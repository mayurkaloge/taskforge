import json

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from agents.__main__ import build_toolsets
from agents.outputs.answer import ANSWER
from agents.runtime import AgentRequest, AgentSpec, DefinitionError, Server, check_server, listen, run_agent, server_toolset
from agents.runtime.definition import _load_tools
from agents.runtime.local import ToolContext, build_local_toolsets, modules_for
from agents.runtime.openapi import OpenApiToolset, base_address, operations
from agents.runtime.servers import _child_env, _load_servers, listed_fingerprint

SPEC = {
    "openapi": "3.0.3",
    "info": {"title": "Ledger", "version": "1"},
    "servers": [{"url": "/api/v1"}],
    "paths": {
        "/payments/{paymentId}": {
            "parameters": [{"name": "paymentId", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"operationId": "getPayment", "summary": "One payment.",
                    "parameters": [{"name": "fields", "in": "query", "schema": {"type": "string"}}]},
            "delete": {"operationId": "deletePayment", "summary": "Delete a payment."},
        },
        "/payments/search": {
            "post": {"summary": "Search payments.", "requestBody": {"required": True, "content": {
                "application/json": {"schema": {"$ref": "#/components/schemas/Query"}}}}},
        },
    },
    "components": {"schemas": {"Query": {"type": "object", "properties": {"supplier": {"type": "string"},
                                                                           "next": {"$ref": "#/components/schemas/Query"}}}}},
}
API = Server("ledger", label="Ledger", url="http://ledger.test/api/v1", openapi="unused.json", key_env="LEDGER_KEY", key_header="X-API-Key")


def ledger(seen: list) -> OpenApiToolset:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/payments/P-404"):
            return httpx.Response(404, json={"message": "no such payment"})
        if request.method == "POST":
            return httpx.Response(200, json={"found": [json.loads(request.content)["supplier"]]})
        raw = request.url.raw_path.decode().split("?")[0]
        return httpx.Response(200, json={"id": raw.rsplit("/", 1)[1], "fields": request.url.params.get("fields")})

    return OpenApiToolset(SPEC, API.url, API.headers(), name="ledger", transport=httpx.MockTransport(handle))


def test_each_operation_is_a_tool_with_its_parameters_and_body():
    ops = {op.name: op for op in operations(SPEC)}
    assert sorted(ops) == ["deletePayment", "getPayment", "post_payments_search"]
    get = ops["getPayment"]
    assert get.read_only and get.input_schema["required"] == ["paymentId"] and set(get.input_schema["properties"]) == {"paymentId", "fields"}
    assert not ops["deletePayment"].read_only
    body = ops["post_payments_search"].input_schema["properties"]["body"]
    assert body["properties"]["supplier"] == {"type": "string"} and "next" in body["properties"]
    assert base_address(SPEC, "https://ledger.test/spec/openapi.json") == "https://ledger.test/api/v1"


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_call_fills_the_path_query_body_and_key_and_a_failure_says_so(anyio_backend, monkeypatch):
    monkeypatch.setenv("LEDGER_KEY", "ledger-secret")
    seen = []
    api = ledger(seen)
    assert await api.call("getPayment", {"paymentId": "P 1/2", "fields": "amount"}) == {"id": "P%201%2F2", "fields": "amount"}
    assert str(seen[0].url) == "http://ledger.test/api/v1/payments/P%201%2F2?fields=amount"
    assert seen[0].headers["x-api-key"] == "ledger-secret" and "ledger-secret" not in str(seen[0].url)
    assert await api.call("post_payments_search", {"body": {"supplier": "S-02"}}) == {"found": ["S-02"]}
    failed = await api.call("getPayment", {"paymentId": "P-404"})
    assert failed["error"] == "the API answered 404" and failed["detail"] == {"message": "no such payment"}


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_only_approved_pinned_operations_reach_the_model(anyio_backend):
    api = ledger([])
    check = await check_server(API, ["getPayment"], {}, client=api)
    assert not check.ok and "not pinned: ['getPayment']" in check.detail
    by_name = {t["name"]: t for t in check.listed}
    assert by_name["deletePayment"]["read_only"] is False and by_name["getPayment"]["endpoint"] == "GET /payments/{paymentId}"
    pins = {"getPayment": listed_fingerprint(by_name["getPayment"])}
    assert (await check_server(API, ["getPayment"], pins, client=api)).ok
    toolset = server_toolset(API, ["getPayment"], pins, client=api)

    def model(messages, info):
        offered = sorted(t.name for t in info.function_tools)
        if len(messages) == 1:
            assert offered == ["getPayment"]
            return ModelResponse(parts=[ToolCallPart("getPayment", {"paymentId": "P-1"})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "done"})])

    seen = []
    spec = AgentSpec(name="asker", input_model=AgentRequest, output_model=ANSWER.model, tool_allowlist=frozenset({"getPayment"}), system_prompt="Ask.")
    with listen(seen.append):
        await run_agent(spec, {"request": "go"}, model=FunctionModel(model), toolsets=[toolset])
    assert [e["tool"] for e in seen if e["type"] == "tool_result" and e["ok"]] == ["getPayment"]


def test_a_command_source_is_one_kind_and_sees_only_what_it_is_given(tmp_path, monkeypatch):
    path = tmp_path / "servers.yaml"
    path.write_text("servers:\n  fs: {command: npx, args: [-y, some-server@1.0.0, data], env: [FS_ROOT]}\n"
                    "  api: {openapi: spec.json, url_env: API_URL}\n", encoding="utf-8")
    servers = _load_servers(str(path), 0)
    assert servers["fs"].kind == "mcp" and servers["fs"].shown == "npx -y some-server@1.0.0 data"
    assert servers["api"].kind == "openapi" and servers["api"].shown == "OpenAPI spec.json at $API_URL"
    monkeypatch.setenv("FS_ROOT", "/data")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    env = _child_env(servers["fs"])
    assert env["FS_ROOT"] == "/data" and "OPENAI_API_KEY" not in env and "PATH" in env
    path.write_text("servers:\n  x: {command: npx, url: http://h}\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="exactly one of url, url_env, script, command"):
        _load_servers(str(path), 1)
    path.write_text("servers:\n  x: {openapi: spec.json, script: s.py}\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="an openapi source"):
        _load_servers(str(path), 2)


BUILT = []


def ledger_tools(ctx: ToolContext) -> FunctionToolset:
    BUILT.append(("ledger", len(ctx.toolsets)))
    tools = FunctionToolset()

    @tools.tool_plain
    def count_payments() -> int:
        return 8

    return tools


def checker_tools(ctx: ToolContext) -> FunctionToolset:
    BUILT.append(("checker", len(ctx.toolsets)))
    tools = FunctionToolset()

    @tools.tool_plain
    def recheck() -> str:
        return "ok"

    return tools


def test_our_tools_come_from_the_module_the_registry_names_and_only_when_needed(tmp_path):
    path = tmp_path / "tools.yaml"
    path.write_text("groups:\n"
                    "  - title: Checker\n    module: tests.test_sources:checker_tools\n    tools: {recheck: {label: R, runs: echo}}\n"
                    "  - title: Ledger\n    module: tests.test_sources:ledger_tools\n    data: rows\n    tools: {count_payments: Count}\n",
                    encoding="utf-8")
    registry = _load_tools(str(path), 0)
    assert modules_for(registry) == ["tests.test_sources:ledger_tools", "tests.test_sources:checker_tools"]
    BUILT.clear()
    built = build_local_toolsets(ToolContext(registry))
    assert BUILT == [("ledger", 0), ("checker", 1)] and built[0].module_ref == "tests.test_sources:ledger_tools"
    BUILT.clear()
    build_local_toolsets(ToolContext(registry, needed=frozenset({"count_payments"})))
    assert BUILT == [("ledger", 0)]
    path.write_text("groups:\n  - title: X\n    data: rows\n    tools: {loose: L}\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="loose: say where it comes from"):
        _load_tools(str(path), 1)


def test_the_shipped_registry_builds_every_module_and_each_provides_its_tools():
    from agents.runtime import load_tools
    from agents.runtime.local import provided

    registry = load_tools()
    offered = {name for ts in build_toolsets(frozenset(), "ddl:", {}, None) for name in provided(ts)}
    ours = {n for n, t in registry.tools.items() if t.module}
    assert ours and ours <= offered, f"listed but not provided: {sorted(ours - offered)}"

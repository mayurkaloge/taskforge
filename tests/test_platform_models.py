import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from starlette.testclient import TestClient

import agents.models as models_module
from agents.ui import server
from agents.ui.server import Studio, create_app
from tests.conftest import copy_assistants
from tests.test_ui import FORM

NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def _filler(schema: dict, defs: dict):
    if "$ref" in schema:
        return _filler(defs[schema["$ref"].rsplit("/", 1)[1]], defs)
    kind = schema.get("type")
    if kind == "object":
        return {k: _filler(schema["properties"][k], defs) for k in schema.get("required", [])}
    return {"array": [], "string": "ok", "integer": 0, "number": 0, "boolean": False}.get(kind)


class Platform(BaseHTTPRequestHandler):
    names = [NAME]
    chats: list[dict] = []
    auth: list[str] = []

    def log_message(self, *args):
        pass

    def _send(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        Platform.auth.append(self.headers.get("Authorization", ""))
        if self.path != "/v1/models":
            return self._send(404, {"detail": "Not Found"})
        self._send(200, {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "examplecorp"} for n in Platform.names]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Platform.chats.append(body)
        message = {"role": "assistant", "content": "All good."}
        if tools := body.get("tools"):
            fn = next((t["function"] for t in tools if t["function"]["name"].startswith("final_result")), tools[0]["function"])
            args = _filler(fn["parameters"], fn["parameters"].get("$defs", {}))
            message = {"role": "assistant", "content": None,
                       "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": fn["name"], "arguments": json.dumps(args)}}]}
        self._send(200, {"id": "chatcmpl-1", "object": "chat.completion", "created": 1793855598, "model": body["model"],
                         "choices": [{"index": 0, "finish_reason": "tool_calls" if tools else "stop", "message": message}],
                         "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}})


@pytest.fixture
def platform(monkeypatch):
    models_module._listed.clear()
    Platform.names, Platform.chats, Platform.auth = [NAME], [], []
    host = ThreadingHTTPServer(("127.0.0.1", 0), Platform)
    threading.Thread(target=host.serve_forever, daemon=True).start()
    monkeypatch.setenv("PLATFORM_LLM_URL", f"http://127.0.0.1:{host.server_port}/v1")
    monkeypatch.setenv("PLATFORM_LLM_KEY", "wk_e2e")
    yield host
    host.shutdown()
    models_module._listed.clear()


@pytest.fixture
def client(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    copy_assistants(folder)
    runs = tmp_path / "runs"
    monkeypatch.setattr(server, "RUNS", runs)
    monkeypatch.setattr(server, "UPLOADS", runs / "ui_uploads")
    with TestClient(create_app(Studio("ddl:", folder=folder, secrets=[]))) as c:
        c.folder, c.runs = folder, runs
        yield c


def test_the_list_is_default_then_the_platforms_models_then_test(platform, client):
    assert client.get("/api/parts").json()["models"] == ["default", f"platform:{NAME}", "test"]
    assert Platform.auth == ["Bearer wk_e2e"]


def test_without_the_platform_configured_the_list_is_default_and_test(client, monkeypatch):
    models_module._listed.clear()
    monkeypatch.delenv("PLATFORM_LLM_URL", raising=False)
    monkeypatch.delenv("PLATFORM_LLM_KEY", raising=False)
    parts = client.get("/api/parts").json()
    assert parts["models"] == ["default", "test"] and parts["models_problems"] == {}
    platform = next(g for g in client.get("/api/debug/status").json()["gateways"] if g["name"] == "platform")
    assert platform["missing"] == ["PLATFORM_LLM_URL", "PLATFORM_LLM_KEY"]


def test_a_platform_that_is_down_is_reported_and_the_page_still_loads(client, monkeypatch):
    models_module._listed.clear()
    monkeypatch.setenv("PLATFORM_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("PLATFORM_LLM_KEY", "wk_secret_value")
    r = client.get("/api/parts")
    assert r.status_code == 200 and r.json()["models"] == ["default", "test"]
    assert "unreachable" in r.json()["models_problems"]["platform"] and "wk_secret_value" not in r.text
    assert "unreachable" in next(g for g in client.get("/api/debug/status").json()["gateways"] if g["name"] == "platform")["problem"]
    models_module._listed.clear()


def test_an_assistant_saves_and_runs_on_a_listed_platform_model(platform, client):
    model = f"platform:{NAME}"
    assert client.post("/api/agents/save", json={**FORM, "model": model}).json()["saved"] == "note-taker.yaml"
    assert model in (client.folder / "note-taker.yaml").read_text(encoding="utf-8")

    run_id = client.post("/api/runs", json={"agent": "note-taker", "request": "hello", "model": model}).json()["id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:") and line[5:].strip() != "{}"]
    assert events[-1]["type"] == "done" and events[-1]["ok"], events[-1]

    assert Platform.chats and {c["model"] for c in Platform.chats} == {NAME}
    folder = client.runs / "note-taker" / run_id.split("/", 1)[1]
    assert "/" not in run_id.split("/", 1)[1] and (folder / "events.jsonl").is_file()
    assert [p.parent.name for p in client.runs.glob("*/ui-*/events.jsonl")] == [folder.name]
    assert client.get("/api/runs").json()[0]["id"] == run_id


def test_default_saves_and_is_checked_as_openai_before_a_run(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert client.post("/api/agents/save", json={**FORM, "model": "default"}).json()["saved"] == "note-taker.yaml"
    run_id = client.post("/api/runs", json={"agent": "note-taker", "request": "hello", "model": "default"}).json()["id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as r:
        text = "".join(r.iter_lines())
    assert "OPENAI_API_KEY" in text


def test_an_assistant_saved_on_an_older_model_can_still_be_saved(client):
    for model in ("openai:gpt-4.1-mini", "ollama:gemma4", "gateway:default"):
        assert client.post("/api/agents/preview", json={**FORM, "model": model}).json()["error"] is None
    assert "model:" in client.post("/api/agents/preview", json={**FORM, "model": "nowhere:x"}).json()["error"]

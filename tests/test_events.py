import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from agents.runtime import AgentRequest, ToolRegistry, agent_as_tool, listen, load_definition, run_agent

INNER = """
name: echo
model: openai:gpt-4.1
output: agents.outputs.answer:ANSWER
prompt: Repeat.
limits: {requests: 4}
"""
OUTER = """
name: outer
model: openai:gpt-4.1
output: agents.outputs.answer:ANSWER
tools: [echo]
prompt: Answer the request with help from the tools.
"""


def inner_model(messages, info):
    retried = any(isinstance(m, ModelRequest) and any(type(p).__name__ == "RetryPromptPart" for p in m.parts) for m in messages)
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "echoed" if retried else "   "})])


def outer_model(messages, info):
    for m in messages:
        if isinstance(m, ModelRequest) and any(isinstance(p, ToolReturnPart) for p in m.parts):
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "done"})])
    return ModelResponse(parts=[ToolCallPart("echo", {"input": {"request": "hi", "files": []}})])


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_events_show_tools_retries_and_sub_runs(tmp_path, anyio_backend):
    (tmp_path / "echo.yaml").write_text(INNER, encoding="utf-8")
    (tmp_path / "outer.yaml").write_text(OUTER, encoding="utf-8")
    inner, outer = load_definition(tmp_path / "echo.yaml"), load_definition(tmp_path / "outer.yaml", ToolRegistry.of("echo"))
    tool = agent_as_tool(inner, model=FunctionModel(inner_model))
    seen = []
    with listen(seen.append):
        await run_agent(outer.spec, AgentRequest(request="go"), model=FunctionModel(outer_model), toolsets=[tool])

    steps = [(e["type"], e["agent"], e["depth"]) for e in seen]
    assert steps == [
        ("run_start", "outer", 1),
        ("tool_call", "outer", 1),
        ("run_start", "echo", 2),
        ("checks", "echo", 2),
        ("checks", "echo", 2),
        ("run_end", "echo", 2),
        ("tool_result", "outer", 1),
        ("checks", "outer", 1),
        ("run_end", "outer", 1),
    ]
    first, second = [e for e in seen if e["type"] == "checks" and e["agent"] == "echo"]
    assert not first["passed"] and "empty_answer" in first["issues"][0] and second["passed"]
    call, result = seen[1], seen[6]
    assert call["tool"] == "echo" and result["id"] == call["id"] and result["ok"] and "echoed" in result["preview"]


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_nothing_is_emitted_without_a_listener_and_a_broken_listener_is_ignored(tmp_path, anyio_backend):
    (tmp_path / "echo.yaml").write_text(INNER, encoding="utf-8")
    inner = load_definition(tmp_path / "echo.yaml")

    def broken(event):
        raise RuntimeError("view crashed")

    with listen(broken):
        result = await run_agent(inner.spec, AgentRequest(request="x"), model=FunctionModel(inner_model))
    assert result.output.answer == "echoed"

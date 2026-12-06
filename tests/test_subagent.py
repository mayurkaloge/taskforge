import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from agents.outputs.answer import AnswerResult
from agents.runtime import AgentRequest, ToolRegistry, agent_as_tool, load_definition, run_agent

INNER = """
name: echo
description: Repeats the request back.
model: openai:gpt-4.1
output: agents.outputs.answer:ANSWER
prompt: Repeat.
limits: {requests: 2}
"""
OUTER = """
name: outer
model: openai:gpt-4.1
output: agents.outputs.answer:ANSWER
tools: [echo]
prompt: Answer the request with help from the tools.
"""


class Out(BaseModel):
    answer: str


def inner_model(answer):
    def model(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": answer})])
    return model


def outer_model(messages, info):
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, ToolReturnPart) and p.tool_name == "echo":
                    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": f"tool said: {p.content}"})])
    return ModelResponse(parts=[ToolCallPart("echo", {"input": {"request": "hi", "files": []}})])


def defs(tmp_path):
    (tmp_path / "echo.yaml").write_text(INNER, encoding="utf-8")
    (tmp_path / "outer.yaml").write_text(OUTER, encoding="utf-8")
    return load_definition(tmp_path / "echo.yaml"), load_definition(tmp_path / "outer.yaml", ToolRegistry.of("echo"))


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_sub_agent_runs_inside_the_outer_agent(tmp_path, anyio_backend):
    inner, outer = defs(tmp_path)
    runs = []
    tool = agent_as_tool(inner, model=FunctionModel(inner_model("echoed")), runs=runs)
    result = await run_agent(outer.spec, AgentRequest(request="go"), model=FunctionModel(outer_model), toolsets=[tool])
    assert result.output.answer == "tool said: {'answer': 'echoed', 'citations': [], 'answered': True, 'open_questions': [], 'out_of_scope': None}"
    assert [c.name for c in result.tool_calls] == ["echo"] and len(runs) == 1 and isinstance(runs[0].result.output, AnswerResult)
    assert runs[0].definition is inner, "the sub-run keeps the definition that ran, for evidence capture"


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_failed_sub_run_is_reported_not_hidden(tmp_path, anyio_backend):
    inner, outer = defs(tmp_path)
    tool = agent_as_tool(inner, model=FunctionModel(inner_model("")), secrets=["s3cret"])
    result = await run_agent(outer.spec, AgentRequest(request="go"), model=FunctionModel(outer_model), toolsets=[tool])
    assert "'failed': True" in result.output.answer and "'error': 'UsageLimitExceeded" in result.output.answer

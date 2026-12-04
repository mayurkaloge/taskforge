import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from agents.outputs.answer import ANSWER
from agents.runtime import AgentRequest, AgentSpec, run_agent


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_third_identical_call_is_not_made(anyio_backend):
    reads: list[str] = []
    files = FunctionToolset()

    @files.tool_plain
    def read_file(path: str) -> str:
        reads.append(path)
        return f"contents of {path}"

    plan = ["a.csv", "a.csv", "a.csv", "b.csv", "a.csv"]

    def model(messages, info):
        returned = [p for m in messages for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
        if len(returned) < len(plan):
            return ModelResponse(parts=[ToolCallPart("read_file", {"path": plan[len(returned)]})])
        model.replies = [p.content for p in returned]
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "done"})])

    spec = AgentSpec(name="reader", input_model=AgentRequest, output_model=ANSWER.model, tool_allowlist=frozenset({"read_file"}),
                     system_prompt="Read.")
    await run_agent(spec, {"request": "go"}, model=FunctionModel(model), toolsets=[files])
    assert reads == ["a.csv", "a.csv", "b.csv"]
    assert model.replies[2].startswith("Not called again: you already called read_file with these same arguments 2 times")
    assert model.replies[3] == "contents of b.csv"

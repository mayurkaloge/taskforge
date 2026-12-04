import pytest
from pydantic import BaseModel, ValidationError
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from agents.runtime import AgentSpec, ValidationContext, ValidationIssue, run_agent

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


class ThingRef(BaseModel):
    id: str


class ThingReport(BaseModel):
    id: str
    value: str


def make_backend(calls: list[str]) -> FunctionToolset:
    backend = FunctionToolset()

    @backend.tool_plain
    def get_thing(id: str) -> str:
        calls.append("get_thing")
        return f"thing-{id}"

    @backend.tool_plain
    def delete_thing(id: str) -> str:
        calls.append("delete_thing")
        return "deleted"

    return backend


def value_is_grounded(output: ThingReport, ctx: ValidationContext[ThingRef]) -> list[ValidationIssue]:
    seen = [c.result for c in ctx.calls_to("get_thing") if not c.failed]
    if output.value not in seen:
        return [ValidationIssue("ungrounded_value", f"value {output.value!r} was not returned by get_thing")]
    return []


def spec(**overrides) -> AgentSpec:
    fields = dict(
        name="thing-reporter",
        input_model=ThingRef,
        output_model=ThingReport,
        tool_allowlist={"get_thing"},
        system_prompt="Look up the thing and report its value.",
        validators=(value_is_grounded,),
        max_retries=2,
    )
    return AgentSpec(**(fields | overrides))


def _tool_results(messages: list[ModelMessage]) -> list[str]:
    return [p.content for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)]


def _answer(info: AgentInfo, **args) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])


def honest_model(seen_tools: list[list[str]] | None = None) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if seen_tools is not None:
            seen_tools.append(sorted(t.name for t in info.function_tools))
        results = _tool_results(messages)
        if not results:
            return ModelResponse(parts=[ToolCallPart("get_thing", {"id": "a"})])
        return _answer(info, id="a", value=results[-1])

    return FunctionModel(respond)


async def test_runner_returns_typed_output_and_tool_calls():
    calls: list[str] = []
    result = await run_agent(spec(), {"id": "a"}, model=honest_model(), toolsets=[make_backend(calls)])

    assert isinstance(result.output, ThingReport)
    assert result.output == ThingReport(id="a", value="thing-a")
    assert [(c.name, c.arg_names, c.result, c.failed) for c in result.tool_calls] == [("get_thing", ["id"], "thing-a", False)]
    assert result.usage.requests == 2
    assert calls == ["get_thing"]


async def test_invalid_input_fails_before_any_model_call():
    model_calls = []

    def respond(messages, info):
        model_calls.append(1)
        return _answer(info, id="x", value="x")

    with pytest.raises(ValidationError):
        await run_agent(spec(), {"wrong_field": 1}, model=FunctionModel(respond))
    assert model_calls == []


async def test_model_only_sees_allowlisted_tools():
    seen: list[list[str]] = []
    await run_agent(spec(), ThingRef(id="a"), model=honest_model(seen), toolsets=[make_backend([])])
    assert seen and all(tools == ["get_thing"] for tools in seen)


async def test_disallowed_tool_call_never_reaches_backend():
    calls: list[str] = []

    def rogue(messages, info):
        if not any(isinstance(m, ModelRequest) and any(isinstance(p, RetryPromptPart) for p in m.parts) for m in messages):
            return ModelResponse(parts=[ToolCallPart("delete_thing", {"id": "a"})])
        results = _tool_results(messages)
        if not results:
            return ModelResponse(parts=[ToolCallPart("get_thing", {"id": "a"})])
        return _answer(info, id="a", value=results[-1])

    result = await run_agent(spec(), {"id": "a"}, model=FunctionModel(rogue), toolsets=[make_backend(calls)])
    assert "delete_thing" not in calls
    assert result.output.value == "thing-a"


async def test_validator_issue_is_fed_back_and_model_recovers():
    retry_messages: list[str] = []

    def hallucinates_first(messages, info):
        retries = [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, RetryPromptPart)]
        retry_messages.extend(str(p.content) for p in retries)
        if not retries:
            return _answer(info, id="a", value="made-up")
        results = _tool_results(messages)
        if not results:
            return ModelResponse(parts=[ToolCallPart("get_thing", {"id": "a"})])
        return _answer(info, id="a", value=results[-1])

    result = await run_agent(spec(), {"id": "a"}, model=FunctionModel(hallucinates_first), toolsets=[make_backend([])])
    assert result.output.value == "thing-a"
    assert any("ungrounded_value" in m for m in retry_messages)


async def test_validators_still_failing_after_max_retries_raises():
    attempts = []

    def always_wrong(messages, info):
        attempts.append(1)
        return _answer(info, id="a", value="made-up")

    with pytest.raises(UnexpectedModelBehavior):
        await run_agent(spec(max_retries=2), {"id": "a"}, model=FunctionModel(always_wrong), toolsets=[make_backend([])])
    assert len(attempts) == 3


def test_spec_rejects_bad_definitions():
    with pytest.raises(ValueError):
        spec(name="")
    with pytest.raises(ValueError):
        spec(max_retries=-1)
    assert spec(tool_allowlist=["get_thing"]).tool_allowlist == frozenset({"get_thing"})

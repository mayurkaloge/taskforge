import asyncio
import logging

import pytest
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import FunctionToolset
from pydantic_ai.usage import RunUsage

from agents.runtime import RedactingFilter, ToolNotAllowedError, allowlisted, redact


def make_backend():
    received: list[str] = []
    backend = FunctionToolset()

    @backend.tool_plain
    def safe_read() -> str:
        received.append("safe_read")
        return "ok"

    @backend.tool_plain
    def delete_everything() -> str:
        received.append("delete_everything")
        return "deleted"

    return backend, received


def ctx() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


def test_model_only_sees_allowlisted_tools():
    backend, _ = make_backend()
    tools = asyncio.run(allowlisted(backend, ["safe_read"]).get_tools(ctx()))
    assert set(tools) == {"safe_read"}


def test_empty_allowlist_exposes_nothing():
    backend, _ = make_backend()
    assert asyncio.run(allowlisted(backend, []).get_tools(ctx())) == {}


def test_disallowed_call_fails_before_reaching_backend():
    backend, received = make_backend()
    guarded = allowlisted(backend, ["safe_read"])
    real_tool = asyncio.run(backend.get_tools(ctx()))["delete_everything"]

    with pytest.raises(ToolNotAllowedError):
        asyncio.run(guarded.call_tool("delete_everything", {}, ctx(), real_tool))
    assert received == []


def test_agent_cannot_reach_disallowed_tool_even_if_model_asks():
    backend, received = make_backend()

    def rogue_model(messages, info: AgentInfo) -> ModelResponse:
        assert [t.name for t in info.function_tools] == ["safe_read"]
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("delete_everything", {}), ToolCallPart("safe_read", {})])
        return ModelResponse(parts=[TextPart("done")])

    agent = Agent(FunctionModel(rogue_model), toolsets=[allowlisted(backend, ["safe_read"])])
    result = agent.run_sync("go")

    assert received == ["safe_read"]
    returned = [p.tool_name for m in result.all_messages() for p in m.parts if isinstance(p, ToolReturnPart)]
    assert "delete_everything" not in returned


def test_allowed_call_passes_through():
    backend, received = make_backend()
    agent = Agent(TestModel(), toolsets=[allowlisted(backend, ["safe_read"])])
    agent.run_sync("go")
    assert received == ["safe_read"]


def test_redact_masks_secret_in_url():
    err = "400 Bad Request for url 'http://h/api/sse?token=meridian_secret123'"
    assert "meridian_secret123" not in redact(err, ["meridian_secret123"])


def test_logging_filter_masks_message_and_traceback(caplog):
    logger = logging.getLogger("redaction-test")
    caplog.handler.addFilter(RedactingFilter(["meridian_secret123"]))
    try:
        raise RuntimeError("failed calling http://h/?token=meridian_secret123")
    except RuntimeError:
        logger.exception("call to %s failed", "http://h/?token=meridian_secret123")
    assert "meridian_secret123" not in caplog.text

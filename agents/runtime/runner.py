from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic

from pydantic_ai import Agent, ModelRetry, RunContext, capture_run_messages
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.usage import RunUsage, UsageLimits

from . import durable
from .events import EventToolset, agent_scope, emit
from .repeat_guard import RepeatGuard
from .skills import skills_toolset
from .spec import AgentSpec, InputT, OutputT, ToolCallRecord, ValidationContext, declined, declined_result_is_empty
from .tool_policy import allowlisted

DEFAULT_USAGE_LIMITS = UsageLimits(request_limit=10, total_tokens_limit=50_000)
_OUTPUT_TOOL_PREFIX = "final_result"


@dataclass(frozen=True)
class RunResult(Generic[OutputT]):
    output: OutputT
    tool_calls: tuple[ToolCallRecord, ...]
    usage: RunUsage
    elapsed_s: float
    messages: tuple[ModelMessage, ...]

    @property
    def declined(self) -> str | None:
        """Why the agent declined the request as not part of its job, or None. A declined run is not a success."""
        return declined(self.output)

    @property
    def served(self) -> tuple[str, ...]:
        """The model ids the responses came back with: what was actually served, which behind a gateway's
        ``default`` may differ from what was asked for."""
        return served_by(self.messages)


def served_by(messages: Sequence[ModelMessage]) -> tuple[str, ...]:
    return tuple(sorted({m.model_name for m in messages if isinstance(m, ModelResponse) and m.model_name}))


def build_prompt(agent_input: Any) -> str:
    """The user prompt is the validated input as JSON; the spec's system prompt explains what to do."""
    return f"Input:\n{agent_input.model_dump_json(indent=2)}"


def tool_calls_from(messages: Sequence[ModelMessage]) -> tuple[ToolCallRecord, ...]:
    outcomes: dict[str, tuple[str, bool]] = {}
    for m in messages:
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, ToolReturnPart):
                    outcomes[p.tool_call_id] = (p.model_response_str(), False)
                elif isinstance(p, RetryPromptPart) and p.tool_call_id:
                    outcomes[p.tool_call_id] = (p.model_response(), True)
    calls = []
    for m in messages:
        if isinstance(m, ModelResponse):
            for p in m.parts:
                if isinstance(p, ToolCallPart) and not p.tool_name.startswith(_OUTPUT_TOOL_PREFIX):
                    result, failed = outcomes.get(p.tool_call_id, (None, False))
                    calls.append(ToolCallRecord(p.tool_name, p.args_as_dict() or {}, result, failed))
    return tuple(calls)


async def run_agent(
    spec: AgentSpec[InputT, OutputT],
    agent_input: InputT | Mapping[str, Any],
    *,
    model: Model | str,
    toolsets: Sequence[AbstractToolset[Any]] = (),
    usage_limits: UsageLimits | None = None,
    model_settings: ModelSettings | None = None,
    files: Mapping[str, Path] | None = None,
) -> RunResult[OutputT]:
    """Validate the input, run the agent with only the allowlisted tools, check validators, return typed output.

    ``files``: those uploaded for the run, by name; its skills' scripts may read them.

    Raises pydantic.ValidationError for bad input (before any model call), and the Pydantic AI exception
    if validators still fail after spec.max_retries retries or a usage limit is hit.
    """
    validated = spec.input_model.model_validate(agent_input)
    seen: dict[str, int] = {}

    agent = Agent(
        model,
        name=spec.name,
        instructions=spec.system_prompt,
        output_type=spec.output_model,
        toolsets=[*(EventToolset(wrapped=RepeatGuard(wrapped=durable.DurableSteps(wrapped=allowlisted(ts, spec.tool_allowlist)), seen=seen))
                    for ts in toolsets),
                  *([EventToolset(wrapped=RepeatGuard(wrapped=durable.DurableSteps(wrapped=skills_toolset(spec.skills, dict(files or {}))),
                                                      seen=seen))] if spec.skills else [])],
        retries=spec.max_retries,
        model_settings=model_settings,
        capabilities=durable.capabilities(),
    )
    check_names = [getattr(v, "__name__", str(v)) for v in spec.validators]

    @agent.output_validator
    def _run_validators(ctx: RunContext[None], output: OutputT) -> OutputT:
        vctx = ValidationContext(input=validated, tool_calls=tool_calls_from(ctx.messages))
        if reason := declined(output):
            issues = declined_result_is_empty(output, vctx)
            emit("checks", passed=not issues, checks=["declined_result_is_empty"], issues=[str(i) for i in issues],
                 failed=["declined_result_is_empty"] if issues else [], declined=reason)
        else:
            found = [(name, list(v(output, vctx))) for name, v in zip(check_names, spec.validators)]
            issues = [i for _, these in found for i in these]
            emit("checks", passed=not issues, checks=check_names, issues=[str(i) for i in issues],
                 failed=[name for name, these in found if these])
        if issues:
            raise ModelRetry("Your answer failed these checks; fix them and answer again:\n" + "\n".join(map(str, issues)))
        return output

    started = time.perf_counter()
    with agent_scope(spec.name):
        emit("run_start", model=getattr(model, "model_name", str(model)), tools=sorted(spec.tool_allowlist), checks=check_names,
             skills=[{"name": s.name, "version": s.version} for s in spec.skills])
        with capture_run_messages() as captured:
            try:
                async with agent:
                    result = await agent.run(build_prompt(validated), usage_limits=usage_limits or DEFAULT_USAGE_LIMITS)
            except Exception as e:
                emit("run_failed", error=f"{type(e).__name__}: {e}"[:1000], cost=_cost(captured),
                     requests=sum(isinstance(m, ModelResponse) for m in captured), seconds=round(time.perf_counter() - started, 1),
                     served=list(served_by(captured)))
                raise
        messages = tuple(result.all_messages())
        emit("run_end", declined=declined(result.output), requests=result.usage.requests, input_tokens=result.usage.input_tokens,
             output_tokens=result.usage.output_tokens, cost=_cost(messages), seconds=round(time.perf_counter() - started, 1),
             output=result.output.model_dump(mode="json"), served=list(served_by(messages)))
    return RunResult(
        output=result.output,
        tool_calls=tool_calls_from(messages),
        usage=result.usage,
        elapsed_s=time.perf_counter() - started,
        messages=messages,
    )


def _cost(messages: Sequence[ModelMessage]) -> float | None:
    try:
        return round(float(sum(m.cost().total_price for m in messages if isinstance(m, ModelResponse))), 4)
    except Exception:
        return None

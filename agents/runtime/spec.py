from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


@dataclass(frozen=True)
class ToolCallRecord:
    """One tool call the agent made during a run, with what came back."""

    name: str
    args: dict[str, Any]
    result: str | None
    failed: bool

    @property
    def arg_names(self) -> list[str]:
        """Argument names only - safe to log (values may contain data)."""
        return sorted(self.args)


@dataclass(frozen=True)
class ValidationIssue:
    """A structured validator finding, fed back to the model on retry."""

    code: str
    message: str

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


@dataclass(frozen=True)
class ValidationContext(Generic[InputT]):
    """What a validator can see besides the output: the input and the tool calls actually made."""

    input: InputT
    tool_calls: tuple[ToolCallRecord, ...]

    def calls_to(self, tool_name: str) -> list[ToolCallRecord]:
        return [c for c in self.tool_calls if c.name == tool_name]

    def returned_texts(self, echo_keys: frozenset[str] = frozenset({"question", "query", "sql", "q", "request", "args", "arguments"})) -> list[str]:
        """Every string the run's tools returned (looking inside JSON: keys and values), leaving out the fields in which
        a tool echoes what it was asked (a search's question, a query's text). What a tool was asked is not what it
        found, so an id the model made up must not count as read because a tool repeated it."""
        return [t for c in self.tool_calls if not c.failed and c.result for t in _strings(c.result, echo_keys)]


def _strings(node: Any, skip: frozenset[str]) -> list[str]:
    if isinstance(node, str):
        try:
            inner = json.loads(node)
        except ValueError:
            return [node]
        return _strings(inner, skip) if not isinstance(inner, str) else [inner]
    if isinstance(node, dict):
        return [t for k, v in node.items() if str(k) not in skip for t in [str(k), *_strings(v, skip)]]
    if isinstance(node, list):
        return [t for v in node for t in _strings(v, skip)]
    return []


DECLINE = "out_of_scope"
"""A result field the model fills only when the request is not part of the agent's job. Such a result skips the
agent's checks, must carry nothing else, and is reported as declined, never as a success."""


def decline_field() -> Any:
    return Field(default=None, description=(
        "Only when the request is not part of this job: one sentence saying why, and leave every other field empty. "
        "Never use it because the task is hard, something is missing or a check failed; do the work and report those."))


def declined(output: BaseModel) -> str | None:
    """The reason a result declines the request, or None."""
    reason = getattr(output, DECLINE, None)
    return reason.strip() or None if isinstance(reason, str) else None


def declined_result_is_empty(output: BaseModel, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """A declined result carries nothing but the reason (a field left at its default carries nothing either)."""
    filled = [name for name, info in type(output).model_fields.items() if name != DECLINE and getattr(output, name)
              and (info.is_required() or getattr(output, name) != info.get_default(call_default_factory=True))]
    if filled:
        return [ValidationIssue("declined_with_content", f"{DECLINE} is set but so is {filled}. Either the request is not "
                                f"part of this job (then leave {filled} empty) or it is (then leave {DECLINE} empty and do it)")]
    return []


Validator = Callable[[OutputT, ValidationContext[InputT]], list[ValidationIssue]]
"""Returns [] when the output passes, otherwise the issues found."""


@dataclass(frozen=True)
class AgentSpec(Generic[InputT, OutputT]):
    name: str
    input_model: type[InputT]
    output_model: type[OutputT]
    tool_allowlist: frozenset[str]
    system_prompt: str
    validators: tuple[Validator[InputT, OutputT], ...] = field(default=())
    max_retries: int = 2
    skills: tuple[Any, ...] = ()

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("AgentSpec.name is required")
        if self.max_retries < 0:
            raise ValueError("AgentSpec.max_retries must be >= 0")
        object.__setattr__(self, "tool_allowlist", frozenset(self.tool_allowlist))
        object.__setattr__(self, "validators", tuple(self.validators))

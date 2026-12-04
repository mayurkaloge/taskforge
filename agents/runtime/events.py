from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.toolsets import WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool

Listener = Callable[[dict[str, Any]], None]
PREVIEW = 2000

_listener: ContextVar[Listener | None] = ContextVar("agent_event_listener", default=None)
_agent: ContextVar[tuple[str, int, int | None]] = ContextVar("agent_event_agent", default=("", 0, None))
_call: ContextVar[int | None] = ContextVar("agent_event_call", default=None)
_ids = itertools.count(1)


@contextmanager
def listen(listener: Listener) -> Iterator[None]:
    token = _listener.set(listener)
    try:
        yield
    finally:
        _listener.reset(token)


def emit(kind: str, **data: Any) -> None:
    listener = _listener.get()
    if listener is None:
        return
    agent, depth, in_call = _agent.get()
    event = {"type": kind, "agent": agent, "depth": depth, "t": round(time.time(), 3), **data}
    if in_call is not None:
        event["in_call"] = in_call
    try:
        listener(event)
    except Exception:
        pass


@contextmanager
def agent_scope(name: str) -> Iterator[None]:
    """Events emitted inside belong to this agent, one level deeper than the caller, inside the caller's tool call."""
    token = _agent.set((name, _agent.get()[1] + 1, _call.get()))
    try:
        yield
    finally:
        _agent.reset(token)


@dataclass
class EventToolset(WrapperToolset[Any]):
    """Emits tool_call / tool_result around every call of the wrapped toolset."""

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]) -> Any:
        if _listener.get() is None:
            return await super().call_tool(name, tool_args, ctx, tool)
        call_id = next(_ids)
        emit("tool_call", id=call_id, tool=name, args=tool_args)
        started = time.perf_counter()
        token = _call.set(call_id)
        try:
            result = await super().call_tool(name, tool_args, ctx, tool)
        except Exception as e:
            emit("tool_result", id=call_id, tool=name, ok=False, ms=_ms(started), preview=f"{type(e).__name__}: {e}"[:PREVIEW])
            raise
        finally:
            _call.reset(token)
        failed = isinstance(result, dict) and (result.get("failed") is True or "error" in result)
        text = str(result)
        emit("tool_result", id=call_id, tool=name, ok=not failed, ms=_ms(started), size=len(text), preview=text[:PREVIEW])
        return result


def total_cost(events: list[dict[str, Any]]) -> float | None:
    """What a run and every run inside it spent, failed ones included: the sum of their run_end and run_failed
    costs. None when a cost is unknown (no price list for the model)."""
    costs = [e.get("cost") for e in events if e.get("type") in ("run_end", "run_failed")]
    return None if any(c is None for c in costs) else round(sum(costs), 4)


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)

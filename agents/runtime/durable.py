from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.toolsets import WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool


def in_workflow_code() -> bool:
    """Running in a workflow, and not inside one of its steps (where everything is part of that step)."""
    try:
        from dbos import DBOS
    except ImportError:
        return False
    try:
        return DBOS.workflow_id is not None and DBOS.step_id is None
    except Exception:
        return False


def capabilities() -> list[Any]:
    """For an agent built in workflow code: its model requests become steps (pydantic-ai's DBOS integration)."""
    if not in_workflow_code():
        return []
    from pydantic_ai.durable_exec.dbos import DBOSDurability

    return [DBOSDurability()]


@dataclass
class DurableSteps(WrapperToolset[Any]):
    """Each tool call one step, in workflow code: recorded once it returns (or raises), never retried by itself (a
    tool may change something), and on recovery its recorded result is given back without calling the tool."""

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]) -> Any:
        if not in_workflow_code():
            return await super().call_tool(name, tool_args, ctx, tool)
        from dbos import DBOS

        return await DBOS.run_step_async({"name": f"tool:{name}", "retries_allowed": False}, super().call_tool, name, tool_args, ctx, tool)

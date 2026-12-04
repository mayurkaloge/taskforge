from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.toolsets import AbstractToolset, WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool


class ToolNotAllowedError(PermissionError):
    """Raised when a tool outside the allowlist is called. Never retried."""

    def __init__(self, tool_name: str, allowed: Iterable[str]):
        self.tool_name = tool_name
        super().__init__(f"Tool {tool_name!r} is not in the allowlist {sorted(allowed)}")


@dataclass
class AllowlistToolset(WrapperToolset[Any]):
    allowed: frozenset[str] = field(default_factory=frozenset)

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        tools = await super().get_tools(ctx)
        return {name: tool for name, tool in tools.items() if name in self.allowed}

    async def call_tool(
        self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]
    ) -> Any:
        if name not in self.allowed:
            raise ToolNotAllowedError(name, self.allowed)
        return await super().call_tool(name, tool_args, ctx, tool)


def allowlisted(toolset: AbstractToolset[Any], allowed: Iterable[str]) -> AllowlistToolset:
    return AllowlistToolset(wrapped=toolset, allowed=frozenset(allowed))

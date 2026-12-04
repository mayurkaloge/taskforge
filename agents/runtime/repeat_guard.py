from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import RunContext
from pydantic_ai.toolsets import WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool

ALLOWED_REPEATS = 2


def said_again(name: str, times: int) -> str:
    return (f"Not called again: you already called {name} with these same arguments {times} times in this task, and its "
            "result is above. Use what you have. If you have what the task needs, give your result now.")


@dataclass
class RepeatGuard(WrapperToolset[Any]):
    seen: dict[str, int] = field(default_factory=dict)

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]) -> Any:
        key = name + "\x00" + json.dumps(tool_args, sort_keys=True, default=str)
        times = self.seen.get(key, 0)
        self.seen[key] = times + 1
        if times >= ALLOWED_REPEATS:
            return said_again(name, times)
        return await super().call_tool(name, tool_args, ctx, tool)

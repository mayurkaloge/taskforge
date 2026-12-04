from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic_ai.toolsets import AbstractToolset

from .parts import ToolRegistry


@dataclass
class ToolContext:
    """What a module's toolset may need for one run (or for listing and trying tools, when ``needed`` is empty)."""

    registry: ToolRegistry
    needed: frozenset[str] = frozenset()
    files: dict[str, Path] = field(default_factory=dict)
    model: Any = None
    secrets: tuple[str, ...] = ()
    runs: list | None = None
    settings: dict[str, str] = field(default_factory=dict)
    toolsets: list[AbstractToolset[Any]] = field(default_factory=list)
    folder: Path | None = None

    def wants(self, tool: str) -> bool:
        return not self.needed or tool in self.needed

    def assistant(self, name: str):
        """The assistant a tool runs: from the caller's folder, else from wherever assistants are (the packs' included)."""
        from .definition import DEFAULT_FOLDER, find_definition, load_agent

        folder = self.folder or DEFAULT_FOLDER
        return load_agent(name, folder if find_definition(name, folder) else DEFAULT_FOLDER)

    def budget(self, tool: str) -> float | None:
        """What all calls of a tool that runs an assistant may spend together in one run: calls_per_run of that
        assistant's cost cap (None: no cap)."""
        info = self.registry.tools[tool]
        cap = self.assistant(info.runs).usage_limits.cost_limit if info.runs else None
        return float(cap) * info.calls_per_run if cap is not None else None


def modules_for(registry: ToolRegistry, needed: Iterable[str] = ()) -> list[str]:
    """The modules providing the needed tools (all, when none are named), those running assistants last."""
    needed = set(needed)
    order: list[str] = []
    for name, tool in registry.tools.items():
        if tool.module and (not needed or name in needed) and tool.module not in order:
            order.append(tool.module)
    runs = {t.module for t in registry.tools.values() if t.runs and t.module}
    return [m for m in order if m not in runs] + [m for m in order if m in runs]


def build_local_toolsets(ctx: ToolContext) -> list[AbstractToolset[Any]]:
    """One toolset per module the context needs, in order; each sees the ones built before it."""
    from .definition import resolve

    built: list[AbstractToolset[Any]] = []
    for ref in modules_for(ctx.registry, ctx.needed):
        factory: Callable[[ToolContext], AbstractToolset[Any]] = resolve(ref, field=f"module {ref}")
        toolset = factory(ToolContext(**{**ctx.__dict__, "toolsets": [*ctx.toolsets, *built]}))
        try:
            toolset.module_ref = ref
        except AttributeError:
            pass
        built.append(toolset)
    return built


def provided(toolset: AbstractToolset[Any]) -> dict[str, Any]:
    """The tools a built toolset holds, by name (a FunctionToolset's own; empty for others)."""
    return dict(getattr(toolset, "tools", {}) or {})

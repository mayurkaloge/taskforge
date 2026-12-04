from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from pydantic import BaseModel

from .spec import Validator


@dataclass(frozen=True)
class Check:
    """A named validator with the one-line description the UI shows. ``needs`` names the tools whose results it
    reads: a definition that turns the check on must allow them, or the result could never pass. ``reads`` is the
    result schema it is written for (None: any result); a definition producing something else can't use it."""

    name: str
    description: str
    run: Validator[Any, Any]
    default_on: bool = True
    needs: tuple[str, ...] = ()
    reads: type[BaseModel] | None = None

    def fits(self, output_model: type[BaseModel]) -> bool:
        return self.reads is None or issubclass(output_model, self.reads)


@dataclass(frozen=True)
class OutputType:
    name: str
    description: str
    model: type[BaseModel]
    builtin: tuple[Validator[Any, Any], ...] = ()
    optional: tuple[Check, ...] = ()
    files: Callable[[Any], dict[str, str]] | None = None

    def check(self, name: str) -> Check:
        for p in self.optional:
            if p.name == name:
                return p
        raise KeyError(f"{self.name} has no optional check {name!r}; known: {[p.name for p in self.optional]}")

    @property
    def default_checks(self) -> tuple[Validator[Any, Any], ...]:
        return self.builtin + tuple(p.run for p in self.optional if p.default_on)


@dataclass(frozen=True)
class Tool:
    """An approved tool, as the loader and the UI see it. What it does comes from the tool's own description.

    ``runs`` names the definition it runs on a model of its own: such a tool costs money, each call under that
    definition's cap, and all its calls in one run under ``calls_per_run`` of those caps. ``checks`` are offered
    to a definition that allows the tool (the default-on ones apply unless the definition lists its checks).
    ``part`` names the argument that says which part of a job a call builds (one call, one part): the UI tracks,
    retries and accepts each part on its own, called ``part_name`` there. ``server`` names the MCP server the tool
    comes from (agents/config/servers.yaml); None for our own tools, which ``module`` provides (package.module:name, a
    function from a ToolContext to a toolset; see local.py). ``data`` is the kinds of data its results carry
    (agents/config/data_policy.yaml); empty for a tool that runs an assistant, which carries what that one's tools bring.
    ``pack`` is the domain pack it comes with (agents/runtime/packs.py); None for the core's. ``tool`` is the name the
    server itself gives the tool, when it is approved under another (two sources offer a tool of the same name);
    ``remote`` is the name the server is called with either way."""

    name: str
    label: str = ""
    group: str = ""
    runs: str | None = None
    calls_per_run: int = 2
    checks: tuple[Check, ...] = ()
    part: str | None = None
    part_name: str = "part"
    server: str | None = None
    data: tuple[str, ...] = ()
    module: str | None = None
    pack: str | None = None
    tool: str | None = None

    @property
    def remote(self) -> str:
        return self.tool or self.name

    @property
    def paid(self) -> bool:
        return self.runs is not None


@dataclass(frozen=True)
class ToolGroup:
    title: str
    note: str = ""
    tools: tuple[str, ...] = ()
    pack: str | None = None


@dataclass(frozen=True)
class ToolRegistry:
    """Every tool a definition may name, in groups for the UI, plus the tools a new definition of each output type
    starts with. A definition naming anything else is refused."""

    tools: dict[str, Tool]
    groups: tuple[ToolGroup, ...] = ()
    suggested: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def of(cls, *tools: Tool | str) -> ToolRegistry:
        made = [t if isinstance(t, Tool) else Tool(t) for t in tools]
        return cls({t.name: t for t in made}, (ToolGroup("", tools=tuple(t.name for t in made)),))

    def checks_with(self, allowed: Iterable[str]) -> dict[str, tuple[Tool, Check]]:
        """The checks that come with the allowed tools, by name."""
        return {c.name: (self.tools[t], c) for t in allowed if t in self.tools for c in self.tools[t].checks}


def discover(module: ModuleType, kind: type) -> list[tuple[str, Any]]:
    """(import path, object) for every ``kind`` instance defined at module level, in definition order."""
    return [(f"{module.__name__}:{name}", obj) for name, obj in vars(module).items()
            if isinstance(obj, kind) and not name.startswith("_")]

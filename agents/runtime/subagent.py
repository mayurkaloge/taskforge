from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from pydantic_ai.models import Model
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

from .definition import AgentDefinition
from .evidence import SubRun
from .redaction import redact
from .runner import run_agent


def agent_as_tool(
    definition: AgentDefinition,
    *,
    model: Model | str,
    toolsets: Sequence[AbstractToolset[Any]] = (),
    name: str | None = None,
    secrets: Iterable[str] = (),
    runs: list[SubRun] | None = None,
) -> FunctionToolset[Any]:
    """A toolset with one tool, ``name`` (default: the definition's name with ``-`` as ``_``).

    ``runs`` collects every sub-run as a SubRun — the definition that ran (its name and version are
    what evidence capture names) with its RunResult — for usage, logging and evidence by the caller.
    """
    spec = definition.spec
    tool_name = name or spec.name.replace("-", "_")
    secrets = tuple(secrets)

    async def run(input: spec.input_model) -> dict[str, Any]:
        try:
            result = await run_agent(spec, input, model=model, toolsets=toolsets, usage_limits=definition.usage_limits)
        except Exception as e:
            return {"failed": True, "error": redact(f"{type(e).__name__}: {e}", secrets)[:500]}
        if runs is not None:
            runs.append(SubRun(definition=definition, result=result))
        return result.output.model_dump()

    run.__annotations__ = {"input": spec.input_model, "return": dict[str, Any]}
    toolset: FunctionToolset[Any] = FunctionToolset(id=f"subagent-{tool_name}")
    toolset.add_function(run, name=tool_name, description=definition.description or spec.name)
    return toolset

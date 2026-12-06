"""Verification for the working brief's 2b question: is the per-run tool budget (``calls_per_run`` x the
assistant's cost cap) enforced on every route to a model-backed tool?

Route map, each inspected against the code (baseline commit):

- The only model-backed tool in the shipped registries is ``ssm_to_sql``
  (``packs/data_engineering/tools.yaml:49``, ``runs: ssm-branch-sql``). Its per-run budget is sized in
  ``agents/runtime/local.py:37-42`` (``ToolContext.budget``) and wired into the toolset by the registry's
  factory at ``packs/data_engineering/tools/mapping.py:203-208`` (``budget_usd=ctx.budget(GENERATOR)``).
  The per-call refusal lives at ``mapping.py:126-130``; a failed call books its whole cap at
  ``mapping.py:141-144`` and a successful one its measured cost at ``mapping.py:145``.
- Every production run path builds toolsets through ``build_toolsets`` (``agents/__main__.py:154-181``)
  -> ``build_local_toolsets`` (``agents/runtime/local.py:46-63``), which calls each module's factory with
  the run's model: the UI run path (``agents/ui/server.py:1354``), the CLI run path (``agents/__main__.py:355``)
  and the CLI eval path (``agents/__main__.py:445``). The Studio's evals and schedules start runs through
  ``Studio.start`` (``agents/ui/server.py:832, 1012``) -> ``prepare`` -> the same ``_execute`` at line 1354.
  So all of them reach the factory that wires the budget.
- The UI's try-a-tool path builds toolsets with ``model=None`` (``agents/ui/server.py:299-304``) and offers
  only free tools there (``server.py:2030-2033``); with no model the factory disables the generator and the
  tool refuses with "ssm_to_sql is not configured" (``mapping.py:119-120``) - it fails closed.
- Sub-agent-as-tool (``agents/runtime/subagent.py:14-43``) passes the inner definition's own usage limits on
  every call (line 33); no shipped registry entry uses it, and ``tests/test_subagent.py:62-69`` already shows
  the inner cap surfacing as a reported failure.
- Skill scripts cannot reach a model at all: the script sandbox refuses every import outside the standard
  library and ``agents.library`` (``agents/runtime/scripts.py:52-56``), and neither carries the runtime.

The tests below drive the real registry and the real factory (no existing test did), and assert the run
budget sized from ``calls_per_run`` is wired and enforced: with ``calls_per_run: 2`` and a $0.05 cap, two
failed calls book the full budget and the third call is refused.
"""

import pytest
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models.function import FunctionModel

from agents.runtime import load_tools
from agents.runtime.local import ToolContext
from packs.data_engineering.tools.mapping import toolset as mapping_entry

BRANCH = """
name: ssm-branch-sql
title: Write the SQL for one mapping branch
description: Write one Spark SQL query for one branch of a target table.
model: openai:gpt-4.1
input: packs.data_engineering.specs.ssm_branch_sql:SsmBranch
output: packs.data_engineering.outputs.sql:SQL
tools: [find_tables, get_table_columns]
max_retries: 1
limits: {requests: 12, cost_usd: 0.05}
prompt: |
  You write one Spark SQL query for one branch of a target table.
"""


@pytest.fixture
def branch_folder(tmp_path):
    """A definitions folder of its own, whose ssm-branch-sql caps a call at $0.05. A folder that is not the
    default one is searched alone (agents/runtime/definition.py:444-451), so nothing here touches the pack's
    own definition file."""
    (tmp_path / "ssm-branch-sql.yaml").write_text(BRANCH, encoding="utf-8")
    return tmp_path


def context(files, folder, model):
    """The ToolContext a run builds, with the real registry and the run's model set."""
    return ToolContext(load_tools(), frozenset(), files, model, (), None, {}, [], folder)


def test_the_registry_factory_wires_the_run_budget(branch_folder, monkeypatch):
    """The factory must size the budget from the registry's calls_per_run (2) x the assistant's cap ($0.05)."""
    import packs.data_engineering.tools.mapping as mapping

    seen = {}
    real = mapping.mapping_toolset

    def spy(*args, **kw):
        seen.update(budget=kw.get("budget_usd"), branch=args[1] if args else kw.get("branch_tool"))
        return real(*args, **kw)

    monkeypatch.setattr(mapping, "mapping_toolset", spy)
    model = FunctionModel(lambda messages, info: ModelResponse())
    mapping_entry(context({}, branch_folder, model))
    assert seen["branch"] is not None, "factory disabled the generator with a model present"
    assert seen["budget"] == 0.10, "budget not sized from calls_per_run (2) x the $0.05 cap"


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_the_call_past_calls_per_run_is_refused_by_the_run_budget(branch_folder, anyio_backend):
    """Two failed calls book their $0.05 caps each; the third call must be refused by the run budget."""
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.create_sheet("Mapping")
    ws.append(["Party master mapping"])
    ws.append(["#", "Target Column", "Source Table", "Source Column", "Transformation Logic", "Processing Steps"])
    ws.append([1, "PARTY_CODE", "CUSTOMER", "CUST_CODE", "Direct mapping", None])
    sheet = branch_folder / "ssm.xlsx"
    wb.save(sheet)

    def failing_branch(messages, info):
        raise ValueError("branch model down")

    ctx = context({"ssm.xlsx": sheet}, branch_folder, FunctionModel(failing_branch))
    tools = mapping_entry(ctx)
    tools.tools["read_mapping_sheet"].function("ssm.xlsx")
    to_sql = tools.tools["ssm_to_sql"].function

    first = await to_sql("PARTY", "CUSTOMER", "all rows", ["Mapping!3"])
    second = await to_sql("PARTY", "CUSTOMER", "all rows", ["Mapping!3"])
    third = await to_sql("PARTY", "CUSTOMER", "all rows", ["Mapping!3"])
    assert first["failed"] and second["failed"], "the two calls inside the budget must run"
    assert "budget" not in first.get("error", "") + second.get("error", "")
    assert third["failed"] and "budget" in third["error"] and "used up" in third["error"], (
        "the call past calls_per_run must be refused by the run budget")

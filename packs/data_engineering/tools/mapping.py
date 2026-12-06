from __future__ import annotations

import csv
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic_ai.messages import ModelResponse

from pydantic_ai.models import Model
from pydantic_ai.toolsets import AbstractToolset, FunctionToolset

from packs.data_engineering.outputs.sql import SqlResult
from agents.runtime import AgentDefinition, Check, RunResult, SubRun, ValidationContext, ValidationIssue, redact, run_agent
from packs.data_engineering.specs.ssm_branch_sql import SsmBranch

GENERATOR = "ssm_to_sql"
ON_FAILURE = ("Report this in open_questions. Don't split the rows into smaller calls and don't write the SQL "
              "another way: the SQL must come from this tool, checked.")

HEADERS = {
    "target_table": re.compile(r"target.*table", re.I),
    "target_column": re.compile(r"target.*(col|field|attr)", re.I),
    "source_tables": re.compile(r"source.*table", re.I),
    "source_columns": re.compile(r"source.*(col|field|attr)", re.I),
    "logic": re.compile(r"logic|transform|rule|deriv|mapping|description", re.I),
    "processing_steps": re.compile(r"process|step|note|comment|query|remark", re.I),
}
FIELDS = ["target_column", "source_tables", "source_columns", "logic", "processing_steps"]


def _text(v: Any) -> str:
    return "" if v is None else str(v).strip()


def _sheets(path: Path) -> list[tuple[str, list[list[str]]]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            return [(path.stem, [[_text(c) for c in row] for row in csv.reader(f)])]
    import openpyxl

    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    return [(ws.title, [[_text(c) for c in row] for row in ws.iter_rows(values_only=True)]) for ws in wb.worksheets]


def _header(rows: list[list[str]]) -> tuple[int, dict[str, int]] | None:
    """(header row index, {field: column index}) of the first row that looks like a mapping header."""
    for i, row in enumerate(rows[:20]):
        found: dict[str, int] = {}
        for j, cell in enumerate(row):
            for field, pattern in HEADERS.items():
                if field not in found and cell and pattern.search(cell):
                    found[field] = j
                    break
        if "target_column" in found and ("source_columns" in found or "logic" in found):
            return i, found
    return None


def read_sheet_rows(path: Path) -> dict[str, Any]:
    """Mapping rows of every mapping sheet in the file, each row with an id like 'Sheet!12'."""
    sheets = []
    for title, rows in _sheets(path):
        header = _header(rows)
        if header is None:
            continue
        start, cols = header
        out = []
        for n, row in enumerate(rows[start + 1:], start + 2):
            get = lambda f: _text(row[cols[f]]) if f in cols and cols[f] < len(row) else ""
            if not get("target_column"):
                continue
            out.append({"id": f"{title}!{n}", "target_table": get("target_table"), **{f: get(f) for f in FIELDS}})
        sheets.append({"sheet": title, "columns_found": sorted(cols), "rows": out})
    return {"file": path.name, "mapping_sheets": sheets}


def mapping_toolset(
    files: dict[str, Path],
    branch_tool: AgentDefinition | None = None,
    *,
    model: Model | str = "",
    toolsets: Sequence[AbstractToolset[Any]] = (),
    secrets: Iterable[str] = (),
    runs: list[SubRun] | None = None,
    budget_usd: float | None = None,
    toolset_id: str = "mapping",
) -> FunctionToolset[Any]:
    """``files`` maps the names the agent may read to paths. ``branch_tool`` is the ssm-branch-sql definition.
    ``budget_usd`` caps what all ssm_to_sql calls of one run may spend together (each call also keeps its own cap).
    ``runs`` collects every sub-run as a SubRun — the definition that ran with its RunResult — for usage and
    evidence by the caller."""
    rows: dict[str, dict[str, str]] = {}
    spent = [0.0]
    secrets = tuple(secrets)
    toolset: FunctionToolset[Any] = FunctionToolset(id=toolset_id)

    @toolset.tool_plain
    def read_mapping_sheet(file: str) -> dict[str, Any]:
        """Read an uploaded mapping spec (.xlsx or .csv): every mapping sheet's rows, one per target column, with
        source tables, source columns, the logic and processing steps. Each row has an id; tools that work on
        mapping rows take these ids."""
        if file not in files:
            return {"error": f"no uploaded file {file!r}; uploaded: {sorted(files)}"}
        result = read_sheet_rows(files[file])
        for sheet in result["mapping_sheets"]:
            for row in sheet["rows"]:
                rows[row["id"]] = row
        if not result["mapping_sheets"]:
            result["error"] = "no sheet with a 'target column' header and a source/logic column"
        return result

    @toolset.tool_plain
    async def ssm_to_sql(target_table: str, driving_table: str, branch_rule: str, row_ids: list[str],
                         description: str = "", source_system: str = "") -> dict[str, Any]:
        """Write the Spark SQL for one branch of a mapping sheet: the rows (ids from read_mapping_sheet) fed by one
        driving table. Call it once per branch with all of that branch's row ids; it reads the rules from the rows
        itself, so don't restate them. branch_rule says in a sentence or two which rows and which rule variants
        belong to this branch. Returns the SQL, a status per target column (mapped / assumed / unmapped) and open
        questions, already checked against the catalog; or {"failed": true} with the reason, in which case report
        it and don't write the SQL another way."""
        if branch_tool is None:
            return {"failed": True, "error": "ssm_to_sql is not configured"}
        limits = branch_tool.usage_limits
        if budget_usd is not None:
            left = budget_usd - spent[0]
            if left < 0.05:
                return {"failed": True, "error": f"this run's budget for {GENERATOR} (${budget_usd:.2f}) is used up. {ON_FAILURE}"}
            cap = float(limits.cost_limit) if limits.cost_limit is not None else left
            limits = replace(limits, cost_limit=Decimal(str(round(min(cap, left), 4))))
        missing = [r for r in row_ids if r not in rows]
        if missing:
            return {"failed": True, "error": f"unknown row ids (call read_mapping_sheet first): {missing[:5]}"}
        branch = SsmBranch(
            id=f"{target_table}-{driving_table}".lower(), target_table=target_table, description=description,
            source_system=source_system, driving_table=driving_table, branch_rule=branch_rule,
            columns=[{k: rows[r][k] for k in FIELDS} for r in row_ids],
        )
        try:
            result = await run_agent(branch_tool.spec, branch, model=model, toolsets=toolsets, usage_limits=limits)
        except Exception as e:
            spent[0] += float(limits.cost_limit or 0)
            return {"failed": True, "error": redact(f"{type(e).__name__}: {e}", secrets)[:500] + ". " + ON_FAILURE}
        spent[0] += _cost(result)
        if runs is not None:
            runs.append(SubRun(definition=branch_tool, result=result))
        return result.output.model_dump()

    return toolset


def _cost(result: RunResult[Any]) -> float:
    try:
        return float(sum(m.cost().total_price for m in result.messages if isinstance(m, ModelResponse)))
    except Exception:
        return 0.0


def _bare(sql: str) -> str:
    """The SQL without comments, whitespace collapsed, no trailing semicolon: what must match exactly."""
    return " ".join(re.sub(r"--[^\n]*", " ", sql).split()).rstrip(";").strip()


def sql_is_the_generators(output: SqlResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """The SQL is what ssm_to_sql returned, unchanged: one call per branch, branches only joined with UNION ALL.

    The generator's SQL is checked against the catalog; anything the calling model writes or merges itself is not."""
    made, drivers = [], []
    for call in ctx.calls_to(GENERATOR):
        try:
            result = json.loads(call.result or "")
        except ValueError:
            continue
        if isinstance(result, dict) and result.get("sql") and not result.get("failed"):
            made.append(result["sql"])
            drivers.append(str(call.args.get("driving_table", "")).strip().lower())
    if not made:
        return [ValidationIssue("no_generated_sql", f"no {GENERATOR} call returned SQL, so there is no checked SQL to answer with. "
                                "Don't write it yourself; say in open_questions why it failed")]
    if pieces := sorted({d for d in drivers if drivers.count(d) > 1}):
        return [ValidationIssue("branch_in_pieces", f"{pieces} was generated in several calls; each piece was checked alone and "
                                "the merged query was not. One call per branch, with all of its rows")]
    rest, missing = _bare(output.sql), 0
    for sql in made:
        if _bare(sql) in rest:
            rest = rest.replace(_bare(sql), " ", 1)
        else:
            missing += 1
    glue = re.sub(r"(?i)\bunion\s+all\b|\bselect\s+\*\s+from\b|\bas\s+\w+\b|[();\s]", "", rest)
    if missing or glue:
        return [ValidationIssue("sql_rewritten", f"the SQL must be the {GENERATOR} result unchanged (several branches: "
                                "joined with UNION ALL only). Copy it exactly; don't edit, merge or add to it")]
    return []


SQL_IS_THE_GENERATORS = Check("sql_is_the_generators", "The SQL is the generator's result unchanged: one call per branch, "
                              "branches joined only with UNION ALL", sql_is_the_generators, reads=SqlResult)


def toolset(ctx) -> FunctionToolset[Any]:
    """The registry's entry point (module: packs.data_engineering.tools.mapping:toolset): reading uploaded mapping sheets, and the
    generator, which runs its assistant on the toolsets built before this one."""
    generator = ctx.registry.tools.get(GENERATOR)
    branch_tool = ctx.assistant(generator.runs) if generator and generator.runs and ctx.wants(GENERATOR) and ctx.model else None
    return mapping_toolset(ctx.files, branch_tool, model=ctx.model or "", toolsets=ctx.toolsets, secrets=ctx.secrets, runs=ctx.runs,
                           budget_usd=ctx.budget(GENERATOR) if branch_tool else None)

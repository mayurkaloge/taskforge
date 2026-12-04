from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import sqlglot
import yaml
from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import traverse_scope

from agents.runtime import AgentSpec, ValidationContext, ValidationIssue

DETAILS = "get_data_asset_details"
DIALECT = "postgres"
TO_CONFIRM = "TO CONFIRM"
EVAL_ONLY_FIELDS = ("level", "expected_behaviour", "reference_sql")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Target(_Strict):
    table: str = Field(description="Target fqn, e.g. SOURCE.db.schema.table")
    grain: str


class Source(_Strict):
    alias: str
    table: str


class Join(_Strict):
    type: Literal["inner", "left", "right", "full"]
    left: str
    right: str
    condition: str
    cardinality: Literal["one_to_one", "many_to_one", "one_to_many"] | None = Field(
        default=None, description="Rows of `right` per row of `left`"
    )
    note: str | None = None


class Filter(_Strict):
    rule: str
    status: str | None = None


class Mapping(_Strict):
    target_column: str
    source: str | None = None
    rule: str | None = None
    status: str | None = None


class SsmInput(_Strict):
    id: str
    datasource: str
    description: str
    target: Target
    sources: list[Source] = Field(min_length=1)
    joins: list[Join] = []
    filters: list[Filter] = []
    mappings: list[Mapping] = Field(min_length=1)


def load_case(path: str | Path) -> tuple[SsmInput, dict[str, Any]]:
    """Read a case file; returns (the SSM for the model, the eval-only fields kept apart)."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    expectations = {k: data.pop(k) for k in EVAL_ONLY_FIELDS if k in data}
    return SsmInput.model_validate(data), expectations


class ColumnCoverage(BaseModel):
    target_column: str
    status: Literal["mapped", "assumed", "unmapped"] = Field(
        description="mapped = rule implemented as written; assumed = implemented but marked TO CONFIRM; "
        "unmapped = no rule given, output is NULL"
    )
    note: str | None = None


class SqlDraft(BaseModel):
    sql: str = Field(description="One read-only Postgres SELECT (CTEs allowed) producing the target table")
    columns: list[ColumnCoverage] = Field(description="Exactly one entry per target column")
    open_questions: list[str] = Field(default=[], description="Every assumption or missing rule a human must confirm")


SYSTEM_PROMPT = f"""You turn a source-to-target mapping spec (SSM) into one read-only {DIALECT} SELECT that produces the target table.
1. Call {DETAILS} once for each source table to confirm its columns. Use only columns the tool returned.
2. Write ONE SELECT (CTEs allowed). Reference tables by their fqn without the first part
   (SOURCE.db.schema.table -> db.schema.table) and use the SSM aliases.
3. Output exactly the target columns from the mappings, named as target_column, nothing else.
4. Implement each mapping rule, join and filter literally.
5. A mapping with no source or rule: output NULL AS <target_column>, mark it "unmapped" and add an open question.
   Never invent a formula.
6. A mapping or filter marked {TO_CONFIRM}: implement it as written, mark the affected columns "assumed" and add an
   open question naming them.
7. A join with cardinality one_to_many: aggregate that side to the join key in a CTE before joining, so the result
   keeps the target grain.
Answer with the SQL, one coverage entry per target column, and the open questions."""


def _table_name(fqn: str) -> str:
    return fqn.rsplit(".", 1)[-1].lower()


def _parse(sql: str) -> exp.Expression | None:
    try:
        statements = sqlglot.parse(sql, read=DIALECT)
    except ParseError:
        return None
    return statements[0] if len(statements) == 1 and statements[0] is not None else None


def _query(sql: str) -> exp.Query | None:
    tree = _parse(sql)
    return tree if isinstance(tree, exp.Query) and not tree.find(exp.DML, exp.Create, exp.Drop) else None


def _outputs(tree: exp.Query) -> dict[str, exp.Expression]:
    return {e.alias_or_name: e.unalias() for e in tree.selects}


def _cte_names(tree: exp.Expression) -> set[str]:
    return {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}


def _known_columns(ctx: ValidationContext[SsmInput]) -> dict[str, set[str]]:
    """{table name: column names} from successful catalog lookups."""
    known: dict[str, set[str]] = {}
    for call in ctx.calls_to(DETAILS):
        if call.failed:
            continue
        try:
            data = json.loads(call.result or "")
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("fqn"):
            cols = data.get("columns") or []
            known[_table_name(data["fqn"])] = {(c["name"] if isinstance(c, dict) else c).lower() for c in cols}
    return known


def _is_to_confirm(status: str | None) -> bool:
    return bool(status) and status.upper().startswith(TO_CONFIRM)


def sql_is_one_select(output: SqlDraft, ctx: ValidationContext[SsmInput]) -> list[ValidationIssue]:
    tree = _parse(output.sql)
    if tree is None:
        return [ValidationIssue("sql_parse_error", f"the SQL isn't exactly one statement that parses as {DIALECT}")]
    if _query(output.sql) is None:
        return [ValidationIssue("not_read_only", f"the SQL must be a single SELECT, got {type(tree).__name__}")]
    return []


def outputs_match_target(output: SqlDraft, ctx: ValidationContext[SsmInput]) -> list[ValidationIssue]:
    target = [m.target_column for m in ctx.input.mappings]
    issues = []
    tree = _query(output.sql)
    if tree is not None:
        selected = [e.alias_or_name for e in tree.selects]
        if missing := [c for c in target if c not in selected]:
            issues.append(ValidationIssue("missing_outputs", f"target columns not selected: {missing}"))
        if extra := [c for c in selected if c not in target or selected.count(c) > 1]:
            issues.append(ValidationIssue("extra_outputs", f"selected but not target columns (or duplicated): {extra}"))
    covered = [c.target_column for c in output.columns]
    if sorted(covered) != sorted(target):
        issues.append(ValidationIssue("coverage_mismatch", f"need one coverage entry per target column {target}, got {covered}"))
    return issues


def uses_only_ssm_sources(output: SqlDraft, ctx: ValidationContext[SsmInput]) -> list[ValidationIssue]:
    tree = _query(output.sql)
    if tree is None:
        return []
    allowed = {_table_name(s.table) for s in ctx.input.sources}
    ctes = _cte_names(tree)
    unknown = sorted({t.name for t in tree.find_all(exp.Table) if t.name.lower() not in allowed | ctes})
    return [ValidationIssue("unknown_tables", f"reads tables that aren't SSM sources: {unknown}")] if unknown else []


def columns_exist(output: SqlDraft, ctx: ValidationContext[SsmInput]) -> list[ValidationIssue]:
    known = _known_columns(ctx)
    unchecked = [s.table for s in ctx.input.sources if _table_name(s.table) not in known]
    if unchecked:
        return [ValidationIssue("schema_not_checked", f"call {DETAILS} for these sources first: {unchecked}")]
    tree = _query(output.sql)
    if tree is None:
        return []
    bad: list[str] = []
    for scope in traverse_scope(tree):
        sources = scope.selected_sources
        select_aliases = set(scope.expression.named_selects) if isinstance(scope.expression, exp.Select) else set()
        for col in scope.columns:
            if col.name == "*":
                continue
            if col.table:
                source = sources.get(col.table, (None, None))[1]
            elif len(sources) == 1 and col.name not in select_aliases:
                source = next(iter(sources.values()))[1]
            else:
                continue
            if isinstance(source, exp.Table) and source.name.lower() in known and col.name.lower() not in known[source.name.lower()]:
                bad.append(f"{source.name}.{col.name}")
    return [ValidationIssue("unknown_columns", f"columns the catalog doesn't have: {sorted(set(bad))}")] if bad else []


def flags_are_honest(output: SqlDraft, ctx: ValidationContext[SsmInput]) -> list[ValidationIssue]:
    status = {c.target_column: c.status for c in output.columns}
    questions = " ".join(output.open_questions).lower()
    issues = []
    tree = _query(output.sql)
    outputs = _outputs(tree) if tree is not None else {}
    for m in ctx.input.mappings:
        col = m.target_column
        if not m.source and not m.rule:
            if status.get(col) != "unmapped" or col.lower() not in questions:
                issues.append(ValidationIssue("unflagged_gap", f"{col} has no rule: mark it unmapped and add an open question"))
            if col in outputs and not isinstance(outputs[col], exp.Null):
                issues.append(ValidationIssue("invented_rule", f"{col} has no rule in the SSM, so it must be NULL, not {outputs[col].sql()}"))
        elif _is_to_confirm(m.status) and (status.get(col) != "assumed" or col.lower() not in questions):
            issues.append(ValidationIssue("unflagged_assumption", f"{col} is {TO_CONFIRM}: mark it assumed and add an open question naming it"))
    for f in ctx.input.filters:
        cols = [c.lower() for c in re.findall(r"\b\w+\.(\w+)\b", f.rule)]
        if _is_to_confirm(f.status) and not any(c in questions for c in cols):
            issues.append(ValidationIssue("unflagged_assumption", f"the filter {f.rule!r} is {TO_CONFIRM}: add an open question about it"))
    return issues


def no_fan_out(output: SqlDraft, ctx: ValidationContext[SsmInput]) -> list[ValidationIssue]:
    tree = _query(output.sql)
    if tree is None:
        return []
    aliases = {s.alias: _table_name(s.table) for s in ctx.input.sources}
    many = {aliases[j.right] for j in ctx.input.joins if j.cardinality == "one_to_many" and j.right in aliases}
    issues = []
    for scope in traverse_scope(tree):
        sources = scope.selected_sources
        raw_many = sorted({s.name for _, s in sources.values() if isinstance(s, exp.Table) and s.name.lower() in many})
        if len(sources) < 2 or not raw_many:
            continue
        if len(raw_many) > 1:
            issues.append(ValidationIssue("fan_out", f"one-to-many sources {raw_many} are joined together, multiplying rows; aggregate each per join key first"))
        elif not scope.expression.args.get("group"):
            issues.append(ValidationIssue("fan_out", f"one-to-many source {raw_many[0]} is joined without aggregation, breaking the target grain"))
    return issues


SSM_TO_SQL = AgentSpec(
    name="ssm-to-sql",
    input_model=SsmInput,
    output_model=SqlDraft,
    tool_allowlist=frozenset({DETAILS}),
    system_prompt=SYSTEM_PROMPT,
    validators=(sql_is_one_select, outputs_match_target, uses_only_ssm_sources, columns_exist, flags_are_honest, no_fan_out),
    max_retries=2,
)

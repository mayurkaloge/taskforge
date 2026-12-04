from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp

from packs.data_engineering.outputs.sql import COLUMNS, DIALECT, FIND, ColumnCoverage, SqlResult, fqn, is_null, looked_up, query
from agents.runtime import Check, ValidationContext, ValidationIssue

BranchSql = SqlResult
KEEP_NULL = re.compile(r"\bkeep\s+(it\s+)?(as\s+)?null\b", re.I)

__all__ = ["COLUMNS", "DIALECT", "FIND", "BranchSql", "ColumnCoverage", "ColumnRule", "SsmBranch",
           "flags_are_honest", "named_columns_used", "outputs_match_target"]


class ColumnRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_column: str
    source_tables: str = ""
    source_columns: str = ""
    logic: str = ""
    processing_steps: str = ""

    @property
    def has_rule(self) -> bool:
        return any(s.strip() for s in (self.source_tables, self.source_columns, self.logic, self.processing_steps))

    @property
    def keep_null(self) -> bool:
        return bool(KEEP_NULL.search(f"{self.logic} {self.processing_steps}"))


class SsmBranch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    target_table: str
    description: str
    source_system: str
    driving_table: str
    branch_rule: str = Field(description="Which rows / rule variants belong to this branch")
    change_log: list[str] = Field(default=[], description="SSM version notes; later entries override earlier rules")
    columns: list[ColumnRule] = Field(min_length=1)


def outputs_match_target(output: SqlResult, ctx: ValidationContext[SsmBranch]) -> list[ValidationIssue]:
    target = [c.target_column.lower() for c in ctx.input.columns]
    issues = []
    if (tree := query(output.sql)) is not None:
        selected = [e.alias_or_name.lower() for e in tree.selects]
        if missing := [c for c in target if c not in selected]:
            issues.append(ValidationIssue("missing_outputs", f"target columns not selected: {missing}"))
        if extra := [c for c in selected if c not in target or selected.count(c) > 1]:
            issues.append(ValidationIssue("extra_outputs", f"selected but not target columns (or duplicated): {sorted(set(extra))}"))
    covered = [c.target_column.lower() for c in output.columns]
    if sorted(covered) != sorted(target):
        issues.append(ValidationIssue("coverage_mismatch", f"need exactly one coverage entry per target column; missing {sorted(set(target) - set(covered))}, extra {sorted(set(covered) - set(target))}"))
    return issues


def _split_names(text: str) -> set[str]:
    return {t.lower() for t in re.split(r"[^\w]+", text) if t}


def named_columns_used(output: SqlResult, ctx: ValidationContext[SsmBranch]) -> list[ValidationIssue]:
    """A "mapped" column must read the source columns the SSM names (those that exist in the tables the SQL reads)."""
    tree = query(output.sql)
    if tree is None:
        return []
    known = looked_up(ctx)
    ctes = {c.alias_or_name.lower(): c.this for c in tree.find_all(exp.CTE)}
    used_tables = {fqn(t) for t in tree.find_all(exp.Table) if t.name.lower() not in ctes}
    available = set().union(*(known.get(t, set()) for t in used_tables))
    aliases = {(t.alias or t.name).lower(): t.name.lower() for t in tree.find_all(exp.Table)}
    outputs = {e.alias_or_name.lower(): e for e in tree.selects}
    status = {c.target_column.lower(): c.status for c in output.columns}
    issues = []
    for rule in ctx.input.columns:
        col = rule.target_column.lower()
        expr = outputs.get(col)
        if expr is None or status.get(col) != "mapped":
            continue
        named = _split_names(rule.source_columns) & available
        if not named:
            continue
        read = {c.name.lower() for c in expr.find_all(exp.Column)}
        todo = [aliases.get(c.table.lower()) for c in expr.find_all(exp.Column) if c.table]
        seen: set[str] = set()
        while todo:
            if (cte := todo.pop()) in ctes and cte not in seen:
                seen.add(cte)
                read |= {c.name.lower() for c in ctes[cte].find_all(exp.Column)}
                todo += [t.name.lower() for t in ctes[cte].find_all(exp.Table)]
        if not named & read:
            issues.append(ValidationIssue("source_column_not_used", f"{rule.target_column}: the SSM names {sorted(named)} but the SQL doesn't read it; "
                                          "use it, or mark the column assumed and add an open question saying why"))
    return issues


def flags_are_honest(output: SqlResult, ctx: ValidationContext[SsmBranch]) -> list[ValidationIssue]:
    status = {c.target_column.lower(): c.status for c in output.columns}
    questions = " ".join(output.open_questions).lower()
    tree = query(output.sql)
    outputs = {e.alias_or_name.lower(): e for e in tree.selects} if tree is not None else {}
    issues = []
    for rule in ctx.input.columns:
        col = rule.target_column.lower()
        expr = outputs.get(col)
        if rule.keep_null or not rule.has_rule:
            if expr is not None and not is_null(expr):
                issues.append(ValidationIssue("invented_rule", f"{rule.target_column}: the SSM gives no source for it, so it must be NULL, not {expr.unalias().sql(DIALECT)[:80]}"))
        if not rule.has_rule and (status.get(col) != "unmapped" or col not in questions):
            issues.append(ValidationIssue("unflagged_gap", f"{rule.target_column} has no rule: mark it unmapped and add an open question naming it"))
        if status.get(col) in {"assumed", "unmapped"} and col not in questions:
            issues.append(ValidationIssue("unflagged_assumption", f"{rule.target_column} is marked {status[col]}: add an open question naming it"))
    return issues


OUTPUTS_MATCH_TARGET = Check("outputs_match_target", "The query selects exactly the branch's target columns, each with one status",
                             outputs_match_target, reads=SqlResult)
NAMED_COLUMNS_USED = Check("named_columns_used", "A column marked mapped reads the source columns its rule names",
                           named_columns_used, reads=SqlResult, needs=(COLUMNS,))
FLAGS_ARE_HONEST = Check("flags_are_honest", "Columns without a rule are NULL, marked unmapped and named in an open question",
                         flags_are_honest, reads=SqlResult)

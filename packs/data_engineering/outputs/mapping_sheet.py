from __future__ import annotations

import csv
import io
import re
from typing import Any

from pydantic import BaseModel, Field

from agents.runtime import Check, OutputType, ValidationContext, ValidationIssue, decline_field

from .sql import COLUMNS, looked_up


class MappingRow(BaseModel):
    target_table: str = ""
    target_column: str
    source_tables: str = Field(default="", description="Fully qualified names, comma separated")
    source_columns: str = ""
    logic: str = Field(default="", description="The rule, as SQL where precision matters; 'keep as null' when there is no source")
    processing_steps: str = ""


class MappingSheetResult(BaseModel):
    rows: list[MappingRow]
    open_questions: list[str] = Field(default=[], description="Every rule the requirement doesn't settle")
    out_of_scope: str | None = decline_field()


def rows_are_complete(output: MappingSheetResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """At least one row, and every row names its target column."""
    if not output.rows:
        return [ValidationIssue("no_rows", "the sheet has no rows")]
    blank = [i for i, r in enumerate(output.rows, 1) if not r.target_column.strip()]
    return [ValidationIssue("blank_target", f"rows without a target column: {blank}")] if blank else []


def sources_exist(output: MappingSheetResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    known = looked_up(ctx)
    named = {t.strip().lower() for r in output.rows for t in re.split(r"[,\n;]+", r.source_tables) if t.strip()}
    unknown = sorted(t for t in named if t not in known)
    return [ValidationIssue("source_not_looked_up", f"look these tables up (get_table_columns) or drop them: {unknown}")] if unknown else []


def to_csv(output: MappingSheetResult) -> dict[str, str]:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(MappingRow.model_fields), lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: ("'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@", "\t", "\r")) else v) for k, v in r.model_dump().items()}
                     for r in output.rows)
    return {"mapping.csv": buf.getvalue()}


MAPPING_SHEET = OutputType(
    name="mapping_sheet",
    description="Source-to-target mapping rows: one per target column, with source tables, columns and the rule",
    model=MappingSheetResult,
    builtin=(rows_are_complete,),
    optional=(Check("sources_exist", "Every source table named in a row was looked up in the catalog", sources_exist, needs=(COLUMNS,)),),
    files=to_csv,
)

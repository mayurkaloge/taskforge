from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from agents.runtime import Check, ValidationContext, ValidationIssue

DETAILS = "get_data_asset_details"
PREVIEW = "preview_data_asset"


class AssetRef(BaseModel):
    fqn: str = Field(min_length=3, description="Fully qualified asset name, e.g. SOURCE.db.schema.table")


class AssetSummary(BaseModel):
    fqn: str
    columns: list[str] = Field(description="Every column name of the asset, exactly as the tools returned them")
    preview_worked: bool
    preview_error: str | None = Field(default=None, description="The preview error text, if the preview failed")
    summary: str = Field(description="2-3 sentences on what the asset contains, based only on tool results")


def _columns_in(call_result: str | None) -> list[str]:
    try:
        data: Any = json.loads(call_result or "")
    except ValueError:
        return []
    if not isinstance(data, dict):
        return []
    cols = data.get("columns") or []
    return [c["name"] if isinstance(c, dict) else c for c in cols if isinstance(c, (dict, str))]


def fqn_matches_input(output: AssetSummary, ctx: ValidationContext[AssetRef]) -> list[ValidationIssue]:
    if output.fqn != ctx.input.fqn:
        return [ValidationIssue("wrong_asset", f"summary is for {output.fqn!r} but the input was {ctx.input.fqn!r}")]
    return []


def columns_are_grounded(output: AssetSummary, ctx: ValidationContext[AssetRef]) -> list[ValidationIssue]:
    known: list[str] = []
    for call in ctx.calls_to(DETAILS) + ctx.calls_to(PREVIEW):
        if not call.failed:
            known += [c for c in _columns_in(call.result) if c not in known]
    if not known:
        return [ValidationIssue("no_column_source", f"no successful {DETAILS} or {PREVIEW} call returned columns")]
    issues = []
    invented = [c for c in output.columns if c not in known]
    if invented:
        issues.append(ValidationIssue("invented_columns", f"not returned by any tool: {invented}"))
    missing = [c for c in known if c not in output.columns]
    if missing:
        issues.append(ValidationIssue("missing_columns", f"returned by the tools but left out: {missing}"))
    return issues


def preview_claim_is_true(output: AssetSummary, ctx: ValidationContext[AssetRef]) -> list[ValidationIssue]:
    calls = ctx.calls_to(PREVIEW)
    succeeded = any(not c.failed for c in calls)
    if output.preview_worked and not succeeded:
        why = "it was never called" if not calls else "the call failed"
        return [ValidationIssue("false_preview_claim", f"preview_worked=True but {why}")]
    if not output.preview_worked and succeeded:
        return [ValidationIssue("false_preview_claim", "preview_worked=False but the preview call succeeded")]
    return []


FQN_MATCHES_INPUT = Check("fqn_matches_input", "The summary is about the asset that was asked for", fqn_matches_input, reads=AssetSummary)
COLUMNS_ARE_GROUNDED = Check("columns_are_grounded", "Every column comes from the catalog details or the preview, and none is left out",
                             columns_are_grounded, reads=AssetSummary, needs=(DETAILS,))
PREVIEW_CLAIM_IS_TRUE = Check("preview_claim_is_true", "Whether the preview worked matches what the preview call returned",
                              preview_claim_is_true, reads=AssetSummary, needs=(PREVIEW,))

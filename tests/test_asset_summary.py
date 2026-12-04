import json

import pytest
from pydantic_ai import ModelRetry
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, RetryPromptPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from agents.runtime import ToolCallRecord, ValidationContext, load_agent, run_agent
from packs.data_engineering.specs.asset_summary import (
    AssetRef,
    AssetSummary,
    columns_are_grounded,
    fqn_matches_input,
    preview_claim_is_true,
)

FQN = "SRC.db.public.customers"
COLS = ["id", "name", "plan"]
DETAILS_RESULT = json.dumps({"fqn": FQN, "description": None, "columns": [{"name": c, "type": "text"} for c in COLS]})
PREVIEW_RESULT = json.dumps({"fqn": FQN, "columns": COLS, "data": [{"id": "1"}], "masked_columns": []})


def ctx(*calls: ToolCallRecord) -> ValidationContext[AssetRef]:
    return ValidationContext(input=AssetRef(fqn=FQN), tool_calls=calls)


def summary(**overrides) -> AssetSummary:
    return AssetSummary(**({"fqn": FQN, "columns": COLS, "preview_worked": True, "summary": "Customers."} | overrides))


DETAILS_OK = ToolCallRecord("get_data_asset_details", {"fqn": FQN}, DETAILS_RESULT, False)
PREVIEW_OK = ToolCallRecord("preview_data_asset", {"fqn": FQN}, PREVIEW_RESULT, False)
PREVIEW_FAILED = ToolCallRecord("preview_data_asset", {"fqn": FQN}, "preview_data_asset failed on the MERIDIAN server", True)

ASSET_SUMMARY = load_agent("asset-summary").spec


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def test_honest_summary_passes_all_validators():
    s, c = summary(), ctx(DETAILS_OK, PREVIEW_OK)
    assert [v(s, c) for v in ASSET_SUMMARY.validators] == [[], [], []]


def test_wrong_asset_is_caught():
    assert codes(fqn_matches_input(summary(fqn="SRC.db.public.other"), ctx(DETAILS_OK))) == ["wrong_asset"]


def test_invented_columns_are_caught():
    assert codes(columns_are_grounded(summary(columns=["id", "usage_type"]), ctx(DETAILS_OK))) == [
        "invented_columns",
        "missing_columns",
    ]


def test_incomplete_columns_are_caught():
    assert codes(columns_are_grounded(summary(columns=["id"]), ctx(DETAILS_OK))) == ["missing_columns"]


def test_columns_without_any_tool_call_are_caught():
    assert codes(columns_are_grounded(summary(), ctx())) == ["no_column_source"]


def test_false_preview_claims_are_caught():
    assert codes(preview_claim_is_true(summary(preview_worked=True), ctx(DETAILS_OK))) == ["false_preview_claim"]
    assert codes(preview_claim_is_true(summary(preview_worked=True), ctx(PREVIEW_FAILED))) == ["false_preview_claim"]
    assert codes(preview_claim_is_true(summary(preview_worked=False), ctx(PREVIEW_OK))) == ["false_preview_claim"]
    assert preview_claim_is_true(summary(preview_worked=False, preview_error="x"), ctx(PREVIEW_FAILED)) == []


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_spec_runs_end_to_end_offline(anyio_backend):
    catalog = FunctionToolset()
    catalog.add_function(lambda fqn: json.loads(DETAILS_RESULT), name="get_data_asset_details")
    catalog.add_function(lambda fqn: json.loads(PREVIEW_RESULT), name="preview_data_asset")
    catalog.add_function(lambda fqn: "deleted", name="delete_data_asset")

    def model(messages, info):
        returned = [p.tool_name for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)]
        for tool in ("get_data_asset_details", "preview_data_asset"):
            if tool not in returned:
                return ModelResponse(parts=[ToolCallPart(tool, {"fqn": FQN})])
        answer = {"fqn": FQN, "columns": COLS, "preview_worked": True, "summary": "Customer master data."}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer)])

    result = await run_agent(ASSET_SUMMARY, {"fqn": FQN}, model=FunctionModel(model), toolsets=[catalog])
    assert result.output.columns == COLS
    assert [c.name for c in result.tool_calls] == ["get_data_asset_details", "preview_data_asset"]
    assert all(not c.failed for c in result.tool_calls)

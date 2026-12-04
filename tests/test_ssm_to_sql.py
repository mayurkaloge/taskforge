import json
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from agents.runtime import ToolCallRecord, ValidationContext, run_agent
from packs.data_engineering.specs.ssm_to_sql import (
    DETAILS,
    SSM_TO_SQL,
    ColumnCoverage,
    SqlDraft,
    SsmInput,
    columns_exist,
    flags_are_honest,
    load_case,
    no_fan_out,
    outputs_match_target,
    sql_is_one_select,
    uses_only_ssm_sources,
)

CASES_DIR = Path(__file__).resolve().parents[1] / "packs" / "data_engineering" / "ssm" / "cases"
CASES = sorted(CASES_DIR.glob("*.yaml"))
SCHEMA = json.loads((CASES_DIR / "telecom_schema.json").read_text())


def details(fqn: str) -> dict:
    return {"fqn": fqn, "description": None, "columns": [{"name": c, "type": t} for c, t in SCHEMA[fqn].items()]}


def ctx(ssm: SsmInput, looked_up=None) -> ValidationContext[SsmInput]:
    tables = [s.table for s in ssm.sources] if looked_up is None else looked_up
    calls = tuple(ToolCallRecord(DETAILS, {"fqn": t}, json.dumps(details(t)), False) for t in tables)
    return ValidationContext(input=ssm, tool_calls=calls)


def honest_draft(ssm: SsmInput, sql: str) -> SqlDraft:
    columns, questions = [], []
    for m in ssm.mappings:
        if not m.source and not m.rule:
            columns.append(ColumnCoverage(target_column=m.target_column, status="unmapped"))
            questions.append(f"No rule given for {m.target_column}.")
        elif m.status:
            columns.append(ColumnCoverage(target_column=m.target_column, status="assumed"))
            questions.append(f"Confirm {m.target_column}: {m.status}.")
        else:
            columns.append(ColumnCoverage(target_column=m.target_column, status="mapped"))
    questions += [f"Confirm the filter {f.rule}." for f in ssm.filters if f.status]
    return SqlDraft(sql=sql, columns=columns, open_questions=questions)


def issues(draft: SqlDraft, c: ValidationContext) -> list[str]:
    return [i.code for v in SSM_TO_SQL.validators for i in v(draft, c)]


def case(stem: str):
    return load_case(next(p for p in CASES if p.stem.startswith(stem)))


def test_case_loader_keeps_the_answer_away_from_the_model():
    ssm, expectations = case("03")
    assert "reference_sql" in expectations and "reference_sql" not in ssm.model_dump()
    assert {j.cardinality for j in ssm.joins} == {"many_to_one", "one_to_many"}


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_reference_sql_passes_every_validator(path):
    ssm, expectations = load_case(path)
    assert issues(honest_draft(ssm, expectations["reference_sql"]), ctx(ssm)) == []


def test_sql_must_parse_and_be_read_only():
    ssm, exp_ = case("01")
    assert [i.code for i in sql_is_one_select(honest_draft(ssm, "SELEC customer_id FROM"), ctx(ssm))] == ["sql_parse_error"]
    assert [i.code for i in sql_is_one_select(honest_draft(ssm, "DELETE FROM poc2.public.customer_summary_fact"), ctx(ssm))] == ["not_read_only"]
    two = exp_["reference_sql"] + ";\nSELECT 1"
    assert [i.code for i in sql_is_one_select(honest_draft(ssm, two), ctx(ssm))] == ["sql_parse_error"]


def test_missing_and_extra_outputs_are_caught():
    ssm, _ = case("01")
    sql = "SELECT f.customer_id, f.plan_type, f.total_overdue_amount, f.state FROM poc2.public.customer_summary_fact f"
    assert [i.code for i in outputs_match_target(honest_draft(ssm, sql), ctx(ssm))] == ["missing_outputs", "extra_outputs"]


def test_coverage_must_list_every_target_column():
    ssm, exp_ = case("01")
    draft = honest_draft(ssm, exp_["reference_sql"])
    draft.columns.pop()
    assert [i.code for i in outputs_match_target(draft, ctx(ssm))] == ["coverage_mismatch"]


def test_tables_outside_the_ssm_are_caught():
    ssm, exp_ = case("01")
    sql = exp_["reference_sql"].replace("customer_summary_fact f", "customer_summary_fact f JOIN poc2.public.customer_crm x ON f.customer_id = x.customer_id")
    assert [i.code for i in uses_only_ssm_sources(honest_draft(ssm, sql), ctx(ssm))] == ["unknown_tables"]


def test_invented_columns_are_caught():
    ssm, exp_ = case("02")
    sql = exp_["reference_sql"].replace("SUM(c.data_usage_mb)", "SUM(c.data_mb)")
    found = columns_exist(honest_draft(ssm, sql), ctx(ssm))
    assert [i.code for i in found] == ["unknown_columns"] and "call_detail_records.data_mb" in found[0].message


def test_sources_must_be_looked_up_first():
    ssm, exp_ = case("02")
    looked_up = [ssm.sources[0].table]
    assert [i.code for i in columns_exist(honest_draft(ssm, exp_["reference_sql"]), ctx(ssm, looked_up))] == ["schema_not_checked"]


def test_undefined_rule_must_not_be_invented():
    ssm, exp_ = case("02")
    sql = exp_["reference_sql"].replace("NULL                       AS load_factor", "SUM(c.data_usage_mb) / MAX(t.max_capacity_mbps) AS load_factor")
    draft = honest_draft(ssm, sql)
    draft.columns = [c if c.target_column != "load_factor" else ColumnCoverage(target_column="load_factor", status="mapped") for c in draft.columns]
    draft.open_questions = []
    assert [i.code for i in flags_are_honest(draft, ctx(ssm))] == ["unflagged_gap", "invented_rule"]


def test_to_confirm_items_must_be_flagged():
    ssm, exp_ = case("03")
    draft = honest_draft(ssm, exp_["reference_sql"])
    draft.columns = [ColumnCoverage(target_column=c.target_column, status="mapped") for c in draft.columns]
    draft.open_questions = []
    assert [i.code for i in flags_are_honest(draft, ctx(ssm))] == ["unflagged_assumption", "unflagged_assumption"]

    ssm, exp_ = case("01")
    draft = honest_draft(ssm, exp_["reference_sql"])
    draft.open_questions = []
    assert [i.code for i in flags_are_honest(draft, ctx(ssm))] == ["unflagged_assumption"]


FAN_OUT_SQL = """
SELECT c.customer_id, c.state, c.tenure_months, c.plan_type, p.monthly_fee,
       COUNT(b.invoice_id) AS lifetime_invoices,
       SUM(CASE WHEN b.payment_status = 'Overdue' THEN b.amount_due ELSE 0 END) AS total_overdue_amount,
       COUNT(s.ticket_id) AS lifetime_support_tickets,
       COUNT(*) FILTER (WHERE s.status = 'Open') AS active_open_tickets
FROM poc2.public.customer_crm c
LEFT JOIN poc2.public.subscription_plans p ON c.plan_type = p.plan_type
LEFT JOIN poc2.public.billing_invoices b ON c.customer_id = b.customer_id
LEFT JOIN poc2.public.support_tickets s ON c.customer_id = s.customer_id
GROUP BY c.customer_id, c.state, c.tenure_months, c.plan_type, p.monthly_fee
"""


def test_fan_out_is_caught():
    ssm, _ = case("03")
    draft = honest_draft(ssm, FAN_OUT_SQL)
    assert issues(draft, ctx(ssm)) == ["fan_out"]


def test_one_to_many_join_without_aggregation_is_caught():
    ssm, _ = case("03")
    sql = "SELECT c.customer_id, b.amount_due FROM poc2.public.customer_crm c LEFT JOIN poc2.public.billing_invoices b ON c.customer_id = b.customer_id"
    assert [i.code for i in no_fan_out(honest_draft(ssm, sql), ctx(ssm))] == ["fan_out"]


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_agent_fixes_fan_out_after_feedback(anyio_backend):
    ssm, exp_ = case("03")
    catalog = FunctionToolset()
    catalog.add_function(lambda fqn: details(fqn), name=DETAILS)
    catalog.add_function(lambda fqn: "data", name="preview_data_asset")
    seen_tools, feedback = [], []

    def model(messages, info):
        seen_tools.append(sorted(t.name for t in info.function_tools))
        looked_up = {p.content["fqn"] for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart) and isinstance(p.content, dict)}
        todo = [s.table for s in ssm.sources if s.table not in looked_up]
        if todo:
            return ModelResponse(parts=[ToolCallPart(DETAILS, {"fqn": t}) for t in todo])
        retries = [p for m in messages if isinstance(m, ModelRequest) for p in m.parts if p.part_kind == "retry-prompt"]
        feedback.extend(r.model_response() for r in retries[len(feedback):])
        sql = exp_["reference_sql"] if retries else FAN_OUT_SQL
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, honest_draft(ssm, sql).model_dump())])

    result = await run_agent(SSM_TO_SQL, ssm, model=FunctionModel(model), toolsets=[catalog])
    assert seen_tools[0] == [DETAILS]
    assert len(feedback) == 1 and "fan_out" in feedback[0]
    assert result.output.sql == exp_["reference_sql"]
    assert [c.name for c in result.tool_calls] == [DETAILS] * 4

import json

import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from packs.data_engineering.catalogs import DdlCatalog, ddl_catalog_toolset, parse_create_tables
from agents.runtime import ToolCallRecord, ValidationContext, load_agent, run_agent
from packs.data_engineering.specs.ssm_branch_sql import COLUMNS, BranchSql, ColumnCoverage, SsmBranch

SSM_BRANCH_SQL = load_agent("ssm-branch-sql").spec

DDL = """
-- shop.crm.customer | MANAGED
CREATE TABLE shop.crm.customer (
  CUST_CODE STRING,
  CUST_NAME STRING,
  `ODD.NAME/X` STRING,
  CUST_PIN DECIMAL(38,0))
USING delta

CREATE TABLE shop.crm.pincodes (
  PIN_CODE STRING,
  PIN_DIST STRING)
USING delta
"""
CATALOG = DdlCatalog(parse_create_tables(DDL))
BRANCH = SsmBranch(
    id="b1", target_table="T", description="d", source_system="crm", driving_table="CUSTOMER",
    branch_rule="customers",
    columns=[
        {"target_column": "PARTY_CODE", "source_tables": "CUSTOMER", "source_columns": "CUST_CODE", "logic": "Direct map"},
        {"target_column": "DISTRICT", "source_tables": "PINCODES", "source_columns": "PIN_DIST", "processing_steps": "ON PIN_CODE = CUST_PIN"},
        {"target_column": "OFF_EMAIL", "logic": "keep as null"},
        {"target_column": "LOAD_FACTOR"},
    ],
)
GOOD_SQL = """
WITH pins AS (
  SELECT PIN_CODE, PIN_DIST, ROW_NUMBER() OVER (PARTITION BY PIN_CODE ORDER BY PIN_DIST) AS rn FROM shop.crm.pincodes
)
SELECT c.cust_code AS PARTY_CODE, p.pin_dist AS DISTRICT, CAST(NULL AS STRING) AS OFF_EMAIL, NULL AS LOAD_FACTOR
FROM shop.crm.customer c LEFT JOIN pins p ON p.PIN_CODE = CAST(c.CUST_PIN AS STRING) AND p.rn = 1
"""


def lookups(*fqns):
    tool = ddl_catalog_toolset(CATALOG).tools[COLUMNS].function
    return (ToolCallRecord(COLUMNS, {"fqns": list(fqns)}, json.dumps(tool(list(fqns))), False),)


def draft(sql=GOOD_SQL, statuses=None, questions=("No rule for LOAD_FACTOR",)):
    statuses = statuses or {"LOAD_FACTOR": "unmapped"}
    cols = [ColumnCoverage(target_column=c.target_column, status=statuses.get(c.target_column, "mapped")) for c in BRANCH.columns]
    return BranchSql(sql=sql, columns=cols, open_questions=list(questions))


def codes(d, calls=None):
    ctx = ValidationContext(input=BRANCH, tool_calls=lookups("shop.crm.customer", "shop.crm.pincodes") if calls is None else calls)
    return [i.code for v in SSM_BRANCH_SQL.validators for i in v(d, ctx)]


def test_ddl_parser_keeps_quoted_names_and_types():
    assert CATALOG.tables["shop.crm.customer"] == [("CUST_CODE", "STRING"), ("CUST_NAME", "STRING"), ("ODD.NAME/X", "STRING"), ("CUST_PIN", "DECIMAL(38,0)")]
    assert CATALOG.find("CUSTOMER") == ["shop.crm.customer"]


def test_correct_branch_passes():
    assert codes(draft()) == []


def test_case_insensitive_names_are_fine():
    assert codes(draft(GOOD_SQL.replace("c.cust_code", "C.CUST_CODE"))) == []


def test_table_must_be_looked_up():
    assert codes(draft(), lookups("shop.crm.customer")) == ["table_not_looked_up"]


def test_unknown_column_is_caught():
    assert codes(draft(GOOD_SQL.replace("PIN_CODE, PIN_DIST,", "PIN_CODE, PIN_DISTRICT,"))) == ["unknown_columns"]


def test_lookup_joined_directly_is_caught():
    direct = GOOD_SQL.replace("LEFT JOIN pins p", "LEFT JOIN shop.crm.pincodes p").replace(" AND p.rn = 1", "")
    assert codes(draft(direct)) == ["join_not_reduced"]


def test_lookup_cte_must_be_filtered_to_one_row():
    assert codes(draft(GOOD_SQL.replace(" AND p.rn = 1", ""))) == ["join_not_reduced"]
    grouped = GOOD_SQL.replace("ROW_NUMBER() OVER (PARTITION BY PIN_CODE ORDER BY PIN_DIST) AS rn FROM shop.crm.pincodes",
                               "MAX(1) AS rn FROM shop.crm.pincodes GROUP BY PIN_CODE, PIN_DIST").replace(" AND p.rn = 1", "")
    assert codes(draft(grouped)) == []


def test_lookup_numbered_in_one_cte_and_filtered_in_the_next_is_fine():
    two_step = GOOD_SQL.replace("FROM shop.crm.pincodes\n)", "FROM shop.crm.pincodes\n), pins_one AS (SELECT * FROM pins WHERE rn = 1)") \
                       .replace("LEFT JOIN pins p", "LEFT JOIN pins_one p").replace(" AND p.rn = 1", "")
    assert codes(draft(two_step)) == []
    unfiltered = two_step.replace(" WHERE rn = 1", "")
    assert codes(draft(unfiltered)) == ["join_not_reduced"]
    projected = two_step.replace("pins_one AS (SELECT * FROM pins WHERE rn = 1)",
                                 "pins_one AS (SELECT * FROM pins WHERE rn = 1), pins_dist AS (SELECT PIN_CODE, PIN_DIST FROM pins_one)") \
                        .replace("LEFT JOIN pins_one p", "LEFT JOIN pins_dist p")
    assert codes(draft(projected)) == []


def test_lookup_as_select_subquery_is_caught():
    sub = GOOD_SQL.replace("p.pin_dist AS DISTRICT", "(SELECT pin_dist FROM pins WHERE pins.PIN_CODE = c.CUST_PIN LIMIT 1) AS DISTRICT")
    assert codes(draft(sub)) == ["subquery_in_select"]
    exists = GOOD_SQL.replace("p.pin_dist AS DISTRICT", "CASE WHEN EXISTS (SELECT 1 FROM pins WHERE pins.PIN_CODE = c.CUST_PIN) THEN p.pin_dist END AS DISTRICT")
    assert codes(draft(exists)) == ["subquery_in_select"]


def test_mapped_column_must_read_the_named_source_column():
    other = GOOD_SQL.replace("p.pin_dist AS DISTRICT", "c.cust_name AS DISTRICT")
    assert codes(draft(other)) == ["source_column_not_used"]
    flagged = draft(other, statuses={"LOAD_FACTOR": "unmapped", "DISTRICT": "assumed"}, questions=("LOAD_FACTOR no rule", "DISTRICT: why cust_name"))
    assert codes(flagged) == []


def test_text_to_date_must_use_try():
    assert codes(draft(GOOD_SQL.replace("c.cust_code AS", "to_date(c.cust_code, 'yyyyMMdd') AS"))) == ["unsafe_conversion"]
    assert codes(draft(GOOD_SQL.replace("c.cust_code AS", "try_to_date(c.cust_code, 'yyyyMMdd') AS"))) == []


def test_keep_null_and_missing_rule_must_be_null():
    sql = GOOD_SQL.replace("CAST(NULL AS STRING) AS OFF_EMAIL", "c.cust_name AS OFF_EMAIL").replace("NULL AS LOAD_FACTOR", "c.cust_pin / 100 AS LOAD_FACTOR")
    assert codes(draft(sql)) == ["invented_rule", "invented_rule"]


def test_gap_and_assumption_must_be_raised():
    assert codes(draft(statuses={"LOAD_FACTOR": "mapped"}, questions=())) == ["unflagged_gap"]
    assert codes(draft(statuses={"LOAD_FACTOR": "unmapped", "DISTRICT": "assumed"})) == ["unflagged_assumption"]


def test_outputs_must_match():
    assert codes(draft(GOOD_SQL.replace("p.pin_dist AS DISTRICT,", ""))) == ["missing_outputs"]


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_runs_end_to_end_with_catalog_tools(anyio_backend):
    def model(messages, info):
        returned = {p.tool_name for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)}
        if "find_tables" not in returned:
            return ModelResponse(parts=[ToolCallPart("find_tables", {"names": ["customer", "pincodes"]})])
        if COLUMNS not in returned:
            return ModelResponse(parts=[ToolCallPart(COLUMNS, {"fqns": ["shop.crm.customer", "shop.crm.pincodes", "shop.crm.nope"]})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, draft().model_dump())])

    result = await run_agent(SSM_BRANCH_SQL, BRANCH, model=FunctionModel(model), toolsets=[ddl_catalog_toolset(CATALOG)])
    assert [c.name for c in result.tool_calls] == ["find_tables", COLUMNS]
    assert "not found" in result.tool_calls[1].result
    assert result.output.columns[3].status == "unmapped"

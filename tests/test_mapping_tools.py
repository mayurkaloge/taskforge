import json

import openpyxl
import pytest
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from packs.data_engineering.catalogs import DdlCatalog, ddl_catalog_toolset, parse_create_tables
from agents.runtime import AgentRequest, load_agent, run_agent
from packs.data_engineering.tools import mapping_toolset, read_sheet_rows

DDL = """
CREATE TABLE shop.crm.customer (
  CUST_CODE STRING,
  CUST_NAME STRING)
USING delta
"""
CATALOG = DdlCatalog(parse_create_tables(DDL))
SQL = "SELECT c.CUST_CODE AS PARTY_CODE, c.CUST_NAME AS PARTY_NAME, CAST(NULL AS STRING) AS OFF_EMAIL FROM shop.crm.customer c"


@pytest.fixture
def sheet(tmp_path):
    wb = openpyxl.Workbook()
    notes = wb.active
    notes.title = "Version Control"
    notes.append(["Version", "Sections updated", "Changed by"])
    notes.append(["V1", "all", "A Person"])
    ws = wb.create_sheet("Mapping")
    ws.append(["Party master mapping"])
    ws.append(["#", "Target Column", "Source Table", "Source Column", "Transformation Logic", "Processing Steps"])
    ws.append([1, "PARTY_CODE", "CUSTOMER", "CUST_CODE", "Direct mapping", None])
    ws.append([2, "PARTY_NAME", "CUSTOMER", "CUST_NAME", "Direct mapping", "trim"])
    ws.append([3, "OFF_EMAIL", None, None, "keep as null", None])
    ws.append([None, None, None, None, None, None])
    path = tmp_path / "ssm.xlsx"
    wb.save(path)
    return path


def test_reader_returns_mapping_rows_only(sheet):
    result = read_sheet_rows(sheet)
    assert [s["sheet"] for s in result["mapping_sheets"]] == ["Mapping"]
    rows = result["mapping_sheets"][0]["rows"]
    assert [r["id"] for r in rows] == ["Mapping!3", "Mapping!4", "Mapping!5"]
    assert rows[1] == {"id": "Mapping!4", "target_table": "", "target_column": "PARTY_NAME", "source_tables": "CUSTOMER",
                       "source_columns": "CUST_NAME", "logic": "Direct mapping", "processing_steps": "trim"}
    assert "Person" not in json.dumps(result)


def test_csv_works_too(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("target column,source tables,source columns,logic\nX,T,A,direct\n", encoding="utf-8")
    assert read_sheet_rows(p)["mapping_sheets"][0]["rows"][0]["target_column"] == "X"


def branch_model(messages, info):
    returned = {p.tool_name for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)}
    if "get_table_columns" not in returned:
        return ModelResponse(parts=[ToolCallPart("get_table_columns", {"fqns": ["shop.crm.customer"]})])
    cols = [{"target_column": c, "status": "mapped"} for c in ("PARTY_CODE", "PARTY_NAME", "OFF_EMAIL")]
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"sql": SQL, "columns": cols, "open_questions": []})])


def outer_model(messages, info):
    returned = {p.tool_name: p.content for m in messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, ToolReturnPart)}
    if "read_mapping_sheet" not in returned:
        return ModelResponse(parts=[ToolCallPart("read_mapping_sheet", {"file": "ssm.xlsx"})])
    if "ssm_to_sql" not in returned:
        ids = [r["id"] for r in returned["read_mapping_sheet"]["mapping_sheets"][0]["rows"]]
        return ModelResponse(parts=[ToolCallPart("ssm_to_sql", {"target_table": "PARTY", "driving_table": "CUSTOMER",
                                                                 "branch_rule": "all rows", "row_ids": ids})])
    return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, returned["ssm_to_sql"])])


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_generic_agent_builds_sql_from_the_uploaded_sheet(sheet, anyio_backend):
    branch_tool = load_agent("ssm-branch-sql")
    outer = load_agent("ssm-to-sql")
    catalog = ddl_catalog_toolset(CATALOG)
    runs = []
    tools = mapping_toolset({"ssm.xlsx": sheet}, branch_tool, model=FunctionModel(branch_model), toolsets=[catalog], runs=runs)

    result = await run_agent(outer.spec, AgentRequest(request="SQL for the party mapping", files=["ssm.xlsx"]),
                             model=FunctionModel(outer_model), toolsets=[catalog, tools])
    assert result.output.sql == SQL and [c.status for c in result.output.columns] == ["mapped"] * 3
    assert [c.name for c in result.tool_calls] == ["read_mapping_sheet", "ssm_to_sql"]
    assert len(runs) == 1 and [c.name for c in runs[0].result.tool_calls] == ["get_table_columns"]
    assert outer.output_files(result.output) == {"output.sql": SQL}


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_tool_refuses_unknown_files_and_rows(sheet, anyio_backend):
    tools = mapping_toolset({"ssm.xlsx": sheet}, load_agent("ssm-branch-sql"), model=FunctionModel(branch_model))
    read, to_sql = tools.tools["read_mapping_sheet"].function, tools.tools["ssm_to_sql"].function
    assert "no uploaded file" in read("other.xlsx")["error"]
    assert (await to_sql("T", "D", "r", ["Mapping!3"]))["failed"]


def test_find_tables_takes_every_name_at_once():
    find = ddl_catalog_toolset(CATALOG).tools["find_tables"].function
    assert find(["customer", "nope"]) == {"customer": ["shop.crm.customer"], "nope": []}


def made(sql, driving="CUSTOMER", failed=False):
    from agents.runtime import ToolCallRecord

    result = {"failed": True, "error": "x"} if failed else {"sql": sql, "columns": [], "open_questions": []}
    return ToolCallRecord("ssm_to_sql", {"driving_table": driving, "row_ids": []}, json.dumps(result), False)


def issues(sql, *calls):
    from packs.data_engineering.outputs.sql import SqlResult
    from agents.runtime import ValidationContext
    from packs.data_engineering.tools.mapping import sql_is_the_generators

    return [i.code for i in sql_is_the_generators(SqlResult(sql=sql), ValidationContext(input=None, tool_calls=calls))]


def test_the_answer_must_be_the_generators_sql():
    other = "SELECT a.X AS PARTY_CODE FROM shop.crm.assured a"
    assert issues(SQL, made(SQL)) == []
    assert issues("-- branch\n" + SQL.replace(" FROM", "\n  FROM") + ";", made(SQL)) == []
    assert issues(f"{SQL}\nUNION ALL\n{other}", made(SQL), made(other, "ASSURED")) == []
    assert issues(SQL.replace("CUST_NAME AS", "UPPER(c.CUST_NAME) AS"), made(SQL)) == ["sql_rewritten"]
    assert issues(SQL, made(SQL, failed=True)) == ["no_generated_sql"]
    assert issues(f"{SQL} UNION ALL {other}", made(SQL), made(other)) == ["branch_in_pieces"]


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_the_generator_stops_at_its_budget_for_the_run(sheet, anyio_backend):
    tools = mapping_toolset({"ssm.xlsx": sheet}, load_agent("ssm-branch-sql"), model=FunctionModel(branch_model),
                            toolsets=[ddl_catalog_toolset(CATALOG)], budget_usd=0.01)
    tools.tools["read_mapping_sheet"].function("ssm.xlsx")
    out = await tools.tools["ssm_to_sql"].function("PARTY", "CUSTOMER", "all rows", ["Mapping!3"])
    assert out["failed"] and "budget" in out["error"] and "Don't split the rows" in out["error"]

import asyncio
import json

import pytest

from packs.data_engineering.meridian import MeridianResultShaper, MeridianToolFailed

COLS = [f"col{i}" for i in range(10)]


class FakeBackend:
    def __init__(self, result):
        self.result = result

    async def call_tool(self, name, tool_args, ctx, tool):
        return self.result


def call(name, result, **kw):
    return asyncio.run(MeridianResultShaper(wrapped=FakeBackend(result), **kw).call_tool(name, {}, None, None))


def test_preview_keeps_all_columns_and_masking_info_trims_rows():
    preview = {"fqn": "x", "columns": COLS, "data": [{"col0": i} for i in range(20)], "masked_columns": COLS[:4], "status": "restricted"}
    out = call("preview_data_asset", json.dumps(preview))
    assert len(out["columns"]) == 10 and len(out["data"]) == 5 and out["masked_columns"] == COLS[:4]


def test_details_drop_stats_and_glossary():
    details = {
        "fqn": "x",
        "description": "d",
        "columns": [{"name": "a", "col_type": "text", "description": None, "stats": {"Minimum": 1}, "glossary_links": [1]}],
        "glossary_links": ["big"],
    }
    assert call("get_data_asset_details", json.dumps(details)) == {
        "fqn": "x",
        "description": "d",
        "columns": [{"name": "a", "type": "text", "description": None}],
    }


def test_asset_list_becomes_fqns():
    assert call("list_data_assets", json.dumps([{"fqn": "a.b", "x": 1}, {"fqn": "a.c"}])) == ["a.b", "a.c"]


def test_failure_reported_as_success_becomes_a_tool_failure():
    with pytest.raises(MeridianToolFailed, match="Preview failed: Connect call failed"):
        call("preview_data_asset", "Preview failed: Connect call failed ('h', 5431)")


@pytest.mark.parametrize("tool", ["preview_data_asset", "get_data_asset_details"])
def test_unknown_asset_reported_as_success_becomes_a_tool_failure(tool):
    with pytest.raises(MeridianToolFailed, match="not found"):
        call(tool, "Asset 'SRC.db.public.nope' not found.")


def test_data_mentioning_not_found_is_not_a_failure():
    assert call("ping", "Asset list: 'x' not found in cache, refreshed") == "Asset list: 'x' not found in cache, refreshed"


def test_other_tools_pass_through_unchanged():
    assert call("ping", "pong") == "pong"


QUERY_RESULT = {"sql_generated": "select 1", "sql": "select 1", "datasource": "warehouse", "dialect": "trino", "engine": "athena",
                "columns": ["n"], "result_id": "r_1", "rowCount": 1, "rowLimit": 100, "truncated": False, "sample_results": [{"n": 7}]}


class Recorder(FakeBackend):
    async def call_tool(self, name, tool_args, ctx, tool):
        self.sent = tool_args
        return self.result


def query(sql, datasource="warehouse", result=QUERY_RESULT, **args):
    backend = Recorder(json.dumps(result))
    out = asyncio.run(MeridianResultShaper(wrapped=backend).call_tool("execute_sql", {"datasource_name": datasource, "sql": sql, **args}, None, None))
    return out, backend.sent


def test_a_query_is_sent_without_charts_and_its_result_is_cut_to_columns_and_rows():
    out, sent = query("select count(*) as n from s.t;", generate_chart=True, show_on_canvas=True, title="x", limit=1000)
    assert sent == {"datasource_name": "warehouse", "sql": "select count(*) as n from s.t", "limit": 20,
                    "generate_chart": False, "show_on_canvas": False}
    assert out == {"dialect": "trino", "columns": ["n"], "rows": [{"n": 7}], "rows_returned": 1, "more_rows": False}


def test_a_result_with_more_rows_than_shown_says_so():
    many = {**QUERY_RESULT, "rowCount": 100, "truncated": True, "sample_results": [{"n": i} for i in range(30)]}
    out, _ = query("with x as (select 1) select * from x", result=many)
    assert out["rows_returned"] == 20 and out["more_rows"] and out["note"].startswith("INCOMPLETE: only the first 20 rows")
    assert "array_agg" in out["note"] and "count in the query" in out["note"]


@pytest.mark.parametrize("sql", [
    "delete from s.t", "drop table s.t", "update s.t set a = 1", "insert into s.t values (1)", "",
    "select 1; delete from s.t", "/* select */ truncate table s.t", "-- select\ndrop table s.t", "selection from s.t",
])
def test_anything_but_one_read_only_statement_never_leaves(sql):
    from packs.data_engineering.meridian.results import QueryRefused

    backend = Recorder("{}")
    with pytest.raises(QueryRefused, match="read-only"):
        asyncio.run(MeridianResultShaper(wrapped=backend).call_tool("execute_sql", {"datasource_name": "warehouse", "sql": sql}, None, None))
    assert not hasattr(backend, "sent")


def test_queries_read_only_the_datasources_the_deployment_names(monkeypatch):
    from packs.data_engineering.meridian.results import QueryRefused

    monkeypatch.setenv("MERIDIAN_SQL_DATASOURCES", "warehouse, Sandbox")
    assert query("select 1", datasource="WAREHOUSE")[1]["datasource_name"] == "WAREHOUSE"
    with pytest.raises(QueryRefused, match="warehouse, Sandbox"):
        query("select 1", datasource="Finance Prod")
    monkeypatch.setenv("MERIDIAN_SQL_DATASOURCES", "")
    assert query("select 1", datasource="Finance Prod")[0]["rows"] == [{"n": 7}]

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.toolsets import WrapperToolset

from agents.runtime import AllowlistToolset, mcp_toolset

FAILURE_PATTERN = re.compile(r"^(Preview failed|Asset '[^']*' not found)")


QUERY = "execute_sql"
SQL_DATASOURCES_ENV = "MERIDIAN_SQL_DATASOURCES"
READS = re.compile(r"^\s*(select|with)\b", re.IGNORECASE)
COMMENTS = re.compile(r"--[^\n]*|/\*.*?\*/", re.DOTALL)


MORE_ROWS = ("INCOMPLETE: only the first {shown} rows are shown; more matched. Nothing can be concluded from what is missing "
             "here. To see a whole list (of tables, columns, values), run it again folded into one row with the dialect's "
             "aggregate (Trino/Athena: array_join(array_agg(x), ', '); PostgreSQL: string_agg(x, ', ')), or narrowed with a "
             "filter. To count rows, count in the query.")


class MeridianToolFailed(ModelRetry):
    """A MERIDIAN tool reported a failure in its result text."""


class QueryRefused(ModelRetry):
    """A query that is not one read-only statement on a datasource queries may read. It never reaches MERIDIAN."""


def sql_datasources() -> list[str]:
    return [d.strip() for d in os.environ.get(SQL_DATASOURCES_ENV, "").split(",") if d.strip()]


def checked_query(tool_args: dict[str, Any], max_rows: int) -> dict[str, Any]:
    """The arguments a query is sent with, or QueryRefused."""
    sql = COMMENTS.sub(" ", str(tool_args.get("sql") or "")).strip().rstrip(";").strip()
    if not READS.match(sql) or ";" in sql:
        raise QueryRefused("Only one read-only statement is run: a single SELECT (or WITH ... SELECT), with no ';' in it.")
    allowed, asked = sql_datasources(), str(tool_args.get("datasource_name") or "")
    if allowed and asked.lower() not in [d.lower() for d in allowed]:
        raise QueryRefused(f"Queries may read only these datasources: {', '.join(allowed)}. {asked!r} is not one of them.")
    limit = tool_args.get("limit")
    return {"datasource_name": asked, "sql": sql, "limit": min(limit, max_rows) if isinstance(limit, int) and limit > 0 else max_rows,
            "generate_chart": False, "show_on_canvas": False}


@dataclass
class MeridianResultShaper(WrapperToolset[Any]):
    preview_rows: int = 5
    query_rows: int = 20

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: Any) -> Any:
        if name == QUERY:
            tool_args = checked_query(tool_args, self.query_rows)
        result = await super().call_tool(name, tool_args, ctx, tool)
        if isinstance(result, str) and FAILURE_PATTERN.match(result):
            raise MeridianToolFailed(
                f"{name} failed on the MERIDIAN server: {result[:300]}. "
                "Don't repeat the same call; report the failure in your answer."
            )
        return shape_result(name, _as_json(result), self.preview_rows, original=result, query_rows=self.query_rows)


def shape_result(name: str, data: Any, preview_rows: int, original: Any = None, query_rows: int = 20) -> Any:
    if name == QUERY and isinstance(data, dict) and isinstance(data.get("sample_results"), list):
        rows = data["sample_results"][:query_rows]
        more = bool(data.get("truncated")) or len(rows) < int(data.get("rowCount") or 0)
        return {"dialect": data.get("dialect"), "columns": data.get("columns"), "rows": rows, "rows_returned": len(rows),
                "more_rows": more, **({"note": MORE_ROWS.format(shown=len(rows))} if more else {})}
    if name == "list_data_assets":
        items = data if isinstance(data, list) else _first_list(data)
        fqns = [i["fqn"] for i in items if isinstance(i, dict) and "fqn" in i]
        return fqns if fqns or items else original
    if name == "get_data_asset_details" and isinstance(data, dict):
        return {
            "fqn": data.get("fqn"),
            "description": data.get("description"),
            "columns": [
                {"name": c.get("name"), "type": c.get("col_type") or c.get("data_type"), "description": c.get("description")}
                for c in data.get("columns", [])
            ],
        }
    if name == "preview_data_asset" and isinstance(data, dict) and isinstance(data.get("data"), list):
        return {**data, "data": data["data"][:preview_rows]}
    return original if original is not None else data


def meridian_toolset(
    url: str,
    *,
    bearer_token: str,
    allowed_tools: Iterable[str],
    toolset_id: str = "meridian",
    read_timeout: float = 60,
    preview_rows: int = 5,
) -> MeridianResultShaper:
    """MERIDIAN MCP over SSE with the allowlist applied first, then result shaping."""
    inner: AllowlistToolset = mcp_toolset(
        url, bearer_token=bearer_token, allowed_tools=allowed_tools, toolset_id=toolset_id, read_timeout=read_timeout
    )
    return MeridianResultShaper(wrapped=inner, preview_rows=preview_rows)


def _as_json(result: Any) -> Any:
    if isinstance(result, str):
        try:
            return json.loads(result)
        except ValueError:
            return result
    return result


def _first_list(data: Any) -> list:
    if isinstance(data, dict):
        return next((v for v in data.values() if isinstance(v, list)), [])
    return []

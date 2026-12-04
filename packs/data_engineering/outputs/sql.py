from __future__ import annotations

import json
import re
from typing import Any, Literal

import sqlglot
from pydantic import BaseModel, Field
from sqlglot import exp
from sqlglot.errors import ParseError
from sqlglot.optimizer.scope import traverse_scope

from agents.runtime import Check, OutputType, ValidationContext, ValidationIssue, decline_field

FIND = "find_tables"
COLUMNS = "get_table_columns"
DIALECT = "spark"


class ColumnCoverage(BaseModel):
    target_column: str
    status: Literal["mapped", "assumed", "unmapped"] = Field(
        description="mapped = rule implemented as written; assumed = rule unclear/contradictory, best reading used; "
        "unmapped = no rule, output is NULL"
    )
    note: str | None = None


class SqlResult(BaseModel):
    sql: str = Field(description="One read-only Spark SQL query (CTEs allowed)")
    columns: list[ColumnCoverage] = Field(default=[], description="One entry per output column, when the request names them")
    open_questions: list[str] = Field(default=[], description="Every assumption or missing rule a human must confirm")
    out_of_scope: str | None = decline_field()


def parse(sql: str) -> exp.Expression | None:
    try:
        statements = sqlglot.parse(sql, read=DIALECT)
    except ParseError:
        return None
    return statements[0] if len(statements) == 1 and statements[0] is not None else None


def query(sql: str) -> exp.Query | None:
    tree = parse(sql)
    return tree if isinstance(tree, exp.Query) and not tree.find(exp.DML, exp.Create, exp.Drop) else None


def fqn(table: exp.Table) -> str:
    return ".".join(p for p in (table.catalog, table.db, table.name) if p).lower()


def is_null(e: exp.Expression) -> bool:
    e = e.unalias()
    return isinstance(e, exp.Null) or (isinstance(e, exp.Cast) and isinstance(e.this, exp.Null))


def column_names(result: str | None) -> dict[str, set[str]]:
    """{fqn: lower-case column names} from a get_table_columns result (one table or a list); errors skipped."""
    try:
        data = json.loads(result or "")
    except ValueError:
        return {}
    known: dict[str, set[str]] = {}
    for item in data if isinstance(data, list) else [data]:
        if not isinstance(item, dict) or "fqn" not in item or "columns" not in item:
            continue
        cols = item["columns"]
        if isinstance(cols, str):
            cols = [re.match(r"(`[^`]+`|\S+)", line).group(1).strip("`") for line in cols.splitlines() if line.strip()]
        if not isinstance(cols, list):
            continue
        known[str(item["fqn"]).lower()] = {str(c.get("name", "") if isinstance(c, dict) else c).lower() for c in cols}
    return known


def looked_up(ctx: ValidationContext[Any]) -> dict[str, set[str]]:
    known: dict[str, set[str]] = {}
    for call in ctx.calls_to(COLUMNS):
        if not call.failed:
            known.update(column_names(call.result))
    return known


def driving_table(ctx: ValidationContext[Any], tree: exp.Query) -> str:
    """The input's driving table if it names one, else the table of the outermost FROM."""
    named = getattr(ctx.input, "driving_table", "")
    if named:
        return str(named).lower().split(".")[-1]
    source = tree.args.get("from_") if isinstance(tree, exp.Select) else None
    return source.this.name.lower() if source is not None and isinstance(source.this, exp.Table) else ""


def is_one_query(output: SqlResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Exactly one statement that parses, and it is a read-only query."""
    tree = parse(output.sql)
    if tree is None:
        return [ValidationIssue("sql_parse_error", f"the SQL isn't exactly one statement that parses as {DIALECT}")]
    if query(output.sql) is None:
        return [ValidationIssue("not_read_only", f"the SQL must be a single query, got {type(tree).__name__}")]
    return []


def tables_and_columns_exist(output: SqlResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    tree = query(output.sql)
    if tree is None:
        return []
    known = looked_up(ctx)
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = {fqn(t) for t in tree.find_all(exp.Table) if t.name.lower() not in ctes}
    if unchecked := sorted(t for t in tables if t not in known):
        return [ValidationIssue("table_not_looked_up", f"call {COLUMNS} (with the exact name from {FIND}) for: {unchecked}")]
    bad: set[str] = set()
    for scope in traverse_scope(tree):
        sources = scope.selected_sources
        aliases = {e.alias.lower() for e in scope.expression.expressions if isinstance(e, exp.Alias)} if isinstance(scope.expression, exp.Select) else set()
        for col in scope.columns:
            if col.name == "*":
                continue
            if col.table:
                source = sources.get(col.table, (None, None))[1]
            elif len(sources) == 1 and col.name.lower() not in aliases:
                source = next(iter(sources.values()))[1]
            else:
                continue
            if isinstance(source, exp.Table) and fqn(source) in known and col.name.lower() not in known[fqn(source)]:
                bad.add(f"{fqn(source)}.{col.name}")
    return [ValidationIssue("unknown_columns", f"columns the catalog doesn't have: {sorted(bad)}")] if bad else []


def _numbered(body: exp.Expression, ctes: dict[str, exp.Expression], seen: frozenset[str] = frozenset()) -> set[str]:
    """Aliases of window numbers in body or in the CTEs it reads (numbered in one CTE, filtered in the next)."""
    names = {w.parent.alias.lower() for w in body.find_all(exp.Window) if isinstance(w.parent, exp.Alias)}
    for table in body.find_all(exp.Table):
        if (name := table.name.lower()) in ctes and name not in seen:
            names |= _numbered(ctes[name], ctes, seen | {name})
    return names


def _reduced(body: exp.Expression, join_on: exp.Expression | None, ctes: dict[str, exp.Expression] | None = None) -> bool:
    """True if a CTE / subquery returns one row per key: GROUP BY, DISTINCT, or a window number filtered to 1."""
    select = body if isinstance(body, exp.Select) else body.find(exp.Select)
    if select is None:
        return False
    if select.args.get("group") or select.args.get("distinct"):
        return True
    ctes = ctes or {}
    source = select.args.get("from_")
    source = source.this if source is not None else None
    if not select.args.get("joins") and isinstance(source, exp.Table) and (name := source.name.lower()) in ctes:
        if _reduced(ctes[name], None, {k: v for k, v in ctes.items() if k != name}):
            return True
    numbered = _numbered(body, ctes)
    filters = list(body.find_all(exp.EQ)) + (list(join_on.find_all(exp.EQ)) if join_on is not None else [])
    return any(
        isinstance(side, exp.Column) and side.name.lower() in numbered and isinstance(other, exp.Literal) and other.this == "1"
        for eq in filters for side, other in ((eq.this, eq.expression), (eq.expression, eq.this))
    )


def _own_selects(tree: exp.Query) -> list[exp.Select]:
    """The query's own SELECTs: the outermost, each side of a UNION, derived tables in a FROM, subqueries in a WHERE or
    a SELECT list. Not the lookups (a CTE's body, a joined subquery), which are judged where they are joined. A rule
    that looked only at the outermost SELECT was satisfied by wrapping the query."""
    own = []
    for select in tree.find_all(exp.Select):
        node, lookup = select.parent, False
        while node is not None and node is not tree:
            if isinstance(node, (exp.CTE, exp.Join)):
                lookup = True
                break
            node = node.parent
        if not lookup:
            own.append(select)
    return own


def lookups_are_reduced(output: SqlResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every table joined onto the driving table must be reduced to one row per key, or joins multiply rows."""
    tree = query(output.sql)
    if tree is None:
        return []
    ctes = {c.alias_or_name.lower(): c.this for c in tree.find_all(exp.CTE)}
    driving = driving_table(ctx, tree)
    bad: list[str] = []

    def check(select: exp.Select, seen: set[str]) -> None:
        for join in select.args.get("joins") or []:
            source, on = join.this, join.args.get("on")
            if isinstance(source, exp.Subquery):
                if not _reduced(source.this, on, ctes):
                    bad.append(f"subquery {source.alias_or_name or '(unnamed)'}")
            elif isinstance(source, exp.Table):
                name = source.name.lower()
                if name in ctes:
                    if not _reduced(ctes[name], on, {k: v for k, v in ctes.items() if k != name}):
                        bad.append(f"CTE {name}")
                elif name != driving:
                    bad.append(fqn(source))
        main = select.args.get("from_")
        main = main.this if main is not None else None
        if isinstance(main, exp.Table) and main.name.lower() in ctes and main.name.lower() not in seen:
            body = ctes[main.name.lower()]
            if isinstance(body, exp.Select):
                check(body, seen | {main.name.lower()})

    for select in _own_selects(tree):
        check(select, set())
    if not bad:
        return []
    return [ValidationIssue("join_not_reduced", f"joined without reducing to one row per join key first (can multiply rows): {sorted(set(bad))}. "
                            "Put each in a CTE with ROW_NUMBER() ... = 1, GROUP BY or DISTINCT on the join key, then join that CTE")]


def no_select_subqueries(output: SqlResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Lookups go in reduced CTEs + LEFT JOIN: a subquery per output column picks arbitrary rows with LIMIT and
    correlated subqueries with LIMIT/ORDER BY often don't run on Spark."""
    tree = query(output.sql)
    if tree is None:
        return []
    cols = list(dict.fromkeys(e.alias_or_name for select in tree.find_all(exp.Select) for e in select.selects if e.find(exp.Subquery, exp.Exists)))
    return [ValidationIssue("subquery_in_select", f"move these lookups into CTEs reduced to one row per key and LEFT JOIN them "
                            f"instead of subqueries in the SELECT list: {cols}")] if cols else []


def safe_conversions(output: SqlResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """to_date(text, format) and to_timestamp(text, format) fail the whole job on one bad value under ANSI mode;
    try_to_date and try_to_timestamp return NULL."""
    tree = query(output.sql)
    if tree is None:
        return []
    unsafe = [e.sql(DIALECT) for e in tree.find_all(exp.TsOrDsToDate, exp.StrToTime, exp.StrToUnix) if e.args.get("format") is not None]
    unsafe += [e.sql(DIALECT) for e in tree.find_all(exp.Anonymous)
               if str(e.this).lower() in ("to_timestamp_ntz", "to_timestamp_ltz") and len(e.expressions) > 1]
    return [ValidationIssue("unsafe_conversion", f"use try_to_date or try_to_timestamp instead of: {unsafe[:3]}")] if unsafe else []


SQL = OutputType(
    name="sql",
    description="One read-only Spark SQL query, plus per-column status and open questions",
    model=SqlResult,
    builtin=(is_one_query,),
    optional=(
        Check("tables_exist", "Every table read was looked up in the catalog and every column exists there", tables_and_columns_exist,
              needs=(COLUMNS,)),
        Check("lookups_reduced", "Every table joined onto the driving table is cut to one row per key first (no row multiplication)", lookups_are_reduced),
        Check("no_select_subqueries", "Lookups are joins, not sub-queries in the SELECT list", no_select_subqueries),
        Check("safe_conversions", "Text-to-date parsing uses try_to_date, so one bad value doesn't fail the job", safe_conversions),
    ),
    files=lambda out: {"output.sql": out.sql},
)

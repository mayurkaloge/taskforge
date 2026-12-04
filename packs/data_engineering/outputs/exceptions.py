from __future__ import annotations

import csv
import io
import json
import re
from typing import Any

from pydantic import BaseModel, Field

from agents.runtime import OutputType, ToolCallRecord, ValidationContext, ValidationIssue, decline_field

QUERY = "execute_sql"


class ExceptionTest(BaseModel):
    rule: str = Field(description="The rule tested, as the request states it")
    tables: list[str] = Field(description="Every table the test reads, as schema.table, exactly as the datasource names them")
    columns: list[str] = Field(description="Every column the test joins, filters or compares on, as table.column")
    logic: str = Field(description="In plain words: how the tables are joined and what makes a record an exception")
    sql: str = Field(description="The query that counted the exceptions, exactly as it was run")
    exceptions: int = Field(description="How many records break the rule: a figure that query returned")
    entities: int | None = Field(default=None, description="How many different entities (e.g. vehicles) those records "
                                                           "belong to, when the query counted them; otherwise leave empty")
    sample_records: list[str] = Field(default=[], description="The ids of up to ten example records, exactly as a query "
                                                              "returned them; empty when none was found")
    caveats: list[str] = Field(default=[], description="What a reviewer must know to read the count: records left out "
                                                       "(e.g. blank dates), possible double counting, how a term was read")


class ExceptionsResult(BaseModel):
    summary: str = Field(default="", description="In two or three sentences: which datasource was tested, against which rules, and what was found")
    tests: list[ExceptionTest] = Field(default=[], description="One per rule tested, including rules that no record breaks")
    open_questions: list[str] = Field(default=[], description="Rules that could not be tested and why, and anything in a "
                                                              "rule that had to be read one way or another")
    out_of_scope: str | None = decline_field()


_TOKENS = re.compile(r"('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`(?:[^`]|``)*`)|--[^\n]*|/\*.*?\*/", re.DOTALL)


def _same(sql: str) -> str:
    """A query's text, for comparing: comments, spacing, the case of keywords and names, and a trailing ';' don't
    matter. A quoted value is kept exactly, its case and spacing too: 'AP' and 'ap' select different records, and a
    '--' inside one is not a comment."""
    values: list[str] = []

    def keep(m: re.Match) -> str:
        if m.group(1) is None:
            return " "
        values.append(m.group(1))
        return f"\x00{len(values) - 1}\x00"

    sql = re.sub(r"\s+", " ", _TOKENS.sub(keep, sql)).lower().strip().rstrip(";").strip()
    return re.sub(r"\x00(\d+)\x00", lambda m: values[int(m.group(1))], sql)


def _ran(sql: str, ctx: ValidationContext[Any]) -> ToolCallRecord | None:
    """The last successful run of this query in the run, if any."""
    wanted = _same(sql)
    runs = [c for c in ctx.calls_to(QUERY) if not c.failed and c.result and _same(str(c.args.get("sql") or "")) == wanted]
    return runs[-1] if runs else None


NOT_A_COUNT = re.compile(r"(^|_)(year|yr|fy|period|month|mon|day|date|dt|id|code|cd|hash|key)$|^(year|fy|period)_", re.IGNORECASE)


def _figures(result: str | None) -> set[int]:
    """Every whole number among the values of a query result's rows, leaving out the columns that hold a year, a date,
    an id or a code: a count reported as 2015 must not pass because the query also returned the year 2015."""
    try:
        data = json.loads(result or "")
    except ValueError:
        return set()
    found: set[int] = set()
    for row in (data.get("rows") if isinstance(data, dict) else None) or []:
        for column, value in row.items() if isinstance(row, dict) else []:
            if isinstance(value, bool) or NOT_A_COUNT.search(str(column)):
                continue
            if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
                found.add(int(value))
            elif isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
                found.add(int(value))
    return found


def _returned(ctx: ValidationContext[Any]) -> str:
    """Everything the run's tools returned, as text, without the fields in which a tool echoes the query it was given."""
    return "\n".join(ctx.returned_texts())


def _named(word: str, text: str) -> bool:
    return bool(re.search(rf"(?<![\w]){re.escape(word.strip())}(?![\w])", text, re.IGNORECASE))


def tests_are_reported(output: ExceptionsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """A summary is given; every rule is a test or an open question; every test names its tables, columns and query."""
    issues = []
    if not output.summary.strip():
        issues.append(ValidationIssue("no_summary", "say in the summary what was tested and what was found"))
    if not output.tests and not output.open_questions:
        issues.append(ValidationIssue("nothing_tested", "report one test per rule; a rule that could not be tested goes in "
                                      "open_questions, with the reason"))
    for n, t in enumerate(output.tests, 1):
        if missing := [f for f in ("rule", "logic", "sql") if not getattr(t, f).strip()] + [f for f in ("tables", "columns") if not getattr(t, f)]:
            issues.append(ValidationIssue("incomplete_test", f"test {n} leaves {missing} empty"))
        if t.exceptions < 0 or (t.entities is not None and not 0 <= t.entities <= t.exceptions):
            issues.append(ValidationIssue("impossible_count", f"test {n}: the entities ({t.entities}) are counted among the "
                                          f"exception records ({t.exceptions}), so they can't be negative or more than them"))
        if len(t.sample_records) > 10:
            issues.append(ValidationIssue("too_many_samples", f"test {n} lists {len(t.sample_records)} example records; give at most ten"))
    return issues


def queries_were_run(output: ExceptionsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every test's query is one that ran in this run, and its counts are figures that query returned."""
    issues = []
    for n, t in enumerate(output.tests, 1):
        if not t.sql.strip():
            continue
        call = _ran(t.sql, ctx)
        if call is None:
            issues.append(ValidationIssue("query_not_run", f"test {n}: its query did not run successfully in this run. Report "
                                          "the query exactly as it was run, after running it"))
            continue
        figures = _figures(call.result)
        stated = {"exceptions": t.exceptions, **({"entities": t.entities} if t.entities is not None else {})}
        if wrong := {k: v for k, v in stated.items() if v not in figures}:
            issues.append(ValidationIssue("count_not_returned", f"test {n} states {wrong}, but its query returned "
                                          f"{sorted(figures) or 'no figures'}. The query must count the exceptions itself "
                                          "(and the different entities, if you report them), and the result must state "
                                          "exactly what it returned"))
    return issues


def names_were_found(output: ExceptionsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every table and column a test names, and every example record, is in what the queries returned."""
    text, issues = _returned(ctx), []
    for n, t in enumerate(output.tests, 1):
        tables = [x for x in t.tables if not _named(x.split(".")[-1], text)]
        columns = [x for x in t.columns if not _named(x.split(".")[-1], text)]
        if tables or columns:
            issues.append(ValidationIssue("name_not_found", f"test {n} names " + " and ".join(
                p for p in ([f"tables {tables}"] if tables else []) + ([f"columns {columns}"] if columns else []))
                + ", which no query returned in this run. Look tables and columns up in the datasource before using them, "
                "and name them exactly as it does"))
        if unknown := [r for r in t.sample_records if not re.search(rf"(?<![\w-]){re.escape(r.strip())}(?![\w-])", text)]:
            issues.append(ValidationIssue("unknown_record", f"test {n} gives example records {unknown}, which no query "
                                          "returned in this run. Give ids exactly as a query returned them"))
    return issues


def _markdown(out: ExceptionsResult) -> str:
    parts = ["# Exceptions found", "", out.summary.strip(), ""]
    for n, t in enumerate(out.tests, 1):
        count = f"{t.exceptions:,} records" + (f" on {t.entities:,} different entities" if t.entities is not None else "")
        parts += [f"## {n}. {t.rule}", "", f"- **Found:** {count}", f"- **Tables:** {', '.join(t.tables)}",
                  f"- **Columns:** {', '.join(t.columns)}", f"- **How:** {t.logic}",
                  *([f"- **Examples:** {', '.join(t.sample_records)}"] if t.sample_records else []),
                  *(f"- **Note:** {c}" for c in t.caveats), "", "```sql", t.sql.strip(), "```", ""]
    if out.open_questions:
        parts += ["## Open questions", "", *(f"- {q}" for q in out.open_questions), ""]
    return "\n".join(parts)


def _csv(out: ExceptionsResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["n", "rule", "exceptions", "entities", "tables", "columns", "logic", "sample_records", "caveats", "sql"])
    for n, t in enumerate(out.tests, 1):
        writer.writerow(_cells([n, t.rule, t.exceptions, "" if t.entities is None else t.entities, " ".join(t.tables), " ".join(t.columns),
                                t.logic, " ".join(t.sample_records), " | ".join(t.caveats), t.sql]))
    return buf.getvalue()


FORMULA = ("=", "+", "-", "@", "\t", "\r")


def _cells(row: list[Any]) -> list[Any]:
    """Text that a spreadsheet would run as a formula (=, +, -, @ first) is kept as text."""
    return [("'" + v if isinstance(v, str) and v.startswith(FORMULA) else v) for v in row]


EXCEPTIONS = OutputType(
    name="exceptions",
    description="Exceptions in a datasource: for each rule, the tables and columns used, the query run and the count it returned",
    model=ExceptionsResult,
    builtin=(tests_are_reported, queries_were_run, names_were_found),
    files=lambda out: {"exceptions.md": _markdown(out), "exceptions.csv": _csv(out)},
)

from __future__ import annotations

import csv
import io
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.outputs.answer import Citation, marker_issues, retrieved_issues, retrieved_passages, verbatim_issues
from agents.runtime import Check, OutputType, ValidationContext, ValidationIssue, decline_field
from agents.runtime.scripts import TOOL as SCRIPT_TOOL


class Finding(BaseModel):
    title: str = Field(description="The exception in one line, e.g. 'Three orders to one supplier split below the tender limit'")
    test: str = Field(description="The test that found it: the name of the skill followed (e.g. split-purchases), or "
                                  "the audit plan's area when no skill fits")
    condition: str = Field(description="What was found, with the figures: which records, what they show")
    criteria: str = Field(description="The rule it breaks, in plain words, with a marker [1], [2] ... pointing at the "
                                      "citation of that rule below")
    cause: str = Field(default="", description="Why it arose, only if the evidence shows it; otherwise leave empty")
    effect: str = Field(description="The consequence or risk")
    recommendation: str = Field(description="What the responsible official should do")
    records: list[str] = Field(description="The ids of every record involved, exactly as the data has them (e.g. "
                                           "payment or supplier ids)")
    amount: float | None = Field(default=None, description="The total amount of those records, when the finding is "
                                                           "about amounts; leave empty otherwise")
    risk: Literal["high", "medium", "low"] = Field(description="high: a breach of law or rule above materiality, or a "
                                                               "sign of fraud risk; medium: a breach below it; low: a "
                                                               "weakness without a breach")
    citations: list[Citation] = Field(default=[], description="The passages the criteria's markers point at: [1] is the first")


class FindingsResult(BaseModel):
    summary: str = Field(description="In two or three sentences: what was tested, on which data, and what was found")
    findings: list[Finding] = Field(default=[], description="One per exception; empty when the tests found none")
    tests_performed: list[str] = Field(default=[], description="Every test performed, with the records it covered and "
                                                               "what it found, including the tests that found nothing")
    open_questions: list[str] = Field(default=[], description="What could not be tested or settled from the data and "
                                                              "documents, for the auditor to follow up")
    out_of_scope: str | None = decline_field()


def _texts(node: Any) -> list[str]:
    """Every string in a tool result, looking inside JSON (a file tool's result is {"content": "<the file>"})."""
    if isinstance(node, str):
        try:
            inner = json.loads(node)
        except ValueError:
            return [node]
        return _texts(inner) if not isinstance(inner, str) else [inner]
    if isinstance(node, dict):
        return [t for v in node.values() for t in _texts(v)]
    if isinstance(node, list):
        return [t for v in node for t in _texts(v)]
    return []


def returned_text(ctx: ValidationContext[Any]) -> str:
    """Everything the run's tools returned, as text, without the fields in which a tool echoes its question: a record id
    the model put in a search is not a record it read."""
    return "\n".join(ctx.returned_texts())


def returned_rows(ctx: ValidationContext[Any]) -> list[dict[str, str]]:
    """Every row of every comma-separated table the run's tools returned (a header line, then rows)."""
    rows: list[dict[str, str]] = []
    for call in ctx.tool_calls:
        if call.failed or not call.result:
            continue
        for text in _texts(call.result):
            lines = [line for line in text.strip().splitlines() if line.strip()]
            if len(lines) < 2 or lines[0].count(",") < 1:
                continue
            try:
                rows += [r for r in csv.DictReader(io.StringIO("\n".join(lines))) if r]
            except csv.Error:
                continue
    return rows


AMOUNTS = [re.compile(p, re.IGNORECASE) for p in (r"amount", r"(net|gross|paid|total)_amount", r"value|total",
                                                   r"amount_\w+", r"\w+_amount")]


def _row_of(record: str, rows: list[dict[str, str]]) -> dict[str, str] | None:
    """The row whose first column (its id) is ``record``."""
    for row in rows:
        first = next(iter(row.values()), None)
        if isinstance(first, str) and first.strip() == record:
            return row
    return None


def _number(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "").strip())
    except ValueError:
        return None


def _amount(row: dict[str, str]) -> float | None:
    for pattern in AMOUNTS:
        for key, value in row.items():
            if key and pattern.fullmatch(key.strip()) and (n := _number(value)) is not None:
                return n
    return None


def findings_are_reported(output: FindingsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """A summary and the tests performed are given; every finding names its records."""
    issues = []
    if not output.summary.strip():
        issues.append(ValidationIssue("no_summary", "say in the summary what was tested and what was found"))
    if not output.tests_performed:
        issues.append(ValidationIssue("no_tests", "list every test performed, including those that found nothing"))
    if bare := [n for n, f in enumerate(output.findings, 1) if not f.records]:
        issues.append(ValidationIssue("no_records", f"findings {bare} name no records; name the ids of the records involved"))
    return issues


def records_were_read(output: FindingsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every record a finding names is in what the tools returned in this run."""
    text = returned_text(ctx)
    issues = []
    for n, f in enumerate(output.findings, 1):
        if missing := [r for r in f.records if not re.search(rf"(?<![\w-]){re.escape(r.strip())}(?![\w-])", text)]:
            issues.append(ValidationIssue("unknown_record", f"finding {n} names {missing}, which no tool returned in this "
                                          "run. Name records exactly as the data has them, and only ones you read"))
    return issues


def amounts_add_up(output: FindingsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """A finding's amount is the sum of its records' amounts, where the data gives them."""
    rows, known, issues = returned_rows(ctx), script_amounts(ctx), []
    for n, f in enumerate(output.findings, 1):
        if f.amount is None:
            continue
        amounts = [_amount(row) if (row := _row_of(r.strip(), rows)) else known.get(r.strip()) for r in f.records]
        given = [a for a in amounts if a is not None]
        if not given:
            continue
        total = sum(given)
        if abs(total - f.amount) > max(1.0, abs(total) * 0.001):
            issues.append(ValidationIssue("amount_mismatch", f"finding {n} says {f.amount:,.2f}, but its records "
                                          f"{f.records} add up to {total:,.2f} in the data"))
    return issues


def script_results(ctx: ValidationContext[Any]) -> list[dict[str, Any]]:
    """What the skills' scripts returned in this run (agents/runtime/scripts.py)."""
    found = []
    for call in ctx.tool_calls:
        if call.name != SCRIPT_TOOL or call.failed or not call.result:
            continue
        try:
            result = json.loads(call.result).get("result")
        except (ValueError, AttributeError):
            continue
        if isinstance(result, dict):
            found.append(result)
    return found


def script_amounts(ctx: ValidationContext[Any]) -> dict[str, float]:
    """Record id -> amount, as the scripts reported them ({"id": ..., "amount": ...} anywhere in a result)."""
    known: dict[str, float] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("id"), str) and isinstance(node.get("amount"), (int, float)):
                known[node["id"].strip()] = float(node["amount"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for result in script_results(ctx):
        walk(result)
    return known


def flags_reported(output: FindingsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every exception a script flagged is a finding naming all its records, or an open question naming them."""
    named = [{r.strip() for r in f.records} for f in output.findings]
    questions = "\n".join(output.open_questions)
    issues = []
    for result in script_results(ctx):
        for flag in result.get("flagged") or []:
            if not isinstance(flag, dict):
                continue
            records = [str(r) for r in (flag.get("records") if isinstance(flag.get("records"), list) else [])]
            if not records or any(set(records) <= n for n in named) or all(r in questions for r in records):
                continue
            issues.append(ValidationIssue("flag_not_reported", f"a script flagged {records} ({flag.get('why', '')}), but no "
                                          "finding names them all. Report them as one finding, or, if the evidence shows it is "
                                          "not an exception, say why in open_questions, naming them"))
    return issues


def citations_hold(output: FindingsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every citation is a passage a search returned, quoted word for word, and marked in the finding's criteria."""
    issues = []
    for n, f in enumerate(output.findings, 1):
        where = f"finding {n}: "
        issues += retrieved_issues(f.citations, ctx, where) + verbatim_issues(f.citations, ctx, where)
        issues += marker_issues(f.criteria, f.citations, f"finding {n}'s criteria")
    return issues


def _where(passage: dict[str, Any]) -> str:
    page = passage.get("page")
    return f"{passage.get('document', '?')}" + (f", page {page}" if page is not None else "")


def criteria_cited(output: FindingsResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every finding cites the rule it breaks."""
    if bare := [n for n, f in enumerate(output.findings, 1) if not f.citations]:
        have = retrieved_passages(ctx)
        shown = "; ".join(f"{pid} ({_where(p)}): \"{str(p.get('text', ''))[:90]}...\"" for pid, p in list(have.items())[:8])
        return [ValidationIssue("uncited_criteria", f"findings {bare} cite no rule. Give each a citation of the rule it breaks: "
                                "passage_id, document and page as the search returned them, and a quote copied word for word "
                                "from that passage, with a marker [1] in its criteria. "
                                + (f"Passages you already retrieved: {shown}" if have else "Search the documents for each rule first")
                                + ". If no passage states the rule, say so in open_questions instead.")]
    return []


def _markdown(out: FindingsResult) -> str:
    parts = ["# Audit findings", "", out.summary.strip(), ""]
    for n, f in enumerate(out.findings, 1):
        sources = "\n".join(f"  [{k}] {c.document}" + (f", page {c.page}" if c.page is not None else "") + f': "{c.quote}"'
                            for k, c in enumerate(f.citations, 1))
        parts += [f"## {n}. {f.title} ({f.risk} risk)", "",
                  f"- **Records:** {', '.join(f.records)}" + (f" (total {f.amount:,.2f})" if f.amount is not None else ""),
                  f"- **Test:** {f.test}", f"- **Condition:** {f.condition}", f"- **Criteria:** {f.criteria}",
                  *([f"- **Cause:** {f.cause}"] if f.cause else []), f"- **Effect:** {f.effect}",
                  f"- **Recommendation:** {f.recommendation}", *([f"- **Sources:**\n{sources}"] if sources else []), ""]
    if not out.findings:
        parts += ["No exceptions found.", ""]
    parts += ["## Tests performed", "", *(f"- {t}" for t in out.tests_performed), ""]
    if out.open_questions:
        parts += ["## Open questions", "", *(f"- {q}" for q in out.open_questions), ""]
    return "\n".join(parts)


def _csv(out: FindingsResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["n", "title", "risk", "records", "amount", "test", "condition", "criteria", "effect", "recommendation"])
    for n, f in enumerate(out.findings, 1):
        writer.writerow(_cells([n, f.title, f.risk, " ".join(f.records), "" if f.amount is None else f.amount, f.test, f.condition,
                                f.criteria, f.effect, f.recommendation]))
    return buf.getvalue()


FORMULA = ("=", "+", "-", "@", "\t", "\r")


def _cells(row: list[Any]) -> list[Any]:
    """Text that a spreadsheet would run as a formula (=, +, -, @ first) is kept as text."""
    return [("'" + v if isinstance(v, str) and v.startswith(FORMULA) else v) for v in row]


FINDINGS = OutputType(
    name="findings",
    description="Audit findings: each exception with its records, the rule it breaks (cited) and a recommendation",
    model=FindingsResult,
    builtin=(findings_are_reported, records_were_read, amounts_add_up, flags_reported, citations_hold),
    optional=(
        Check("criteria_cited", "Every finding cites the rule it breaks, from the documents", criteria_cited,
              needs=("search_documents",)),
    ),
    files=lambda out: {"findings.md": _markdown(out), "findings.csv": _csv(out)},
)

from __future__ import annotations

import csv
import io
import json
import re
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from agents.runtime import OutputType, ValidationContext, ValidationIssue, decline_field

Scope = Literal["standalone", "consolidated", "unknown"]
Kind = Literal["missing_value", "low_confidence", "unmapped_label", "inconsistent_total", "unknown_scope", "suspicious_unit"]
EXCEPTIONS_TOOL = "group_exceptions"
SCOPES_TOOL = "get_statement_scopes"
WORKFLOW_TOOL = "get_workflow"
PAGE_MAP_TOOL = "get_page_map"


class Document(BaseModel):
    id: str = Field(description="The document's id in the application")
    entity: str = Field(description="The entity, as the application names it")
    financial_year: str = Field(description="The financial year, as the application has it")
    report: str = Field(description="The report's title")
    pages: int = Field(description="How many pages it has")
    scope: Scope = Field(description="The document's scope exactly as the application's scope reading gives it; "
                                     "unknown when it says unknown, whatever the request asked for")
    scope_basis: str = Field(description="What the scope rests on, as the application states it")


class StatementPages(BaseModel):
    statement: str = Field(description="balance_sheet, profit_and_loss, cash_flow, changes_in_equity, notes, or another classification")
    pages: str = Field(description="The page range, e.g. 101-102")
    scope: Literal["standalone", "consolidated", "subsidiary", "unknown"] = Field(description="Its scope as read from its pages")
    state: str = Field(description="Its extraction state in a few words: how many values read, missing or low confidence")


class Finding(BaseModel):
    title: str = Field(description="What needs attention, in one line, with the page: e.g. 'Trade receivables not read (page 102)'")
    test: Kind = Field(description="The group it belongs to")
    records: list[str] = Field(description="The ids of the queue items it covers, exactly as the exception queue has them "
                                           "(e.g. RQ-1, CC-1, scope:cash_flow, units:page-133)")
    page: int | None = Field(default=None, description="The page to open")
    source_link: str = Field(default="", description="The link to that page, exactly as the exception queue gives it as page_link. "
                                                     "Required when the finding has a page")
    condition: str = Field(description="What was found: the label, the value as extracted, its units and confidence, the page")
    effect: str = Field(description="Why it needs the reviewer: what stays wrong or unknown while it is unresolved")
    recommendation: str = Field(description="What the reviewer should do in the application: inspect the page, then accept, "
                                            "edit or reject the value; map the label; read the scope from the page")
    risk: Literal["high", "medium", "low"] = Field(description="high: a total, a scope or a unit, which affects more than one "
                                                               "value; medium: one value or label; low: a weakness only")


class ChecklistLine(BaseModel):
    item: str = Field(description="What the line is about: a statement, fields, pages, units, scope")
    status: Literal["accepted", "unresolved", "not extracted", "unavailable"] = Field(
        description="accepted: the application marks every value in it accepted; unresolved: it needs the reviewer; not extracted: "
                    "the application holds no values for it; unavailable: the document doesn't give it")
    detail: str = Field(description="Counts and pages, from the tools")


class Checklist(BaseModel):
    ready: bool = Field(description="True only when nothing is unresolved and the scope is known")
    fields_accepted: int = Field(description="Values the application marks accepted, as its workflow reports")
    fields_unresolved: int = Field(description="Items in the exception queue not yet resolved")
    fields_unavailable: int = Field(description="Values the document does not give at all")
    pages_needing_attention: list[int] = Field(default=[], description="Every page a finding points at")
    units: str = Field(description="The units the statements are in, and where they differ")
    lines: list[ChecklistLine] = Field(default=[])


class ReadinessResult(BaseModel):
    summary: str = Field(default="", description="In two or three sentences: which document, what state it is in, how many items "
                                                 "need attention. Empty only when declining the request")
    document: Document | None = Field(default=None)
    page_map: list[StatementPages] = Field(default=[], description="The statements found and where, plus unresolved page groups")
    findings: list[Finding] = Field(default=[], description="One per item needing attention; empty when nothing does")
    checklist: Checklist | None = Field(default=None)
    tests_performed: list[str] = Field(default=[], description="What was checked, with the counts, including checks that found nothing")
    open_questions: list[str] = Field(default=[], description="What could not be settled from the application, and what is the "
                                                              "reviewer's to decide (accepting, editing, committing)")
    out_of_scope: str | None = decline_field()


def _loads(text: str | None) -> Any:
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


def _document(output: ReadinessResult) -> str | None:
    return output.document.id if output.document else None


def _last(ctx: ValidationContext[Any], tool: str, document: str | None = None) -> dict[str, Any] | None:
    """The last result of a tool in this run, as data, for ``document`` when the results say which document they are
    about: what the application said of another document proves nothing about this one. None if it wasn't called,
    returned nothing usable, or was never asked about this document."""
    results = []
    for call in ctx.calls_to(tool):
        data = _loads(call.result) if not call.failed else None
        if isinstance(data, dict) and not data.get("error"):
            results.append((str(data.get("document_id") or call.args.get("document_id") or ""), data))
    if not results:
        return None
    if document and any(doc for doc, _ in results):
        mine = [data for doc, data in results if doc == document]
        return mine[-1] if mine else None
    return results[-1][1]


def _returned_text(ctx: ValidationContext[Any]) -> str:
    return "\n".join(ctx.returned_texts())


def result_is_reported(output: ReadinessResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """A summary, the document, a checklist and the checks performed are given; every finding names its items."""
    issues = []
    if not output.summary.strip():
        issues.append(ValidationIssue("no_summary", "say in the summary which document was prepared and what state it is in"))
    if output.document is None:
        issues.append(ValidationIssue("no_document", "give the document: id, entity, financial year, report, pages and scope, as the application has them"))
    if output.checklist is None:
        issues.append(ValidationIssue("no_checklist", "give the readiness checklist"))
    if not output.tests_performed:
        issues.append(ValidationIssue("no_tests", "list what was checked, including the checks that found nothing"))
    if bare := [n for n, f in enumerate(output.findings, 1) if not f.records]:
        issues.append(ValidationIssue("no_records", f"findings {bare} name no items; name the ids from the exception queue"))
    return issues


def items_were_read(output: ReadinessResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every id a finding names, and every page link, is in what the tools returned in this run."""
    text = _returned_text(ctx)
    issues = []
    for n, f in enumerate(output.findings, 1):
        if missing := [r for r in f.records if not re.search(rf"(?<![\w:-]){re.escape(r.strip())}(?![\w-])", text)]:
            issues.append(ValidationIssue("unknown_item", f"finding {n} names {missing}, which no tool returned in this run. Name "
                                          "items exactly as the exception queue has them, and only ones you read"))
        if f.source_link and not re.search(re.escape(f.source_link) + r"(?![\w/-])", text):
            issues.append(ValidationIssue("unknown_link", f"finding {n}'s source_link is not one a tool returned; copy the item's page_link"))
        if f.page is not None and not f.source_link:
            issues.append(ValidationIssue("no_link", f"finding {n} points at page {f.page} but has no source_link; copy the item's page_link"))
    return issues


def queue_is_complete(output: ReadinessResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """The exception queue was read, every item in it is a finding or an open question, and the checklist's counts are the queue's."""
    queue = _last(ctx, EXCEPTIONS_TOOL, _document(output))
    if queue is None:
        return [ValidationIssue("queue_not_read", "the exception queue of this document was not read in this run; read it before reporting what needs attention")]
    named = {r.strip() for f in output.findings for r in f.records}
    questions = "\n".join(output.open_questions)
    items = [i for i in queue.get("items") or [] if isinstance(i, dict)]
    dropped = [i["id"] for i in items if i.get("id") and str(i["id"]) not in named and str(i["id"]) not in questions]
    issues = []
    if dropped:
        issues.append(ValidationIssue("item_dropped", f"the exception queue lists {dropped}, but no finding names them. Report each as a "
                                      "finding, or, if the evidence shows it needs no attention, say why in open_questions, naming it"))
    if output.checklist is not None:
        total, pages = int(queue.get("total") or 0), [p for p in queue.get("pages_needing_attention") or [] if isinstance(p, int)]
        if output.checklist.fields_unresolved != total:
            issues.append(ValidationIssue("count_mismatch", f"the checklist says {output.checklist.fields_unresolved} unresolved, but the "
                                          f"exception queue has {total} items; use the queue's count"))
        if sorted(set(output.checklist.pages_needing_attention)) != pages:
            issues.append(ValidationIssue("pages_mismatch", f"pages_needing_attention must be the queue's: {pages}"))
        if output.checklist.ready and (total or (output.document and output.document.scope == "unknown")):
            issues.append(ValidationIssue("not_ready", "the checklist says ready, but items are unresolved or the scope is unknown"))
    return issues


def scope_is_the_applications(output: ReadinessResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """The document's scope is exactly what the application's scope reading says; unknown when it was not read."""
    if output.document is None:
        return []
    scopes = _last(ctx, SCOPES_TOOL, output.document.id) or _last(ctx, EXCEPTIONS_TOOL, output.document.id)
    read = (scopes or {}).get("document_scope") or (scopes or {}).get("scope")
    if read not in ("standalone", "consolidated", "unknown"):
        if output.document.scope != "unknown":
            return [ValidationIssue("scope_assumed", "the scope was not read from the application in this run, so it is unknown; "
                                    "read the statement scopes, or report unknown")]
        return []
    if output.document.scope != read:
        return [ValidationIssue("scope_changed", f"the application's scope reading says {read!r}, but the result says "
                                f"{output.document.scope!r}; report the scope exactly as read, never assume it")]
    unknown = [s.get("statement") for s in scopes.get("statements") or scopes.get("statement_scopes") or [] if isinstance(s, dict) and s.get("scope") == "unknown"]
    wrong = [p.statement for p in output.page_map if p.statement in unknown and p.scope != "unknown"]
    if wrong:
        return [ValidationIssue("statement_scope_assumed", f"the application could not read the scope of {wrong}; the page map must say unknown for them")]
    return []


def nothing_was_accepted_here(output: ReadinessResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """The accepted count is the application's; this run accepts and commits nothing."""
    if output.checklist is None:
        return []
    workflow = _last(ctx, WORKFLOW_TOOL, _document(output))
    accepted = workflow.get("accepted_values") if workflow else None
    if isinstance(accepted, int) and output.checklist.fields_accepted != accepted:
        return [ValidationIssue("accepted_mismatch", f"the application's workflow reports {accepted} accepted values, the checklist says "
                                f"{output.checklist.fields_accepted}; only the application's count can be reported")]
    if workflow is None and output.checklist.fields_accepted:
        return [ValidationIssue("accepted_unread", "the workflow was not read, so no value can be reported as accepted")]
    if claims := [s for s in _sentences(output.model_dump(mode="json")) if COMMITTED.search(s) and not _not_a_claim(s)]:
        return [ValidationIssue("commit_claimed", f"the result says something was committed ({claims[0][:120]!r}); this run commits "
                                "nothing, the reviewer does, in the application")]
    return []


COMMITTED = re.compile(r"\bcommit(ted|s)?\b", re.IGNORECASE)
NOT_A_CLAIM = re.compile(r"\b(not|never|nothing|no|none|neither|nor)\b(\W+\w+){0,2}?\W+commit"
                         r"|\b(will|shall|should|must|can|could|may|might|would|to|needs? to|has to|have to)\s+(not\s+)?(be\s+|have\s+been\s+)?commit"
                         r"|\b(reviewer|reviewers|approver)s?\s+(then\s+|later\s+)?commits?\b"
                         r"|^\W*commit\b|\bcommit_document\b", re.IGNORECASE)


def _not_a_claim(sentence: str) -> bool:
    """Every mention of a commit in the sentence is denied, still to do, the reviewer's, or an instruction."""
    return len(COMMITTED.findall(sentence)) <= len(NOT_A_CLAIM.findall(sentence))


def _sentences(node: Any) -> list[str]:
    """Every sentence in every text of the result: its summary, findings, recommendations, questions and checklist."""
    if isinstance(node, str):
        return [s for s in re.split(r"(?<=[.!?;])\s+|\n+", node) if s.strip()]
    if isinstance(node, dict):
        return [s for v in node.values() for s in _sentences(v)]
    if isinstance(node, list):
        return [s for v in node for s in _sentences(v)]
    return []


def statements_accepted_are_accepted(output: ReadinessResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """A statement's checklist line says accepted only when the application has values for it and has accepted them all."""
    page_map = _last(ctx, PAGE_MAP_TOOL, _document(output))
    if output.checklist is None or page_map is None:
        return []
    statements = {s.get("statement"): s for s in page_map.get("statements") or [] if isinstance(s, dict)}
    wrong = []
    for line in output.checklist.lines:
        item = re.sub(r"[\s-]+", "_", line.item.lower())
        name = next((n for n in sorted(statements, key=len, reverse=True) if n in item), None)
        if line.status == "accepted" and name:
            read, accepted = statements[name].get("values_read"), statements[name].get("values_accepted")
            if not read or accepted != read:
                wrong.append(f"{line.item}: {accepted or 0} of {read or 0} values accepted")
    if wrong:
        return [ValidationIssue("line_not_accepted", f"these lines say accepted, but the application does not: {wrong}. A statement with "
                                "no values is 'not extracted'; one with values not yet accepted is 'unresolved'")]
    return []


def pages_are_in_the_document(output: ReadinessResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every page a finding or the page map points at is a page of the document."""
    if output.document is None:
        return []
    last = output.document.pages
    issues = []
    if bad := [n for n, f in enumerate(output.findings, 1) if f.page is not None and not 1 <= f.page <= last]:
        issues.append(ValidationIssue("page_out_of_range", f"findings {bad} point at pages outside 1-{last}"))
    for p in output.page_map:
        if not re.fullmatch(r"\d+(-\d+)?", p.pages.strip()):
            issues.append(ValidationIssue("bad_range", f"page_map {p.statement}: pages must be a number or a range like 101-102, not {p.pages!r}"))
        elif not 1 <= (first := int(p.pages.split("-")[0])) <= (end := int(p.pages.split("-")[-1])):
            issues.append(ValidationIssue("bad_range", f"page_map {p.statement}: {p.pages} must start at page 1 or later and "
                                          "run forwards"))
        elif end > last:
            issues.append(ValidationIssue("page_out_of_range", f"page_map {p.statement}: {p.pages} is beyond page {last}"))
    return issues


def _plain(name: str) -> str:
    return name.replace("_", " ").capitalize()


def _markdown(out: ReadinessResult) -> str:
    d, c = out.document, out.checklist
    today = time.strftime("%Y-%m-%d")
    head = f"{d.entity} - {d.report} ({d.financial_year})" if d else "Document"
    parts = [f"# Readiness checklist: {head}", "", f"Prepared {today}. " + out.summary.strip(), ""]
    if d:
        parts += [f"- **Document:** {d.id}, {d.pages} pages", f"- **Scope:** {d.scope} ({d.scope_basis})", ""]
    if c:
        parts += [f"## {'Ready for review' if c.ready else 'Not ready: items need attention'}", "",
                  f"- **Accepted fields:** {c.fields_accepted}", f"- **Unresolved items:** {c.fields_unresolved}",
                  f"- **Unavailable fields:** {c.fields_unavailable}",
                  f"- **Pages needing attention:** {', '.join(map(str, c.pages_needing_attention)) or 'none'}", f"- **Units:** {c.units}", ""]
        if c.lines:
            parts += ["| Item | Status | Detail |", "|---|---|---|", *(f"| {l.item} | {l.status} | {l.detail} |" for l in c.lines), ""]
    if out.page_map:
        parts += ["## Page map", "", "| Statement | Pages | Scope | State |", "|---|---|---|---|",
                  *(f"| {_plain(p.statement)} | {p.pages} | {p.scope} | {p.state} |" for p in out.page_map), ""]
    parts += ["## Needs attention", ""]
    for n, f in enumerate(out.findings, 1):
        link = f" ([page {f.page}]({f.source_link}))" if f.source_link else (f" (page {f.page})" if f.page else "")
        parts += [f"### {n}. {f.title} - {f.risk} risk{link}", "", f"- **Items:** {', '.join(f.records)}",
                  f"- **Found:** {f.condition}", f"- **Why it matters:** {f.effect}", f"- **Reviewer:** {f.recommendation}", ""]
    if not out.findings:
        parts += ["Nothing needs attention.", ""]
    parts += ["## Checks performed", "", *(f"- {t}" for t in out.tests_performed), ""]
    if out.open_questions:
        parts += ["## Open questions", "", *(f"- {q}" for q in out.open_questions), ""]
    parts += ["Accepting, editing and committing values is the reviewer's decision, made in the accounts application. "
              "Nothing in this checklist changes the document.", ""]
    return "\n".join(parts)


def _csv(out: ReadinessResult) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["n", "group", "risk", "page", "items", "title", "found", "reviewer", "source_link"])
    for n, f in enumerate(out.findings, 1):
        writer.writerow(_cells([n, f.test, f.risk, "" if f.page is None else f.page, " ".join(f.records), f.title, f.condition, f.recommendation, f.source_link]))
    return buf.getvalue()


FORMULA = ("=", "+", "-", "@", "\t", "\r")


def _cells(row: list[Any]) -> list[Any]:
    """Text that a spreadsheet would run as a formula (=, +, -, @ first) is kept as text."""
    return [("'" + v if isinstance(v, str) and v.startswith(FORMULA) else v) for v in row]


READINESS = OutputType(
    name="readiness",
    description="An annual report prepared for review: the page map, every item needing attention, and a dated readiness checklist",
    model=ReadinessResult,
    builtin=(result_is_reported, items_were_read, queue_is_complete, scope_is_the_applications, nothing_was_accepted_here,
             statements_accepted_are_accepted, pages_are_in_the_document),
    files=lambda out: {"readiness-checklist.md": _markdown(out), "exceptions.csv": _csv(out)},
)

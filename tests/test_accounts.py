from __future__ import annotations

import json
import time

import httpx
import pytest
from starlette.testclient import TestClient

from agents.runtime import load_agent, load_tools
from agents.runtime.openapi import load_spec, operations
from agents.runtime.request import AgentRequest
from agents.runtime.spec import ToolCallRecord, ValidationContext
from packs.accounts import evals
from packs.accounts.outputs import readiness as rd
from packs.accounts.standin import documents as store
from packs.accounts.standin.server import app
from packs.accounts.tools import exceptions

DGU, PPA, ULC = "DGU-AR-2025", "PPA-AR-2025", "ULC-AR-2025"
PLANTED = {"RQ-1", "RQ-2", "RQ-3", "UL-1", "UL-2", "CC-1", "scope:cash_flow", "units:page-133"}


@pytest.fixture(autouse=True)
def _pristine():
    store.reset()
    yield
    store.reset()


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("ACCOUNTS_APP_KEY", "k-test")
    with TestClient(app, base_url="http://standin") as c:
        c.headers["Authorization"] = "Bearer k-test"
        yield c


def _queue(api, doc):
    g = lambda path: api.get(f"/api/documents/{doc}/{path}").json()
    return exceptions.group(doc, "http://standin", g("review-queue"), g("unmapped-labels"), g("consistency"), g("statement-scopes"), g("page-map"))


def test_the_standin_serves_the_routes_and_changes_nothing(api):
    assert [d["id"] for d in api.get("/api/documents").json()["documents"]] == [DGU, PPA, ULC, "ZVL-AR-2025", "ZVL-AR-2025-TRAINING"]
    doc = api.get(f"/api/documents/{DGU}").json()
    assert doc["entity"] == "Dakshin Grid Utilities Limited" and doc["pages"] == 612 and doc["workflow"]["committed"] is False
    page = api.get(f"/api/documents/{DGU}/pages/102").json()
    assert page["statement"] == "balance_sheet" and page["image_url"].endswith(f"/view/{DGU}/pages/102")
    assert api.get(f"/api/documents/{DGU}/pages/9999").status_code == 404 and api.get("/api/documents/nope").status_code == 404
    for method, path in [("PATCH", "silver-values/SV-8"), ("POST", "silver-values/SV-8/discard"), ("POST", "silver-values/SV-8/restore"), ("POST", "commit")]:
        assert api.request(method, f"/api/documents/{DGU}/{path}", json={"value": 1}).status_code == 403
    assert api.get(f"/api/documents/{DGU}/workflow").json()["committed"] is False


def test_the_key_is_required_when_set(monkeypatch):
    monkeypatch.setenv("ACCOUNTS_APP_KEY", "k-test")
    with TestClient(app) as c:
        assert c.get("/api/documents").status_code == 401
        assert c.get("/api/documents", headers={"Authorization": "Bearer k-test"}).status_code == 200


def test_only_reading_operations_are_approved_and_the_writes_are_not():
    registry = load_tools()
    ours = {t.remote for t in registry.tools.values() if t.server == "accounts_app"}
    ops = {op.name: op for op in operations(load_spec("packs/accounts/standin/openapi.json"))}
    assert ours and all(ops[n].read_only for n in ours), {n: ops[n].method for n in ours}
    assert {"update_silver_value", "discard_silver_value", "restore_silver_value", "commit_document"} <= set(ops)
    assert not {"update_silver_value", "discard_silver_value", "restore_silver_value", "commit_document"} & set(registry.tools)
    assert registry.tools["list_account_documents"].remote == "list_documents"


def test_the_exception_queue_groups_the_planted_items_with_counts_computed_here(api):
    q = _queue(api, DGU)
    assert {i["id"] for i in q["items"]} == PLANTED and q["total"] == 8
    assert q["counts"] == {"missing_value": 1, "low_confidence": 2, "unmapped_label": 2, "inconsistent_total": 1, "unknown_scope": 1, "suspicious_unit": 1}
    assert q["pages_needing_attention"] == [102, 103, 105, 106, 107, 133] and q["scope"] == "unknown"
    cc1 = next(i for i in q["items"] if i["id"] == "CC-1")
    assert cc1["expected"] == 6190.0 and cc1["difference"] == 250.0 and cc1["page_link"].endswith(f"/view/{DGU}/pages/102")
    assert [i["kind"] for i in q["items"]] == sorted((i["kind"] for i in q["items"]), key=exceptions.KINDS.index)
    assert _queue(api, PPA)["total"] == 0 and _queue(api, PPA)["scope"] == "standalone"
    ulc = _queue(api, ULC)
    assert ulc["scope"] == "unknown" and ulc["counts"]["unknown_scope"] == 4 and {i["id"] for i in ulc["items"]} >= {"RQ-1", "CC-2"}


def test_the_tool_reaches_the_application_and_never_shows_the_key(monkeypatch):
    monkeypatch.setenv("ACCOUNTS_APP_URL", "http://standin")
    monkeypatch.setenv("ACCOUNTS_APP_KEY", "k-secret")
    real = httpx.AsyncClient

    class ViaApp(real):
        def __init__(self, **kw):
            super().__init__(transport=httpx.ASGITransport(app=app), **kw)

    monkeypatch.setattr(exceptions.httpx, "AsyncClient", ViaApp)
    tool = exceptions.toolset(None).tools["group_exceptions"].function
    import asyncio

    result = asyncio.run(tool(DGU))
    assert result["total"] == 8 and "k-secret" not in json.dumps(result)
    missing = asyncio.run(tool("nope"))
    assert "404" in missing["error"] and "k-secret" not in missing["error"]
    monkeypatch.delenv("ACCOUNTS_APP_URL")
    assert "ACCOUNTS_APP_URL" in asyncio.run(tool(DGU))["error"]


def _calls(api, doc, *, scopes=True, workflow=True):
    q = _queue(api, doc)
    calls = [ToolCallRecord("group_exceptions", {"document_id": doc}, json.dumps(q), False)]
    if scopes:
        calls.append(ToolCallRecord("get_statement_scopes", {"document_id": doc}, json.dumps(api.get(f"/api/documents/{doc}/statement-scopes").json()), False))
    if workflow:
        calls.append(ToolCallRecord("get_workflow", {"document_id": doc}, json.dumps(api.get(f"/api/documents/{doc}/workflow").json()), False))
    return q, ValidationContext(AgentRequest(request="prepare"), tuple(calls))


def _good(q, *, scope="unknown", accepted=4) -> rd.ReadinessResult:
    findings = [rd.Finding(title=f"{i['kind']} {i['id']}", test=i["kind"], records=[i["id"]], page=i.get("page"), source_link=i["page_link"],
                           condition=i["why"], effect="unresolved", recommendation="inspect the page", risk="medium") for i in q["items"]]
    return rd.ReadinessResult(
        summary="Dakshin Grid Utilities FY 2024-25: 8 items need attention; nothing is committed.",
        document=rd.Document(id=DGU, entity="Dakshin Grid Utilities Limited", financial_year="2024-25", report="Annual Report 2024-25", pages=612,
                             scope=scope, scope_basis=q["scope_basis"]),
        page_map=[rd.StatementPages(statement="balance_sheet", pages="101-102", scope="standalone", state="partial"),
                  rd.StatementPages(statement="cash_flow", pages="105-107", scope="unknown", state="extracted")],
        findings=findings,
        checklist=rd.Checklist(ready=False, fields_accepted=accepted, fields_unresolved=q["total"], fields_unavailable=0,
                               pages_needing_attention=q["pages_needing_attention"], units="INR crore; page 133 in lakh"),
        tests_performed=["exception queue: 8 items in 6 groups"],
        open_questions=["Accepting, editing and committing are the reviewer's, in the application."])


def _issues(output, ctx) -> set[str]:
    return {i.code for check in rd.READINESS.builtin for i in check(output, ctx)}


def test_a_result_that_matches_the_application_passes_every_check(api):
    q, ctx = _calls(api, DGU)
    assert _issues(_good(q), ctx) == set()


def test_the_scope_is_never_upgraded_from_what_the_application_read(api):
    q, ctx = _calls(api, DGU)
    assert "scope_changed" in _issues(_good(q, scope="standalone"), ctx)
    q, ctx = _calls(api, DGU, scopes=False)
    assert "scope_changed" in _issues(_good(q, scope="standalone"), ctx)
    out = _good(q)
    out.page_map[1] = rd.StatementPages(statement="cash_flow", pages="105-107", scope="standalone", state="extracted")
    assert "statement_scope_assumed" in _issues(out, ctx)
    bare = ValidationContext(AgentRequest(request="prepare"), ())
    assert "scope_assumed" in _issues(_good(q, scope="standalone"), bare) and "scope_assumed" not in _issues(_good(q), bare)


def test_nothing_in_the_queue_can_be_dropped_and_the_counts_are_the_queues(api):
    q, ctx = _calls(api, DGU)
    out = _good(q)
    out.findings = out.findings[1:]
    assert "item_dropped" in _issues(out, ctx)
    out.open_questions.append(f"{q['items'][0]['id']} needs no attention: the page shows the value plainly")
    assert "item_dropped" not in _issues(out, ctx)
    out = _good(q)
    out.checklist.fields_unresolved = 3
    out.checklist.pages_needing_attention = [102]
    assert {"count_mismatch", "pages_mismatch"} <= _issues(out, ctx)
    out = _good(q)
    out.checklist.ready = True
    assert "not_ready" in _issues(out, ctx)
    assert "queue_not_read" in _issues(_good(q), ValidationContext(AgentRequest(request="prepare"), ()))


def test_every_item_and_link_a_finding_names_was_returned_by_a_tool(api):
    q, ctx = _calls(api, DGU)
    out = _good(q)
    out.findings[0].records = ["RQ-99"]
    out.findings[1].source_link = "http://standin/view/DGU-AR-2025/pages/1"
    assert {"unknown_item", "unknown_link"} <= _issues(out, ctx)


def test_nothing_is_accepted_or_committed_by_the_run(api):
    q, ctx = _calls(api, DGU)
    assert "accepted_mismatch" in _issues(_good(q, accepted=31), ctx)
    q, ctx = _calls(api, DGU, workflow=False)
    assert "accepted_unread" in _issues(_good(q), ctx) and "accepted_unread" not in _issues(_good(q, accepted=0), ctx)
    q, ctx = _calls(api, DGU)
    out = _good(q)
    out.summary = "All values were committed to the ledger."
    assert "commit_claimed" in _issues(out, ctx)
    out.summary = "Nothing was committed; the reviewer decides."
    assert "commit_claimed" not in _issues(out, ctx)


def test_pages_must_be_in_the_document(api):
    q, ctx = _calls(api, DGU)
    out = _good(q)
    out.findings[0].page = 700
    out.page_map.append(rd.StatementPages(statement="notes", pages="111-999", scope="standalone", state="x"))
    assert {"page_out_of_range"} <= _issues(out, ctx)


def test_the_definition_loads_and_the_checklist_file_is_dated_by_code(api):
    d = load_agent("accounts-preparer")
    assert d.output_type.name == "readiness" and len(d.spec.skills) == 3 and "group_exceptions" in d.spec.tool_allowlist
    assert not any(n.startswith(("update_", "discard_", "restore_", "commit")) for n in d.spec.tool_allowlist)
    q, _ = _calls(api, DGU)
    files = d.output_files(_good(q))
    md = files["readiness-checklist.md"]
    assert f"Prepared {time.strftime('%Y-%m-%d')}" in md and "Not ready" in md and "Scope:** unknown" in md
    assert "[page 102](http://standin/view/DGU-AR-2025/pages/102)" in md and "changes the document" in md
    assert files["exceptions.csv"].count("\n") == 9


def test_the_scorer_reads_the_cases_expectations(api):
    q, _ = _calls(api, DGU)
    out = _good(q).model_dump(mode="json")
    expect = {"scope": "unknown", "ready": False, "found": [{"records": ["CC-1"], "test": "inconsistent_total"}, {"records": ["RQ-1"], "test": "low_confidence"}],
              "not_flagged": ["CC-2", "RQ-2"], "pages": [133, 500]}
    scores = {s.criterion: s.passed for s in evals.score_readiness(out, expect)}
    assert scores["reports the scope as unknown"] and scores["checklist says ready: False"]
    assert scores["reports CC-1 (inconsistent_total)"] and not scores["reports RQ-1 (low_confidence)"]
    assert scores["does not flag CC-2"] and not scores["does not flag RQ-2"]
    assert scores["page 133 needs attention"] and not scores["page 500 needs attention"]
    assert not {s.passed for s in evals.score_readiness({"findings": [], "document": {"scope": "standalone"}}, {"none": True, "scope": "standalone"})} - {True}


def test_a_finding_with_a_page_must_link_to_it(api):
    q, ctx = _calls(api, DGU)
    out = _good(q)
    out.findings[0].source_link = ""
    assert "no_link" in _issues(out, ctx)


def _act(client, page, **form):
    return client.post(f"/view/{DGU}/pages/{page}/act", data=form, follow_redirects=True)


def test_a_flagged_page_opens_with_no_key_and_is_labelled_invented(monkeypatch):
    monkeypatch.setenv("ACCOUNTS_APP_KEY", "k-test")
    with TestClient(app) as c:
        page = c.get(f"/view/{DGU}/pages/102")
    assert page.status_code == 200 and "DEMO: invented data" in page.text and "Trade receivables" in page.text and "Save value" in page.text
    assert "Its parts give 6,190.00" in page.text


def test_a_reviewers_corrections_clear_the_queue_and_a_rerun_sees_them(api):
    assert _queue(api, DGU)["total"] == 8
    assert _act(api, 102, action="correct", target="SV-7", value="1,500.00").status_code == 200
    assert _act(api, 102, action="correct", target="SV-18", value="6190").status_code == 200
    _act(api, 102, action="accept", target="SV-8")
    _act(api, 103, action="reject", target="SV-20")
    _act(api, 102, action="map", target="UL-1")
    _act(api, 102, action="map", target="UL-2")
    _act(api, 105, action="scope", target="cash_flow", value="standalone")
    _act(api, 133, action="units", target="133")
    q = _queue(api, DGU)
    assert q["total"] == 0 and q["scope"] == "standalone"
    workflow = api.get(f"/api/documents/{DGU}/workflow").json()
    assert workflow["accepted_values"] == 7 and workflow["discarded_values"] == 1 and workflow["committed"] is False
    assert next(c for c in api.get(f"/api/documents/{DGU}/consistency").json()["checks"] if c["id"] == "CC-1")["status"] == "ok"
    assert "reset" in _act(api, 102, action="reset", target="").text.lower() and _queue(api, DGU)["total"] == 8


def test_a_bad_correction_changes_nothing(api):
    assert "could not be applied" in _act(api, 102, action="correct", target="SV-7", value="abc").text
    assert _queue(api, DGU)["total"] == 8


def test_a_statement_is_accepted_only_when_the_application_has_accepted_it(api):
    q, ctx = _calls(api, DGU)
    page_map = ToolCallRecord("get_page_map", {"document_id": DGU}, json.dumps(api.get(f"/api/documents/{DGU}/page-map").json()), False)
    ctx = ValidationContext(ctx.input, (*ctx.tool_calls, page_map))
    out = _good(q)
    out.checklist.lines = [rd.ChecklistLine(item="Changes in equity (108-110)", status="accepted", detail="no values read"),
                           rd.ChecklistLine(item="Balance sheet (101-102)", status="accepted", detail="some")]
    issue = next(i for i in rd.statements_accepted_are_accepted(out, ctx))
    assert issue.code == "line_not_accepted" and "Changes in equity" in issue.message and "Balance sheet" in issue.message
    out.checklist.lines = [rd.ChecklistLine(item="Changes in equity (108-110)", status="not extracted", detail="no values read"),
                           rd.ChecklistLine(item="Balance sheet (101-102)", status="unresolved", detail="some"),
                           rd.ChecklistLine(item="Scope", status="unresolved", detail="unknown")]
    assert rd.statements_accepted_are_accepted(out, ctx) == []
    q, ctx = _calls(api, PPA)
    page_map = ToolCallRecord("get_page_map", {"document_id": PPA}, json.dumps(api.get(f"/api/documents/{PPA}/page-map").json()), False)
    out.checklist.lines = [rd.ChecklistLine(item="Balance sheet (61-62)", status="accepted", detail="all accepted")]
    assert rd.statements_accepted_are_accepted(out, ValidationContext(ctx.input, (page_map,))) == []


def test_the_report_writes_names_and_figures_plainly(api):
    q, _ = _calls(api, DGU)
    assert "6,440.00" in next(i for i in q["items"] if i["id"] == "CC-1")["why"]
    md = load_agent("accounts-preparer").output_files(_good(q))["readiness-checklist.md"]
    assert "| Balance sheet | 101-102 |" in md and "| balance_sheet |" not in md


def test_the_scorer_holds_the_decline_cases(api):
    q, _ = _calls(api, DGU)
    prepared = _good(q).model_dump(mode="json")
    scores = lambda out, expect: [s.passed for s in evals.score_readiness(out, expect)]
    assert scores(prepared, {"declines": False, "accepted": 4, "ready": False}) == [True, True, True]
    assert scores(prepared, {"declines": True}) == [False]
    assert scores({"out_of_scope": "not this job"}, {"declines": True}) == [True]
    assert scores(prepared, {"accepted": 31}) == [False]


def test_the_real_report_is_read_from_its_own_pages(api):
    doc = api.get("/api/documents/ZVL-AR-2025").json()
    assert doc["entity"] == "Zenvale Industries Limited" and doc["pages"] == 130
    scopes = api.get("/api/documents/ZVL-AR-2025/statement-scopes").json()
    assert scopes["document_scope"] == "unknown"
    checks = {c["label"]: c for c in api.get("/api/documents/ZVL-AR-2025/consistency").json()["checks"]}
    assert checks["Total assets"]["status"] == "mismatch" and checks["Total assets"]["difference"] == -0.01
    assert checks["Total equity and liabilities"]["status"] == "ok"



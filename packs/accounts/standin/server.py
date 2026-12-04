from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from packs.accounts.standin import documents as store
from packs.accounts.standin.documents import DOCUMENTS

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parents[2] / ".env")
PORT = int(os.environ.get("ACCOUNTS_STANDIN_PORT", "8200"))
PAGES_DIR = Path(__file__).with_name("pages")
HOST = os.environ.get("ACCOUNTS_STANDIN_HOST", "127.0.0.1")


def _authorised(request: Request) -> bool:
    key = os.environ.get("ACCOUNTS_APP_KEY", "").strip()
    return not key or request.headers.get("authorization", "") == f"Bearer {key}"


def _doc(request: Request) -> dict[str, Any] | None:
    return DOCUMENTS.get(request.path_params["document_id"])


def _page_url(request: Request, doc_id: str, page: int) -> str:
    base = os.environ.get("ACCOUNTS_APP_PUBLIC_URL", "").strip().rstrip("/") or str(request.base_url).rstrip("/")
    return f"{base}/view/{doc_id}/pages/{page}"


def _page_of(doc: dict[str, Any], page: int) -> dict[str, Any]:
    for s in doc["statements"]:
        for p in s["pages"]:
            if p["page"] == page:
                return {**p, "classification": s["statement"], "statement": s["statement"], "scope": s["scope"]}
    for o in doc["other_pages"]:
        first, last = (int(x) for x in o["pages"].split("-"))
        if first <= page <= last:
            return {"page": page, "classification": o["classification"], "statement": None, "scope": None, "units": o["units"],
                    "extraction": o["extraction"]}
    return {"page": page, "classification": "unclassified", "statement": None, "scope": None, "units": None, "extraction": "none"}


def _workflow(doc: dict[str, Any]) -> dict[str, Any]:
    statuses = [v["status"] for v in doc["values"]]
    return {"document_id": doc["id"], "state": "in_review", "committed": False, "committed_at": None,
            "accepted_values": statuses.count("accepted"), "pending_values": statuses.count("pending"),
            "discarded_values": statuses.count("discarded"), "review_queue": len(doc["review_queue"]),
            "unmapped_labels": len(doc["unmapped_labels"])}


def guarded(handler):
    async def wrapped(request: Request):
        if not _authorised(request):
            return JSONResponse({"error": "missing or invalid key"}, status_code=401)
        if "document_id" in request.path_params and _doc(request) is None:
            return JSONResponse({"error": f"no document {request.path_params['document_id']!r}"}, status_code=404)
        return await handler(request)
    return wrapped


@guarded
async def list_documents(request: Request):
    return JSONResponse({"documents": [{k: d[k] for k in ("id", "entity", "financial_year", "report", "pages")} for d in DOCUMENTS.values()]})


@guarded
async def get_document(request: Request):
    d = _doc(request)
    return JSONResponse({**{k: d[k] for k in ("id", "entity", "financial_year", "report", "pages", "ingestion")}, "workflow": _workflow(d)})


@guarded
async def get_page_map(request: Request):
    d = _doc(request)
    statements = []
    for s in d["statements"]:
        values = [v for v in d["values"] if v["statement"] == s["statement"]]
        statements.append({"statement": s["statement"], "pages_range": f"{s['first_page']}-{s['last_page']}", "scope": s["scope"],
                           "values_read": sum(1 for v in values if v["value"] is not None),
                           "values_accepted": sum(1 for v in values if v["value"] is not None and v["status"] == "accepted"),
                           "values_missing": sum(1 for v in values if v["value"] is None),
                           "values_low_confidence": sum(1 for v in values if v["value"] is not None and v["confidence"] < d["scopes"]["confidence_threshold"]),
                           "pages": s["pages"]})
    return JSONResponse({"document_id": d["id"], "pages": d["pages"], "statements": statements, "other_pages": d["other_pages"]})


@guarded
async def get_page(request: Request):
    d, page = _doc(request), int(request.path_params["page"])
    if not 1 <= page <= d["pages"]:
        return JSONResponse({"error": f"the document has pages 1-{d['pages']}"}, status_code=404)
    info = _page_of(d, page)
    return JSONResponse({**info, "document_id": d["id"], "values": [v for v in d["values"] if v["page"] == page],
                         "image_url": _page_url(request, d["id"], page)})


@guarded
async def get_page_image(request: Request):
    d, page = _doc(request), int(request.path_params["page"])
    if not 1 <= page <= d["pages"]:
        return JSONResponse({"error": f"the document has pages 1-{d['pages']}"}, status_code=404)
    return JSONResponse({"document_id": d["id"], "page": page, "image_url": _page_url(request, d["id"], page)})


@guarded
async def get_review_queue(request: Request):
    d = _doc(request)
    return JSONResponse({"document_id": d["id"], "confidence_threshold": d["scopes"]["confidence_threshold"],
                         "items": d["review_queue"], "count": len(d["review_queue"])})


@guarded
async def get_unmapped_labels(request: Request):
    d = _doc(request)
    return JSONResponse({"document_id": d["id"], "items": d["unmapped_labels"], "count": len(d["unmapped_labels"])})


@guarded
async def get_consistency(request: Request):
    d = _doc(request)
    return JSONResponse({"document_id": d["id"], "checks": d["consistency"],
                         "mismatches": sum(1 for c in d["consistency"] if c["status"] == "mismatch")})


@guarded
async def get_statement_scopes(request: Request):
    d = _doc(request)
    return JSONResponse({"document_id": d["id"], **d["scopes"]})


@guarded
async def list_silver_values(request: Request):
    d, q = _doc(request), request.query_params
    values = d["values"]
    if q.get("statement"):
        values = [v for v in values if v["statement"] == q["statement"]]
    if q.get("page"):
        values = [v for v in values if str(v["page"]) == q["page"]]
    if q.get("status"):
        values = [v for v in values if v["status"] == q["status"]]
    return JSONResponse({"document_id": d["id"], "values": values, "count": len(values)})


@guarded
async def get_workflow(request: Request):
    return JSONResponse(_workflow(_doc(request)))


@guarded
async def refused(request: Request):
    return JSONResponse({"error": "not through the API: the reviewer does this on the application's own pages"}, status_code=403)


async def health(request: Request):
    return JSONResponse({"status": "ok", "documents": len(DOCUMENTS)})


async def openapi(request: Request):
    return Response((HERE / "openapi.json").read_text(encoding="utf-8"), media_type="application/json")


STYLE = """
body{margin:0;background:#e9ebef;color:#1c2330;font:15px/1.5 Georgia,'Times New Roman',serif}
.bar{background:#1c2330;color:#fff;padding:10px 24px;font:13px/1.4 system-ui,sans-serif;display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap}
.bar a{color:#c9d4ff}.tag{background:#c2410c;border-radius:4px;padding:1px 8px;font-weight:600}
.sheet{background:#fff;max-width:820px;margin:24px auto;padding:40px 48px;box-shadow:0 1px 6px rgba(0,0,0,.2)}
h1{font-size:20px;margin:0;text-align:center}h2{font-size:15px;margin:4px 0 20px;text-align:center;font-weight:400}
table{width:100%;border-collapse:collapse;margin-top:12px}th,td{padding:7px 8px;border-bottom:1px solid #dfe2e8;text-align:left;vertical-align:top}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}tr.flag{background:#fff3cd}.why{font:12.5px system-ui,sans-serif;color:#8a4b00}
.note{background:#fff3cd;border-left:4px solid #d97706;padding:10px 14px;margin:14px 0;font:13.5px system-ui,sans-serif}
.done{background:#dcfce7;border-left:4px solid #16a34a;padding:10px 14px;margin:14px 0;font:13.5px system-ui,sans-serif}
form{display:inline-flex;gap:6px;align-items:center;margin:4px 6px 0 0;font:13px system-ui,sans-serif}input,select{font:13px system-ui,sans-serif;padding:3px 6px;width:110px}
button{font:13px system-ui,sans-serif;padding:3px 10px;cursor:pointer;border:1px solid #6b7280;border-radius:4px;background:#f3f4f6}button.go{background:#4338ca;color:#fff;border-color:#4338ca}
.split{display:flex;gap:16px;max-width:1500px;margin:14px auto;padding:0 16px;align-items:flex-start}.split .pic{flex:1 1 50%;position:sticky;top:8px}
.split .pic img{width:100%;display:block;border:1px solid #c5cad3;background:#fff}.split .sheet{flex:1 1 50%;max-width:none;margin:0;padding:22px 26px;min-width:0}
@media(max-width:900px){.split{display:block}.split .pic{position:static;margin-bottom:12px}}
.foot{text-align:center;color:#6b7280;font:12.5px system-ui,sans-serif;margin-top:28px}
"""
e = html.escape


def _figure(value: float | None) -> str:
    return "not read" if value is None else f"{value:,.2f}"


def _action(page: int, action: str, target: str, label: str, *, field: str = "", go: bool = False) -> str:
    return (f'<form method="post" action="{page}/act"><input type="hidden" name="action" value="{e(action)}">'
            f'<input type="hidden" name="target" value="{e(target)}">{field}<button class="{"go" if go else ""}">{e(label)}</button></form>')


def _value_row(doc: dict[str, Any], v: dict[str, Any], page: int) -> str:
    queued = next((q for q in doc["review_queue"] if q["value_id"] == v["id"]), None)
    unmapped = next((u for u in doc["unmapped_labels"] if u["id"] == v["id"]), None)
    mismatch = next((c for c in doc["consistency"] if c["status"] == "mismatch" and c["label"] == v["label"] and c["statement"] == v["statement"]), None)
    why, actions = "", ""
    edit = f'<input name="value" placeholder="corrected value" value="{"" if v["value"] is None else v["value"]}">'
    if queued:
        why = "Could not be read" if queued["reason"] == "missing" else f"Read with confidence {v['confidence']:.2f}"
    elif mismatch:
        why = f"Its parts give {mismatch['expected']:,.2f}; difference {mismatch['difference']:,.2f}"
    if queued or mismatch:
        actions = _action(page, "correct", v["id"], "Save value", field=edit, go=True)
        if v["value"] is not None:
            actions += _action(page, "accept", v["id"], "Accept as read")
        actions += _action(page, "reject", v["id"], "Reject")
    elif unmapped:
        why = "Label not mapped" + (f"; suggested: {unmapped['suggested_mapping']}" if unmapped.get("suggested_mapping") else "")
        actions = _action(page, "map", v["id"], "Accept the mapping", go=True) + _action(page, "reject", v["id"], "Reject")
    flagged = queued or mismatch or unmapped
    detail = f'<div class="why">{e(why)}</div>{actions}' if flagged else ""
    return (f'<tr class="{"flag" if flagged else ""}"><td>{e(v["label"])}{detail}</td>'
            f'<td class="n">{_figure(v["value"])}</td></tr>')


def _page_html(doc: dict[str, Any], page: int, done: str = "") -> str:
    info = _page_of(doc, page)
    values = [v for v in doc["values"] if v["page"] == page]
    statement = next((s for s in doc["statements"] if s["statement"] == info["statement"]), None)
    title = (info["classification"] or "").replace("_", " ").capitalize()
    picture = _picture(doc["id"], page).is_file()
    notes = []
    if statement and statement["scope"] == "unknown":
        choose = '<select name="value"><option>standalone</option><option>consolidated</option></select>'
        notes.append(f'<div class="note">Scope not read: {e(statement["basis"])}.<br>' + _action(page, "scope", statement["statement"], "Set the scope", field=choose, go=True) + "</div>")
    if statement:
        usual = store.usual_units(statement)
        if info.get("units") and info["units"] != usual:
            notes.append(f'<div class="note">This page is in {e(info["units"])}; the rest of the statement is in {e(usual)}.<br>'
                         + _action(page, "units", str(page), f"Confirm {usual}", go=True) + "</div>")
    rows = "".join(_value_row(doc, v, page) for v in values)
    body = (f'<table><tr><th>Particulars</th><th class="n">{e(info.get("units") or "")}</th></tr>{rows}</table>' if values
            else '<p style="text-align:center;color:#6b7280">No values were extracted from this page.</p>')
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(doc["entity"])}, page {page}</title><style>{STYLE}</style></head><body>
<div class="bar"><span><span class="tag">{"Training copy: errors planted" if doc["id"].endswith("-TRAINING") else "Real filing" if picture else "DEMO: invented data"}</span> &nbsp;Accounts application</span>
<span><a href="{page - 1}">Previous page</a> &nbsp; Page {page} of {doc["pages"]} &nbsp; <a href="{page + 1}">Next page</a></span></div>
<div class="{"split" if picture else ""}">{f'<div class="pic"><img src="{page}/image" alt="Page {page} of the report"></div>' if picture else ""}
<div class="sheet"><h1>{e(doc["entity"])}</h1><h2>{e(doc["report"])}: {e(title)}{f' ({e(info["scope"])})' if info.get("scope") else ""}</h2>
{f'<div class="done">{e(done)} Prepare the document again in the Studio to see the queue change.</div>' if done else ""}
{"".join(notes)}{body}<div class="foot">Page {page}<br><br>{_action(page, "reset", "", "Reset the demo")}</div></div></div></body></html>"""


def _picture(doc_id: str, page: int) -> Path:
    """The picture of a page; the training copy shows the real report's pages."""
    return PAGES_DIR / doc_id.removesuffix("-TRAINING") / f"{page}.jpg"


async def view_picture(request: Request):
    d, page = _doc(request), int(request.path_params["page"])
    path = _picture(d["id"] if d else "", page)
    return FileResponse(path, media_type="image/jpeg") if d and path.is_file() else HTMLResponse("<p>No picture of this page.</p>", status_code=404)


async def view_page(request: Request):
    d, page = _doc(request), int(request.path_params["page"])
    if d is None or not 1 <= page <= d["pages"]:
        return HTMLResponse("<p>No such page.</p>", status_code=404)
    return HTMLResponse(_page_html(d, page, request.query_params.get("done", "")))


async def act_on_page(request: Request):
    d, page = _doc(request), int(request.path_params["page"])
    if d is None:
        return HTMLResponse("<p>No such document.</p>", status_code=404)
    form = {k: v[0] for k, v in parse_qs((await request.body()).decode("utf-8")).items()}
    action, target, value = form.get("action", ""), form.get("target", ""), form.get("value", "")
    done = ""
    try:
        if action == "correct":
            store.correct_value(d, target, float(value.replace(",", "")))
            done = "Value saved."
        elif action == "accept":
            store.accept_value(d, target)
            done = "Value accepted."
        elif action == "reject":
            store.reject_value(d, target)
            done = "Value rejected."
        elif action == "map":
            store.map_label(d, target)
            done = "Mapping accepted."
        elif action == "scope":
            store.set_scope(d, target, value)
            done = f"Scope set to {value}."
        elif action == "units":
            store.confirm_units(d, int(target))
            done = "Units confirmed."
        elif action == "reset":
            store.reset()
            done = "The demo was reset."
    except (ValueError, KeyError, StopIteration):
        done = "That could not be applied."
    return RedirectResponse(f"/view/{d['id']}/pages/{page}?done={quote(done)}", status_code=303)


D = "/api/documents/{document_id}"
app = Starlette(routes=[
    Route("/healthz", health), Route("/openapi.json", openapi),
    Route("/view/{document_id}/pages/{page:int}", view_page), Route("/view/{document_id}/pages/{page:int}/image", view_picture), Route("/view/{document_id}/pages/{page:int}/act", act_on_page, methods=["POST"]),
    Route("/api/documents", list_documents), Route(D, get_document), Route(f"{D}/page-map", get_page_map),
    Route(D + "/pages/{page:int}", get_page), Route(D + "/pages/{page:int}/image", get_page_image),
    Route(f"{D}/review-queue", get_review_queue), Route(f"{D}/unmapped-labels", get_unmapped_labels),
    Route(f"{D}/consistency", get_consistency), Route(f"{D}/statement-scopes", get_statement_scopes),
    Route(f"{D}/silver-values", list_silver_values), Route(f"{D}/workflow", get_workflow),
    Route(D + "/silver-values/{value_id}", refused, methods=["PATCH"]),
    Route(D + "/silver-values/{value_id}/discard", refused, methods=["POST"]),
    Route(D + "/silver-values/{value_id}/restore", refused, methods=["POST"]),
    Route(f"{D}/commit", refused, methods=["POST"]),
])

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")

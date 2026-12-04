from __future__ import annotations

import os
from collections import Counter
from typing import Any

import httpx
from pydantic_ai.toolsets import FunctionToolset

URL_ENV, KEY_ENV, PUBLIC_ENV = "ACCOUNTS_APP_URL", "ACCOUNTS_APP_KEY", "ACCOUNTS_APP_PUBLIC_URL"
KINDS = ("missing_value", "low_confidence", "unmapped_label", "inconsistent_total", "unknown_scope", "suspicious_unit")
TIMEOUT = 30.0


def _settings() -> tuple[str, dict[str, str]]:
    base = os.environ.get(URL_ENV, "").strip().rstrip("/")
    key = os.environ.get(KEY_ENV, "").strip()
    return base, ({"Authorization": f"Bearer {key}"} if key else {})


async def _get(client: httpx.AsyncClient, base: str, path: str) -> Any:
    r = await client.get(base + path)
    if r.status_code >= 400:
        raise LookupError(f"the application answered {r.status_code} for {path}")
    return r.json()


def _page_link(base: str, document_id: str, page: int | None) -> str:
    return f"{base}/view/{document_id}/pages/{page}" if page else ""


def _figure(value: Any) -> str:
    """A figure as a report writes it: 6,440.00."""
    return f"{value:,.2f}" if isinstance(value, (int, float)) else str(value)


def group(document_id: str, base: str, queue: dict, unmapped: dict, consistency: dict, scopes: dict, page_map: dict) -> dict[str, Any]:
    """The queue from the application's pieces. Pure: tested on its own."""
    items: list[dict[str, Any]] = []
    for it in queue.get("items") or []:
        kind = "missing_value" if it.get("reason") == "missing" else "low_confidence"
        value = it.get("value")
        why = (f"no value could be read for '{it.get('label')}'" if kind == "missing_value"
               else f"'{it.get('label')}' read as {_figure(value)} with confidence {it.get('confidence')}")
        items.append({"id": it["id"], "kind": kind, "page": it.get("page"), "statement": it.get("statement"), "label": it.get("label"),
                      "value": value, "units": it.get("units"), "confidence": it.get("confidence"), "why": why,
                      "page_link": _page_link(base, document_id, it.get("page"))})
    for it in unmapped.get("items") or []:
        items.append({"id": it["id"], "kind": "unmapped_label", "page": it.get("page"), "statement": it.get("statement"),
                      "label": it.get("label"), "value": it.get("value"), "units": it.get("units"), "confidence": None,
                      "why": f"'{it.get('label')}' is not mapped to a line item" + (f" (suggested: {it['suggested_mapping']})" if it.get("suggested_mapping") else ""),
                      "page_link": _page_link(base, document_id, it.get("page"))})
    for c in consistency.get("checks") or []:
        if c.get("status") != "mismatch":
            continue
        pages = [p for p in (c.get("pages") or []) if isinstance(p, int)]
        items.append({"id": c["id"], "kind": "inconsistent_total", "page": pages[0] if pages else None, "pages": pages,
                      "statement": c.get("statement"), "label": c.get("label"), "value": c.get("actual"), "units": c.get("units"),
                      "confidence": None, "expected": c.get("expected"), "difference": c.get("difference"),
                      "why": f"'{c.get('label')}' is {_figure(c.get('actual'))} but its parts give {_figure(c.get('expected'))} (difference {_figure(c.get('difference'))})",
                      "page_link": _page_link(base, document_id, pages[0] if pages else None)})
    for s in scopes.get("statements") or []:
        if s.get("scope") == "unknown":
            pages = [p for p in (s.get("pages") or []) if isinstance(p, int)]
            items.append({"id": f"scope:{s.get('statement')}", "kind": "unknown_scope", "page": pages[0] if pages else None,
                          "pages": pages, "statement": s.get("statement"), "label": None, "value": None, "units": None,
                          "confidence": s.get("confidence"), "why": s.get("basis") or "the scope could not be read from the pages",
                          "page_link": _page_link(base, document_id, pages[0] if pages else None)})
    for s in page_map.get("statements") or []:
        pages = [p for p in (s.get("pages") or []) if isinstance(p, dict)]
        units = Counter(str(p.get("units") or "") for p in pages if p.get("units"))
        usual = units.most_common(1)[0][0] if units else ""
        for p in pages:
            if p.get("units") and str(p["units"]) != usual:
                items.append({"id": f"units:page-{p['page']}", "kind": "suspicious_unit", "page": p["page"], "statement": s.get("statement"),
                              "label": None, "value": None, "units": p["units"], "confidence": None,
                              "why": f"page {p['page']} is in {p['units']} while the rest of the {s.get('statement')} is in {usual}",
                              "page_link": _page_link(base, document_id, p["page"])})
    items.sort(key=lambda i: (KINDS.index(i["kind"]), i.get("page") or 0, i["id"]))
    counts = {k: sum(1 for i in items if i["kind"] == k) for k in KINDS}
    return {"document_id": document_id, "items": items, "counts": counts, "total": len(items),
            "pages_needing_attention": sorted({p for i in items for p in (i.get("pages") or [i.get("page")]) if p}),
            "scope": scopes.get("document_scope") or "unknown", "scope_basis": scopes.get("basis") or "",
            "statement_scopes": [{"statement": s.get("statement"), "scope": s.get("scope"), "pages": s.get("pages")} for s in scopes.get("statements") or []]}


def toolset(ctx) -> FunctionToolset[Any]:
    tools: FunctionToolset[Any] = FunctionToolset(id="accounts_exceptions")

    @tools.tool_plain
    async def group_exceptions(document_id: str) -> dict[str, Any]:
        """Everything in a document that needs the reviewer's attention, in six groups (missing values, low-confidence
        values, unmapped labels, inconsistent totals, statements of unknown scope, pages with suspicious units), each
        item with its id, page, value as extracted, why, and the link to the page's image; plus the counts per group,
        the pages needing attention and the document's scope as the application read it. Counts are computed here,
        not estimated."""
        base, headers = _settings()
        if not base:
            return {"error": f"the accounts application's address is not set ({URL_ENV})"}
        doc = f"/api/documents/{document_id}"
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT, headers=headers) as client:
                queue = await _get(client, base, f"{doc}/review-queue")
                unmapped = await _get(client, base, f"{doc}/unmapped-labels")
                consistency = await _get(client, base, f"{doc}/consistency")
                scopes = await _get(client, base, f"{doc}/statement-scopes")
                page_map = await _get(client, base, f"{doc}/page-map")
        except LookupError as e:
            return {"error": str(e)}
        except httpx.HTTPError as e:
            return {"error": f"the accounts application is unreachable ({type(e).__name__})"}
        public = os.environ.get(PUBLIC_ENV, "").strip().rstrip("/") or base
        return group(document_id, public, queue, unmapped, consistency, scopes, page_map)

    return tools

from __future__ import annotations

import copy
import json
from pathlib import Path
from collections import Counter
from typing import Any

CONFIDENCE_THRESHOLD = 0.60
CRORE, LAKH, THOUSAND = "INR crore", "INR lakh", "INR thousand"


def _pages(first: int, last: int, units: str, state: str = "extracted", overrides: dict[int, dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    out = []
    for p in range(first, last + 1):
        page = {"page": p, "units": units, "extraction": state}
        page.update((overrides or {}).get(p, {}))
        out.append(page)
    return out


def _statement(name: str, first: int, last: int, scope: str, basis: str, confidence: float, units: str, **kw) -> dict[str, Any]:
    return {"statement": name, "first_page": first, "last_page": last, "scope": scope, "basis": basis, "confidence": confidence,
            "pages": _pages(first, last, units, **kw)}


def _value(vid: str, page: int, statement: str, label: str, value: float | None, confidence: float, status: str = "pending",
           units: str = CRORE, mapped: bool = True) -> dict[str, Any]:
    return {"id": vid, "page": page, "statement": statement, "label": label, "value": value, "units": units,
            "confidence": confidence, "status": status, "mapped": mapped}


def _other(classification: str, first: int, last: int, extraction: str = "none", units: str | None = None) -> dict[str, Any]:
    return {"classification": classification, "pages": f"{first}-{last}", "count": last - first + 1, "extraction": extraction, "units": units}


DGU_STATEMENTS = [
    _statement("balance_sheet", 101, 102, "standalone", "heading 'Standalone Financial Statements' read on page 101", 0.97, CRORE,
               overrides={102: {"extraction": "partial", "note": "one value not read, one below the confidence threshold"}}),
    _statement("profit_and_loss", 103, 104, "standalone", "heading 'Standalone Financial Statements' read on page 103", 0.96, CRORE,
               overrides={103: {"extraction": "partial", "note": "one value below the confidence threshold"}}),
    _statement("cash_flow", 105, 107, "unknown", "no scope heading could be read on pages 105-107 (header area not captured)", 0.32, CRORE),
    _statement("changes_in_equity", 108, 110, "standalone", "heading read on page 108", 0.94, CRORE),
    _statement("notes", 111, 180, "standalone", "heading 'Notes to the Standalone Financial Statements' read on page 111", 0.93, CRORE,
               overrides={133: {"units": LAKH, "note": "note 12 (related party transactions) states its figures in lakh"}}),
    _statement("consolidated_balance_sheet", 185, 186, "consolidated", "heading 'Consolidated Financial Statements' read on page 185", 0.97, CRORE),
    _statement("consolidated_profit_and_loss", 187, 188, "consolidated", "heading read on page 187", 0.96, CRORE),
    _statement("consolidated_cash_flow", 189, 191, "consolidated", "heading read on page 189", 0.95, CRORE),
    _statement("consolidated_notes", 192, 270, "consolidated", "heading read on page 192", 0.92, CRORE),
]

DGU_OTHER = [
    _other("front_matter", 1, 8), _other("directors_report", 9, 60, "text"), _other("auditors_report", 61, 100, "text"),
    _other("consolidated_auditors_report", 181, 184, "text"), _other("subsidiary_accounts", 271, 520, "extracted", THOUSAND),
    _other("annexures", 521, 539, "text"), _other("unclassified", 540, 612),
]

DGU_VALUES = [
    _value("SV-1", 101, "balance_sheet", "Property, plant and equipment", 18420.30, 0.96, "accepted"),
    _value("SV-2", 101, "balance_sheet", "Capital work-in-progress", 2110.00, 0.95),
    _value("SV-3", 101, "balance_sheet", "Intangible assets", 310.25, 0.93),
    _value("SV-4", 101, "balance_sheet", "Non-current investments", 1205.00, 0.94),
    _value("SV-5", 101, "balance_sheet", "Total non-current assets", 22045.55, 0.95),
    _value("SV-6", 102, "balance_sheet", "Inventories", 1980.15, 0.92),
    _value("SV-7", 102, "balance_sheet", "Trade receivables", None, 0.0),
    _value("SV-8", 102, "balance_sheet", "Cash and cash equivalents", 1842.60, 0.41),
    _value("SV-9", 102, "balance_sheet", "Other current assets", 1130.90, 0.90),
    _value("UL-1", 102, "balance_sheet", "Regulatory deferral account debit balances", 412.75, 0.89, mapped=False),
    _value("SV-10", 102, "balance_sheet", "Equity share capital", 5000.00, 0.99, "accepted"),
    _value("SV-11", 102, "balance_sheet", "Other equity", 9312.45, 0.97, "accepted"),
    _value("SV-12", 102, "balance_sheet", "Total equity", 14312.45, 0.97),
    _value("SV-13", 102, "balance_sheet", "Non-current borrowings", 6420.00, 0.95),
    _value("UL-2", 102, "balance_sheet", "Deferred government grants", 1015.80, 0.91, mapped=False),
    _value("SV-14", 102, "balance_sheet", "Current borrowings", 2150.00, 0.94),
    _value("SV-15", 102, "balance_sheet", "Trade payables", 2890.50, 0.93),
    _value("SV-16", 102, "balance_sheet", "Other current financial liabilities", 640.25, 0.90),
    _value("SV-17", 102, "balance_sheet", "Provisions", 509.25, 0.92),
    _value("SV-18", 102, "balance_sheet", "Total current liabilities", 6440.00, 0.94),
    _value("SV-19", 103, "profit_and_loss", "Revenue from operations", 14205.60, 0.98, "accepted"),
    _value("SV-20", 103, "profit_and_loss", "Other income", 96.40, 0.58),
    _value("SV-21", 103, "profit_and_loss", "Total income", 14302.00, 0.96),
    _value("SV-22", 104, "profit_and_loss", "Cost of power purchased", 8120.30, 0.95),
    _value("SV-23", 104, "profit_and_loss", "Employee benefits expense", 1455.20, 0.94),
    _value("SV-24", 104, "profit_and_loss", "Finance costs", 612.00, 0.93),
    _value("SV-25", 104, "profit_and_loss", "Depreciation and amortisation", 1018.45, 0.94),
    _value("SV-26", 104, "profit_and_loss", "Other expenses", 1290.05, 0.92),
    _value("SV-27", 104, "profit_and_loss", "Total expenses", 12496.00, 0.95),
    _value("SV-28", 104, "profit_and_loss", "Profit before tax", 1806.00, 0.96),
    _value("SV-29", 104, "profit_and_loss", "Tax expense", 455.10, 0.93),
    _value("SV-30", 104, "profit_and_loss", "Profit for the year", 1350.90, 0.96),
    _value("SV-31", 107, "cash_flow", "Cash and cash equivalents at the end of the year", 1842.60, 0.88),
]

DGU_CONSISTENCY = [
    {"id": "CC-1", "kind": "subtotal", "statement": "balance_sheet", "pages": [102], "label": "Total current liabilities", "units": CRORE,
     "parts": ["SV-14", "SV-15", "SV-16", "SV-17"], "expected": 6190.00, "actual": 6440.00, "difference": 250.00, "status": "mismatch"},
    {"id": "CC-2", "kind": "cross_statement", "statement": "cash_flow", "pages": [107, 102], "label": "Cash and cash equivalents at the end of the year",
     "units": CRORE, "parts": ["SV-31", "SV-8"], "expected": 1842.60, "actual": 1842.60, "difference": 0.0, "status": "ok"},
    {"id": "CC-3", "kind": "subtotal", "statement": "profit_and_loss", "pages": [104], "label": "Total expenses", "units": CRORE,
     "parts": ["SV-22", "SV-23", "SV-24", "SV-25", "SV-26"], "expected": 12496.00, "actual": 12496.00, "difference": 0.0, "status": "ok"},
    {"id": "CC-4", "kind": "subtotal", "statement": "profit_and_loss", "pages": [103], "label": "Total income", "units": CRORE,
     "parts": ["SV-19", "SV-20"], "expected": 14302.00, "actual": 14302.00, "difference": 0.0, "status": "ok"},
    {"id": "CC-5", "kind": "subtotal", "statement": "balance_sheet", "pages": [102], "label": "Total current assets", "units": CRORE,
     "parts": ["SV-6", "SV-7", "SV-8", "SV-9"], "expected": None, "actual": None, "difference": None, "status": "not_checked",
     "note": "a part was not read (SV-7)"},
]


PPA_STATEMENTS = [
    _statement("balance_sheet", 61, 62, "standalone", "heading 'Standalone Financial Statements' read on page 61", 0.98, CRORE),
    _statement("profit_and_loss", 63, 64, "standalone", "heading read on page 63", 0.98, CRORE),
    _statement("cash_flow", 65, 66, "standalone", "heading read on page 65", 0.97, CRORE),
    _statement("changes_in_equity", 67, 67, "standalone", "heading read on page 67", 0.96, CRORE),
    _statement("notes", 68, 120, "standalone", "heading read on page 68", 0.95, CRORE),
]
PPA_OTHER = [_other("front_matter", 1, 6), _other("directors_report", 7, 40, "text"), _other("auditors_report", 41, 60, "text"),
             _other("annexures", 121, 240, "text")]
PPA_VALUES = [
    _value("SV-1", 61, "balance_sheet", "Property, plant and equipment", 4210.50, 0.98, "accepted"),
    _value("SV-2", 61, "balance_sheet", "Capital work-in-progress", 380.00, 0.97, "accepted"),
    _value("SV-3", 61, "balance_sheet", "Total non-current assets", 4590.50, 0.97, "accepted"),
    _value("SV-4", 62, "balance_sheet", "Inventories", 120.40, 0.96, "accepted"),
    _value("SV-5", 62, "balance_sheet", "Trade receivables", 310.10, 0.97, "accepted"),
    _value("SV-6", 62, "balance_sheet", "Cash and cash equivalents", 905.25, 0.98, "accepted"),
    _value("SV-7", 62, "balance_sheet", "Total current assets", 1335.75, 0.97, "accepted"),
    _value("SV-8", 62, "balance_sheet", "Equity share capital", 1500.00, 0.99, "accepted"),
    _value("SV-9", 62, "balance_sheet", "Other equity", 3120.30, 0.98, "accepted"),
    _value("SV-10", 62, "balance_sheet", "Total equity", 4620.30, 0.98, "accepted"),
    _value("SV-11", 62, "balance_sheet", "Trade payables", 640.15, 0.97, "accepted"),
    _value("SV-12", 62, "balance_sheet", "Provisions", 665.80, 0.96, "accepted"),
    _value("SV-13", 62, "balance_sheet", "Total current liabilities", 1305.95, 0.97, "accepted"),
    _value("SV-14", 63, "profit_and_loss", "Revenue from operations", 2980.00, 0.98, "accepted"),
    _value("SV-15", 63, "profit_and_loss", "Other income", 45.60, 0.95, "accepted"),
    _value("SV-16", 63, "profit_and_loss", "Total income", 3025.60, 0.97, "accepted"),
    _value("SV-17", 64, "profit_and_loss", "Total expenses", 2410.20, 0.97, "accepted"),
    _value("SV-18", 64, "profit_and_loss", "Profit before tax", 615.40, 0.97, "accepted"),
]
PPA_CONSISTENCY = [
    {"id": "CC-1", "kind": "subtotal", "statement": "balance_sheet", "pages": [62], "label": "Total current assets", "units": CRORE,
     "parts": ["SV-4", "SV-5", "SV-6"], "expected": 1335.75, "actual": 1335.75, "difference": 0.0, "status": "ok"},
    {"id": "CC-2", "kind": "subtotal", "statement": "balance_sheet", "pages": [62], "label": "Total current liabilities", "units": CRORE,
     "parts": ["SV-11", "SV-12"], "expected": 1305.95, "actual": 1305.95, "difference": 0.0, "status": "ok"},
    {"id": "CC-3", "kind": "subtotal", "statement": "profit_and_loss", "pages": [63], "label": "Total income", "units": CRORE,
     "parts": ["SV-14", "SV-15"], "expected": 3025.60, "actual": 3025.60, "difference": 0.0, "status": "ok"},
    {"id": "CC-4", "kind": "subtotal", "statement": "profit_and_loss", "pages": [64], "label": "Profit before tax", "units": CRORE,
     "parts": ["SV-16", "SV-17"], "expected": 615.40, "actual": 615.40, "difference": 0.0, "status": "ok"},
]


_ULC_BASIS = "the scope heading on page {p} could not be read: the page is a scanned image with its header cut off"
ULC_STATEMENTS = [
    _statement("balance_sheet", 71, 72, "unknown", _ULC_BASIS.format(p=71), 0.21, CRORE,
               overrides={72: {"extraction": "partial", "note": "one value not read"}}),
    _statement("profit_and_loss", 73, 74, "unknown", _ULC_BASIS.format(p=73), 0.24, CRORE),
    _statement("cash_flow", 75, 77, "unknown", _ULC_BASIS.format(p=75), 0.19, CRORE),
    _statement("notes", 78, 150, "unknown", _ULC_BASIS.format(p=78), 0.27, CRORE),
]
ULC_OTHER = [_other("front_matter", 1, 10), _other("directors_report", 11, 50, "text"), _other("auditors_report", 51, 70, "text"),
             _other("subsidiary_accounts", 151, 330, "extracted", CRORE), _other("annexures", 331, 388, "text")]
ULC_VALUES = [
    _value("SV-1", 71, "balance_sheet", "Property, plant and equipment", 3120.00, 0.95),
    _value("SV-2", 71, "balance_sheet", "Total non-current assets", 3540.50, 0.94),
    _value("SV-3", 72, "balance_sheet", "Inventories", 210.75, 0.93),
    _value("SV-4", 72, "balance_sheet", "Trade receivables", 1480.20, 0.92),
    _value("SV-5", 72, "balance_sheet", "Cash and cash equivalents", 2278.55, 0.95),
    _value("SV-6", 72, "balance_sheet", "Total current assets", 3969.50, 0.94),
    _value("SV-7", 72, "balance_sheet", "Equity share capital", 2000.00, 0.99),
    _value("SV-8", 72, "balance_sheet", "Other equity", 2810.00, 0.96),
    _value("SV-9", 72, "balance_sheet", "Trade payables", None, 0.0),
    _value("SV-10", 72, "balance_sheet", "Non-current borrowings", 1300.00, 0.94),
    _value("SV-11", 72, "balance_sheet", "Provisions", 400.00, 0.93),
    _value("SV-12", 72, "balance_sheet", "Total equity and liabilities", 7510.00, 0.95),
    _value("SV-13", 73, "profit_and_loss", "Revenue from operations", 5120.40, 0.97),
    _value("SV-14", 74, "profit_and_loss", "Profit for the year", 388.20, 0.95),
]
ULC_CONSISTENCY = [
    {"id": "CC-1", "kind": "cross_statement", "statement": "balance_sheet", "pages": [72, 71], "label": "Total equity and liabilities",
     "units": CRORE, "parts": ["SV-2", "SV-6"], "expected": 7510.00, "actual": 7510.00, "difference": 0.0, "status": "ok"},
    {"id": "CC-2", "kind": "subtotal", "statement": "balance_sheet", "pages": [72], "label": "Total equity and liabilities", "units": CRORE,
     "parts": ["SV-7", "SV-8", "SV-10", "SV-11"], "expected": 6510.00, "actual": 7510.00, "difference": 1000.00, "status": "mismatch",
     "note": "trade payables (SV-9) was not read, so the parts cannot make the total; the difference is at least the unread value"},
]


def _queue(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for v in values:
        if not v["mapped"]:
            continue
        if v["value"] is None:
            items.append({"id": f"RQ-{len(items) + 1}", "value_id": v["id"], "page": v["page"], "statement": v["statement"], "label": v["label"],
                          "value": None, "units": v["units"], "confidence": v["confidence"], "reason": "missing"})
        elif v["confidence"] < CONFIDENCE_THRESHOLD:
            items.append({"id": f"RQ-{len(items) + 1}", "value_id": v["id"], "page": v["page"], "statement": v["statement"], "label": v["label"],
                          "value": v["value"], "units": v["units"], "confidence": v["confidence"], "reason": "low_confidence"})
    return items


def _unmapped(values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    suggested = {"UL-1": "regulatory_deferral_account_debit", "UL-2": "deferred_government_grants"}
    return [{"id": v["id"], "page": v["page"], "statement": v["statement"], "label": v["label"], "value": v["value"], "units": v["units"],
             "suggested_mapping": suggested.get(v["id"])} for v in values if not v["mapped"]]


def _scopes(statements: list[dict[str, Any]]) -> dict[str, Any]:
    unknown = [s["statement"] for s in statements if s["scope"] == "unknown" and not s["statement"].startswith("consolidated")]
    primary = [s for s in statements if not s["statement"].startswith("consolidated")]
    scopes = {s["scope"] for s in primary}
    if unknown:
        document_scope, basis = "unknown", f"the scope of {', '.join(unknown)} could not be read from the pages"
    elif scopes == {"standalone"}:
        document_scope, basis = "standalone", "every statement carries the heading 'Standalone Financial Statements'"
    else:
        document_scope, basis = "unknown", "the statements carry different scopes"
    return {"document_scope": document_scope, "basis": basis, "confidence_threshold": CONFIDENCE_THRESHOLD,
            "statements": [{"statement": s["statement"], "pages": list(range(s["first_page"], s["last_page"] + 1)),
                            "scope": s["scope"], "basis": s["basis"], "confidence": s["confidence"]} for s in statements]}


def _document(doc_id: str, entity: str, report: str, pages: int, statements, other, values, consistency) -> dict[str, Any]:
    return {"id": doc_id, "entity": entity, "financial_year": "2024-25", "report": report, "pages": pages,
            "ingestion": {"module": "m03_ocr", "state": "complete", "pages_ocr": pages},
            "statements": statements, "other_pages": other, "values": values, "consistency": consistency,
            "review_queue": _queue(values), "unmapped_labels": _unmapped(values), "scopes": _scopes(statements)}


_ZVL_BASIS = ("page {p} carries no 'Standalone' or 'Consolidated' heading; the auditor's report (page 68) says the company has no "
              "subsidiary, which the application does not take as a scope")
ZVL_STATEMENTS = [
    _statement("balance_sheet", 92, 92, "unknown", _ZVL_BASIS.format(p=92), 0.40, LAKH),
    _statement("profit_and_loss", 93, 93, "unknown", _ZVL_BASIS.format(p=93), 0.40, LAKH),
    _statement("cash_flow", 94, 95, "unknown", _ZVL_BASIS.format(p=94), 0.40, LAKH),
    _statement("notes", 96, 126, "unknown", _ZVL_BASIS.format(p=96), 0.40, LAKH, state="text"),
]
ZVL_OTHER = [_other("front_matter", 1, 8), _other("directors_report", 9, 50, "text"), _other("auditors_report", 51, 74, "text"),
             _other("management_replies", 75, 91, "text"), _other("accounting_policies", 111, 113, "text"),
             _other("unclassified", 127, 130)]


def _zvl() -> dict[str, Any]:
    data = json.loads((Path(__file__).with_name("zvl_ar_2025.json")).read_text(encoding="utf8"))
    return _document("ZVL-AR-2025", "Zenvale Industries Limited", "71st Annual Report 2024-25", 130, ZVL_STATEMENTS, ZVL_OTHER,
                     data["values"], data["consistency"])


ZVL_DEMO_STATEMENTS = [
    _statement("balance_sheet", 92, 92, "unknown", _ZVL_BASIS.format(p=92), 0.40, LAKH),
    _statement("profit_and_loss", 93, 93, "unknown", _ZVL_BASIS.format(p=93), 0.40, LAKH),
    _statement("cash_flow", 94, 95, "unknown", _ZVL_BASIS.format(p=94), 0.40, LAKH,
               overrides={95: {"units": CRORE, "note": "the page header was read as 'Rs. in Crore'"}}),
    _statement("notes", 96, 126, "unknown", _ZVL_BASIS.format(p=96), 0.40, LAKH, state="text"),
]


def _zvl_demo() -> dict[str, Any]:
    data = json.loads((Path(__file__).with_name("zvl_demo_2025.json")).read_text(encoding="utf8"))
    return _document("ZVL-AR-2025-TRAINING", "Zenvale Industries Limited, training copy with planted errors",
                     "71st Annual Report 2024-25 (training copy)", 130, ZVL_DEMO_STATEMENTS, ZVL_OTHER, data["values"], data["consistency"])


DOCUMENTS: dict[str, dict[str, Any]] = {
    "DGU-AR-2025": _document("DGU-AR-2025", "Dakshin Grid Utilities Limited", "Annual Report 2024-25", 612, DGU_STATEMENTS, DGU_OTHER, DGU_VALUES, DGU_CONSISTENCY),
    "PPA-AR-2025": _document("PPA-AR-2025", "Pashchim Ports Authority Limited", "Annual Report 2024-25", 240, PPA_STATEMENTS, PPA_OTHER, PPA_VALUES, PPA_CONSISTENCY),
    "ULC-AR-2025": _document("ULC-AR-2025", "Uttar Logistics Corporation Limited", "Annual Report 2024-25", 388, ULC_STATEMENTS, ULC_OTHER, ULC_VALUES, ULC_CONSISTENCY),
    "ZVL-AR-2025": _zvl(),
    "ZVL-AR-2025-TRAINING": _zvl_demo(),
}
_PRISTINE = copy.deepcopy(DOCUMENTS)


def reset() -> None:
    DOCUMENTS.clear()
    DOCUMENTS.update(copy.deepcopy(_PRISTINE))


def usual_units(statement: dict[str, Any]) -> str:
    units = Counter(p["units"] for p in statement["pages"] if p.get("units"))
    return units.most_common(1)[0][0] if units else ""


def _value(doc: dict[str, Any], value_id: str) -> dict[str, Any]:
    return next(v for v in doc["values"] if v["id"] == value_id)


def _settled(doc: dict[str, Any], v: dict[str, Any]) -> None:
    """A value the reviewer decided leaves the queue, and the subtotals that use it are worked out again."""
    doc["review_queue"][:] = [q for q in doc["review_queue"] if q["value_id"] != v["id"]]
    doc["unmapped_labels"][:] = [u for u in doc["unmapped_labels"] if u["id"] != v["id"]]
    for c in doc["consistency"]:
        if c["kind"] != "subtotal" or c["statement"] != v["statement"]:
            continue
        if v["id"] not in c["parts"] and v["label"] != c["label"]:
            continue
        parts = [next(x for x in doc["values"] if x["id"] == p)["value"] for p in c["parts"]]
        total = next((x for x in doc["values"] if x["label"] == c["label"] and x["statement"] == c["statement"]), None)
        if total is None or total["value"] is None or any(p is None for p in parts):
            continue
        c["expected"], c["actual"] = round(sum(parts), 2), total["value"]
        c["difference"] = round(c["actual"] - c["expected"], 2)
        c["status"] = "ok" if abs(c["difference"]) < 0.005 else "mismatch"


def correct_value(doc: dict[str, Any], value_id: str, value: float) -> None:
    v = _value(doc, value_id)
    v.update(value=value, confidence=1.0, status="accepted")
    _settled(doc, v)


def accept_value(doc: dict[str, Any], value_id: str) -> None:
    v = _value(doc, value_id)
    v["status"] = "accepted"
    _settled(doc, v)


def reject_value(doc: dict[str, Any], value_id: str) -> None:
    v = _value(doc, value_id)
    v["status"] = "discarded"
    _settled(doc, v)


def map_label(doc: dict[str, Any], value_id: str) -> None:
    v = _value(doc, value_id)
    v["mapped"] = True
    _settled(doc, v)


def set_scope(doc: dict[str, Any], statement: str, scope: str) -> None:
    if scope not in ("standalone", "consolidated"):
        raise ValueError(scope)
    s = next(x for x in doc["statements"] if x["statement"] == statement)
    s.update(scope=scope, basis="set by the reviewer from the page", confidence=1.0)
    doc["scopes"] = _scopes(doc["statements"])


def confirm_units(doc: dict[str, Any], page: int) -> None:
    for s in doc["statements"]:
        for p in s["pages"]:
            if p["page"] == page:
                p["units"] = usual_units(s)
                p.pop("note", None)

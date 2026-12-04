from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

LAKH = "INR lakh"
OUT = Path(__file__).with_name("zvl_ar_2025.json")
PAGES = {"balance_sheet": 92, "profit_and_loss": 93, "cash_flow": (94, 95)}
NUM = re.compile(r"^\(?-?[\d,]+\.\d+\)?$|^-$")

UNMAPPED = {"Social Obligation Expenses", "Grant Received", "Excess liability write back", "Interest on Gratuity Received",
            "Interest on Gratuity Fund"}
SKIP = ("Particulars", "PARTICULARS", "No.", "Significant", "Additional", "The accompanying", "As per", "For ", "Chartered",
        "FRN", "Sd/", "Dr.", "Membership", "Place", "Date", "UDIN", "Rohit", "(Seen", "DIN", "Amt in", "Note to", "71st", "ISO", "I)",
        "II)", "Funds from", "Profit / (Loss) from discontinuing", "Profit/(Loss) from discontinuing", "Tax expenses of discontinuing",
        "Cash & Cash Equivalents comprises", "Others (Stamps")


def text(page: int) -> list[str]:
    raw = subprocess.run(["pdftotext", "-raw", "-f", str(page), "-l", str(page), PDF, "-"], capture_output=True, check=True).stdout
    return raw.decode("utf8", "ignore").splitlines()


def number(tok: str) -> float:
    if tok == "-":
        return 0.0
    neg = tok.startswith("(") or tok.startswith("-")
    n = float(tok.strip("()-").replace(",", ""))
    return -n if neg else n


def rows(page: int) -> list[tuple[str, float | None]]:
    out = []
    for line in text(page):
        line = line.strip()
        if not line or line.startswith(SKIP):
            continue
        toks = line.split()
        nums = []
        while toks and NUM.match(toks[-1]) and len(nums) < 2:
            nums.insert(0, toks.pop())
        if not nums:
            continue
        if toks and re.fullmatch(r"\d+(&\d+)?", toks[-1]):
            toks.pop()
        label = " ".join(toks).strip("` ")
        label = re.sub(r"^([a-z]|[ivx]+|\d)\)\s*", "", label)
        label = re.sub(r"^[A-G]\.\s+", "", label).rstrip(":")
        if not label or label.startswith("."):
            continue
        out.append((label, number(nums[0])))
    return out


def main() -> None:
    values, seen = [], {}

    def add(statement: str, page: int, label: str, value: float | None, confidence: float = 0.99) -> None:
        if statement == "balance_sheet" and label == "TOTAL":
            label = "Total equity and liabilities" if not any(v["label"] == "Total equity and liabilities" for v in values) else "Total assets"
        key = (statement, label.lower())
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            label = f"{label} ({seen[key]})"
        vid = f"SV-{len(values) + 1}"
        values.append({"id": vid, "page": page, "statement": statement, "label": label, "value": value, "units": LAKH,
                       "confidence": confidence, "status": "pending", "mapped": label.split(" (")[0] not in UNMAPPED})

    for name, pg in PAGES.items():
        for page in ((pg,) if isinstance(pg, int) else pg):
            for label, value in rows(page):
                if page == 94 and label.startswith("2. CASH FLOW"):
                    continue
                add(name, page, label, value)
    short = next((i for i, v in enumerate(values) if v["label"].startswith("Increase/(Decrease) in Other Long Term")), None)
    if short is not None:
        values.insert(short + 1, {"id": "", "page": values[short]["page"], "statement": "cash_flow",
                                  "label": "Increase/(decrease) in Short Term Borrowings", "value": None, "units": LAKH, "confidence": 0.0,
                                  "status": "pending", "mapped": True})
    for i, v in enumerate(values, 1):
        v["id"] = f"SV-{i}"
        if v["label"] == "Grant Received":
            v["confidence"] = 0.55
    json.dump({"values": values, "consistency": checks(values)}, OUT.open("w"), indent=1)
    print(f"{len(values)} values, {OUT.name}")
    demo = plant(values)
    json.dump({"values": demo, "consistency": checks(demo)}, OUT.with_name("zvl_demo_2025.json").open("w"), indent=1)
    print("training copy written")


def plant(values: list[dict]) -> list[dict]:
    """The training copy: the same figures with ONE reading slip planted (the other planted error, a units slip, is on a page in
    documents.py). Trade receivables 51,309.25 comes out as 5,130.92 with low confidence, as a dropped digit would."""
    import copy

    out = copy.deepcopy(values)
    v = next(x for x in out if x["statement"] == "balance_sheet" and x["label"] == "Trade Receivables")
    assert v["value"] == 51309.25, v
    v.update(value=5130.92, confidence=0.48)
    return out


def checks(values: list[dict]) -> list[dict]:
    by = {}
    for v in values:
        by.setdefault((v["statement"], v["label"].lower()), v)

    def get(statement: str, label: str) -> dict:
        return by[(statement, label.lower())]

    out = []

    def check(kind: str, statement: str, label: str, parts: list[dict], total: dict, signs: list[int] | None = None) -> None:
        signs = signs or [1] * len(parts)
        cc = {"id": f"CC-{len(out) + 1}", "kind": kind, "statement": statement, "pages": sorted({total["page"], *(p["page"] for p in parts)}),
              "label": label, "units": LAKH, "parts": [p["id"] for p in parts] + ([] if kind == "subtotal" else [])}
        if any(p["value"] is None for p in parts) or total["value"] is None:
            miss = next(p for p in parts if p["value"] is None)
            cc.update(expected=None, actual=None, difference=None, status="not_checked", note=f"a part was not read ({miss['id']})")
        else:
            exp = round(sum(s * p["value"] for s, p in zip(signs, parts)), 2)
            cc.update(expected=exp, actual=total["value"], difference=round(total["value"] - exp, 2))
            cc["status"] = "ok" if abs(cc["difference"]) < 0.005 else "mismatch"
        out.append(cc)

    bs = lambda l: get("balance_sheet", l)
    pl = lambda l: get("profit_and_loss", l)
    cf = lambda l: get("cash_flow", l)
    tel, ta = bs("Total equity and liabilities"), bs("Total assets")
    check("subtotal", "balance_sheet", "Total equity and liabilities",
          [bs(l) for l in ("Share Capital", "Reserves and Surplus", "Long Term Borrowings", "Other Long Term Liabilities", "Long Term Provisions",
                           "Short Term Borrowings", "Trade Payable MSME", "Trade Payable Other than MSME", "Other Current Liabilities",
                           "Short Term Provisions")], tel)
    check("subtotal", "balance_sheet", "Total assets",
          [bs(l) for l in ("Property, Plant & Equipment", "Capital Work-in-Progress", "Intangible Assets", "Non Current Investments",
                           "Long Term Loans and Advances", "Other Non Current Assets", "Inventories", "Trade Receivables",
                           "Cash and Cash Equivalents", "Short Term Loans and Advances", "Other Current Assets")], ta)
    check("cross_statement", "balance_sheet", "Total equity and liabilities equals total assets", [ta], tel)
    check("subtotal", "profit_and_loss", "Net Sale", [pl("Gross Sale"), pl("Less : GST")], pl("Net Sale"), [1, -1])
    check("subtotal", "profit_and_loss", "Total Revenue from Operations", [pl("Net Sale"), pl("Other Operating Revenue")],
          pl("Total Revenue from Operations"))
    check("subtotal", "profit_and_loss", "Total Income", [pl("Total Revenue from Operations"), pl("Other Income")], pl("Total Income"))
    check("subtotal", "profit_and_loss", "Total Expenditure",
          [pl(l) for l in ("Cost of Materials Consumed", "Change in Inventories", "Employees Benefits Expenses", "Finance Cost",
                           "Depreciation and Amortisation Expenses", "Social Obligation Expenses", "Other Expenses")],
          pl("Total Expenditure"))
    check("subtotal", "profit_and_loss", "Profit before exceptional extraordinary items", [pl("Total Income"), pl("Total Expenditure")],
          pl("Profit before exceptional extraordinary items"), [1, -1])
    check("cross_statement", "profit_and_loss", "Profit before tax in the cash flow equals the profit and loss",
          [cf("Profit before Tax")], pl("Profit before tax"))
    check("subtotal", "cash_flow", "Net Increase/(Decrease) in cash and equivalents",
          [cf("Cash from Operating Activities (D+G)"), cf("Net cash flow from Investing activities"), cf("Net cash flow from finacing activities")],
          cf("Net Increase/(Decrease) in cash and equivalents"))
    check("subtotal", "cash_flow", "Cash and cash equivalents closing balance",
          [cf("Cash and cash equivalents opening balance"), cf("Net Increase/(Decrease) in cash and equivalents")],
          cf("Cash and cash equivalents closing balance"))
    check("cross_statement", "cash_flow", "Cash at the end of the year in the cash flow equals the balance sheet",
          [cf("Cash and cash equivalents closing balance")], bs("Cash and Cash Equivalents"))
    return out


def render_pages(pdf: str) -> None:
    """Page pictures for the application's page view (needs PyMuPDF): pages/ZVL-AR-2025/<n>.jpg."""
    import pymupdf

    out = Path(__file__).with_name("pages") / "ZVL-AR-2025"
    out.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf) as doc:
        for i, page in enumerate(doc, 1):
            page.get_pixmap(matrix=pymupdf.Matrix(1.1, 1.1)).save(out / f"{i}.jpg", jpg_quality=45)
    print(f"{len(list(out.glob('*.jpg')))} page pictures")


if __name__ == "__main__":
    PDF = sys.argv[1]
    main()
    render_pages(PDF)

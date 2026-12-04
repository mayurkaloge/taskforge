"""Find payments above a limit that carry fewer approvals than required.

Approvals are the different officers in the columns named like approver, approver_1, approved_by: the same officer
twice is one approval. A payment exactly at the limit is not above it.
"""

INPUTS = {
    "payments": {"kind": "table", "about": "the table of payments, with one column per approval"},
    "limit": {"kind": "number", "from": "documents", "about": "the amount above which more approvals are required"},
    "approvals_required": {"kind": "number", "from": "documents", "about": "how many approvals a payment above the limit needs"},
}
DATA = ["rows"]

from decimal import Decimal

from agents.library.tables import TableError, column, columns, ident, number, plain


def run(payments, limit, approvals_required):
    limit, needed = Decimal(str(limit)), int(approvals_required)
    key, amount = ident(payments), column(payments, r"amount|value|net_amount|gross_amount|paid_amount")
    approvers = columns(payments, r"approv\w*")
    if not approvers:
        raise TableError("no approval columns (named like approver or approved_by)")
    above = [r for r in payments if number(r, amount) > limit]
    officers = {r[key]: sorted({r[c].strip() for c in approvers if r.get(c, "").strip()}) for r in above}
    short = [r for r in above if len(officers[r[key]]) < needed]
    return {"tested": f"{len(payments)} payments; {len(above)} above {plain(limit):,}, each needing {needed} approvals "
                      f"(columns {', '.join(approvers)}); {len(short)} have fewer",
            "above_limit": [{"id": r[key], "amount": plain(number(r, amount)),
                             "approvals": officers[r[key]]} for r in above],
            "flagged": [{"records": [r[key]], "total": plain(number(r, amount)),
                         "why": f"{plain(number(r, amount)):,} is above {plain(limit):,} with "
                                f"{len(officers[r[key]])} of {needed} approvals"} for r in short]}

"""Find suppliers in a register that share a bank account, tax id or address, and whether each was paid.

Values are compared without case, commas and spacing. Payments, when given, say which of the suppliers were paid and
how much: shared details between suppliers nobody paid matter less.
"""

INPUTS = {
    "suppliers": {"kind": "table", "about": "the supplier register"},
    "payments": {"kind": "table", "about": "the payments, to see which suppliers were paid"},
}
DATA = ["rows"]

from decimal import Decimal

from agents.library.tables import column, group_by, ident, number, plain, shared_values

DETAILS = (r"bank_?account(_no|_number)?|account_?(no|number)|iban", r"(tax|gst|pan|vat)_?(id|no|number|in)?", r"address")


def run(suppliers, payments):
    key = ident(suppliers)
    pay_supplier = column(payments, r"(supplier|vendor)(_id|_code)?")
    amount = column(payments, r"amount|value|net_amount|gross_amount|paid_amount")
    paid = {who: rows for who, rows in group_by(payments, lambda r: r[pay_supplier]).items()}
    flagged, compared = [], []
    for pattern in DETAILS:
        detail = column(suppliers, pattern, required=False)
        if not detail:
            continue
        compared.append(detail)
        for value, rows in shared_values(suppliers, detail).items():
            ids = [r[key] for r in rows]
            payment_ids = [p[ident(payments)] for i in ids for p in paid.get(i, [])]
            total = sum((number(p, amount) for i in ids for p in paid.get(i, [])), Decimal(0))
            flagged.append({"records": ids, "payments": payment_ids, "shared": detail,
                            "paid": {i: plain(sum((number(p, amount) for p in paid.get(i, [])), Decimal(0))) for i in ids},
                            "why": f"suppliers {', '.join(ids)} share {detail} {value!r}; paid {plain(total):,} in "
                                   f"{len(payment_ids)} payments"})
    return {"tested": f"{len(suppliers)} suppliers compared on {', '.join(compared) or 'nothing (no such columns)'}; "
                      f"{len(flagged)} shared values", "flagged": flagged}

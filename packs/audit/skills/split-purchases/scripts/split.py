"""Find orders to one supplier for one item, within a window of days, whose total is above a limit while each is below it.

Orders are grouped by supplier and item (the item, when the table has one); in each group, every longest run of orders
whose first and last fall within the window is tested. The totals are exact.
"""

INPUTS = {
    "payments": {"kind": "table", "about": "the table of payments or orders"},
    "limit": {"kind": "number", "from": "documents", "about": "the limit the orders may have been split to avoid, e.g. the open-tender limit"},
    "window_days": {"kind": "number", "from": "documents", "about": "how many days apart orders may be and still count as one purchase"},
}
DATA = ["rows"]

from decimal import Decimal

from agents.library.tables import column, day, group_by, ident, number, plain, runs_within, total


def run(payments, limit, window_days):
    limit = Decimal(str(limit))
    key, when, amount = ident(payments), column(payments, r"(order_|payment_|invoice_)?date"), column(payments, r"amount|value|net_amount|gross_amount|paid_amount")
    supplier = column(payments, r"(supplier|vendor)(_id|_code)?")
    item = column(payments, r"item|description|category|goods", required=False)
    groups = group_by(payments, lambda r: (r[supplier], (r[item] if item else "").lower()))
    runs = []
    for (who, _), rows in groups.items():
        for run_ in runs_within(rows, when, int(window_days)):
            sum_ = total(run_, amount)
            each_below = all(number(r, amount) < limit for r in run_)
            runs.append({
                "supplier": who, "item": run_[0][item] if item else "",
                "orders": [{"id": r[key], "date": r[when], "amount": plain(number(r, amount))} for r in run_],
                "total": plain(sum_), "days": (day(run_[-1], when) - day(run_[0], when)).days,
                "above_limit": sum_ > limit, "each_below_limit": each_below,
            })
    flagged = [{"records": [o["id"] for o in r["orders"]], "total": r["total"],
                "why": f"{len(r['orders'])} orders to {r['supplier']} within {r['days']} days total {r['total']:,}, above "
                       f"the limit of {plain(limit):,}, each below it"}
               for r in runs if r["above_limit"] and r["each_below_limit"]]
    return {"tested": f"{len(payments)} orders in {len(groups)} supplier-item groups; {len(runs)} runs within "
                      f"{int(window_days)} days tested against {plain(limit):,}",
            "runs_tested": runs, "flagged": flagged}

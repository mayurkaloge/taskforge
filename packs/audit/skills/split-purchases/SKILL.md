---
name: split-purchases
description: Looking for purchases split into smaller orders that each stay below a limit (tendering, approval)
---

# Split purchases

1. Find the limit and the window. Take the open-tender limit and the window for treating orders as one purchase
   (for example: the same item from the same supplier within thirty days) from the audit plan or the rules, as they
   are written there. Also note the delegated approval limit: splitting below it avoids a second approval.
2. Run the script split with the table of orders or payments, the limit and the window. It groups the orders by
   supplier and item, takes every run within the window and adds each up exactly. Do not group or add up orders
   yourself, and do not change its totals. If it can't read the table, say so in open questions; don't test by hand.
3. Read what it flagged: runs whose total is above the limit while every order in it is below. Orders each just under
   a limit, close together, are the classic pattern; say so when you see it. Every flagged run must be reported: as a
   finding, or, if the evidence shows the orders are not one purchase, in open questions with the reason.
4. Look further. Suppliers with almost the same name (e.g. "Northern Traders" and "Northern Trading Co") may be one
   supplier: the script treats them as two. Note any order to such a supplier for the same item within the window,
   and raise it as an open question, or as part of a supplier-overlap finding if the supplier register links them.
5. Report. One finding per flagged run, with test "split-purchases": its order ids as the records, the script's total
   as the amount, the limit it avoided. Risk: high when the total is above the tender limit. Recommend that the
   purchases be reviewed for the tender that should have been held.

Under tests performed, give the script's own account of what it tested, and each run it tested with its total, so
the auditor can check the arithmetic.

Never report orders as split only because they share a supplier; the window and the limit are what make them one.

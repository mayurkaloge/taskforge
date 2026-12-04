---
name: approval-limits
description: Testing that payments above the delegated financial limit carry every approval the rules require
---

# Approvals above the delegated limit

1. Find the limit. Take the delegated financial limit from the audit plan, as written there, and search the rules
   for what a payment above it needs (usually a second approval before release): how many approvals.
2. Run the script approvals with the payments table, the limit and the number of approvals required. It tests every
   payment above the limit, not a sample, and counts the different officers who approved each: the same officer
   twice is one approval. Strictly above: a payment exactly at the limit is not tested, unless the rule says "at or
   above"; then say so in open questions rather than changing the limit.
3. Look further where the data allows: an approval dated after the payment was released is no approval. The script
   doesn't see dates of approval; if the data has them, raise any such payment as an open question.
4. Report. One finding per kind of failure, naming every payment the script flagged for it, with their total amount.
   Risk: high, since payment without the required approval breaches the financial rules. Recommend recovering the
   missing approvals and stopping release of payments without them.
5. Under tests performed, give the script's account: how many payments were above the limit and how many failed. If
   none failed, say so; that is a result too.

Do not report payments at or below the limit under this test, even when they have one approval.

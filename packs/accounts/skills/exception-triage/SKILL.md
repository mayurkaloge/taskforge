---
name: exception-triage
description: Turning the exception queue into findings a reviewer can act on - one per item, with the page, the value as extracted and what to do
---

# From the exception queue to findings

1. Get the exception queue for the document. It groups everything that needs attention and counts it; the counts
   and the grouping are computed, so use them as they are. Each item already carries its page and its page_link, so
   copy them into the finding. Don't open or read pages to get them, and never go through pages one by one.
2. One finding per item, in the queue's order: inconsistent totals and unknown scopes first (they affect many values),
   then suspicious units, missing values, low-confidence values, unmapped labels. Several items of one kind on one
   page may be one finding naming all their ids.
3. Each finding says:
   - what was found: the label, the value as extracted, written as a report writes it (6,440.00), its units and
     confidence, the page;
   - why it needs the reviewer: what stays wrong or unknown while it is unresolved (a wrong subtotal distorts the
     statement; an unknown scope means the values can't be attributed; a unit mix-up multiplies every value on the
     page by a hundred);
   - what the reviewer should do in the application: inspect the page, then accept, edit or reject the value; map the
     label; read the scope from the page. Never say what the right value is unless the page itself shows it, and even
     then the reviewer enters it.
4. Risk: high for a total, a scope or a unit (more than one value depends on it); medium for one value or one label;
   low for a weakness that changes no value.
5. An item that, on the evidence, needs no attention is not dropped: name it in open questions and say why.
6. Under checks performed, give each group with its count, including the groups with nothing in them.

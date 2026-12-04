---
name: supplier-overlaps
description: Checking the supplier register for suppliers sharing a bank account, tax id or address, and for lookalike names
---

# Supplier overlaps

1. Find the supplier register (supplier id, name, tax id, bank account, address) and the payments. Without a
   register, you can only compare names in the payment data: report lookalike names as an open question, not a
   finding.
2. Run the script overlaps with the register and the payments. It compares every supplier's bank account, tax id and
   address with every other's, and says how much each supplier sharing one was paid.
3. Judge what it flagged. Two different suppliers sharing a bank account or a tax id is an exception. Sharing an
   address is an exception where the rules say so; otherwise note it in open questions. Names that differ only in
   endings or spacing ("Traders" / "Trading Co") are lookalikes, which the script doesn't compare: a reason to look,
   not a finding by themselves.
4. Follow the money. Check whether the suppliers sharing a detail sold the same items; that also bears on split
   purchases.
5. Report. One finding per shared detail, with test "supplier-overlaps", naming the supplier ids the script flagged
   (and their payment ids, if you list them). Risk: high when payments were made to both, since the rules require
   such suppliers to be referred before either is paid. Recommend referral to the officer the rules name, and
   verification of both suppliers' documents.

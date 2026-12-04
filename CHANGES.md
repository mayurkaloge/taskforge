# Changes

- Fixed: the eval runner stopped at the first case that raised, so remaining cases never ran, the report was saved
  incomplete, and `trust()` (which requires a complete report) could never match it — one misconfigured case silently
  blocked certification visibility. A raising case now records its error and the loop carries on; the report covers
  every case (`complete` = every case has a recorded outcome) with the failure reason visible in the case's result,
  and certification stays impossible on an errored case because an errored case never passes. Regression test:
  `tests/test_trust.py::test_an_evaluation_records_a_raising_case_and_still_runs_the_rest` (fails before, passes
  after). Files: `agents/ui/server.py` (`_evaluate`), `tests/test_trust.py`. Python 3.11.18: 606 passed before,
  607 passed after.

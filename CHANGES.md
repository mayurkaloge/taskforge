# Changes

- `fix/fingerprint-whitespace`: tool fingerprints no longer depend on whitespace within a tool's description. A tool's
  description is its docstring, and newer Pythons strip docstring indentation differently, so the checked-in pin for the
  knowledge server's `search_documents` matched on Python 3.11 but failed on 3.13 (`fingerprint()` normalised with
  `.strip()` only). `fingerprint()` (agents/runtime/servers.py) now collapses every run of whitespace to one space before
  hashing. Pins made before this change hold the old strip-only hash, so the pin check (`PinnedToolset._problem`,
  `check_server`, the Tools page drift check in agents/ui/server.py) now compares through `pin_matches()`, which also
  accepts the legacy hash for the approved snapshot's description and schema — the snapshot (agents/config/tool_snapshots/)
  keeps the words as approved, so a pin holds while the server lists the same words whatever indent this Python's
  docstrings carry. No pin or snapshot file was touched; re-pinning is an approval act and stays with people.
  Tests: three new in tests/test_servers.py (`test_the_fingerprint_ignores_whitespace_within_the_description`,
  `test_a_pin_holds_when_the_server_lists_the_same_words_with_different_whitespace`,
  `test_a_pin_made_before_whitespace_was_normalised_still_holds`); all three fail before the change and pass after.
  Suite: 608 passed + 1 pre-existing flake (tests/test_trust.py::test_each_status_follows_from_the_cases_and_the_last_report,
  intermittent at baseline) on CPython 3.11.18; 609 passed on CPython 3.13.18, where the two knowledge pin tests failed
  before the change.

# Changes

- `agents/runtime/redaction.py` — `redact()` now masks each secret's JSON-escaped form (json.dumps(s)[1:-1]) in addition to the raw secret, escaped pass first. Reason: run events/traces (Run.push, agents/ui/server.py:128) and run output (agents/ui/server.py:1366) redact a JSON document with plain substring replacement; a secret containing a quote, backslash or newline only appears there in its JSON-escaped form and slipped through un-masked. Only the log-record path handled this before (redaction.py:34). Failing tests first: tests/test_redaction_paths.py (3 tests, all failed before the fix, all pass after).
- `tests/test_redaction_paths.py` — new tests pinning JSON-escaped-secret redaction on the shared redact() and the trace/tool-result path (events.jsonl via Run.push).

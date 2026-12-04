# Changes

One line per change, with the reason. The first thing read on the merge back.

## feature/evidence-record — full run capture and the tamper-evident hash chain

- Added `agents/runtime/evidence.py`: the hash-chain primitives (`ChainRecord`, `check_chain`, `content_hash`, JSON-lines round-trip) and the capture helpers (`messages_json`, `tool_results_json`, `capture_payload`). New file, so it can be commented freely.
- Added the `evidence` table (new table: allowed — the store only creates tables and adds columns) and nullable `record_hash`/`record_previous` columns on `runs` and `actions` (added columns, never altered). Every run record, activity-log entry and evidence capture chains onto one ledger in write order; the hash covers `previous` and `payload` only, because `seq` is assigned by the store and shared across kinds, so it is not gap-free.
- `Store.log` and `Store.add_run` now write their ledger record in the same transaction as the row; `Store.record_evidence`/`Store.run_evidence` chain a finished run's capture (its own first, then one per assistant run inside it as a tool, keyed `<run>#n`); `Store.chain_check` walks the whole ledger and names the first record where the chain no longer holds, then that the activity-log and run rows still match what was chained for them.
- `Studio._capture` prepares a finished run's full evidence — complete model messages, tool results, and the definition text and version that produced it — and `_save_outcome` writes it inside the existing outcome transaction, so the run start is still one transaction and its end one more (test_perf47 pins this). Nested assistant runs chain as their own records keyed on the same run identity.
- Captured content passes through the same redaction every other run record goes through before it is hashed and written: capture is not a redaction bypass.
- New routes, no existing route touched: `GET /api/runs/{agent}/{folder}/evidence` (the run's capture as JSON), `GET /api/runs/{agent}/{folder}/evidence.jsonl` (its ledger records as chained JSON lines), `GET /api/evidence/check` (the chain-verification checker: `{"ok", "checked", "broken_at", "why"}`).
- `Store.activity` and `Store.run` surface their chain link as `hash`/`previous`; `record_hash`/`record_previous` stay the column names.
- Added `tests/test_evidence.py`: capture content and definition version, redaction of a secret in captured messages, chained JSON-lines shape, nested-run chaining, tamper detection (edit, deletion, at the record where it breaks), and the routes.
- Suite: 614 passed on CPython 3.13.16 (the two `test_knowledge` failures reproduce on pristine `main` in this environment; the commissioned baseline is 609 on CPython 3.11, where the branch was not run — no CPython 3.11 in this sandbox).

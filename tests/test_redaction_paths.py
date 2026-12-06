"""Secrets that arrive JSON-escaped must still be redacted in every output path.

The log-record path already handles this (redaction.py redacts json.dumps(fields)
with the json.dumps(s)[1:-1] form of each secret). These tests pin the same
guarantee on the other paths: run events/traces (Run.push -> events.jsonl) and
run output (json.dumps -> redact -> output.json), both of which redact a JSON
document with plain substring replacement.
"""

import json

from agents.runtime import redact
from agents.ui.server import Run

SECRET = 'p@ss"w0rd\\x'  # quote and backslash: JSON-escaped form differs from the raw form


def test_redact_masks_json_escaped_secret_in_a_json_document():
    document = json.dumps({"tool_result": f"token={SECRET}"}, indent=2)
    out = redact(document, [SECRET])
    assert SECRET not in out, "raw secret survived redaction of a JSON document"
    assert json.dumps(SECRET)[1:-1] not in out, "JSON-escaped secret survived redaction of a JSON document"
    assert "<REDACTED>" in json.loads(out)["tool_result"]


def test_run_events_file_masks_json_escaped_secret(tmp_path):
    run = Run("r1", tmp_path, lambda text: redact(text, [SECRET]))
    run.push({"event": "tool-result", "result": f"token={SECRET}"})
    run.finish()
    written = (tmp_path / "events.jsonl").read_text(encoding="utf-8")
    assert SECRET not in written, "raw secret survived in events.jsonl"
    assert json.dumps(SECRET)[1:-1] not in written, "JSON-escaped secret survived in events.jsonl"
    assert "<REDACTED>" in json.loads(written)["result"]


def test_run_output_file_masks_json_escaped_secret(tmp_path):
    output = {"summary": f"token={SECRET}", "rows": [SECRET]}
    out = redact(json.dumps(output, indent=2), [SECRET])
    (tmp_path / "output.json").write_text(out, encoding="utf-8")
    written = (tmp_path / "output.json").read_text(encoding="utf-8")
    assert SECRET not in written, "raw secret survived in output.json"
    assert json.dumps(SECRET)[1:-1] not in written, "JSON-escaped secret survived in output.json"
    assert "<REDACTED>" in json.loads(written)["rows"][0]

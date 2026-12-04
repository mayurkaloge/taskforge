"""The evidence record: full capture of what a run did, and a hash chain over the records that prove it.

Part 1 (capture): a run's complete model messages, the results its tools returned, and the exact
agent definition (its file's text and its fingerprint version) that produced it. The run folder keeps
the summary it always did; the full content is chained in the evidence ledger and retrievable per
run. Nested assistant runs already produce their own run records; each captures its own evidence as
its own chained record keyed on the same run identity, so nothing here assumes a flat execution.

Part 2 (chain): every evidence record, activity-log entry and run record carries the hash of the
record before it, in write order. ``check_chain`` walks any such sequence and names the first record
where the chain no longer holds — an edit or a deletion of a past record lands there.

Captured content goes through the same redaction every other run record goes through before it is
hashed and written; capture must never be a way to write a secret down in the clear.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

GENESIS = ""  # the first record's ``previous``: there is nothing before it


def content_hash(payload: Any) -> str:
    """The hash of one record's content: sha256 over its canonical JSON form (sorted keys), full length."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass
class ChainRecord:
    """One record in a hash chain: its position (``seq``, reporting only), the hash of the record before
    it, its payload, and the hash over both. The hash covers ``previous`` and ``payload`` only — ``seq``
    is assigned by the store as records are written and is not always gap-free (runs and actions share
    one ledger). A checker recomputes ``hash`` from the other two."""

    seq: int
    previous: str = GENESIS
    payload: dict[str, Any] = field(default_factory=dict)
    hash: str = ""

    def __post_init__(self) -> None:
        if not self.hash:
            self.hash = content_hash({"previous": self.previous, "payload": self.payload})


@dataclass
class ChainCheck:
    """The result of walking a chain: ok until it isn't, and ``broken_at`` the seq of the first record
    that does not fit (its content was edited, or the record before it is gone)."""

    ok: bool
    checked: int
    broken_at: int | None = None
    why: str | None = None


def check_chain(records: list[ChainRecord]) -> ChainCheck:
    """Walk the records in order; the first one whose stored hash does not match its content, or whose
    ``previous`` is not the hash of the record before it, is where the chain is broken: an edit changes
    the first relation, a deletion or insertion the second."""
    for i, r in enumerate(records):
        if r.hash != content_hash({"previous": r.previous, "payload": r.payload}):
            return ChainCheck(False, i, r.seq, "record's content no longer matches its hash (edited in place)")
        expected_previous = records[i - 1].hash if i else GENESIS
        if r.previous != expected_previous:
            return ChainCheck(False, i, r.seq,
                              "does not point at the record before it (deleted, inserted or reordered)" if i
                              else "the first record does not start the chain")
    return ChainCheck(True, len(records))


def to_json_line(r: ChainRecord) -> str:
    """One chain record as one JSON line, hash included: how evidence records and log exports are written."""
    return json.dumps({"seq": r.seq, "previous": r.previous, "hash": r.hash, "payload": r.payload},
                      default=str, ensure_ascii=False)


def from_json_line(line: str) -> ChainRecord | None:
    """The record one line of an evidence file holds (None for a line that is not one)."""
    try:
        raw = json.loads(line)
    except ValueError:
        return None
    if not isinstance(raw, dict) or not all(k in raw for k in ("seq", "previous", "hash", "payload")):
        return None
    return ChainRecord(seq=raw["seq"], previous=raw["previous"], payload=raw["payload"], hash=raw["hash"])


def messages_json(messages: Any) -> list[dict[str, Any]]:
    """Model messages as JSON in full: what was asked and what the model answered, in order, one per
    message, ``kind`` saying which. Serialised as a list so pydantic-ai writes each whole."""
    from pydantic_ai.messages import ModelMessagesTypeAdapter

    if not messages:
        return []
    dumped = json.loads(ModelMessagesTypeAdapter.dump_json(list(messages)))
    return dumped if isinstance(dumped, list) else [dumped]


def tool_results_json(tool_calls: Any) -> list[dict[str, Any]]:
    """The tool calls of a run with what each returned: name, arguments, result, whether it failed.
    Takes the runtime's ToolCallRecord objects (duck-typed: name/args/result/failed)."""
    return [{"tool": c.name, "args": c.args, "result": c.result, "failed": c.failed} for c in tool_calls]


def capture_payload(*, run: str, agent: str, definition: dict[str, Any], messages: list[dict[str, Any]],
                    tool_results: list[dict[str, Any]], index: int = 0) -> dict[str, Any]:
    """The full capture of one run (``index`` 0) or of an assistant run inside it as a tool (``index``
    1, 2, ...): the complete model messages, the tool results, and the definition that produced them."""
    return {"kind": "capture", "run": run, "index": index, "agent": agent, "definition": definition,
            "messages": messages, "tool_results": tool_results}

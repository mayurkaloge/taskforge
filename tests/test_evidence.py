"""Full run capture and the tamper-evident hash chain (the evidence-record feature, parts 1 and 2).

Part 1: a run keeps the complete model messages and tool results it produced, and the exact agent
definition (its file's text and its fingerprint version) that produced it. The run folder keeps the
summary it always did; the full content is chained in the evidence ledger and retrievable per run,
each nested assistant run inside it as its own chained record keyed on the same run identity.

Part 2: every activity-log entry, run record and evidence record is chained onto one ledger — each
carries the hash of the record before it — so an edit or deletion of a past record is detectable by
``Store.chain_check`` (GET /api/evidence/check).

Captured content goes through the same redaction every other run record goes through before it is
hashed and written: capture must never be a way to write a secret down in the clear.
"""
import json

from sqlalchemy import create_engine, text

from agents.state import Store
from tests.test_review import auth
from tests.test_users import FORM, studio, wait_for

SECRET = "s3cret-value-42"
MASK = "<REDACTED>"


def start_run(c, request="Say something."):
    run = c.post("/api/runs", json={"agent": "note-taker", "request": request, "model": "test"}).json()
    wait_for(c, run["id"])
    return run


def test_a_run_keeps_its_model_messages_tool_results_and_definition_version(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = start_run(c)

    evidence = c.get(f"/api/runs/{run['id']}/evidence").json()
    assert evidence["run"] == run["id"]
    assert evidence["version"], "the definition version that produced the run"
    assert len(evidence["messages"]) >= 1, "the complete model messages"
    assert {m["kind"] for m in evidence["messages"]} == {"request", "response"}, "a full conversation"
    assert evidence["tool_results"] == [], "no tools on this assistant: none to record"
    assert evidence["hash"] and "seq" in evidence, "the capture is chained like every record"


def test_the_definition_the_run_used_is_recorded_with_it(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = start_run(c)

    evidence = c.get(f"/api/runs/{run['id']}/evidence").json()
    assert evidence["definition"]["name"] == "note-taker"
    assert "prompt:" in evidence["definition"]["yaml"], "the definition as it was when the run started"
    assert evidence["definition"]["version"] == evidence["version"]


def test_a_secret_in_the_captured_messages_comes_back_masked(studio):
    c = studio(auth())
    c.studio.secrets = [SECRET]
    c.post("/api/agents/save", json=FORM)
    run = start_run(c, request=f"the key is {SECRET}")

    body = c.get(f"/api/runs/{run['id']}/evidence").text
    assert SECRET not in body, "capture is redacted before it is hashed and stored"
    assert MASK in body


def test_the_evidence_of_a_run_is_served_as_chained_json_lines(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = start_run(c)

    lines = c.get(f"/api/runs/{run['id']}/evidence.jsonl")
    assert lines.status_code == 200
    records = [json.loads(line) for line in lines.text.splitlines() if line.strip()]
    assert records and all({"seq", "previous", "hash", "payload"} <= set(r) for r in records)
    assert all(r["previous"] == before["hash"] for before, r in zip(records, records[1:])), "each record chains to the one before it"


def test_the_activity_log_and_run_records_are_chained_and_a_checker_passes_them(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = start_run(c)

    actions, _ = c.studio.store.activity()
    assert all(a["hash"] and "previous" in a for a in actions), "every logged action is chained"
    assert c.studio.store.run(run["id"])["hash"], "the run record joins the same chain"

    check = c.get("/api/evidence/check").json()
    assert check["ok"] is True and check["broken_at"] is None and check["checked"] >= 3


def test_a_nested_assistant_run_is_captured_as_its_own_chained_record():
    s = Store("sqlite://")
    top = {"run": "note-taker/ui-1", "index": 0, "agent": "note-taker", "messages": [{"kind": "request"}]}
    nested = {"run": "note-taker/ui-1", "index": 1, "agent": "branch-sql", "messages": [{"kind": "response"}]}
    s.record_evidence("note-taker/ui-1", [top, nested])

    records = s.run_evidence("note-taker/ui-1")
    assert [r["ref"] for r in records] == ["note-taker/ui-1", "note-taker/ui-1#1"], "keyed on the same run identity"
    assert records[1]["previous"] == records[0]["hash"], "chained into the same picture, not a flat one"
    check = s.chain_check()
    assert check["ok"] is True and check["checked"] == 2


def test_an_edited_action_is_detected_at_its_record(tmp_path):
    s = Store(f"sqlite:///{(tmp_path / 'chain.db').as_posix()}")
    s.log("u1", "Person", "start_run", target="x/1", detail={"model": "test"})
    engine = create_engine(f"sqlite:///{(tmp_path / 'chain.db').as_posix()}")
    with engine.begin() as c:
        c.execute(text("UPDATE actions SET detail = '{\"model\": \"forged\"}'"))

    check = s.chain_check()
    assert check["ok"] is False and check["broken_at"] is not None
    assert "no longer matches" in check["why"]


def test_a_deleted_run_record_is_detected(tmp_path):
    s = Store(f"sqlite:///{(tmp_path / 'chain.db').as_posix()}")
    s.add_run("note-taker/ui-1", agent="note-taker", model="test", job_id=None)
    engine = create_engine(f"sqlite:///{(tmp_path / 'chain.db').as_posix()}")
    with engine.begin() as c:
        c.execute(text("DELETE FROM runs WHERE id = 'note-taker/ui-1'"))

    check = s.chain_check()
    assert check["ok"] is False and "gone" in check["why"]


def test_a_deletion_or_edit_in_the_chain_is_reported_at_the_record_where_it_breaks():
    from agents.runtime.evidence import ChainRecord, check_chain

    a = ChainRecord(seq=1, previous="", payload={"k": 1})
    b = ChainRecord(seq=2, previous=a.hash, payload={"k": 2})
    c = ChainRecord(seq=3, previous=b.hash, payload={"k": 3})
    assert check_chain([a, b, c]).ok and check_chain([a, b, c]).broken_at is None

    edited = ChainRecord(seq=2, previous=b.hash, payload={"k": "changed"}, hash=b.hash)
    broken = check_chain([a, edited, c])
    assert not broken.ok and broken.broken_at == 2

    removed = check_chain([a, c])
    assert not removed.ok and removed.broken_at == 3, "c points at b, which is gone"

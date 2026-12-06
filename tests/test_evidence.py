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

import pytest
from sqlalchemy import create_engine, select, text

from agents.state import Store
from agents.ui import server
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


def test_a_secret_that_json_escaping_changes_is_masked_in_the_capture_too(studio):
    """A secret holding a quote, backslash or newline takes a different form inside a JSON string; the capture's
    redaction must catch that form as well (the gap PR #5 closed for other paths)."""
    tricky = 'to"ken\\x\n'
    c = studio(auth())
    c.studio.secrets = [tricky]
    c.post("/api/agents/save", json=FORM)
    run = start_run(c, request=f"the key is {tricky}ok")

    body = c.get(f"/api/runs/{run['id']}/evidence").text
    assert tricky not in body, "the raw secret is not in the capture"
    assert tricky.replace('"', '\\"').replace("\\", "\\\\").replace("\n", "\\n") not in body, \
        "nor its JSON-escaped form, which is how it sits inside the stored JSON"
    assert MASK in body


def test_the_chain_check_needs_the_admin_role(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    start_run(c)

    as_auditor = c.post("/api/auth/dev", json={"user": "auditor"}).json()
    assert as_auditor["user"]["role"] == "user"
    refused = c.get("/api/evidence/check")
    assert refused.status_code == 403 and "admin" in refused.json()["error"]

    c.post("/api/auth/dev", json={"user": "admin"})
    allowed = c.get("/api/evidence/check")
    assert allowed.status_code == 200 and allowed.json()["ok"] is True


def test_a_failed_run_is_captured_too(studio, monkeypatch):
    """The runs that went wrong are the ones evidence is for: a run whose tool raises still gets its capture —
    the definition that ran, and the error in the outcome — chained like any other."""
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel
    from pydantic_ai.toolsets import FunctionToolset

    def boom(messages, info):
        raise RuntimeError("the tool is down")

    def with_boom(*args, **kw):
        return [FunctionToolset([boom])]

    monkeypatch.setattr(server, "build_toolsets", with_boom)
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = start_run(c)

    evidence = c.get(f"/api/runs/{run['id']}/evidence").json()
    assert evidence["agent"] == "note-taker" and evidence["version"], "the definition that ran is captured even on failure"
    assert evidence["hash"] and evidence["seq"], "and it is chained like every capture"
    check = c.studio.store.chain_check()
    assert check["ok"] is True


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


OUTER_WITH_TOOL = {**FORM, "name": "with-helper", "tools": ["helper"], "prompt": "Answer using the extra tool you have."}


def test_a_run_with_an_assistant_as_a_tool_captures_both_through_the_studio(studio, monkeypatch):
    """The capture path itself, not a hand-built payload list: an outer run whose tool runs another assistant.
    The nested capture names that assistant and its definition version, and the whole capture survives to /evidence."""
    import agents.runtime.definition as definition_module
    from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
    from pydantic_ai.models.function import FunctionModel

    from agents.runtime import agent_as_tool, load_agent

    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    tools_yaml = c.studio.folder.parent / "tools.yaml"
    tools_yaml.write_text("groups:\n  - title: Helpers\n    module: tests.test_evidence:helper_toolset\n"
                          "    tools: {helper: {label: Helper, runs: note-taker}}\n", encoding="utf-8")
    real_load_tools = definition_module.load_tools
    monkeypatch.setattr(definition_module, "load_tools", lambda *a, **k: real_load_tools(tools_yaml))
    saved = c.post("/api/agents/save", json=OUTER_WITH_TOOL)
    assert saved.status_code == 200, saved.json().get("error")
    inner = load_agent("note-taker", c.studio.folder)

    def inner_model(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "from the helper"})])

    def outer_model(messages, info):
        for m in messages:
            if isinstance(m, ModelRequest) and any(isinstance(p, ToolReturnPart) for p in m.parts):
                return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "done"})])
        return ModelResponse(parts=[ToolCallPart("helper", {"input": {"request": "hi", "files": []}})])

    def with_helper(*args, **kw):
        return [agent_as_tool(inner, model=FunctionModel(inner_model), runs=kw.get("runs"), name="helper")]

    monkeypatch.setattr(server, "build_toolsets", with_helper)
    run = c.post("/api/runs", json={"agent": "with-helper", "request": "Say something.", "model": "test"}).json()
    wait_for(c, run["id"])
    evidence = c.get(f"/api/runs/{run['id']}/evidence").json()
    assert evidence["agent"] == "with-helper" and evidence["version"], "the outer run's own capture"
    assert len(evidence["nested"]) == 1, "the nested assistant run is captured too"
    sub = evidence["nested"][0]
    assert sub["agent"] == "note-taker", "the nested record names the assistant that ran"
    assert sub["version"] and sub["version"] == inner.fingerprint("test"), "and its definition version"
    assert sub["messages"], "with its complete model messages"
    assert sub["previous"] == evidence["hash"], "chained after the run's own capture"
    check = c.studio.store.chain_check()
    assert check["ok"] is True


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


def test_a_checker_pass_passes_the_head_hash_out(tmp_path):
    s = Store(f"sqlite:///{(tmp_path / 'chain.db').as_posix()}")
    s.log("u1", "Person", "start_run", target="x/1")
    check = s.chain_check()
    assert check["ok"] is True and len(check["head"]) == 64, "the hash to anchor outside the database"
    assert s.chain_check(page=1)["checked"] == check["checked"], "a paged walk checks every record"


def test_honest_concurrent_writers_keep_one_chain(tmp_path):
    """The reviewer's reproduction: 8 threads x 40 Store.log calls on one SQLite file. Each writer reads the head
    and inserts under the chain lock (the head-row update), so the ledger stays one chain, not a forest."""
    import threading

    s = Store(f"sqlite:///{(tmp_path / 'chain.db').as_posix()}")

    def burst(n):
        for i in range(n):
            s.log(None, f"writer-{i}", "start_run", target="x/1", detail={"i": i})

    threads = [threading.Thread(target=burst, args=(40,)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not any(t.is_alive() for t in threads), "a writer deadlocked on the chain lock"

    check = s.chain_check()
    assert check["ok"] is True, f"the chain forked at {check['broken_at']}: {check['why']}"
    assert check["checked"] == 320


def test_a_forked_chain_write_is_refused_by_the_database(tmp_path):
    """The backstop under the lock: two records claiming the same predecessor cannot both be written, even by a
    writer that read the head outside the lock."""
    from datetime import datetime, timezone

    from sqlalchemy.exc import IntegrityError

    from agents.state import EVIDENCE

    s = Store(f"sqlite:///{(tmp_path / 'chain.db').as_posix()}")
    s.log("u1", "Person", "start_run", target="x/1")
    with s.engine.begin() as c:
        head = c.execute(select(EVIDENCE.c.hash).order_by(EVIDENCE.c.seq.desc()).limit(1)).scalar()
        c.execute(EVIDENCE.insert().values(kind="action", ref="x/1", previous=head, payload={"kind": "action", "forged": True},
                                           hash="0" * 64, created_at=datetime.now(timezone.utc)))
        with pytest.raises(IntegrityError):
            c.execute(EVIDENCE.insert().values(kind="action", ref="x/1", previous=head, payload={"kind": "action", "forged": "again"},
                                               hash="1" * 64, created_at=datetime.now(timezone.utc)))

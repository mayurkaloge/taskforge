import asyncio
import json
import threading
import time

import pytest

from tests.test_review import auth
from tests.test_users import FORM, studio, wait_for

PAID = {**FORM, "name": "paid", "model": "openai:gpt-4.1-mini", "limits": {"requests": 3, "cost_usd": 0.5}}


def test_a_prompt_or_description_too_long_is_refused(studio):
    c = studio(auth())
    for field, size in (("prompt", 50_001), ("description", 2_001), ("example", 4_001)):
        r = c.post("/api/agents/preview", json={**FORM, field: "x" * size})
        assert "at most" in (r.json()["error"] or "") and field in r.json()["error"], field
    assert c.post("/api/agents/preview", json={**FORM, "prompt": "x" * 50_000}).json()["error"] is None


@pytest.mark.parametrize("name, data, ok", [
    ("fake.txt", b"MZ\x90\x00\x03\x00\x00\x00PE", False),
    ("fake.csv", b"\x7fELF\x02\x01\x01", False),
    ("run.md", b"#!/bin/sh\nrm -rf /\n", False),
    ("bin.json", b"{\"a\": 1}\x00\x00\x00", False),
    ("fake.xlsx", b"just text", False),
    ("fake.pdf", b"not a pdf", False),
    ("good.csv", b"a,b\n1,2\n", True),
    ("utf16.txt", "a,b\n1,2\n".encode("utf-16"), True),
    ("good.xlsx", b"PK\x03\x04rest", True),
    ("good.pdf", b"%PDF-1.7\n...", True),
])
def test_an_upload_is_what_its_name_says(studio, name, data, ok):
    c = studio(auth())
    r = c.post("/api/upload", files={"file": (name, data, "application/octet-stream")})
    assert (r.status_code == 200) is ok, (name, r.json())


def test_a_change_sent_from_another_site_is_refused(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM, headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.post("/api/agents/save", json=FORM, headers={"Origin": "http://testserver"}).status_code == 200
    assert c.post("/api/agents/save", json={**FORM, "overwrite": True}).status_code == 200
    behind = {"Origin": "https://studio.example", "X-Forwarded-Host": "studio.example"}
    assert c.post("/api/agents/save", json={**FORM, "overwrite": True}, headers=behind).status_code == 200
    assert c.get("/api/agents", headers={"Origin": "https://evil.example"}).status_code == 200


def test_starts_from_many_threads_at_once_never_book_past_the_budget(studio, monkeypatch):
    from agents.ui import server as server_module

    monkeypatch.setattr(server_module, "run_agent", _never_ends)
    c = studio(auth())
    s = c.studio
    s.daily_budget = 3.0
    assert c.post("/api/agents/save", json=PAID).status_code == 200
    booked = s.reserved
    monkeypatch.setattr(s, "reserved", lambda: (booked(), time.sleep(0.01))[0])
    results, barrier = [], threading.Barrier(30)

    def one(i):
        barrier.wait()
        try:
            results.append(s.prepare("paid", f"r{i}", [], "openai:gpt-4.1-mini", None))
        except ValueError as e:
            results.append(e)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(30)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    accepted = [r for r in results if not isinstance(r, Exception)]
    refused = [r for r in results if isinstance(r, Exception)]
    assert len(accepted) == 6 and len(refused) == 24
    assert all("spending limit" in str(e) for e in refused)
    assert s.reserved() == pytest.approx(3.0) and not s._held


async def _never_ends(*args, **kw):
    await asyncio.sleep(3600)


def test_the_api_starts_a_run_and_its_events_are_written_as_it_goes(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "hi", "model": "test"}).json()
    assert wait_for(c, run["id"])["status"] == "ok"
    live = c.studio.runs[run["id"]]
    lines = (live.folder / "events.jsonl").read_text(encoding="utf-8").splitlines()
    assert lines == live.events and live._file.closed


def test_a_finished_run_leaves_memory_and_is_replayed_from_disk(studio):
    c = studio(auth())
    c.studio.forget_after = 0.05
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "hi", "model": "test"}).json()
    wait_for(c, run["id"])
    for _ in range(100):
        if run["id"] not in c.studio.runs:
            break
        time.sleep(0.02)
    assert run["id"] not in c.studio.runs
    events = [json.loads(line[6:]) for line in c.get(f"/api/runs/{run['id']}/events").text.splitlines() if line.startswith("data: {\"")]
    assert events[0]["type"] in ("queued", "started") and events[-1]["type"] == "done"
    assert next(r for r in c.get("/api/runs").json() if r["id"] == run["id"])["status"] == "ok"


def test_a_restart_reads_each_finished_runs_events_once(tmp_path, monkeypatch):
    from agents.state import Store

    store = Store(f"sqlite:///{(tmp_path / 's.db').as_posix()}")
    runs = tmp_path / "runs"
    for n in range(3):
        rid = f"a/ui-test-2026010{n}-000000-abc"
        store.add_run(rid, agent="a", model="test", job_id=None, parent_id=None, request="x", input={}, uploads=[], by=None)
        store.update_run(rid, status="ok")
        (runs / rid).mkdir(parents=True)
        (runs / rid / "events.jsonl").write_text(json.dumps({"type": "run_end"}) + "\n", encoding="utf-8")
    read = []
    real = __import__("agents.state", fromlist=["_events"])._events
    monkeypatch.setattr("agents.state._events", lambda path: read.append(path) or real(path))
    store.backfill_tool_calls(runs, {})
    assert len(read) == 3
    store.backfill_tool_calls(runs, {})
    Store(f"sqlite:///{(tmp_path / 's.db').as_posix()}").backfill_tool_calls(runs, {})
    assert len(read) == 3

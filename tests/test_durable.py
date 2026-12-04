import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest

from agents.state import Store
from agents.ui import server
from agents.ui.server import STOPPED_RUNNING, Studio

FORM = {"name": "note-taker", "description": "Answers in a sentence.", "model": "test", "output": "agents.outputs.answer:ANSWER",
        "tools": [], "checks": [], "prompt": "Answer in one sentence.", "limits": {"requests": 3, "cost_usd": 0.05}}


def _utc(**delta) -> datetime:
    return datetime.now(timezone.utc) + timedelta(**delta)


@pytest.fixture
def place(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    folder.mkdir()
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    db = f"sqlite:///{(tmp_path / 'studio.db').as_posix()}"

    def studio() -> Studio:
        return Studio("ddl:", folder=folder, skip_preflight=True, db=db)

    first = studio()
    text, error = first.to_yaml(FORM)
    assert not error
    (folder / "note-taker.yaml").write_text(text, encoding="utf-8")
    return {"studio": studio, "first": first, "folder": folder, "runs": tmp_path / "runs", "db": db}


async def _settle(studio: Studio, run_id: str) -> dict:
    for _ in range(400):
        row = studio.store.run(run_id)
        if row["status"] not in ("queued", "running") and not any(not t.done() for t in studio.tasks):
            return row
        await asyncio.sleep(0.01)
    raise AssertionError(f"{run_id} never finished: {studio.store.run(run_id)['status']}")


def _orphan(store: Store, run_id: str, *, status: str, model: str = "test", owner: str | None = "gone-host-1-abc",
            lease: datetime | None = None, reserved: float = 0.0, created: datetime | None = None, callback=None) -> None:
    store.add_run(run_id, agent="note-taker", model=model, job_id=store.create_job("x", "note-taker"), status=status)
    store.update_run(run_id, owner=owner, lease_until=lease or _utc(seconds=-5), reserved=reserved, callback=callback,
                     **({"created_at": created} if created else {}))


def test_a_run_is_claimed_once_and_only_when_nobody_holds_it(tmp_path):
    store = Store(f"sqlite:///{(tmp_path / 'studio.db').as_posix()}")
    _orphan(store, "note-taker/ui-expired", status="running")
    _orphan(store, "note-taker/ui-old", status="queued", owner=None, lease=None)
    _orphan(store, "note-taker/ui-live", status="running", owner="other", lease=_utc(seconds=60), reserved=0.3)
    _orphan(store, "note-taker/ui-done", status="ok")

    claimed = store.claim_orphans("me", _utc(seconds=90))
    assert sorted(r["id"] for r in claimed) == ["note-taker/ui-expired", "note-taker/ui-old"]
    assert all(r["owner"] == "me" for r in claimed)
    assert store.claim_orphans("someone-else", _utc(seconds=90)) == []
    assert store.held_by_others("me") == pytest.approx(0.3) and store.held_by_others("other") == 0

    assert store.release_leases("me") == 2
    assert len(store.claim_orphans("next", _utc(seconds=90), now=_utc(seconds=1))) == 2
    assert store.renew_leases("next", _utc(seconds=90)) == 2


def test_a_run_waiting_when_the_studio_stopped_is_started_again_by_the_next(place):
    async def go():
        first = place["first"]
        first.slots = asyncio.Semaphore(0)
        run = first.start("note-taker", "hello", [], "test", None)
        await asyncio.sleep(0.05)
        assert first.store.run(run.id)["status"] == "queued"
        await first.shutdown()
        row = first.store.run(run.id)
        assert row["status"] == "queued" and row["finished_at"] is None

        second = place["studio"]()
        assert second.recover() == {"resumed": [run.id], "continued": [], "failed": []}
        done = await _settle(second, run.id)
        assert done["status"] == "ok" and done["resumed"] == 1 and done["owner"] == second.instance
        events = [json.loads(x)["type"] for x in (place["runs"] / run.id / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert "resumed" in events and events[-1] == "done"
        assert second.recover() == {"resumed": [], "continued": [], "failed": []}

    asyncio.run(go())


def test_a_run_going_when_the_studio_stopped_fails_saying_why(place, monkeypatch):
    async def hangs(*a, **k):
        await asyncio.Event().wait()

    monkeypatch.setattr(server, "run_agent", hangs)

    async def go():
        first = place["first"]
        run = first.start("note-taker", "hello", [], "test", None)
        for _ in range(200):
            if first.store.run(run.id)["status"] == "running":
                break
            await asyncio.sleep(0.01)
        await first.shutdown()
        row = first.store.run(run.id)
        assert row["status"] == "failed" and row["error"] == STOPPED_RUNNING and row["finished_at"]
        assert (place["runs"] / run.id / "error.txt").read_text(encoding="utf-8") == STOPPED_RUNNING
        assert place["studio"]().recover() == {"resumed": [], "continued": [], "failed": []}

    asyncio.run(go())


def test_a_paid_run_a_crashed_studio_left_is_failed_at_its_cap(place):
    async def go():
        store = place["first"].store
        _orphan(store, "note-taker/ui-crashed", status="running", model="gateway:default", reserved=0.4)
        folder = place["runs"] / "note-taker" / "ui-crashed"
        folder.mkdir(parents=True)
        (folder / "events.jsonl").write_text(json.dumps({"type": "started", "depth": 0, "t": 1}) + "\n", encoding="utf-8")
        second = place["studio"]()
        assert second.recover() == {"resumed": [], "continued": [], "failed": ["note-taker/ui-crashed"]}
        row = store.run("note-taker/ui-crashed")
        assert row["status"] == "failed" and row["error"] == STOPPED_RUNNING
        assert row["cost"] == pytest.approx(0.4) and row["cost_estimated"]
        assert json.loads((folder / "cost.json").read_text(encoding="utf-8")) == {"cost": 0.4, "estimated": True}
        last = json.loads((folder / "events.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert last["type"] == "done" and not last["ok"]

    asyncio.run(go())


def test_a_waiting_run_is_failed_instead_when_it_cannot_be_what_was_asked_for(place):
    async def go():
        first = place["first"]
        first.slots = asyncio.Semaphore(0)
        changed = first.start("note-taker", "hello", [], "test", None)
        await asyncio.sleep(0.05)
        await first.shutdown()
        text, _ = first.to_yaml({**FORM, "prompt": "Answer in two sentences."})
        (place["folder"] / "note-taker.yaml").write_text(text, encoding="utf-8")
        _orphan(first.store, "note-taker/ui-stale", status="queued", created=_utc(hours=-2))

        second = place["studio"]()
        out = second.recover()
        assert sorted(out["failed"]) == sorted([changed.id, "note-taker/ui-stale"]) and out["resumed"] == []
        assert "has changed since it was asked for" in second.store.run(changed.id)["error"]
        assert "waited more than 60 minutes" in second.store.run("note-taker/ui-stale")["error"]

    asyncio.run(go())


def test_a_signed_callback_is_not_posted_unsigned_after_a_restart(place):
    async def go():
        store = place["first"].store
        _orphan(store, "note-taker/ui-hook", status="running",
                callback={"url": "http://hooks.example/x", "status": "pending", "signed": True})
        second = place["studio"]()
        posted = []
        second.webhook_transport = __import__("httpx").MockTransport(lambda r: posted.append(r))
        second.recover()
        await _settle(second, "note-taker/ui-hook")
        callback = store.run("note-taker/ui-hook")["callback"]
        assert callback["status"] == "failed" and "secret is never stored" in callback["error"] and posted == []

    asyncio.run(go())


def test_another_studios_held_caps_count_against_todays_budget(place):
    store = place["first"].store
    _orphan(store, "note-taker/ui-elsewhere", status="running", owner="other-host", lease=_utc(seconds=60), reserved=1.25)
    studio = place["studio"]()
    assert studio.reserved() == pytest.approx(1.25) and studio.load()["reserved"] == pytest.approx(1.25)
    assert studio.recover() == {"resumed": [], "continued": [], "failed": []}


def _scheduled(store: Store, job_id: str) -> str:
    return store.add_schedule(agent="note-taker", name="Daily notes", request="hello", model="test", every="day", at="09:00",
                              day=0, tz="UTC", enabled=True, created_by="builder", last_at=_utc(minutes=-1), last_job=job_id,
                              last_status="started")


def test_a_scheduled_run_resumed_by_the_next_studio_tells_its_schedule(place):
    async def go():
        first = place["first"]
        first.slots = asyncio.Semaphore(0)
        run = first.start("note-taker", "hello", [], "test", None)
        sid = _scheduled(first.store, run.job)
        await asyncio.sleep(0.05)
        await first.shutdown()
        assert first.store.schedule(sid)["last_status"] == "started"

        second = place["studio"]()
        assert second.recover()["resumed"] == [run.id]
        await _settle(second, run.id)
        s = second.store.schedule(sid)
        assert s["last_status"] == "ok" and s["failures"] == 0

    asyncio.run(go())


def test_a_scheduled_run_failed_after_a_restart_counts_as_a_failure_once(place):
    async def go():
        store = place["first"].store
        _orphan(store, "note-taker/ui-sched", status="running", model="gateway:default", reserved=0.1)
        sid = _scheduled(store, store.run("note-taker/ui-sched")["job_id"])
        second = place["studio"]()
        assert second.recover()["failed"] == ["note-taker/ui-sched"]
        s = store.schedule(sid)
        assert s["last_status"] == "failed" and s["failures"] == 1 and "open its work" in s["last_note"]
        second._schedule_outcome(s["last_job"], "note-taker/ui-sched", "failed")
        assert store.schedule(sid)["failures"] == 1

    asyncio.run(go())

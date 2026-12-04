from datetime import datetime, timedelta, timezone

import pytest

from agents.ui.schedules import clean, describe, next_time
from tests.test_review import auth
from tests.test_users import FORM, studio, wait_for

UTC = timezone.utc


def at(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(UTC)


def test_each_kind_of_schedule_runs_at_its_next_time_in_its_zone():
    ist = "Asia/Kolkata"
    after = at("2026-11-06T10:00:00+05:30")
    assert next_time({"every": "day", "at": "09:00", "day": 0, "tz": ist}, after) == at("2026-11-07T09:00:00+05:30")
    assert next_time({"every": "weekdays", "at": "09:00", "day": 0, "tz": ist}, after) == at("2026-11-09T09:00:00+05:30")
    assert next_time({"every": "week", "at": "18:30", "day": 4, "tz": ist}, after) == at("2026-11-06T18:30:00+05:30")
    assert next_time({"every": "month", "at": "07:00", "day": 1, "tz": ist}, after) == at("2026-12-01T07:00:00+05:30")
    assert next_time({"every": "hours", "at": "00:15", "day": 6, "tz": ist}, after) == at("2026-11-06T12:15:00+05:30")
    assert next_time({"every": "day", "at": "09:00", "day": 0, "tz": "UTC"}, after) == at("2026-11-06T09:00:00+00:00")
    assert describe({"every": "week", "at": "18:30", "day": 4, "tz": ist}) == "Every Friday at 18:30 (Asia/Kolkata)"


@pytest.mark.parametrize("form, why", [({"every": "yearly"}, "every is one of"), ({"every": "day", "at": "25:00"}, "time of day"),
                                       ({"every": "month", "day": 31}, "1 to 28"), ({"every": "hours", "day": 5}, "how many hours"),
                                       ({"every": "day", "tz": "Mars/Base"}, "no time zone")])
def test_a_schedule_that_cant_run_is_refused(form, why):
    with pytest.raises(ValueError, match=why):
        clean(form)


def fire(c, now=None):
    async def go():
        return c.studio.fire_due(now)
    return c.portal.call(go)


def test_the_scheduler_starts_a_schedule_as_its_maker_once_and_pauses_it_after_three_failures(studio):
    c = studio(auth())
    c.studio.scheduling = False
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    plan = {"name": "Daily notes", "request": "Write today's note.", "model": "test", "every": "day", "at": "09:00"}
    c.post("/api/auth/dev", json={"user": "auditor"})
    assert c.post("/api/agents/note-taker/schedules/save", json=plan).status_code == 403
    c.post("/api/auth/dev", json={"user": "builder"})
    paid = c.post("/api/agents/note-taker/schedules/save", json={**plan, "model": "openai:gpt-4.1"})
    assert paid.status_code == 400
    s = c.post("/api/agents/note-taker/schedules/save", json=plan).json()
    assert "error" not in s, s
    assert s["enabled"] and s["when"] == "Every day at 09:00 (Asia/Kolkata)" and s["by"] == "Builder" and s["next_at"] > datetime.now(UTC).timestamp()

    store = c.studio.store
    now = datetime.now(UTC)
    store.update_schedule(s["id"], next_at=now - timedelta(days=3))
    assert fire(c, now) == [s["id"]] and fire(c, now) == []
    after = store.schedule(s["id"])
    assert after["last_status"] == "started" and after["next_at"] > now.timestamp()
    job = store.job(after["last_job"])
    assert job["title"].startswith("Daily notes · ") and job["created_by"] == "dev:builder"
    wait_for(c, job["runs"][0]["id"])
    assert store.schedule(s["id"])["last_status"] == "ok"
    assert any(a["action"] == "scheduled_run" and a["user_name"] == "Scheduler, for Builder" for a in store.actions(limit=20))

    c.post("/api/auth/dev", json={"user": "admin"})
    assert c.post("/api/agents/note-taker/schedules/save", json={**plan, "id": s["id"], "request": "Other."}).status_code == 403
    assert c.post(f"/api/schedules/{s['id']}/switch", json={"enabled": False}).json()["enabled"] is False
    assert fire(c, datetime.now(UTC) + timedelta(days=2)) == []
    assert c.post(f"/api/schedules/{s['id']}/switch", json={"enabled": True}).json()["enabled"] is True

    store.update_schedule(s["id"], model="openai:gpt-4.1")
    for i in range(3):
        store.update_schedule(s["id"], next_at=datetime.now(UTC) - timedelta(minutes=1))
        assert fire(c) == [s["id"]]
    paused = store.schedule(s["id"])
    assert not paused["enabled"] and paused["failures"] == 3 and "Paused after 3 failed runs" in paused["last_note"] and "Certified" in paused["last_note"]

    c.post("/api/auth/dev", json={"user": "builder"})
    assert c.post(f"/api/schedules/{s['id']}/delete", json={}).json() == {"deleted": s["id"]}
    assert c.get("/api/agents/note-taker/schedules").json() == []

import io
import json
import logging
import time
from datetime import datetime, timedelta, timezone

import pytest
from starlette.testclient import TestClient

from agents import metrics
from agents.runtime.logs import configure_logging, run_context
from agents.runtime.redaction import install_redaction
from agents.state import Store
from agents.ui import server
from agents.ui.server import Studio, create_app
from tests.conftest import copy_assistants

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
DAY = 86400.0
FORM = {"name": "note-taker", "description": "Answers in a sentence.", "model": "test", "output": "agents.outputs.answer:ANSWER",
        "tools": [], "checks": [], "prompt": "Answer in one sentence.", "limits": {"requests": 3, "cost_usd": 0.05}}


def run(i, *, agent="a", status="ok", version="v1", served="m-1", model="gateway:default", accepted=False, cost=0.01,
        requests=2, ago_days=3.0, seconds=10.0, kind="work", callback=None, check_retries=0, tool_errors=0):
    created = NOW.timestamp() - ago_days * DAY
    return {"id": f"{agent}/ui-{i}", "agent": agent, "model": model, "served": served, "version": version, "status": status,
            "accepted": accepted, "cost": cost, "cost_estimated": False, "requests": requests, "created_at": created,
            "finished_at": created + seconds, "callback": callback, "kind": kind, "check_retries": check_retries, "tool_errors": tool_errors}


def test_the_store_gives_each_run_its_retries_tool_errors_and_kind_of_job(tmp_path):
    store = Store(f"sqlite:///{(tmp_path / 'studio.db').as_posix()}")
    job = store.create_job("work", "a")
    evaluation = store.create_job("Evaluation of a", "a", kind="evaluation")
    store.add_run("a/ui-1", agent="a", model="test", job_id=job)
    store.add_run("a/ui-2", agent="a", model="test", job_id=evaluation)
    store.add_run("b/ui-3", agent="b", model="test", job_id=None)
    store.add_run("a/ui-old", agent="a", model="test", job_id=job)
    store.update_run("a/ui-old", created_at=NOW - timedelta(days=60), status="ok")
    store.add_checks("a/ui-1", [{"type": "checks", "agent": "a", "depth": 1, "passed": False, "checks": ["x"], "failed": ["x"]},
                                {"type": "checks", "agent": "a", "depth": 1, "passed": False, "checks": ["x"], "failed": ["x"]},
                                {"type": "checks", "agent": "a", "depth": 1, "passed": True, "checks": ["x"], "failed": []}])
    store.add_tool_calls("a/ui-1", [{"type": "tool_call", "id": 1, "tool": "t", "args": {}},
                                    {"type": "tool_result", "id": 1, "ok": False, "preview": "boom"},
                                    {"type": "tool_call", "id": 2, "tool": "t", "args": {}},
                                    {"type": "tool_result", "id": 2, "ok": True}], {})
    store.update_run("a/ui-1", status="ok", cost=0.02, requests=3, served="m-1", version="v1")

    rows = {r["id"]: r for r in store.metric_runs(NOW - timedelta(days=30), "a")}
    assert set(rows) == {"a/ui-1", "a/ui-2"}
    one = rows["a/ui-1"]
    assert one["check_retries"] == 2 and one["tool_errors"] == 1 and one["kind"] == "work"
    assert one["served"] == "m-1" and one["version"] == "v1" and one["finished_at"] >= one["created_at"]
    assert rows["a/ui-2"]["kind"] == "evaluation" and rows["a/ui-2"]["check_retries"] == 0
    assert {r["agent"] for r in store.metric_runs(NOW - timedelta(days=30))} == {"a", "b"}


def test_figures_per_version_served_model_and_day_leave_evaluations_out():
    runs = [run(1, version="v1", served="m-1", accepted=True, ago_days=5, seconds=10, check_retries=1),
            run(2, version="v1", served="m-1", status="declined", ago_days=5, seconds=20),
            run(3, version="v2", served="m-2", accepted=False, ago_days=2, seconds=30, tool_errors=2),
            run(4, version="v2", served="m-2", status="failed", cost=None, ago_days=2, seconds=40,
                callback={"status": "failed", "url": "https://x"}),
            run(5, version="v2", served="m-2", kind="evaluation", ago_days=1)]
    reports = [{"fingerprint": "v1", "cases": 4, "cases_passed": 3, "finished": 10.0, "complete": True},
               {"fingerprint": "v2", "cases": 4, "cases_passed": 1, "finished": 20.0},
               {"fingerprint": "v2", "cases": 4, "cases_passed": 2, "finished": 30.0}]
    since = NOW.timestamp() - 7 * DAY
    m = metrics.agent_metrics("a", runs, reports, since, NOW.timestamp())

    t = m["totals"]
    assert m["evaluation_runs"] == 1 and t["runs"] == 4 and t["finished"] == 4
    assert (t["ok"], t["declined"], t["failed"], t["accepted"]) == (2, 1, 1, 1)
    assert t["acceptance_rate"] == 0.5 and t["decline_rate"] == 0.25 and t["failure_rate"] == 0.25
    assert t["cost"] == 0.03 and t["cost_per_run"] == 0.01 and t["requests"] == 8
    assert t["seconds_p50"] == 25.0 and t["seconds_p95"] == 38.5
    assert t["check_retries"] == 1 and t["tool_errors"] == 2 and t["callback_failures"] == 1

    v1, v2 = m["by_version"]
    assert v1["version"] == "v1" and v1["runs"] == 2 and v1["acceptance_rate"] == 1.0 and v1["evaluation"]["pass_rate"] == 0.75
    assert v2["version"] == "v2" and v2["acceptance_rate"] == 0.0 and v2["evaluation"]["cases_passed"] == 2
    assert v1["first_seen"] < v2["first_seen"]
    assert [s["served"] for s in m["by_served"]] == ["m-1", "m-2"]
    assert len(m["by_day"]) == 8 and sum(d["runs"] for d in m["by_day"]) == 4
    assert [d["runs"] for d in m["by_day"] if d["runs"]] == [2, 2]
    assert [e["version"] for e in m["evaluations"]] == ["v1", "v2"]


def test_figures_of_no_runs_are_empty_not_errors():
    m = metrics.agent_metrics("a", [], [], NOW.timestamp() - DAY, NOW.timestamp())
    assert m["totals"]["runs"] == 0 and m["totals"]["acceptance_rate"] is None and m["totals"]["seconds_p50"] is None
    assert m["by_version"] == [] and len(m["by_day"]) == 2


def sig(runs, budget=5.0, spent=0.0, reserved=0.0):
    return metrics.signals(runs, daily_budget=budget, spent_today=spent, reserved=reserved, now=NOW.timestamp())


def kinds(found):
    return [(s["kind"], s["agent"], s["severity"]) for s in found]


def test_the_budget_signal_warns_at_80_percent_and_is_critical_at_the_cap():
    assert sig([], spent=3.0, reserved=0.9) == []
    assert kinds(sig([], spent=3.0, reserved=1.0)) == [("budget_near_cap", None, "warning")]
    found = sig([], spent=4.0, reserved=1.5)
    assert kinds(found) == [("budget_near_cap", None, "critical")] and "110%" in found[0]["message"]
    assert sig([], budget=0, spent=1.0) == []


def test_three_failures_in_a_row_are_a_streak_and_a_success_ends_it():
    failing = [run(1), run(2, status="failed"), run(3, status="interrupted"), run(4, status="failed")]
    found = sig(failing)
    assert kinds(found) == [("failure_streak", "a", "critical")] and found[0]["detail"] == {"runs": 3, "latest": "a/ui-4"}
    assert sig(failing + [run(5)]) == []
    assert sig(failing[:3]) == []
    assert sig([run(i, status="failed", kind="evaluation") for i in range(5)]) == []


def test_an_acceptance_drop_after_a_version_change_needs_enough_reviewed_results():
    old = [run(i, version="v1", accepted=True, ago_days=10) for i in range(5)]
    new = [run(10 + i, version="v2", accepted=i < 2, ago_days=3) for i in range(5)]
    found = sig(old + new)
    assert kinds(found) == [("acceptance_drop", "a", "warning")]
    assert found[0]["detail"]["acceptance"] == 0.4 and found[0]["detail"]["previous_acceptance"] == 1.0
    assert sig(old + new[:4]) == []
    fresh = [run(10 + i, version="v2", ago_days=0.2) for i in range(5)]
    assert sig(old + fresh) == []
    assert sig(old + [run(10 + i, version="v2", accepted=i < 4, ago_days=3) for i in range(5)]) == []


def test_a_change_of_the_model_that_answers_is_signalled_for_a_week():
    runs = [run(1, served="m-1", ago_days=6), run(2, served="m-1", ago_days=5), run(3, served="m-2", ago_days=4), run(4, served="m-2", ago_days=3)]
    found = sig(runs)
    assert kinds(found) == [("served_model_change", "a", "warning")]
    assert found[0]["detail"] == {"model": "gateway:default", "served": "m-2", "previous": "m-1", "since_run": "a/ui-3"}
    assert sig([run(1, served="m-1", ago_days=20), run(2, served="m-2", ago_days=10), run(3, served="m-2", ago_days=1)]) == []
    assert sig([run(1, served="m-1", model="x"), run(2, served="m-2", model="y")]) == []


def test_callbacks_that_failed_in_the_last_day_are_signalled():
    failed = {"status": "failed", "url": "https://x", "error": "HTTP 500"}
    found = sig([run(1, callback=failed, ago_days=0.5), run(2, callback={"status": "delivered"}, ago_days=0.5),
                 run(3, callback=failed, ago_days=3)])
    assert kinds(found) == [("callback_failures", "a", "warning")] and found[0]["detail"] == {"runs": ["a/ui-1"], "count": 1}


def test_signals_come_worst_first():
    runs = [run(i, status="failed") for i in range(3)] + [run(9, agent="b", callback={"status": "failed"}, ago_days=0.1)]
    assert [s["kind"] for s in sig(runs, spent=4.5)] == ["failure_streak", "budget_near_cap", "callback_failures"]
    assert [s["severity"] for s in sig(runs, spent=4.5)] == ["critical", "warning", "warning"]


@pytest.fixture
def json_log():
    root = logging.getLogger()
    before = list(root.handlers), root.level, logging.getLogger("agents").level
    stream = io.StringIO()
    configure_logging("json", "INFO", stream)
    yield stream
    for h in list(root.handlers):
        if h not in before[0]:
            root.removeHandler(h)
    root.setLevel(before[1])
    logging.getLogger("agents").setLevel(before[2])


def lines(stream):
    return [json.loads(x) for x in stream.getvalue().splitlines() if x.strip()]


def test_a_log_line_names_the_run_it_was_written_for_and_hides_secrets(json_log):
    install_redaction(["sk-secret-123"])
    log = logging.getLogger("agents.test")
    log.info("outside")
    with run_context("a/ui-1", "a"):
        log.info("key %s used", "sk-secret-123", extra={"fields": {"url": "https://x?key=sk-secret-123", "n": 2}})
        try:
            raise RuntimeError("failed with sk-secret-123")
        except RuntimeError:
            log.exception("boom")
    logging.getLogger("agents.test").debug("not at INFO")
    out = lines(json_log)
    assert [x["msg"] for x in out] == ["outside", "key <REDACTED> used", "boom"]
    assert "run_id" not in out[0]
    assert out[1]["run_id"] == "a/ui-1" and out[1]["agent"] == "a" and out[1]["level"] == "info" and out[1]["logger"] == "agents.test"
    assert out[1]["url"] == "https://x?key=<REDACTED>" and out[1]["n"] == 2
    assert "RuntimeError" in out[2]["exc"] and "sk-secret-123" not in json_log.getvalue()
    assert datetime.fromisoformat(out[0]["t"]).tzinfo is not None


def test_logging_is_set_up_once_and_refuses_unknown_settings(json_log):
    configure_logging("json", "INFO", json_log)
    logging.getLogger("agents.test").warning("once")
    assert [x["msg"] for x in lines(json_log)] == ["once"]
    with pytest.raises(ValueError, match="json or text"):
        configure_logging("xml")
    with pytest.raises(ValueError, match="STUDIO_LOG_LEVEL"):
        configure_logging("json", "LOUD")


@pytest.fixture
def client(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    copy_assistants(folder)
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    with TestClient(create_app(Studio("ddl:", folder=folder, secrets=["sk-secret-123"]))) as c:
        c.folder, c.runs = folder, tmp_path / "runs"
        yield c


def finish(client, request="hello"):
    run_id = client.post("/api/runs", json={"agent": "note-taker", "request": request, "model": "test"}).json()["id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as r:
        for _ in r.iter_lines():
            pass
    return run_id


def test_a_studio_run_shows_in_the_assistants_figures_and_its_log_lines(client, json_log):
    install_redaction(["sk-secret-123"])
    client.post("/api/agents/save", json=FORM)
    first = finish(client)
    client.post(f"/api/runs/{first}/accept", json={"accepted": True})
    finish(client)

    m = client.get("/api/agents/note-taker/metrics?days=7").json()
    assert m["agent"] == "note-taker" and m["totals"]["runs"] == 2 and m["totals"]["ok"] == 2 and m["totals"]["accepted"] == 1
    assert m["totals"]["acceptance_rate"] == 0.5 and m["totals"]["seconds_p50"] is not None
    assert len(m["by_version"]) == 1 and m["by_version"][0]["version"] and m["by_served"][0]["served"] == "test"
    assert len(m["by_day"]) in (8, 9) and m["by_day"][-1]["runs"] == 2
    assert client.get("/api/agents/note-taker/metrics?days=0").status_code == 400
    assert client.get("/api/agents/note-taker/metrics?days=x").status_code == 400

    events = [x for x in lines(json_log) if x.get("event") in ("run_started", "run_finished")]
    assert [(x["event"], x["run_id"]) for x in events][:2] == [("run_started", first), ("run_finished", first)]
    done = events[1]
    assert done["agent"] == "note-taker" and done["status"] == "ok" and done["seconds"] >= 0 and done["served"] == "test"
    assert client.get("/api/signals").json() == {"signals": []}
    assert client.get("/api/debug/status").json()["signals"] == []


def test_a_failure_streak_is_logged_once_as_a_signal(client, json_log, monkeypatch):
    client.post("/api/agents/save", json=FORM)

    async def broken(*a, **k):
        raise RuntimeError("model down, key sk-secret-123")

    monkeypatch.setattr(server, "run_agent", broken)
    for _ in range(4):
        finish(client)
    found = client.get("/api/signals").json()["signals"]
    assert [(s["kind"], s["agent"]) for s in found] == [("failure_streak", "note-taker")] and found[0]["detail"]["runs"] == 4
    logged = [x for x in lines(json_log) if x.get("event") == "signal"]
    assert len(logged) == 1 and logged[0]["kind"] == "failure_streak" and logged[0]["level"] == "warning"
    assert [x["level"] for x in lines(json_log) if x.get("event") == "run_finished"] == ["warning"] * 4
    assert "sk-secret-123" not in json_log.getvalue()
    assert client.get("/api/signals?agent=other").json() == {"signals": []}

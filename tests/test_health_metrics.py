import pytest
from starlette.testclient import TestClient

from agents.ui import prometheus
from agents.ui import server
from agents.ui.server import Studio, create_app
from tests.conftest import copy_assistants

FORM = {"name": "note-taker", "description": "Answers in a sentence.", "model": "test", "output": "agents.outputs.answer:ANSWER",
        "tools": [], "checks": [], "prompt": "Answer in one sentence.\nNo lists.", "limits": {"requests": 3, "cost_usd": 0.05}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    copy_assistants(folder)
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    studio = Studio("ddl:", folder=folder, secrets=["s3cret-value"])
    with TestClient(create_app(studio)) as c:
        c.studio = studio
        yield c


def test_health_is_open_and_carries_nothing(client):
    assert client.get("/healthz").status_code == 200
    assert client.get("/healthz").json() == {"status": "ok"}


def test_ready_answers_when_the_database_does(client):
    assert client.get("/readyz").status_code == 200
    assert client.get("/readyz").json() == {"status": "ok", "database": "ok"}


def test_ready_shows_an_unreachable_database_but_never_why(client, monkeypatch):
    def down(self):
        raise RuntimeError("could not connect to postgres://studio:its-password@db.internal:5432/studio")

    monkeypatch.setattr(type(client.studio.store), "ready", down)
    r = client.get("/readyz")
    assert r.status_code == 503 and r.json() == {"status": "unavailable", "database": "unreachable"}
    assert "postgres" not in r.text and "password" not in r.text and "db.internal" not in r.text


def test_metrics_refuse_an_unsigned_caller(client, monkeypatch):
    monkeypatch.setattr(client.studio.auth, "user", lambda cookies: None)
    assert client.get("/metrics").status_code == 401
    assert client.get("/metrics", headers={"Authorization": "Bearer stk_not-a-token"}).status_code == 401


def test_metrics_answer_a_signed_in_caller_and_a_bearer_token(client):
    assert client.get("/metrics").status_code == 200
    token = client.post("/api/tokens", json={"name": "scrape", "role": "user"}).json()["token"]
    r = client.get("/metrics", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200 and r.text.startswith("# HELP")
    assert r.headers["content-type"].startswith("text/plain")


def test_metrics_count_runs_and_leak_no_user_content(client):
    client.post("/api/agents/save", json=FORM)
    run_id = client.post("/api/runs", json={"agent": "note-taker", "request": "hello", "model": "test"}).json()["id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as r:
        list(r.iter_lines())

    text = client.get("/metrics").text
    assert 'taskforge_runs{kind="work",status="ok"} 1' in text
    assert "taskforge_run_duration_seconds_count" in text and "taskforge_run_duration_seconds_sum" in text
    assert "taskforge_run_requests_sum" in text
    assert "taskforge_budget_daily_cap_usd 5" in text and "taskforge_budget_spent_today_usd" in text
    assert "note-taker" not in text and "s3cret" not in text


def test_render_counts_everything_the_runs_table_says():
    runs = [{"kind": "evaluation", "status": "ok", "cost": 0.01, "requests": 2, "created_at": 1.0, "finished_at": 3.0,
             "check_retries": 0, "tool_errors": 1},
            {"kind": None, "status": "failed", "cost": None, "requests": None, "created_at": 2.0, "finished_at": None,
             "check_retries": 2, "tool_errors": 0}]
    text = prometheus.render(runs, window_days=30, daily_budget=5.0, spent_today=0.01, reserved=0.25)
    assert 'taskforge_runs{kind="evaluation",status="ok"} 1' in text
    assert 'taskforge_runs{kind="work",status="failed"} 1' in text
    assert 'taskforge_run_duration_seconds_count{kind="evaluation"} 1' in text
    assert 'taskforge_run_duration_seconds_sum{kind="evaluation"} 2' in text
    assert 'taskforge_run_duration_seconds_max{kind="evaluation"} 2' in text
    assert 'taskforge_run_cost_usd_sum{kind="evaluation"} 0.01' in text
    assert 'taskforge_run_requests_sum{kind="evaluation"} 2' in text
    assert "taskforge_check_retries 2" in text and "taskforge_tool_errors 1" in text
    assert "taskforge_budget_daily_cap_usd 5" in text
    assert "taskforge_budget_spent_today_usd 0.01" in text
    assert "taskforge_budget_reserved_usd 0.25" in text


def test_render_escapes_label_values():
    runs = [{"kind": "work", "status": 'o"k', "cost": None, "requests": None, "created_at": 1.0, "finished_at": 2.0,
             "check_retries": 0, "tool_errors": 0}]
    text = prometheus.render(runs, window_days=30, daily_budget=0, spent_today=0, reserved=0)
    assert 'taskforge_runs{kind="work",status="o\\"k"} 1' in text

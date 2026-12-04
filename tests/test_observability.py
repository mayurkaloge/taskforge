import json
import re
import time

import pytest
from pydantic_ai.models.openai import OpenAIChatModel
from starlette.testclient import TestClient

from agents.evals import all_cases, new_report, save_report, served_in, trust, write_cases
from agents.models import HEADERS, build_model, correlation_headers
from agents.runtime import load_definition
from agents.runtime import definition as definition_module
from agents.runtime import skills as skills_module
from agents.state import Store
from agents.ui import server
from agents.ui.server import Studio, create_app
from tests.conftest import copy_assistants

ENV = {"LLM_GATEWAY_URL": "http://gw.example/v1/", "LLM_GATEWAY_KEY": "gw-test-key", "LLM_GATEWAY_MODEL": "big-model",
       "OLLAMA_BASE_URL": "http://ollama.example:11434"}
FORM = {"name": "note-taker", "description": "Answers in a sentence.", "model": "test", "output": "agents.outputs.answer:ANSWER",
        "tools": [], "checks": [], "prompt": "Answer in one sentence.", "limits": {"requests": 3, "cost_usd": 0.05}}
TRACE = "0af7651916cd43dd8448eb211c80319c"


def test_every_request_of_a_run_carries_its_id_version_user_and_trace(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    headers = correlation_headers("checker/ui-test-1", "checker", "abc123", "oidc:42", TRACE)
    assert set(headers) == set(HEADERS)
    assert headers["X-Run-Id"] == "checker/ui-test-1" and headers["X-Agent-Version"] == "abc123" and headers["X-User"] == "oidc:42"
    assert re.fullmatch(rf"00-{TRACE}-[0-9a-f]{{16}}-01", headers["traceparent"])
    assert "X-User" not in correlation_headers("r", "a")
    assert re.fullmatch(r"00-[0-9a-f]{32}-[0-9a-f]{16}-01", correlation_headers("r", "a")["traceparent"])
    with pytest.raises(ValueError, match="32 hex digits"):
        correlation_headers("r", "a", trace_id="nope")
    assert correlation_headers("r\n\x00", "a")["X-Run-Id"] == "r??"

    model = build_model("gateway:default", headers)
    assert isinstance(model, OpenAIChatModel) and model.model_name == "big-model"
    sent = model.client.default_headers
    assert all(sent[k] == v for k, v in headers.items())
    assert model.client.api_key == "gw-test-key" and str(model.client.base_url).rstrip("/") == "http://gw.example/v1"
    assert "gw-test-key" not in json.dumps(headers)
    assert build_model("ollama:gemma4", headers).client.default_headers["X-Agent"] == "checker"
    assert build_model("gateway:default").client.default_headers.get("X-Run-Id") is None
    assert build_model("test", headers) == "test"


@pytest.fixture
def client(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    copy_assistants(folder)
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    with TestClient(create_app(Studio("ddl:", folder=folder))) as c:
        c.folder, c.runs = folder, tmp_path / "runs"
        yield c


def test_a_run_records_its_trace_which_model_answered_and_every_check(client):
    client.post("/api/agents/save", json=FORM)
    run_id = client.post("/api/runs", json={"agent": "note-taker", "request": "hello", "model": "test"}).json()["id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:") and line[5:].strip() != "{}"]
    store = Store(f"sqlite:///{(client.runs / 'studio.db').as_posix()}")
    record = store.run(run_id)
    assert record["served"] == "test" and re.fullmatch(r"[0-9a-f]{32}", record["trace_id"])
    assert events[0]["trace"] == record["trace_id"]
    assert json.loads((client.runs / run_id / "input.json").read_text(encoding="utf-8"))["trace"] == record["trace_id"]
    assert json.loads((client.runs / run_id / "run.json").read_text(encoding="utf-8"))["served"] == ["test"]
    ends = [e for e in events if e["type"] == "run_end"]
    assert ends and ends[0]["served"] == ["test"]
    checks = store.checks(run_id)
    assert checks and checks[0]["agent"] == "note-taker" and checks[0]["passed"] and checks[0]["failed"] == [] and checks[0]["depth"] == 1
    assert isinstance(checks[0]["checks"], list)


def test_checks_are_kept_per_run_with_the_ones_that_failed_and_counted_per_assistant(tmp_path):
    store = Store(f"sqlite:///{(tmp_path / 'studio.db').as_posix()}")
    store.add_run("a/ui-1", agent="a", model="test", job_id=None)
    events = [{"type": "checks", "agent": "a", "depth": 1, "t": 1.0, "passed": False, "checks": ["cites", "answers"],
               "failed": ["cites"], "issues": ["no citation"]},
              {"type": "checks", "agent": "a", "depth": 1, "t": 2.0, "passed": True, "checks": ["cites", "answers"], "failed": [], "issues": []},
              {"type": "checks", "agent": "inner", "depth": 2, "in_call": 7, "t": 1.5, "passed": True, "checks": ["x"], "failed": [],
               "issues": [], "declined": "not mine"},
              {"type": "tool_call", "id": 7, "tool": "inner", "args": {}}]
    assert store.add_checks("a/ui-1", events) == 3
    rows = store.checks("a/ui-1")
    assert [r["passed"] for r in rows] == [False, True, True] and rows[0]["failed"] == ["cites"] and rows[2]["in_call"] == 7
    assert rows[2]["declined"] == "not mine"
    stats = {(s["agent"], s["check"]): s for s in store.check_stats()}
    assert stats[("a", "cites")]["runs"] == 2 and stats[("a", "cites")]["failed"] == 1 and stats[("a", "cites")]["last_failed"] == 1.0
    assert stats[("a", "answers")]["failed"] == 0 and stats[("inner", "x")]["runs"] == 1
    assert [s["check"] for s in store.check_stats(agent="inner")] == ["x"]

    store.add_run("a/ui-2", agent="a", model="test", job_id=None, status="ok")
    folder = tmp_path / "runs" / "a" / "ui-2"
    folder.mkdir(parents=True)
    (folder / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events[:1]), encoding="utf-8")
    assert store.backfill_checks(tmp_path / "runs") == 1 and store.backfill_checks(tmp_path / "runs") == 0
    assert len(store.checks("a/ui-2")) == 1


def test_errors_survive_a_restart_and_the_oldest_go(tmp_path, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'studio.db').as_posix()}"
    store = Store(url)
    store.add_error("run x", "it broke")
    store.add_error("POST /api/runs", "no such agent", refused=True)
    again = Store(url)
    errors = again.errors()
    assert [e["where"] for e in errors] == ["POST /api/runs", "run x"] and errors[0]["refused"] and not errors[1]["refused"]
    assert errors[0]["t"] >= errors[1]["t"] > 0
    monkeypatch.setattr(Store, "KEEP_ERRORS", 3)
    for n in range(5):
        again.add_error("w", f"e{n}")
    assert [e["error"] for e in again.errors()] == ["e4", "e3", "e2"]


def test_the_studio_keeps_its_errors_in_the_store(client):
    assert client.post("/api/runs", json={"agent": "nope", "request": "x"}).status_code == 400
    errors = client.get("/api/debug/status").json()["errors"]
    assert errors and errors[0]["refused"] and errors[0]["where"] == "POST /api/runs"
    assert Store(f"sqlite:///{(client.runs / 'studio.db').as_posix()}").errors()[0]["where"] == "POST /api/runs"
    assert client.get("/api/debug/status").json()["check_stats"] == []


def assistant(folder, name="checker"):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.yaml"
    path.write_text(f"name: {name}\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt: Check it.\nlimits: {{requests: 3, cost_usd: 0.05}}\n",
                    encoding="utf-8")
    return path


def test_a_certification_lapses_when_another_model_answers_behind_the_same_name(tmp_path):
    cases, root = tmp_path / "cases", tmp_path / "reports"
    d = load_definition(assistant(tmp_path / "defs"))
    write_cases("checker", [{"name": "one", "request": "Check this.", "expect": [{"contains": "ok"}]}], cases)
    r = new_report(d, d.model, all_cases("checker", cases), "test")
    r.update(cases=1, cases_passed=1, finished=time.time(), complete=True, served="model-a")
    save_report(r, root / "checker" / "r1")
    assert trust(d, cases, root)["status"] == "certified"
    assert trust(d, cases, root, served="model-a")["status"] == "certified"
    t = trust(d, cases, root, served="model-b")
    assert t["status"] == "changed" and t["served_change"] == {"certified_on": "model-a", "now": "model-b"}
    assert t["last"]["served"] == "model-a"
    assert served_in(["model-a,model-b", "model-a", None, ""]) == "model-a,model-b" and served_in([None]) is None


@pytest.fixture
def studio(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    folder.mkdir()
    monkeypatch.setattr(definition_module, "DEFAULT_FOLDER", folder)
    monkeypatch.setattr(skills_module, "DEFAULT_SKILLS", tmp_path / "skills")
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    s = Studio("ddl:", folder=folder, skip_preflight=True)
    s.cases_dir, s.reports_dir, s.skills_dir = tmp_path / "cases", tmp_path / "reports", tmp_path / "skills"
    with TestClient(create_app(s)) as c:
        c.studio, c.folder = s, folder
        yield c


def test_an_evaluation_records_what_answered_and_the_studio_notices_a_change(studio):
    assistant(studio.folder, "checker")
    studio.post("/api/agents/checker/cases", json={"cases": [{"name": "first", "request": "Check it.", "expect": [{"not_contains": "zz"}]}]})
    assert studio.post("/api/agents/checker/evals", json={"model": "test", "max_cost": 1}).status_code == 200
    for _ in range(100):
        state = studio.get("/api/agents/checker/evals").json()
        if state["running"]["done"]:
            break
        time.sleep(0.1)
    assert state["reports"][0]["served"] == "test" and state["trust"]["status"] == "certified"
    store = studio.studio.store
    assert store.last_served("checker", "test") == "test"
    store.add_run("checker/ui-later", agent="checker", model="test", job_id=None, status="ok")
    store.update_run("checker/ui-later", served="test-v2")
    t = studio.get("/api/agents/checker/evals").json()["trust"]
    assert t["status"] == "changed" and t["served_change"]["now"] == "test-v2"
    ready = {r["item"]: r for r in studio.studio.trust(studio.studio._agent("checker"))["readiness"]}
    assert "now answers as test-v2, not test" in ready["evaluated"]["text"]

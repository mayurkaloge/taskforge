import inspect
import json
import shutil
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from starlette.testclient import TestClient

from agents.runtime import DefinitionError, ToolRegistry, listen, load_definition, load_tools, run_agent, total_cost
from agents.runtime.definition import DEFAULT_FOLDER, _load_tools
from agents.runtime.subagent import agent_as_tool
from agents.state import Store
from packs.data_engineering.tools import mapping_toolset
from agents.ui import server
from agents.ui.server import Parts, Studio, create_app
from tests.conftest import copy_assistants

NOTE_TAKER = {"name": "note-taker", "description": "Answers in a sentence.", "model": "test", "output": "agents.outputs.answer:ANSWER",
              "tools": [], "checks": [], "prompt": "Answer in one sentence.", "limits": {"requests": 3, "cost_usd": 0.05}}


@pytest.fixture
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 'studio.db').as_posix()}")


def test_a_part_is_accepted_by_a_person_one_attempt_at_a_time(store):
    job = store.create_job("Party master", "ssm-to-sql")
    store.add_run("ssm-to-sql/ui-a", agent="ssm-to-sql", model="test", job_id=job)
    failed = store.add_part(job_id=job, run_id="ssm-to-sql/ui-a", tool="ssm_to_sql", name="branch", key="CUSTOMER", status="failed", error="limit")
    store.add_part(job_id=job, run_id="ssm-to-sql/ui-a", tool="ssm_to_sql", name="branch", key="ASSURED", status="ok", output={"sql": "SELECT 1"})
    store.update_run("ssm-to-sql/ui-a", status="partial", cost=0.09)
    assert store.job(job)["state"] == "needs work" and store.job(job)["parts_failed"] == ["CUSTOMER"]
    with pytest.raises(ValueError, match="only an attempt that finished"):
        store.accept_part(job, failed, True)

    store.add_run("ssm-to-sql/ui-b", agent="ssm-to-sql", model="test", job_id=job, parent_id="ssm-to-sql/ui-a")
    first = store.add_part(job_id=job, run_id="ssm-to-sql/ui-b", tool="ssm_to_sql", name="branch", key="CUSTOMER", status="ok", output={"sql": "SELECT 2"})
    second = store.add_part(job_id=job, run_id="ssm-to-sql/ui-b", tool="ssm_to_sql", name="branch", key="CUSTOMER", status="ok", output={"sql": "SELECT 3"})
    store.update_run("ssm-to-sql/ui-b", status="ok", cost=0.04)
    assert store.job(job)["state"] == "to review"
    for p in [first, second]:
        store.accept_part(job, p, True)
    assert [p["id"] for p in store.job(job)["parts"] if p["accepted"]] == [second]
    assert store.job(job)["state"] == "to review"
    store.accept_part(job, next(p["id"] for p in store.job(job)["parts"] if p["key"] == "ASSURED"), True)
    listed = store.jobs()[0]
    assert listed["state"] == "accepted" and listed["parts_accepted"] == 2 and listed["cost"] == pytest.approx(0.13) and listed["run_count"] == 2


def test_spend_counts_finished_runs_and_a_stopped_server_leaves_none_running(store):
    job = store.create_job("x", "a")
    store.add_run("a/ui-1", agent="a", model="m", job_id=job)
    store.add_run("a/ui-2", agent="a", model="m", job_id=job)
    store.update_run("a/ui-1", status="failed", cost=0.3, cost_estimated=True)
    store.update_run("a/ui-2", status="running")
    assert store.spent_since(0) == pytest.approx(0.3)
    assert store.mark_interrupted() == 1
    assert store.run("a/ui-2")["status"] == "interrupted" and store.run("a/ui-2")["finished_at"]


def test_runs_saved_as_folders_before_the_store_are_imported_once(store, tmp_path):
    ok = tmp_path / "runs" / "sql-to-pyspark" / "ui-openai-gpt-4.1-20261027-082140-11e68e"
    bad = tmp_path / "runs" / "ssm-to-sql" / "ui-openai-gpt-4.1-20261027-082109-bb6dba"
    for folder in (ok, bad):
        folder.mkdir(parents=True)
        (folder / "input.json").write_text(json.dumps({"model": "openai:gpt-4.1", "input": {"request": "go", "files": []}}), encoding="utf-8")
    (ok / "run.json").write_text(json.dumps({"total": {"cost": 0.0238}}), encoding="utf-8")
    (bad / "error.txt").write_text("UsageLimitExceeded", encoding="utf-8")
    (bad / "cost.json").write_text(json.dumps({"cost": 1.2}), encoding="utf-8")
    part = tmp_path / "runs" / "ssm-to-sql" / "ui-openai-gpt-4.1-20261027-090000-aaaaaa"
    part.mkdir()
    (part / "input.json").write_text(json.dumps({"model": "openai:gpt-4.1", "input": {"request": "go"}}), encoding="utf-8")
    (part / "run.json").write_text(json.dumps({"total": {"cost": 0.09}}), encoding="utf-8")
    (part / "events.jsonl").write_text(json.dumps({"type": "run_failed", "depth": 2}) + "\n", encoding="utf-8")
    assert store.import_folders(tmp_path / "runs") == 3 and store.import_folders(tmp_path / "runs") == 0
    assert store.run(f"ssm-to-sql/{part.name}")["status"] == "partial"
    runs = {r["id"].split("/")[0]: r for r in store.runs() if part.name not in r["id"]}
    assert runs["sql-to-pyspark"]["status"] == "ok" and runs["sql-to-pyspark"]["cost"] == pytest.approx(0.0238)
    assert runs["ssm-to-sql"]["status"] == "failed" and runs["ssm-to-sql"]["cost_estimated"] and runs["ssm-to-sql"]["job_id"] is None


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_failed_run_inside_a_tool_reports_its_call_and_spend(tmp_path, anyio_backend):
    (tmp_path / "echo.yaml").write_text("name: echo\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt: Repeat.\nlimits: {requests: 2}\n",
                                        encoding="utf-8")
    (tmp_path / "outer.yaml").write_text("name: outer\nmodel: test\noutput: agents.outputs.answer:ANSWER\ntools: [echo]\nprompt: Use help.\n",
                                         encoding="utf-8")
    inner, outer = load_definition(tmp_path / "echo.yaml"), load_definition(tmp_path / "outer.yaml", ToolRegistry.of("echo"))
    never_valid = FunctionModel(lambda m, info: ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": ""})]))
    calls = [0]

    def outer_model(messages, info):
        calls[0] += 1
        if calls[0] == 1:
            return ModelResponse(parts=[ToolCallPart("echo", {"input": {"request": "hi", "files": []}})])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "the tool failed"})])

    seen = []
    with listen(seen.append):
        await run_agent(outer.spec, {"request": "x"}, model=FunctionModel(outer_model),
                        toolsets=[agent_as_tool(inner, model=never_valid)])
    call = next(e for e in seen if e["type"] == "tool_call")
    failed = next(e for e in seen if e["type"] == "run_failed")
    assert failed["depth"] == 2 and failed["in_call"] == call["id"] and failed["requests"] >= 1 and "cost" in failed
    assert all("in_call" not in e for e in seen if e["depth"] == 1)
    assert next(e for e in seen if e["type"] == "run_end")["output"]["answer"] == "the tool failed"


def test_total_cost_adds_failed_runs_and_is_unknown_when_any_is():
    assert total_cost([{"type": "run_end", "cost": 0.05}, {"type": "run_failed", "cost": 0.02}, {"type": "tool_call"}]) == pytest.approx(0.07)
    assert total_cost([{"type": "run_end", "cost": 0.05}, {"type": "run_failed", "cost": None}]) is None


def test_parts_of_a_run_come_from_its_events():
    parts = Parts()
    for e in [
        {"type": "tool_call", "id": 1, "tool": "ssm_to_sql", "args": {"driving_table": "PCOM_CUSTOMER"}, "depth": 1},
        {"type": "tool_call", "id": 2, "tool": "ssm_to_sql", "args": {"driving_table": "PCOM_ASSURED"}, "depth": 1},
        {"type": "tool_call", "id": 9, "tool": "find_tables", "args": {}, "depth": 2, "in_call": 2},
        {"type": "run_end", "depth": 2, "in_call": 2, "output": {"sql": "SELECT 1"}, "cost": 0.01},
        {"type": "run_failed", "depth": 2, "in_call": 1, "error": "UsageLimitExceeded", "cost": 0.02},
        {"type": "tool_result", "id": 1, "ok": False}, {"type": "tool_result", "id": 2, "ok": True},
        {"type": "tool_call", "id": 3, "tool": "ssm_to_sql", "args": {"driving_table": "X"}, "depth": 1},
        {"type": "tool_result", "id": 3, "ok": False, "preview": "{'failed': True, 'error': 'unknown row ids'}"},
    ]:
        parts.see(e)
    got = {p["key"]: (p["status"], p["cost"], p["name"]) for p in parts.done}
    assert got == {"PCOM_ASSURED": ("ok", 0.01, "branch"), "PCOM_CUSTOMER": ("failed", 0.02, "branch"), "X": ("failed", 0.0, "branch")}
    assert parts.incomplete


def test_a_part_names_a_real_argument_of_a_tool_that_runs_an_assistant(tmp_path):
    for name, tool in load_tools().tools.items():
        if tool.part:
            assert tool.part in inspect.signature(mapping_toolset({}).tools[name].function).parameters, name
    bad = tmp_path / "tools.yaml"
    bad.write_text("groups:\n  - title: x\n    tools:\n      lookup: {label: Look, part: table}\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="part is for tools that run an assistant"):
        _load_tools(str(bad), 0)


@pytest.fixture
def client(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    copy_assistants(folder)
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    studio = Studio("ddl:", folder=folder)
    with TestClient(create_app(studio)) as c:
        c.post("/api/agents/save", json=NOTE_TAKER)
        c.studio = studio
        yield c


def finish(client, run_id):
    with client.stream("GET", f"/api/runs/{run_id}/events") as r:
        return [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:") and line[5:].strip() != "{}"]


def test_a_follow_up_starts_from_the_earlier_run_in_the_same_job(client, tmp_path):
    up = client.post("/api/upload", files={"file": ("m.csv", b"target column,logic\nX,direct\n")}).json()
    first = client.post("/api/runs", json={"agent": "note-taker", "request": "Summarise m.csv", "uploads": [up["id"]], "model": "test"}).json()
    assert finish(client, first["id"])[-1]["status"] == "ok"
    jobs = client.get("/api/jobs").json()
    assert [(j["id"], j["title"], j["state"]) for j in jobs] == [(first["job"], "Summarise m.csv", "to review")]

    second = client.post("/api/runs", json={"agent": "note-taker", "request": "Shorter, please", "parent": first["id"], "model": "test"}).json()
    finish(client, second["id"])
    assert second["job"] == first["job"]
    sent = json.loads((tmp_path / "runs" / second["id"] / "input.json").read_text(encoding="utf-8"))["input"]
    assert sent["files"] == ["m.csv"]
    assert sent["previous"]["status"] == "ok" and "answer" in sent["previous"]["result"]

    job = client.get(f"/api/jobs/{first['job']}").json()
    assert [r["id"] for r in job["runs"]] == [first["id"], second["id"]] and job["runs"][1]["parent"] == first["id"]
    assert client.post(f"/api/runs/{second['id']}/accept", json={"accepted": True}).json()["ok"]
    assert client.get(f"/api/jobs/{first['job']}").json()["state"] == "accepted"
    assert client.get("/api/runs").json()[0]["accepted"]


def test_follow_ups_and_jobs_that_dont_exist_are_refused(client):
    assert client.post("/api/runs", json={"agent": "note-taker", "request": "x", "parent": "note-taker/ui-nope", "model": "test"}).status_code == 400
    assert client.post("/api/runs", json={"agent": "note-taker", "request": "x", "job": "j-00000000", "model": "test"}).status_code == 400
    assert client.post("/api/runs", json={"agent": "note-taker", "request": "x", "job": "../x", "model": "test"}).status_code == 400
    assert client.get("/api/jobs/j-00000000").status_code == 400
    run = client.post("/api/runs", json={"agent": "note-taker", "request": "x", "model": "test"}).json()
    finish(client, run["id"])
    branch = client.post("/api/runs", json={"agent": "ssm-branch-sql", "input": {}, "parent": run["id"], "model": "test"})
    assert branch.status_code == 400 and "structured input" in branch.json()["error"]


def test_a_run_from_before_jobs_joins_the_job_its_follow_up_starts(client):
    client.studio.store.add_run("note-taker/ui-old", agent="note-taker", model="test", job_id=None, request="Old request")
    client.studio.store.update_run("note-taker/ui-old", status="ok")
    run = client.post("/api/runs", json={"agent": "note-taker", "request": "Again", "parent": "note-taker/ui-old", "model": "test"}).json()
    finish(client, run["id"])
    job = client.get(f"/api/jobs/{run['job']}").json()
    assert job["title"] == "Old request" and [r["id"] for r in job["runs"]] == ["note-taker/ui-old", run["id"]]



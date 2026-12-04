import json
import shutil

import pytest
from starlette.testclient import TestClient

from agents.runtime.definition import DEFAULT_FOLDER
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
    with TestClient(create_app(Studio("ddl:", folder=folder, secrets=["s3cret-value"]))) as c:
        c.folder = folder
        yield c


def test_parts_come_from_the_code(client):
    parts = client.get("/api/parts").json()
    sql = next(t for t in parts["types"] if t["name"] == "sql")
    assert sql["path"] == "packs.data_engineering.outputs.sql:SQL" and sql["builtin"][0]["description"]
    assert {"tables_exist", "lookups_reduced"} <= {p["name"] for p in sql["optional"]}
    tools = {t["name"]: {**t, "paid": g["paid"]} for g in parts["tool_groups"] for t in g["tools"]}
    assert {"read_mapping_sheet", "ssm_to_sql", "find_tables"} <= set(tools)
    assert tools["ssm_to_sql"]["paid"] and tools["find_tables"]["available"] and tools["find_tables"]["description"]
    assert tools["preview_data_asset"]["source"] == "meridian" and not tools["preview_data_asset"]["available"]
    assert not {"delete_ingestion_job", "update_asset_tags", "register_custom_expectation"} & set(tools)
    assert parts["suggested"]["sql"] == ["read_mapping_sheet", "find_tables", "get_table_columns"]


def test_preview_validates_with_the_loader(client):
    ok = client.post("/api/agents/preview", json=FORM).json()
    assert ok["error"] is None and "prompt: |" in ok["yaml"] and "No lists." in ok["yaml"]
    bad = client.post("/api/agents/preview", json={**FORM, "checks": ["no_such_check"]}).json()
    assert "no check 'no_such_check'" in bad["error"]
    assert "name:" in client.post("/api/agents/preview", json={**FORM, "name": "../evil"}).json()["error"]


def test_save_writes_a_definition_and_refuses_to_overwrite(client):
    assert client.post("/api/agents/save", json=FORM).json()["saved"] == "note-taker.yaml"
    assert (client.folder / "note-taker.yaml").is_file()
    assert client.post("/api/agents/save", json=FORM).status_code == 409
    listed = {a["name"]: a for a in client.get("/api/agents").json()}
    assert listed["note-taker"]["type"] == "answer" and listed["note-taker"]["takes_request"]


def test_run_streams_steps_and_is_saved_for_replay(client):
    client.post("/api/agents/save", json=FORM)
    up = client.post("/api/upload", files={"file": ("m.csv", b"target column,logic\nX,direct\n")}).json()
    run_id = client.post("/api/runs", json={"agent": "note-taker", "request": "hello", "uploads": [up["id"]], "model": "test"}).json()["id"]

    with client.stream("GET", f"/api/runs/{run_id}/events") as r:
        events = [json.loads(line[5:]) for line in r.iter_lines() if line.startswith("data:") and line[5:].strip() != "{}"]
    types = [e["type"] for e in events]
    assert types[0] == "started" and "run_start" in types and "checks" in types and types[-1] == "done"
    assert events[0]["files"] == ["m.csv"] and events[-1]["ok"] and "answer.md" in events[-1]["files"]
    history = client.get("/api/runs").json()
    assert history[0]["id"] == run_id and history[0]["ok"]


def test_debug_status_inspector_and_tool_tester(client):
    status = client.get("/api/debug/status").json()
    assert status["definitions"] >= 4 and not status["definitions_broken"] and "read_mapping_sheet" in [t for m in status["our_tools"] for t in m["tools"]]
    assert "s3cret" not in json.dumps(status)

    client.post("/api/agents/save", json=FORM)
    run_id = client.post("/api/runs", json={"agent": "note-taker", "request": "hello", "model": "test"}).json()["id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as r:
        list(r.iter_lines())
    files = client.get(f"/api/debug/runs/{run_id}").json()
    assert {"input.json", "events.jsonl", "run.json", "output.json"} <= set(files)

    up = client.post("/api/upload", files={"file": ("m.csv", b"target column,logic\nX,direct\n")}).json()
    sheet = client.post("/api/debug/tool", json={"tool": "read_mapping_sheet", "args": {"file": "m.csv"}, "uploads": [up["id"]]}).json()
    assert '"target_column": "X"' in sheet["result"]
    assert client.post("/api/debug/tool", json={"tool": "ssm_to_sql", "args": {}}).status_code == 400
    assert any("ssm_to_sql" in e["where"] or "can't be tried" in e["error"] for e in client.get("/api/debug/status").json()["errors"])


def test_bad_requests_are_refused(client):
    assert client.post("/api/runs", json={"agent": "nope", "request": "x"}).status_code == 400
    assert client.post("/api/runs", json={"agent": "ssm-to-sql", "request": "x", "uploads": ["../../etc"]}).status_code == 400
    assert client.post("/api/upload", files={"file": ("run.exe", b"x")}).status_code == 400
    assert client.get("/api/runs/x/..%2F..%2Fsecret/events").status_code in (400, 404)



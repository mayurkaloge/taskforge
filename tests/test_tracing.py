import json
import re

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.testclient import TestClient

from agents.runtime import tracing
from agents.ui import server
from agents.ui.server import Studio, create_app
from tests.conftest import copy_assistants

FORM = {"name": "note-taker", "description": "Answers in a sentence.", "model": "test", "output": "agents.outputs.answer:ANSWER",
        "tools": [], "checks": [], "prompt": "Answer in one sentence.", "limits": {"requests": 3, "cost_usd": 0.05}}
EXPORTER = InMemorySpanExporter()


@pytest.fixture(autouse=True)
def exported(monkeypatch):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    tracing.configure(EXPORTER)
    EXPORTER.clear()
    yield EXPORTER


def by_name(exporter):
    return {s.name: s for s in exporter.get_finished_spans()}


def test_without_an_endpoint_nothing_is_set_up_and_a_run_still_gets_a_trace_id(monkeypatch):
    from opentelemetry.trace import NoOpTracer

    monkeypatch.setattr(tracing, "_provider", None)
    assert tracing.configure() is False
    monkeypatch.setattr(tracing, "_tracer", NoOpTracer)
    span = tracing.start_run("a/ui-1", "a", "v1", "test")
    assert tracing.ids(span) is None
    tracing.end_run(span, {"status": "ok"})


def test_events_become_spans_under_the_run_without_their_content(exported):
    root = tracing.start_run("outer/ui-1", "outer", "fp1", "openai:gpt-4.1", "oidc:7", "j-1")
    spans = tracing.Spans(root)
    for e in [
        {"type": "run_start", "agent": "outer", "depth": 1, "t": 100.0, "model": "gpt-4.1", "tools": ["echo"], "checks": ["cites"], "skills": [{"name": "steps", "version": "abc"}]},
        {"type": "tool_call", "agent": "outer", "depth": 1, "t": 100.5, "id": 1, "tool": "echo", "args": {"input": {"request": "SECRET-ISH"}}},
        {"type": "run_start", "agent": "echo", "depth": 2, "in_call": 1, "t": 100.6, "model": "gpt-4.1", "tools": [], "checks": [], "skills": []},
        {"type": "checks", "agent": "echo", "depth": 2, "in_call": 1, "t": 101.0, "passed": False, "checks": ["answer_is_not_blank"],
         "failed": ["answer_is_not_blank"], "issues": ["the answer is blank: the row said SECRET-ISH"]},
        {"type": "checks", "agent": "echo", "depth": 2, "in_call": 1, "t": 101.5, "passed": True, "checks": ["answer_is_not_blank"], "failed": [], "issues": []},
        {"type": "run_end", "agent": "echo", "depth": 2, "in_call": 1, "t": 102.0, "requests": 2, "cost": 0.01, "served": ["gpt-4.1-2025"], "output": {"answer": "SECRET-ISH"}},
        {"type": "tool_result", "agent": "outer", "depth": 1, "t": 102.1, "id": 1, "tool": "echo", "ok": True, "ms": 1600, "size": 20, "preview": "SECRET-ISH"},
        {"type": "tool_call", "agent": "outer", "depth": 1, "t": 102.2, "id": 2, "tool": "search", "args": {"q": "x"}},
        {"type": "tool_result", "agent": "outer", "depth": 1, "t": 102.3, "id": 2, "tool": "search", "ok": False, "ms": 100, "preview": "ToolError: down"},
        {"type": "tool_blocked", "agent": "outer", "depth": 1, "t": 102.4, "tool": "old_tool", "server": "meridian", "reason": "pin"},
        {"type": "checks", "agent": "outer", "depth": 1, "t": 103.0, "passed": True, "checks": ["cites"], "failed": [], "issues": []},
        {"type": "run_end", "agent": "outer", "depth": 1, "t": 103.5, "requests": 3, "cost": 0.02, "served": ["gpt-4.1-2025"], "output": {}},
    ]:
        spans.see(e)
    spans.close()
    tracing.end_run(root, {"status": "ok", "cost": 0.03, "served": "gpt-4.1-2025", "requests": 5})
    got = by_name(exported)
    assert set(got) == {"run outer", "tool echo", "run echo", "tool search"}
    run, echo_tool, echo, search = got["run outer"], got["tool echo"], got["run echo"], got["tool search"]
    assert run.parent is None and echo_tool.parent.span_id == run.context.span_id and echo.parent.span_id == echo_tool.context.span_id
    assert search.parent.span_id == run.context.span_id
    assert run.attributes["studio.run.id"] == "outer/ui-1" and run.attributes["agent.version"] == "fp1" and run.attributes["studio.user"] == "oidc:7"
    assert run.attributes["agent.skills"] == "steps@abc" and run.attributes["agent.tools"] == 1 and run.attributes["agent.checks"] == "cites"
    assert run.attributes["studio.run.status"] == "ok" and run.attributes["studio.run.cost_usd"] == 0.03 and run.attributes["gen_ai.response.model"] == "gpt-4.1-2025"
    assert echo_tool.attributes["tool.ok"] is True and echo_tool.attributes["tool.ms"] == 1600 and echo_tool.attributes["tool.result_chars"] == 20
    assert echo_tool.start_time == 100_500_000_000 and echo_tool.end_time == 102_100_000_000
    assert not search.status.is_ok and search.status.description == "ToolError: down"
    assert echo.attributes["studio.run.cost_usd"] == 0.01 and echo.attributes["gen_ai.response.model"] == "gpt-4.1-2025"
    checks = [ev for ev in echo.events if ev.name == "checks"]
    assert [ev.attributes["checks.passed"] for ev in checks] == [False, True] and checks[0].attributes["checks.failed"] == "answer_is_not_blank"
    assert checks[0].attributes["checks.issues"] == 1
    assert [ev.name for ev in run.events] == ["tool_blocked", "checks"]
    everything = json.dumps([[s.name, dict(s.attributes), [[ev.name, dict(ev.attributes)] for ev in s.events]] for s in exported.get_finished_spans()])
    assert "SECRET-ISH" not in everything and "args" not in everything and "preview" not in everything


def test_a_run_left_open_is_closed_as_an_error(exported):
    root = tracing.start_run("a/ui-1", "a", "v", "test")
    spans = tracing.Spans(root)
    spans.see({"type": "run_start", "agent": "a", "depth": 1, "t": 1.0, "tools": [], "checks": [], "skills": []})
    spans.see({"type": "tool_call", "agent": "a", "depth": 1, "t": 1.1, "id": 1, "tool": "slow", "args": {}})
    spans.close()
    tracing.end_run(root, {"status": "failed", "error": "It hit one of its limits"})
    got = by_name(exported)
    assert got["tool slow"].status.description == "left open" and not got["run a"].status.is_ok
    assert got["run a"].status.description == "It hit one of its limits"


@pytest.fixture
def client(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    copy_assistants(folder)
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    with TestClient(create_app(Studio("ddl:", folder=folder))) as c:
        c.runs = tmp_path / "runs"
        yield c


def test_a_studio_run_is_one_trace_whose_ids_its_requests_carry(client, exported):
    client.post("/api/agents/save", json=FORM)
    run_id = client.post("/api/runs", json={"agent": "note-taker", "request": "hello", "model": "test"}).json()["id"]
    status = client.get(f"/api/runs/{run_id}?wait=30").json()
    assert status["done"] and re.fullmatch(r"[0-9a-f]{16}", status["version"])
    root = next(s for s in exported.get_finished_spans() if s.name == "run note-taker")
    assert format(root.context.trace_id, "032x") == status["trace"] and root.parent is None
    assert root.attributes["agent.version"] == status["version"] and root.attributes["studio.run.status"] == "ok"
    assert root.attributes["gen_ai.response.model"] == "test" and root.attributes["studio.run.id"] == run_id
    assert [ev.name for ev in root.events] == ["checks"] and root.events[0].attributes["checks.passed"] is True
    meta = json.loads((client.runs / run_id / "input.json").read_text(encoding="utf-8"))
    assert meta["trace"] == status["trace"] and meta["version"] == status["version"]
    line = next(r for r in client.get("/api/runs").json() if r["id"] == run_id)
    assert line["version"] == status["version"] and line["served"] == "test"

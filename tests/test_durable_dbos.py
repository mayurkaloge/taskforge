import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("dbos")

from agents.ui.server import Studio
from tests.conftest import copy_assistants

ROOT = Path(__file__).resolve().parents[1]
FORM = {"name": "table-finder", "model": "test", "output": "agents.outputs.answer:ANSWER", "tools": ["find_tables"],
        "checks": [], "prompt": "Find the table.", "limits": {"requests": 4, "cost_usd": 0.05}}


@pytest.fixture
def place(tmp_path):
    copy_assistants(tmp_path / "definitions")
    (tmp_path / "ddl").mkdir()
    (tmp_path / "ddl" / "t.txt").write_text("CREATE TABLE x.y.party (\n  ID STRING)\nUSING delta\n", encoding="utf-8")
    studio = Studio("ddl:", folder=tmp_path / "definitions", db=f"sqlite:///{(tmp_path / 'studio.db').as_posix()}")
    text, error = studio.to_yaml(FORM)
    assert not error
    (tmp_path / "definitions" / "table-finder.yaml").write_text(text, encoding="utf-8")
    studio.store.engine.dispose()
    return tmp_path


def child(phase: str, place: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "STUDIO_DURABLE": "dbos", "STUDIO_DURABLE_DB": f"sqlite:///{(place / 'dbos.sqlite').as_posix()}",
           "PYDANTIC_AI_NO_BANNER": "1", "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(ROOT / "tests" / "durable_child.py"), phase, str(place)], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


def calls(place: Path) -> list[str]:
    return (place / "calls.log").read_text(encoding="utf-8").splitlines()


def events(place: Path) -> list[dict]:
    run_id = (place / "run_id").read_text(encoding="utf-8")
    return [json.loads(x) for x in (place / "runs" / run_id / "events.jsonl").read_text(encoding="utf-8").splitlines()]


def test_a_run_a_crashed_studio_left_is_carried_on_without_doing_again_what_was_done(place):
    crashed = child("start", place)
    assert crashed.returncode == 3, crashed.stderr[-2000:]
    assert calls(place) == ["start model 1", "start tool find_tables", "start model 2", "start crash"]

    carried = child("carry", place)
    assert carried.returncode == 0, carried.stderr[-2000:]
    row = json.loads(carried.stdout.strip().splitlines()[-1])
    assert row["status"] == "ok" and row["durable"] and row["error"] is None
    assert calls(place)[4:] == ["carry model 2"]
    kinds = [e["type"] for e in events(place)]
    assert "resumed" in kinds and kinds[-1] == "done" and events(place)[-1]["ok"]
    assert any(e["type"] == "resumed" and e.get("continued") for e in events(place))


def test_a_run_going_when_the_studio_is_stopped_is_carried_on_by_the_next(place):
    stopped = child("stop", place)
    assert stopped.returncode == 0, stopped.stderr[-2000:]
    assert calls(place) == ["stop model 1", "stop tool find_tables"]

    carried = child("carry", place)
    assert carried.returncode == 0, carried.stderr[-2000:]
    row = json.loads(carried.stdout.strip().splitlines()[-1])
    assert row["status"] == "ok" and row["error"] is None
    assert calls(place)[2:] == ["carry tool find_tables", "carry model 2"]

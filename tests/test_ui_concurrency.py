import asyncio
import json
import shutil

import pytest

from agents.runtime.definition import DEFAULT_FOLDER
from agents.ui import server
from agents.ui.server import Studio
from tests.conftest import copy_assistants


@pytest.fixture
def studio_factory(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    copy_assistants(folder)
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")

    def make(**kw):
        studio = Studio("ddl:", folder=folder, skip_preflight=True, **kw)
        studio.live, studio.peak, studio.gate = 0, 0, asyncio.Event()

        async def fake_run(run, d, agent_input, files, model):
            studio.live += 1
            studio.peak = max(studio.peak, studio.live)
            await studio.gate.wait()
            studio.live -= 1
            run.push({"type": "done", "ok": True, "depth": 0, "t": 0})

        studio._run = fake_run
        return studio
    return make


def events(run):
    return [json.loads(line)["type"] for line in run.events]


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_five_runs_at_once_two_at_a_time(studio_factory, anyio_backend):
    studio = studio_factory(max_parallel=2)
    agents = ["ssm-to-sql"] * 3 + ["sql-to-pyspark"] * 2
    runs = [studio.start(a, f"request {i}", [], "test", None) for i, a in enumerate(agents)]
    await asyncio.sleep(0.05)
    assert len({r.id for r in runs}) == 5 and len({r.folder for r in runs}) == 5
    assert studio.load()["running"] == 2 and studio.load()["queued"] == 3
    assert sum("queued" in events(r) for r in runs) == 3
    studio.gate.set()
    await asyncio.gather(*list(studio.tasks))
    assert studio.peak == 2 and all(r.done for r in runs) and studio.load()["running"] == 0


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_daily_budget_holds_caps_and_refuses_what_could_pass_it(studio_factory, anyio_backend):
    studio = studio_factory(daily_budget=3.0)
    first = studio.start("ssm-to-sql", "x", [], "openai:gpt-4.1", None)
    assert first.reserved == pytest.approx(2.2)
    with pytest.raises(ValueError, match="spending limit"):
        studio.start("ssm-to-sql", "y", [], "openai:gpt-4.1", None)
    assert studio.start("sql-to-pyspark", "z", [], "test", None).reserved == 0
    studio.gate.set()
    await asyncio.gather(*list(studio.tasks))
    assert studio.reserved() == 0

    studio.store.update_run(first.id, status="ok", cost=2.85)
    assert studio.spent_today() == pytest.approx(2.85)
    with pytest.raises(ValueError, match=r"only \$0.15 of today's \$3.00"):
        studio.start("sql-to-pyspark", "w", [], "openai:gpt-4.1", None)

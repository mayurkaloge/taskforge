import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic_ai.models.test import TestModel
from pydantic_ai.toolsets import WrapperToolset

from agents.ui import server
from agents.ui.server import Studio, create_app

phase, place = sys.argv[1], Path(sys.argv[2])
LOG = place / "calls.log"


def note(line: str) -> None:
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


class CountingModel(TestModel):
    async def request(self, messages, model_settings, model_request_parameters):
        n = sum(1 for m in messages if m.kind == "response") + 1
        note(f"{phase} model {n}")
        if phase == "start" and n == 2:
            note(f"{phase} crash")
            os._exit(3)
        return await super().request(messages, model_settings, model_request_parameters)


@dataclass
class CountingTools(WrapperToolset[Any]):
    async def call_tool(self, name, tool_args, ctx, tool):
        note(f"{phase} tool {name}")
        if phase == "stop":
            await asyncio.sleep(30)
        return await super().call_tool(name, tool_args, ctx, tool)


server.RUNS = place / "runs"
server.UPLOADS = place / "runs" / "ui_uploads"
server.build_model = lambda model, headers=None: CountingModel()
_build = server.build_toolsets
server.build_toolsets = lambda *a, **k: [CountingTools(wrapped=t) for t in _build(*a, **k)]
Studio.LEASE, Studio.HEARTBEAT = 2.0, 0.3


async def main() -> None:
    studio = Studio(f"ddl:{place / 'ddl'}", folder=place / "definitions", skip_preflight=True,
                    db=f"sqlite:///{(place / 'studio.db').as_posix()}")
    app = create_app(studio)
    async with app.router.lifespan_context(app):
        if phase in ("start", "stop"):
            run = studio.start("table-finder", "Which table holds parties?", [], "test", None)
            (place / "run_id").write_text(run.id, encoding="utf-8")
            if phase == "stop":
                for _ in range(300):
                    if "stop tool" in (LOG.read_text(encoding="utf-8") if LOG.exists() else ""):
                        break
                    await asyncio.sleep(0.05)
                return
            await run.task
            return
        run_id = (place / "run_id").read_text(encoding="utf-8")
        for _ in range(600):
            row = studio.store.run(run_id)
            if row["status"] not in ("queued", "running"):
                break
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.3)
        print(json.dumps({k: row[k] for k in ("status", "error", "owner", "durable", "requests")}))


asyncio.run(main())

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

MODES = ("off", "dbos")
VERSION = "studio-run-1"
_studio: Any = None
_workflow: Any = None


def mode() -> str:
    value = (os.environ.get("STUDIO_DURABLE") or "off").strip().lower()
    if value not in MODES:
        raise ValueError(f"STUDIO_DURABLE is {value!r}; it is one of {list(MODES)}")
    return value


def system_db(runs: Path) -> str:
    explicit = os.environ.get("STUDIO_DURABLE_DB", "").strip()
    if explicit:
        return explicit
    studio_db = os.environ.get("STUDIO_DB_URL", "").strip()
    if studio_db.startswith("postgresql"):
        return studio_db
    return f"sqlite:///{(runs / 'dbos.sqlite').as_posix()}"


def enabled() -> bool:
    return _studio is not None


def _register() -> Any:
    """The workflow, registered with DBOS once per process (before it is launched, so DBOS can recover it)."""
    global _workflow
    if _workflow is None:
        from dbos import DBOS

        @DBOS.workflow(name="studio.run", max_recovery_attempts=5)
        async def studio_run(run_id: str) -> None:
            if _studio is None:
                raise RuntimeError("no Studio is running here")
            await _studio.workflow(run_id)

        _workflow = studio_run
    return _workflow


def launch(studio: Any, url: str) -> None:
    """From the Studio's event loop: DBOS then runs the workflows it recovers on that loop, beside the Studio's own."""
    global _studio
    from dbos import DBOS, DBOSConfig

    _register()
    DBOS(config=DBOSConfig(name="agent-studio", system_database_url=url, executor_id=studio.instance, application_version=VERSION,
                           log_level="WARNING"))
    DBOS.launch()
    _studio = studio


def stop() -> None:
    global _studio
    if _studio is None:
        return
    from dbos import DBOS

    _studio = None
    DBOS.destroy()


async def run(run_id: str) -> None:
    """Run (or, for an id DBOS already knows as finished, return at once) the workflow of this run."""
    from dbos import SetWorkflowID

    with SetWorkflowID(run_id):
        await _register()(run_id)


async def recover(owner: str) -> list[str]:
    """Ask DBOS to run again the pending workflows of a Studio that is gone; the ids it took on."""
    from dbos import DBOS

    handles = await DBOS.recover_workflows_async([owner])
    return [h.get_workflow_id() for h in handles]

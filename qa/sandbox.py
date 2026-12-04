from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from qa.no_paid_models import no_paid_models

no_paid_models(HERE.parent / ".env")

import uvicorn

import agents.__main__
import agents.runtime.definition as definition_module
import agents.runtime.skills as skills_module
from agents.preflight import secrets
from agents.runtime import install_redaction
from agents.runtime.logs import configure_logging
from agents.ui import server
from agents.ui.server import Studio, create_app
from agents.ui.users import Auth


def make_studio(root: Path, tools: str = "ddl:", max_parallel: int = 3, daily_budget: float = 5.0, preflight: bool = False) -> Studio:
    root = Path(root).resolve()
    folder = root / "definitions"
    folder.mkdir(parents=True, exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)
    definition_module.DEFAULT_FOLDER = folder
    skills_module.DEFAULT_SKILLS = root / "skills"
    server.RUNS = root / "runs"
    server.UPLOADS = root / "runs" / "ui_uploads"
    agents.__main__.SERVER_LISTS = root / "runs" / "servers"
    configure_logging()
    install_redaction(secrets())
    server.may_change_pack = lambda user, pack: False
    import agents.runtime.registry_edit as registry_edit

    def _read_only(*args, **kwargs):
        raise ValueError("this is a QA sandbox: tool sources, approvals and pins are read-only here (they are the repository's files)")

    registry_edit.upsert_source = registry_edit.approve = registry_edit.remove_source = registry_edit.snapshot = _read_only
    s = Studio(tools, folder=folder, secrets=secrets(), skip_preflight=not preflight, max_parallel=max_parallel,
               daily_budget=daily_budget, db=f"sqlite:///{(root / 'studio.db').as_posix()}", auth=Auth())
    s.cases_dir, s.reports_dir, s.skills_dir = root / "cases", root / "reports", root / "skills"
    return s


def main() -> None:
    p = argparse.ArgumentParser(prog="python qa/sandbox.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--root", required=True, help="a folder for this Studio's state; created if missing")
    p.add_argument("--tools", default="ddl:", help="as for python -m agents.ui (default: sources off)")
    p.add_argument("--max-parallel", type=int, default=3)
    p.add_argument("--daily-budget", type=float, default=5.0)
    p.add_argument("--preflight", action="store_true", help="keep the free checks before a run (default: skipped, as in the test suite)")
    a = p.parse_args()
    studio = make_studio(Path(a.root), a.tools, a.max_parallel, a.daily_budget, a.preflight)
    print(f"QA Studio on http://127.0.0.1:{a.port}  state: {Path(a.root).resolve()}  ({a.max_parallel} runs at a time, "
          f"${a.daily_budget:.2f} a day, preflight {'on' if a.preflight else 'off'})", flush=True)
    uvicorn.run(create_app(studio), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()

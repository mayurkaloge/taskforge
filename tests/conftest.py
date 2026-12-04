import hashlib
import os
import shutil
import tempfile
from pathlib import Path

os.environ["AGENT_DEFINITIONS"] = tempfile.mkdtemp(prefix="agent-studio-tests-definitions-")

from qa.no_paid_models import no_paid_models

no_paid_models(Path(__file__).resolve().parents[1] / ".env")

import pytest
from sqlalchemy import create_engine, text

PG = os.environ.get("STUDIO_TEST_PG", "").strip().rstrip("/")
_made: set[str] = set()


def db_url(url: str) -> str:
    if not PG or not url.startswith("sqlite"):
        return url
    name = "t_" + hashlib.sha1(url.encode()).hexdigest()[:16]
    if name not in _made:
        with create_engine(f"{PG}/postgres", isolation_level="AUTOCOMMIT").connect() as c:
            c.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
            c.execute(text(f'CREATE DATABASE "{name}"'))
        _made.add(name)
    return f"{PG}/{name}"


@pytest.fixture(autouse=True)
def _the_deployments_own_folders_are_scratch(tmp_path_factory, monkeypatch):
    from agents import evals
    from agents.runtime import definition, skills

    root = tmp_path_factory.mktemp("deployment")
    monkeypatch.setattr(definition, "DEFAULT_FOLDER", root / "definitions")
    monkeypatch.setattr(skills, "DEFAULT_SKILLS", root / "skills")
    monkeypatch.setattr(evals, "DEFAULT_CASES", root / "cases")
    monkeypatch.setattr(evals, "REPORTS", root / "reports")


@pytest.fixture(autouse=True)
def _tests_may_define_output_types(monkeypatch):
    from agents.runtime import definition

    monkeypatch.setattr(definition, "CODE_PREFIXES", (*definition.CODE_PREFIXES, "tests."))


@pytest.fixture(autouse=True)
def _store_on_postgres(monkeypatch):
    if PG:
        from agents import state

        real = state.create_engine
        monkeypatch.setattr(state, "create_engine", lambda url, **kw: real(db_url(url), **({} if url.startswith("sqlite") else kw)))


def copy_assistants(folder: Path) -> Path:
    from agents.runtime import definition_files

    folder.mkdir(parents=True, exist_ok=True)
    for path in definition_files():
        shutil.copy(path, folder / path.name)
    return folder


@pytest.fixture
def enforced(monkeypatch):
    monkeypatch.setenv("DATA_POLICY_ENFORCE", "true")

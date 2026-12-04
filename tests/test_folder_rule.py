import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "agents"
CONFIG = CORE / "config"
DEPLOYMENT_CONTENT = [CORE / "definitions", CONFIG / "skills", CONFIG / "servers.yaml", CONFIG / "tools.yaml",
                      CONFIG / "tool_pins.json", CONFIG / "tool_snapshots", CONFIG / "brand.yaml", CONFIG / "brand"]
FORBIDDEN = re.compile(r"spark|mapping[\s_-]*spec|\bssm\b|\bmeridian\b|\bddl\b|telecom|data-engineering"
                       r"|invoice|purchase order|split purchase|annual report|balance sheet",
                       re.IGNORECASE)
CHECKED = {".py", ".md", ".txt", ".yaml", ".yml", ".json", ".toml", ".html"}


def checked(path: Path) -> bool:
    return path.suffix in CHECKED and "__pycache__" not in path.parts and not any(
        path == d or d in path.parents for d in DEPLOYMENT_CONTENT)


def _files():
    return [p for p in CORE.rglob("*") if p.is_file() and checked(p)]


def test_generic_dirs_exist():
    assert (CORE / "runtime").is_dir() and (ROOT / "packs").is_dir()


def test_what_people_make_is_theirs_and_not_checked():
    assert not checked(CORE / "definitions" / "spark-reviewer.yaml")
    assert not checked(CONFIG / "skills" / "sql-review" / "SKILL.md")
    assert not checked(CONFIG / "servers.yaml") and not checked(CONFIG / "tools.yaml")
    assert not checked(CONFIG / "brand.yaml") and not checked(CONFIG / "brand" / "logo.png")
    assert checked(CORE / "runtime" / "runner.py") and checked(CONFIG / "domain.md") and checked(CORE / "ui" / "static" / "index.html")


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_domain_terms(path):
    hits = [f"line {n}: {line.strip()}" for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if FORBIDDEN.search(line)]
    assert not hits, f"{path.relative_to(ROOT)} mentions a domain term:\n" + "\n".join(hits)


def test_no_test_sees_the_deployments_own_folders():
    from agents import evals
    from agents.runtime import definition, skills

    for folder in (definition.DEFAULT_FOLDER, skills.DEFAULT_SKILLS, evals.DEFAULT_CASES, evals.REPORTS):
        assert not folder.resolve().is_relative_to(ROOT), folder
    import os

    assert os.environ.get("AGENT_DEFINITIONS") and not Path(os.environ["AGENT_DEFINITIONS"]).resolve().is_relative_to(ROOT)

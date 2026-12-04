import json
import re
from pathlib import Path

import pytest
import yaml

CASES_DIR = Path(__file__).resolve().parents[1] / "packs" / "data_engineering" / "ssm" / "cases"
SCHEMA = {fqn.split(".", 1)[1]: cols for fqn, cols in json.loads((CASES_DIR / "telecom_schema.json").read_text()).items()}
CASES = sorted(CASES_DIR.glob("*.yaml"))


def _table(fqn: str) -> str:
    return fqn.split(".", 1)[1]


def _refs(expr: str) -> list[tuple[str, str]]:
    return re.findall(r"\b([a-z])\.([a-z_][a-z0-9_]*)\b", expr or "")


def test_cases_exist():
    assert len(CASES) == 3


@pytest.mark.parametrize("path", CASES, ids=lambda p: p.stem)
def test_case_matches_schema(path):
    case = yaml.safe_load(path.read_text())
    aliases = {s["alias"]: _table(s["table"]) for s in case["sources"]}
    target_cols = SCHEMA[_table(case["target"]["table"])]

    for alias, table in aliases.items():
        assert table in SCHEMA, f"unknown source table {table}"

    mapped = [m["target_column"] for m in case["mappings"]]
    assert sorted(mapped) == sorted(target_cols), "every target column is mapped exactly once"

    expressions = [m["source"] or "" for m in case["mappings"]]
    expressions += [j["condition"] for j in case["joins"]] + [f["rule"] for f in case["filters"]]
    expressions += [m["rule"] or "" for m in case["mappings"]]
    for expr in expressions:
        for alias, column in _refs(expr):
            assert alias in aliases, f"unknown alias {alias!r} in {expr!r}"
            assert column in SCHEMA[aliases[alias]], f"{aliases[alias]} has no column {column!r} ({expr!r})"

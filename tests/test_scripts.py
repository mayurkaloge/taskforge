import asyncio
import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic_ai.messages import ModelResponse, RetryPromptPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from agents.library.tables import TableError, read_table, runs_within, shared_values, total
from agents.runtime import load_agent, run_agent
from agents.runtime import scripts as S
from agents.runtime.skills import read_skill
from packs.audit.outputs.findings import Finding, FindingsResult, flags_reported

SAMPLES = Path(__file__).resolve().parents[1] / "packs" / "audit" / "samples"
PLAN = (SAMPLES / "audit-plan-2026.md").read_text(encoding="utf-8")

GOOD = '''"""Add up a column."""
INPUTS = {"rows": {"kind": "table", "about": "a table"}, "limit": {"kind": "number", "from": "documents", "about": "a limit"}}
DATA = ["rows"]
from agents.library.tables import total
def run(rows, limit):
    return {"total": float(total(rows, "amount")), "above": float(total(rows, "amount")) > limit}
'''


def write(folder: Path, name: str, text: str) -> Path:
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    path = folder / "scripts" / f"{name}.py"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_library_groups_windows_and_adds_up_exactly(tmp_path):
    rows = read_table(SAMPLES / "payments-sample.csv")
    metro = [r for r in rows if r["supplier_id"] == "S-02"]
    assert [[r["payment_id"] for r in run] for run in runs_within(metro, "date", 30)] == [["P-1002", "P-1003", "P-1004"]]
    assert total(metro, "amount") == 2940000 and runs_within(metro, "date", 5) == [[metro[0], metro[1]]]
    suppliers = read_table(SAMPLES / "suppliers-sample.csv")
    assert [[r["supplier_id"] for r in v] for v in shared_values(suppliers, "bank_account").values()] == [["S-02", "S-04"]]
    (tmp_path / "bad.csv").write_text("id,amount\nA,12a\n", encoding="utf-8")
    with pytest.raises(TableError, match="row A: amount '12a' is not a number"):
        total(read_table(tmp_path / "bad.csv"), "amount")


def test_a_script_is_read_without_running_and_may_import_only_the_library(tmp_path):
    script = S.read_script(write(tmp_path / "adding", "add", GOOD))
    assert (script.name, script.description, script.data) == ("add", "Add up a column.", ("rows",))
    assert [(i.name, i.kind, i.grounded) for i in script.inputs] == [("rows", "table", False), ("limit", "number", True)]
    for text, why in [(GOOD.replace("from agents.library.tables import total", "import os"), r"imports \['os'\]"),
                      (GOOD.replace("from agents.library.tables", "from agents.runtime.secrets"), "imports"),
                      (GOOD.replace("from agents.library.tables import total", "import urllib.request"), "imports"),
                      (GOOD.replace('"""Add up a column."""', ""), "docstring"),
                      (GOOD.replace('DATA = ["rows"]', ""), "DATA"),
                      (GOOD.replace("def run(", "def go("), "define run"),
                      (GOOD.replace('"kind": "number"', '"kind": "money"'), "kind")]:
        with pytest.raises(S.ScriptError, match=why):
            S.read_script(write(tmp_path / "bad", "x", text))


def test_a_skills_version_covers_its_scripts(tmp_path):
    folder = tmp_path / "adding"
    folder.mkdir()
    (folder / "SKILL.md").write_text("---\nname: adding\ndescription: When adding\n---\n1. Run the script add.", encoding="utf-8")
    before = read_skill(folder).version
    write(folder, "add", GOOD)
    with_script = read_skill(folder)
    assert with_script.version != before and [s.name for s in with_script.scripts] == ["add"]
    write(folder, "add", GOOD.replace("Add up", "Total"))
    assert read_skill(folder).version != with_script.version


def test_a_script_runs_alone_without_our_keys_and_within_its_time(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-must-not-reach-a-script")
    (tmp_path / "t.csv").write_text("id,amount\nA,100\nB,250.5\n", encoding="utf-8")
    good = S.read_script(write(tmp_path / "adding", "add", GOOD))
    assert asyncio.run(S.execute(good, {"limit": 300.0}, {"rows": tmp_path / "t.csv"})) == {"total": 350.5, "above": True}
    peek = replace(good, path=write(tmp_path / "peek", "p", 'import os\ndef run(rows, limit):\n    return {"env": sorted(os.environ)}\n'))
    env = asyncio.run(S.execute(peek, {"limit": 1.0}, {"rows": tmp_path / "t.csv"}))["env"]
    assert "OPENAI_API_KEY" not in env and not any("KEY" in k or "SECRET" in k or "TOKEN" in k for k in env)
    slow = replace(good, path=write(tmp_path / "slow", "s", "def run(rows, limit):\n    while True:\n        pass\n"))
    assert "stopped" in asyncio.run(S.execute(slow, {"limit": 1.0}, {"rows": tmp_path / "t.csv"}, timeout=2))["error"]
    broken = replace(good, path=write(tmp_path / "broken", "b", "def run(rows, limit):\n    return 1 / 0\n"))
    assert asyncio.run(S.execute(broken, {"limit": 1.0}, {"rows": tmp_path / "t.csv"}))["error"].startswith("ZeroDivisionError")


def test_inputs_from_the_documents_must_be_values_the_run_read():
    assert {2500000, 25, 30, 1000000, 2} <= S.numbers_in("over 10,00,000; a limit of 25 lakh; within 30 days; two approvals")
    split = load_agent("exception-hunter").spec.skills[1].scripts[0]
    assert S.ungrounded(split, {"limit": 2500000, "window_days": 30}, PLAN) == []
    assert S.ungrounded(split, {"limit": 250000, "window_days": 30}, PLAN) == ["limit=250000"]
    assert S.ungrounded(split, {"limit": 2500000, "window_days": 45}, PLAN) == ["window_days=45"]


def test_flags_a_script_raised_must_be_reported():
    result = {"result": {"flagged": [{"records": ["P-1002", "P-1003", "P-1004"], "why": "29,40,000 above 25,00,000"}]}}
    from agents.runtime import ToolCallRecord, ValidationContext

    ctx = ValidationContext(input=None, tool_calls=(ToolCallRecord(S.TOOL, {}, json.dumps(result), False),))
    empty = FindingsResult(summary="Tested.", tests_performed=["split purchases: none found"])
    assert [i.code for i in flags_reported(empty, ctx)] == ["flag_not_reported"]
    explained = empty.model_copy(update={"open_questions": ["P-1002, P-1003 and P-1004 were one framework contract"]})
    assert flags_reported(explained, ctx) == []


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_run_computes_through_the_script_and_cannot_drop_what_it_flagged(anyio_backend):
    d = load_agent("exception-hunter")
    spec = replace(d.spec, validators=(flags_reported,), tool_allowlist=frozenset({"read_text_file"}))
    files = FunctionToolset()

    @files.tool_plain
    def read_text_file(path: str) -> str:
        return PLAN

    split = {"skill": "split-purchases", "script": "split",
             "inputs": {"payments": "payments-sample.csv", "limit": 2500000, "window_days": 30}}
    steps = iter([
        ToolCallPart(S.TOOL, split),
        ToolCallPart("read_text_file", {"path": "audit-plan-2026.md"}),
        ToolCallPart(S.TOOL, split),
        "no findings",
        "the finding",
    ])
    seen = {}

    def model(messages, info):
        step = next(steps)
        if isinstance(step, ToolCallPart):
            return ModelResponse(parts=[step])
        parts = [p for m in messages for p in getattr(m, "parts", [])]
        seen.setdefault("retries", [p for p in parts if isinstance(p, RetryPromptPart)])
        script = [p for p in parts if isinstance(p, ToolReturnPart) and p.tool_name == S.TOOL][-1].content
        seen["script"] = script
        findings = [] if step == "no findings" else [Finding(
            title="Orders split below the tender limit", test="split-purchases", condition="Three orders.", criteria="x",
            effect="x", recommendation="x", records=script["result"]["flagged"][0]["records"],
            amount=script["result"]["flagged"][0]["total"], risk="high").model_dump()]
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"summary": "Tested.", "findings": findings,
                                                                              "tests_performed": [script["result"]["tested"]]})])

    result = await run_agent(spec, {"request": "Test the payments"}, model=FunctionModel(model), toolsets=[files])
    assert "limit=2500000, window_days=30 must be values you read" in str(seen["retries"][0].content)
    provenance = seen["script"]["provenance"]
    assert provenance["script"] == "split" and provenance["inputs"]["payments"] == "payments-sample.csv"
    assert provenance["tables"]["payments-sample.csv"] and provenance["library"] == S.library_version()
    assert result.output.findings[0].records == ["P-1002", "P-1003", "P-1004"] and result.output.findings[0].amount == 2940000

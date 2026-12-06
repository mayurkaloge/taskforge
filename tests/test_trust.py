import json
import time

import pytest
from starlette.testclient import TestClient

from agents.evals import DefinitionError, reports, save_report, trust, write_cases
from agents.evals.expect import describe, problems, score
from agents.runtime import definition as definition_module
from agents.runtime import load_agent, load_definition
from agents.runtime import skills as skills_module
from agents.ui import server
from agents.ui.server import Studio, create_app

RESULT = {"summary": "x", "findings": [{"records": ["P-1002", "P-1003", "P-1004"], "title": "Split"}, {"records": ["P-1005"]}],
          "citations": [{"document": "rules/a.pdf"}], "out_of_scope": None}


def test_expectations_anyone_can_write_are_scored_with_reasons():
    scored = score(RESULT, [{"contains": "split"}, {"not_contains": "fraud"}, {"includes": ["P-1002", "P-1004"], "in": "findings.records"},
                            {"includes": ["P-1005", "P-1002"], "in": "findings.records"}, {"excludes": ["P-1001"], "in": "findings.records"},
                            {"count": "findings", "min": 1, "max": 1}, {"declines": False}, {"includes": ["rules/a.pdf"], "in": "citations.document"}])
    assert [s.passed for s in scored] == [True, True, True, False, True, False, True, True]
    assert scored[3].detail == "items [1, 2] hold only some of them" and scored[5].detail == "there are 2"
    assert describe({"includes": ["P-1005"], "in": "findings.records"}) == "one finding holds P-1005"
    assert problems([{"contains": "x", "includes": ["y"]}]) == ["expectation 1 has ['contains', 'includes'] of ['contains', 'not_contains', 'includes', 'excludes', 'count', 'declines', 'equals', 'covers', 'matches']; give exactly one"]
    assert problems([{"includes": ["y"]}])[0].endswith("in, the path of the list they are in") and problems([]) and not problems([{"declines": True}])


def test_an_expectation_on_a_path_the_result_lacks_does_not_pass_vacuously():
    scored = score({"summary": "x"}, [{"count": "findings", "max": 0}, {"excludes": ["P-1001"], "in": "findings.records"},
                                      {"count": "findings", "min": 1}, {"excludes": ["P-1001"], "in": "citations.document"}])
    assert [s.passed for s in scored] == [False, False, False, False]
    assert scored[0].detail == "the result has no findings" and scored[1].detail == "the result has no findings.records"
    kept = score({"findings": [], "citations": []}, [{"count": "findings", "max": 0}, {"excludes": ["P-1001"], "in": "findings.records"},
                                                     {"count": "citations", "min": 1}])
    assert [s.passed for s in kept] == [True, True, False]


def test_a_field_equals_a_value_as_written_not_as_text():
    answer = {"answer": "The documents don't say.", "answered": False, "citations": [], "pages": 3, "status": "Done"}
    scored = score(answer, [{"equals": False, "in": "answered"}, {"equals": True, "in": "answered"}, {"equals": 3, "in": "pages"},
                            {"equals": "done", "in": "status"}, {"equals": 0, "in": "answered"}, {"equals": False, "in": "missing"}])
    assert [s.passed for s in scored] == [True, False, True, True, False, False]
    assert scored[1].detail == "it is false" and describe({"equals": False, "in": "answered"}) == "answered is false"
    assert problems([{"equals": False}]) and problems([{"equals": [1], "in": "x"}]) and not problems([{"equals": False, "in": "answered"}])


def assistant(folder, name="checker", skills=()):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.yaml"
    path.write_text(f"name: {name}\nmodel: test\noutput: agents.outputs.answer:ANSWER\nskills: {list(skills)}\nprompt: Check it.\n"
                    "limits: {requests: 3, cost_usd: 0.05}\n", encoding="utf-8")
    return path


def test_the_fingerprint_changes_with_what_the_assistant_is(tmp_path, monkeypatch):
    skills = tmp_path / "skills"
    (skills / "steps").mkdir(parents=True)
    (skills / "steps" / "SKILL.md").write_text("---\nname: steps\ndescription: When checking\n---\n1. Look.", encoding="utf-8")
    monkeypatch.setattr(skills_module, "DEFAULT_SKILLS", skills)
    d = load_definition(assistant(tmp_path / "defs", skills=["steps"]))
    first = d.fingerprint()
    assert first == load_definition(d.path).fingerprint() and first != d.fingerprint("openai:gpt-4.1-mini")
    (skills / "steps" / "SKILL.md").write_text("---\nname: steps\ndescription: When checking\n---\n1. Look twice.", encoding="utf-8")
    assert load_definition(d.path).fingerprint() != first


def test_each_status_follows_from_the_cases_and_the_last_report(tmp_path):
    cases, root = tmp_path / "cases", tmp_path / "reports"
    d = load_definition(assistant(tmp_path / "defs"))
    assert trust(d, cases, root)["status"] == "experimental"
    write_cases("checker", [{"name": "one", "request": "Check this.", "expect": [{"contains": "ok"}]}], cases)
    assert trust(d, cases, root)["status"] == "not_evaluated"

    from agents.evals import all_cases, new_report

    finished = [0.0]

    def report(passed, fingerprint=None, **kw):
        r = new_report(d, d.model, all_cases("checker", cases), "test")
        finished.append(max(time.time(), finished[-1] + 0.001))
        r.update(cases=1, cases_passed=passed, finished=finished[-1], complete=True, **kw)
        if fingerprint:
            r["fingerprint"] = fingerprint
        save_report(r, root / "checker" / f"r{len(finished):03d}")

    report(0)
    assert trust(d, cases, root)["status"] == "failing"
    report(1)
    t = trust(d, cases, root)
    assert t["status"] == "certified" and t["last"]["cases_passed"] == 1 and len(reports("checker", root)) == 2
    write_cases("checker", [{"name": "one", "request": "Check this again.", "expect": [{"contains": "ok"}]}], cases)
    assert trust(d, cases, root)["status"] == "changed"


def test_the_deployments_own_cases_are_checked_before_they_are_written(tmp_path):
    cases = tmp_path / "cases"
    with pytest.raises(DefinitionError, match="give exactly one"):
        write_cases("checker", [{"name": "bad", "request": "x", "expect": [{}]}], cases)
    with pytest.raises(DefinitionError, match="already exist in the pack"):
        write_cases("exception-hunter", [{"name": "payments-2026", "request": "x", "expect": [{"contains": "y"}]}], cases)
    assert not (cases / "checker.yaml").exists()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    folder.mkdir()
    monkeypatch.setattr(definition_module, "DEFAULT_FOLDER", folder)
    monkeypatch.setattr(skills_module, "DEFAULT_SKILLS", tmp_path / "skills")
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    s = Studio("ddl:", folder=folder, skip_preflight=True)
    s.cases_dir, s.reports_dir, s.skills_dir = tmp_path / "cases", tmp_path / "reports", tmp_path / "skills"
    with TestClient(create_app(s)) as c:
        c.studio, c.folder = s, folder
        yield c


def test_a_pack_assistant_is_read_only_and_a_copy_is_yours(studio):
    studio.post("/api/auth/dev", json={"user": "builder"})
    agents = {a["name"]: a for a in studio.get("/api/agents").json()}
    hunter = agents["exception-hunter"]
    assert not hunter["editable"] and hunter["trust"]["status"] == "not_evaluated" and hunter["trust"]["pack_cases"] == 3
    form = {"name": "exception-hunter", "model": "test", "output": "packs.audit.outputs.findings:FINDINGS", "tools": [], "checks": [],
            "prompt": "Changed.", "overwrite": True}
    refused = studio.post("/api/agents/save", json=form)
    assert refused.status_code == 403 and "make a copy" in refused.json()["error"]
    assert "Changed." not in load_agent("exception-hunter").text
    copy = studio.post("/api/agents/exception-hunter/duplicate", json={"name": "my-hunter"}).json()["name"]
    raw = (studio.folder / f"{copy}.yaml").read_text(encoding="utf-8")
    assert "domain: audit" in raw and "audit/approval-limits" in raw
    mine = {a["name"]: a for a in studio.get("/api/agents").json()}["my-hunter"]
    assert mine["editable"] and mine["error"] is None and mine["trust"]["status"] == "experimental"
    assert load_agent("my-hunter", studio.folder).spec.system_prompt.startswith("You assist auditors")


def test_skills_are_written_in_the_studio_and_used_by_assistants(studio):
    bad = studio.post("/api/skills/save", json={"name": "approval-limits", "description": "x", "text": "1. y"})
    assert bad.status_code == 400 and "another skill is named" in bad.json()["error"]
    assert studio.post("/api/skills/save", json={"name": "advances", "description": "", "text": "1. y"}).status_code == 400
    assert studio.post("/api/skills/save", json={"name": "advances", "description": "Testing contractor advances",
                                                  "text": "1. Find the period.\n2. List the late ones."}).json() == {"saved": "advances"}
    assistant(studio.folder, "advance-checker", skills=["advances"])
    skill = next(k for k in studio.get("/api/skills").json() if k["name"] == "advances")
    assert skill["editable"] and skill["used_by"] == ["advance-checker"] and skill["text"].startswith("1. Find the period.")
    assert "still used by advance-checker" in studio.post("/api/skills/advances/delete", json={}).json()["error"]


def test_an_evaluation_runs_each_case_as_a_run_and_certifies_the_assistant(studio):
    assistant(studio.folder, "checker")
    saved = studio.post("/api/agents/checker/cases", json={"cases": [
        {"name": "first", "request": "Check the first thing.", "expect": [{"not_contains": "zz-never-zz"}]},
        {"name": "second", "request": "Check the second thing.", "expect": [{"count": "citations", "max": 1000}]}]}).json()
    assert [c["name"] for c in saved["own"]] == ["first", "second"] and saved["own"][0]["described"] == ['never mentions "zz-never-zz"']
    assert studio.post("/api/agents/checker/evals", json={"model": "test", "max_cost": 1}).status_code == 200
    for _ in range(100):
        state = studio.get("/api/agents/checker/evals").json()
        if state["running"]["done"]:
            break
        time.sleep(0.1)
    assert state["running"]["passed"] == 2 and state["reports"][0]["cases_passed"] == 2
    runs = [r["folder"] for r in state["reports"][0]["results"]]
    assert all(r.startswith("checker/ui-") for r in runs)
    assert state["trust"]["status"] == "certified"
    checker = {a["name"]: a for a in studio.get("/api/agents").json()}["checker"]
    assert checker["trust"]["status"] == state["trust"]["status"]
    job = studio.get("/api/jobs").json()[0]
    assert job["title"].startswith("Evaluation of checker") and len(studio.get(f"/api/jobs/{job['id']}").json()["runs"]) == 2

def test_an_evaluation_records_a_raising_case_and_still_runs_the_rest(studio, monkeypatch):
    s = studio.studio
    real_start = s.start

    def start_unless_boom(agent, request, *rest, **kw):
        if "boom" in request:
            raise ValueError("the tool server is unreachable")
        return real_start(agent, request, *rest, **kw)

    monkeypatch.setattr(s, "start", start_unless_boom)
    assistant(studio.folder, "checker")
    studio.post("/api/agents/checker/cases", json={"cases": [
        {"name": "first", "request": "Check the first thing.", "expect": [{"not_contains": "zz-never-zz"}]},
        {"name": "second", "request": "boom", "expect": [{"not_contains": "zz-never-zz"}]},
        {"name": "third", "request": "Check the third thing.", "expect": [{"not_contains": "zz-never-zz"}]}]})
    assert studio.post("/api/agents/checker/evals", json={"model": "test", "max_cost": 1}).status_code == 200
    for _ in range(100):
        state = studio.get("/api/agents/checker/evals").json()
        if state["running"]["done"]:
            break
        time.sleep(0.1)
    assert state["running"]["done_cases"] == 3
    report = state["reports"][0]
    by_name = {r["case"]: r for r in report["results"]}
    assert set(by_name) == {"first", "second", "third"}
    assert "the tool server is unreachable" in by_name["second"]["error"] and not by_name["second"]["passed"]
    assert by_name["first"]["folder"] and by_name["third"]["folder"]
    assert report["complete"] is False
    assert state["trust"]["status"] == "not_evaluated"


def test_a_start_refusal_is_recorded_but_does_not_demote_a_certified_assistant(studio, monkeypatch):
    s = studio.studio
    assistant(studio.folder, "checker")
    studio.post("/api/agents/checker/cases", json={"cases": [
        {"name": "first", "request": "Check the first thing.", "expect": [{"not_contains": "zz-never-zz"}]},
        {"name": "second", "request": "Check the second thing.", "expect": [{"not_contains": "zz-never-zz"}]}]})
    assert studio.post("/api/agents/checker/evals", json={"model": "test", "max_cost": 1}).status_code == 200
    for _ in range(100):
        state = studio.get("/api/agents/checker/evals").json()
        if state["running"]["done"]:
            break
        time.sleep(0.1)
    assert state["trust"]["status"] == "certified"

    def refuse(agent, request, *rest, **kw):
        raise ValueError("This could cost up to $0.05, and only $0.00 of today's $5.00 spending limit is left, "
                         "so it wasn't started")

    monkeypatch.setattr(s, "start", refuse)
    time.sleep(1.0)  # a report folder is named to the second; keep the certified report's folder from being overwritten
    assert studio.post("/api/agents/checker/evals", json={"model": "test", "max_cost": 1}).status_code == 200
    for _ in range(100):
        state = studio.get("/api/agents/checker/evals").json()
        if state["running"]["done"]:
            break
        time.sleep(0.1)
    newest = state["reports"][0]
    assert newest["cases"] == 2 and all("spending limit" in r["error"] for r in newest["results"])
    assert newest["complete"] is False
    assert state["trust"]["status"] == "certified"


def test_coverage_of_a_reference_set_and_comparison_with_a_reference_file(tmp_path):
    (tmp_path / "expected").mkdir()
    (tmp_path / "expected" / "findings.json").write_text(json.dumps(
        [{"title": "Split invoice", "records": ["P-1002", "P-1004"]}, {"title": "Duplicate", "records": ["P-1005"]}]), encoding="utf-8")
    (tmp_path / "expected" / "answer.txt").write_text("the  Documents don't say.\n", encoding="utf-8")
    scored = score(RESULT, [{"covers": ["P-1002", "P-1004", "P-1005"], "in": "findings.records"},
                            {"covers": ["P-1002", "P-1004", "P-1005", "P-1009"], "in": "findings.records", "share": 0.75},
                            {"covers": ["split", "rules/a.pdf", "zz-never"]},
                            {"matches": "expected/findings.json", "in": "findings"},
                            {"matches": "expected/missing.json"}], tmp_path)
    assert [s.passed for s in scored] == [True, True, False, False, False]
    assert scored[2].detail == "2 of 3; missing zz-never"
    assert scored[3].detail == "differs at findings[0].records has 3 items, not 2, findings[0].title, findings[1].title"
    assert scored[4].detail.startswith("the reference can't be read: FileNotFoundError")
    answer = {"answer": "The documents  DON'T say.", "answered": False}
    scored = score(answer, [{"matches": "expected/answer.txt", "in": "answer"}, {"matches": "expected/answer.txt"}], tmp_path)
    assert scored[0].passed and not scored[1].passed and scored[1].detail == "differs at the result"
    assert describe({"covers": ["a", "b"], "in": "x.y", "share": 0.5}) == "at least 50% of a, b are in x.y"
    assert describe({"matches": "ref.json"}) == "the result matches ref.json"
    assert problems([{"covers": []}]) and problems([{"covers": ["a"], "share": 0}]) and problems([{"matches": "../secret.yaml"}])
    assert problems([{"matches": "C:/x.json"}]) and not problems([{"covers": ["a"], "share": 0.5}, {"matches": "expected/ref.json", "in": "a"}])


def test_a_reference_file_is_found_next_to_the_case_file_and_fingerprinted(tmp_path):
    from agents.evals import all_cases, cases_fingerprint, score as score_case

    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "ref.json").write_text('{"answered": true}', encoding="utf-8")
    with pytest.raises(DefinitionError, match="no such files"):
        write_cases("checker", [{"name": "one", "request": "Check.", "expect": [{"matches": "gone.json"}]}], cases)
    write_cases("checker", [{"name": "one", "request": "Check.", "expect": [{"matches": "ref.json"}]}], cases)
    pairs = all_cases("checker", cases)
    assert pairs[0][1].references == ((cases / "ref.json").resolve(),)
    assert [s.passed for s in score_case(pairs[0][0], pairs[0][1], {"answered": True})] == [True]
    assert [s.detail for s in score_case(pairs[0][0], pairs[0][1], {"answered": False})] == ["differs at answered"]
    first = cases_fingerprint(pairs)
    (cases / "ref.json").write_text('{"answered": false}', encoding="utf-8")
    assert cases_fingerprint(all_cases("checker", cases)) != first

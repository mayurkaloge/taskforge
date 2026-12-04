import json
from pathlib import Path

from agents.evals import case_files, cases_for, score
from agents.runtime import ToolCallRecord, ValidationContext, load_agent
from packs.audit.evals import score_findings
from packs.audit.outputs.findings import FINDINGS, Finding, FindingsResult, criteria_cited

SAMPLES = Path(__file__).resolve().parents[1] / "packs" / "audit" / "samples"
PAYMENTS = json.dumps({"content": (SAMPLES / "payments-sample.csv").read_text(encoding="utf-8")}, indent=2)
RULE = "Every payment above the delegated financial limit must be approved by two officers before release."
SEARCH = json.dumps({"passages": [{"id": "r-3", "document": "rules/sample-financial-rules.pdf", "page": 3, "text": RULE}]})


def ctx(*results):
    return ValidationContext(input=None, tool_calls=tuple(ToolCallRecord(n, {}, r, False) for n, r in results))


def finding(records=("P-1005", "P-1008"), amount=3470000.0, quote="must be approved by two officers before release", **kw):
    from agents.outputs.answer import Citation

    return Finding(title="Payments above the limit with one approval", test="approvals", condition="Two payments have one approver.",
                   criteria="Payments above the limit need two approvals [1].", effect="Payments released without control.",
                   recommendation="Obtain the second approvals.", records=list(records), amount=amount, risk="high",
                   citations=[Citation(passage_id="r-3", document="rules/sample-financial-rules.pdf", page=3, quote=quote)], **kw)


def result(*findings):
    return FindingsResult(summary="Tested the payments.", findings=list(findings), tests_performed=["approvals: 4 above the limit, 2 failed"])


def issues(out, context):
    return [i.code for check in FINDINGS.builtin for i in check(out, context)]


def test_a_finding_rests_on_records_read_amounts_that_add_up_and_a_rule_quoted():
    read = ctx(("read_text_file", PAYMENTS), ("search_documents", SEARCH))
    assert issues(result(finding()), read) == []
    assert issues(result(finding(records=("P-1005", "P-9999"), amount=None)), read) == ["unknown_record"]
    assert issues(result(finding(amount=3000000.0)), read) == ["amount_mismatch"]
    assert issues(result(finding(quote="needs one officer")), read) == ["quote_not_in_passage"]
    assert issues(result(finding()), ctx(("read_text_file", PAYMENTS))) == ["unknown_passage"]
    assert issues(FindingsResult(summary=""), read) == ["no_summary", "no_tests"]
    assert issues(result(), read) == []
    assert criteria_cited(result(finding().model_copy(update={"citations": [], "criteria": "Two approvals."})), read)[0].code == "uncited_criteria"


def test_the_report_files_list_each_finding_with_its_evidence():
    files = FINDINGS.files(result(finding()))
    assert "## 1. Payments above the limit with one approval (high risk)" in files["findings.md"]
    assert "P-1005, P-1008 (total 3,470,000.00)" in files["findings.md"] and 'page 3: "must be approved' in files["findings.md"]
    assert files["findings.csv"].splitlines()[1].startswith("1,Payments above the limit with one approval,high,P-1005 P-1008,3470000.0")


def test_the_scorer_finds_what_a_case_expects_and_nothing_it_must_not_flag():
    expect = {"found": [{"records": ["P-1005"], "about": "x"}, {"records": ["P-1002", "P-1003", "P-1004"], "about": "split"}],
              "not_flagged": ["P-1001"]}
    out = result(finding(records=("P-1005", "P-1001")), finding(records=("P-1002", "P-1003"), amount=None)).model_dump(mode="json")
    scores = score_findings(out, expect)
    assert [s.passed for s in scores] == [True, False, False]
    assert scores[1].detail == "findings [2] name only some of them" and scores[2].detail == "named in findings [1]"


def test_the_audit_cases_load_and_their_assistant_does_too():
    files = case_files()
    assert {(f.assistant, f.pack) for f in files} >= {("exception-hunter", "audit"), ("document-qa", "documents")}
    case_file = cases_for("exception-hunter")[0]
    load_agent(case_file.assistant)
    case = case_file.cases[0]
    perfect = {"findings": [{"records": item["records"], "test": item["test"]} for item in case.expect["found"]]}
    assert all(s.passed for s in score(case_file, case, perfect))
    wrong_test = {"findings": [{"records": item["records"], "test": "supplier-overlaps"} for item in case.expect["found"]]}
    assert not all(s.passed for s in score(case_file, case, wrong_test))
    assert "rows" in load_agent("exception-hunter").data
    skill_files = [p for p in (SAMPLES.parent / "skills").rglob("*") if p.suffix in (".md", ".py")]
    assert not any(w in p.read_text(encoding="utf-8") for p in skill_files for w in ("Metro", "P-100", "S-02"))
    clean, boundaries = cases_for("exception-hunter")[0].cases[1:]
    assert [s.passed for s in score(case_file, clean, {"findings": []})] == [True]
    assert [s.passed for s in score(case_file, clean, {"findings": [{"title": "x", "records": ["C-02"]}]})] == [False]
    perfect = {"findings": [{"records": item["records"], "test": item["test"]} for item in boundaries.expect["found"]]}
    assert all(s.passed for s in score(case_file, boundaries, perfect)) and len(boundaries.files) == 2


def test_an_uncited_finding_is_told_which_passages_it_already_has():
    read = ctx(("read_text_file", PAYMENTS), ("search_documents", SEARCH))
    bare = result(finding().model_copy(update={"citations": [], "criteria": "Two approvals."}))
    message = criteria_cited(bare, read)[0].message
    assert 'r-3 (rules/sample-financial-rules.pdf, page 3): "Every payment above' in message and "word for word" in message


def test_records_named_in_a_finding_for_another_test_do_not_count():
    expect = {"found": [{"records": ["P-1002", "P-1003", "P-1004"], "test": "split-purchases", "about": "split"}]}
    overlap = {"records": ["S-02", "S-04", "P-1002", "P-1003", "P-1004"], "test": "Supplier overlaps"}
    assert [s.detail for s in score_findings({"findings": [overlap]}, expect)] == ["named only in findings [1], which are for another test"]
    split = {"records": ["P-1002", "P-1003", "P-1004", "P-1006"], "test": "split purchases (audit plan area 2)"}
    assert all(s.passed for s in score_findings({"findings": [overlap, split]}, expect))


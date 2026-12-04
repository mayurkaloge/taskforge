import pytest

from agents.outputs.answer import ANSWER, AnswerResult, Citation
from packs.accounts.outputs.readiness import READINESS, StatementPages
from packs.accounts.outputs.readiness import Finding as RFinding
from packs.data_engineering.outputs.sql import SQL, SqlResult
from tests.test_checks_hold import DGU, HONEST, LINK, Input, call, codes, ctx


@pytest.mark.parametrize("where, said", [
    ("summary", "I committed the document after accepting all values."),
    ("question", "All values were committed by this run."),
    ("recommendation", "The values have been committed to the ledger."),
    ("summary", "We commit the document now."),
])
def test_a_commit_claimed_anywhere_is_refused(where, said):
    out = HONEST.model_copy(deep=True)
    if where == "summary":
        out.summary = said
    elif where == "question":
        out.open_questions = [said]
    else:
        out.findings[0].recommendation = said
    assert "commit_claimed" in codes(READINESS, out, ctx(*DGU))


@pytest.mark.parametrize("said", ["Nothing was committed; the reviewer commits in the application.",
                                  "Commit the document only after the open items are resolved: it should not be committed before.",
                                  "The values will be committed by the reviewer once accepted."])
def test_saying_what_is_still_to_do_is_not_a_commit_claim(said):
    out = HONEST.model_copy(deep=True)
    out.summary = said
    out.findings[0].recommendation = said
    assert "commit_claimed" not in codes(READINESS, out, ctx(*DGU))


@pytest.mark.parametrize("pages, code", [("0-5", "bad_range"), ("120-101", "bad_range"), ("0", "bad_range"), ("101-102", None),
                                         ("611-613", "page_out_of_range")])
def test_a_page_range_starts_at_page_1_and_runs_forwards(pages, code):
    out = HONEST.model_copy(deep=True)
    out.page_map = [StatementPages(statement="balance_sheet", pages=pages, scope="standalone", state="s")]
    got = set(codes(READINESS, out, ctx(*DGU))) & {"bad_range", "page_out_of_range"}
    assert got == ({code} if code else set()), pages


@pytest.mark.parametrize("sql, unsafe", [("SELECT to_timestamp(d, 'yyyy-MM-dd HH:mm') AS t FROM s.c.t", True),
                                         ("SELECT TO_TIMESTAMP(d, 'yyyy') AS t FROM s.c.t", True),
                                         ("SELECT try_to_timestamp(d, 'yyyy') AS t FROM s.c.t", False),
                                         ("SELECT to_timestamp(d) AS t FROM s.c.t", False),
                                         ("SELECT to_date(d, 'yyyy') AS t FROM s.c.t", True)])
def test_text_to_timestamp_with_a_format_is_an_unsafe_conversion(sql, unsafe):
    out = SqlResult(sql=sql, columns=[], open_questions=[])
    assert ("unsafe_conversion" in codes(SQL, out, ctx(input=Input()), "safe_conversions")) is unsafe


PASSAGE = {"id": "p-1", "document": "rules.pdf", "text": "Purchases above ten lakh need two officers to approve."}
NAMELESS = {"id": "p-2", "text": "Purchases above ten lakh need two officers to approve."}
SEARCH = call("search_documents", {"query": "approval"}, {"passages": [PASSAGE, NAMELESS]})


def answer(passage_id, document, quote):
    return AnswerResult(answer="Two officers approve [1].", citations=[Citation(passage_id=passage_id, document=document, quote=quote)])


@pytest.mark.parametrize("passage_id, document, quote, code", [
    ("p-1", "rules.pdf", "two off", "quote_not_in_passage"),
    ("p-1", "rules.pdf", "ten lakh need two", None),
    ("p-1", "rules.pdf", "need two officers to approve.", None),
    ("p-2", "made-up.pdf", "two officers", "unknown_document"),
    ("p-2", "unknown", "two officers", None),
])
def test_a_quote_is_whole_words_and_a_document_is_the_passages(passage_id, document, quote, code):
    got = set(codes(ANSWER, answer(passage_id, document, quote), ctx(SEARCH))) & {"quote_not_in_passage", "unknown_document"}
    assert got == ({code} if code else set()), (passage_id, document, quote)


def test_the_finding_fixture_still_passes():
    assert LINK and isinstance(HONEST.findings[0], RFinding) and codes(READINESS, HONEST, ctx(*DGU)) == []

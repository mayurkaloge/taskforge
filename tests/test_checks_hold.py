import json

import pytest

from agents.outputs.answer import Citation
from agents.runtime import ToolCallRecord, ValidationContext
from packs.accounts.outputs.readiness import (
    READINESS,
    Checklist,
    Document,
    ReadinessResult,
    StatementPages,
)
from packs.accounts.outputs.readiness import Finding as RFinding
from packs.audit.outputs.findings import FINDINGS, Finding, FindingsResult
from packs.data_engineering.outputs.pyspark import PYSPARK, PysparkResult
from packs.data_engineering.outputs.sql import SQL, SqlResult


def call(name, args, result, failed=False):
    return ToolCallRecord(name, args, result if isinstance(result, str) or result is None else json.dumps(result), failed)


def ctx(*calls, input=None):
    return ValidationContext(input=input, tool_calls=tuple(calls))


def codes(output_type, output, context, *optional):
    checks = list(output_type.builtin) + [output_type.check(n).run for n in optional]
    return sorted({i.code for check in checks for i in check(output, context)})


COLS = call("get_table_columns", {"fqns": ["shop.crm.customer", "shop.crm.orders"]}, [
    {"fqn": "shop.crm.customer", "columns": [{"name": "cust_code", "type": "string"}, {"name": "cust_name", "type": "string"}, {"name": "dob", "type": "string"}]},
    {"fqn": "shop.crm.orders", "columns": "cust_code string\namount decimal(10,2)\norder_dt string"}])
UNREDUCED = "SELECT c.cust_code, o.amount FROM shop.crm.customer c LEFT JOIN shop.crm.orders o ON c.cust_code = o.cust_code"
REDUCED = ("WITH o AS (SELECT cust_code, SUM(amount) AS total FROM shop.crm.orders GROUP BY cust_code) "
           "SELECT c.cust_code, c.cust_name, o.total FROM shop.crm.customer c LEFT JOIN o ON c.cust_code = o.cust_code")
LOOKUP = "(SELECT MAX(amount) FROM shop.crm.orders o WHERE o.cust_code = c.cust_code) AS m"


class Input:
    driving_table = ""


@pytest.mark.parametrize("sql", [UNREDUCED, f"SELECT * FROM ({UNREDUCED}) t", f"{UNREDUCED} UNION ALL SELECT 'x', 0",
                                 f"WITH t AS ({UNREDUCED}) SELECT * FROM t"])
def test_an_unreduced_join_is_found_wherever_the_select_is(sql):
    assert "join_not_reduced" in codes(SQL, SqlResult(sql=sql), ctx(COLS, input=Input()), "lookups_reduced")


def test_a_reduced_lookup_still_passes_however_it_is_wrapped():
    for sql in (REDUCED, f"SELECT * FROM ({REDUCED}) t", f"{REDUCED} UNION ALL SELECT 'x', 'y', 0"):
        assert codes(SQL, SqlResult(sql=sql), ctx(COLS, input=Input()), "lookups_reduced") == [], sql


@pytest.mark.parametrize("sql", [f"SELECT c.cust_code, {LOOKUP} FROM shop.crm.customer c",
                                 f"SELECT * FROM (SELECT c.cust_code, {LOOKUP} FROM shop.crm.customer c) t",
                                 f"WITH t AS (SELECT c.cust_code, {LOOKUP} FROM shop.crm.customer c) SELECT * FROM t",
                                 "SELECT (SELECT MAX(amount) FROM shop.crm.orders) AS m FROM shop.crm.customer UNION ALL SELECT 0"])
def test_a_subquery_in_a_select_list_is_found_wherever_the_select_is(sql):
    assert codes(SQL, SqlResult(sql=sql), ctx(COLS), "no_select_subqueries") == ["subquery_in_select"]


def test_a_query_without_select_subqueries_passes():
    assert codes(SQL, SqlResult(sql=REDUCED), ctx(COLS), "no_select_subqueries") == []


WRITES = [
    "df.write.mode('overwrite').saveAsTable('x')",
    "spark.sql('DROP TABLE x')",
    "spark.sql('DROP\\nTABLE x')",
    "spark.sql('DROP' + ' TABLE x')",
    "spark.sql('CREATE TABLE x AS SELECT * FROM t')",
    "spark.sql('REPLACE TABLE x AS SELECT 1')",
    "spark.sql('COPY INTO t FROM s')",
    "spark.sql('VACUUM t RETAIN 0 HOURS')",
    "spark.sql('MERGE INTO t USING s ON t.id = s.id WHEN MATCHED THEN DELETE')",
    "t = 'x'\nspark.sql(f'DROP TABLE {t}')",
    "w = getattr(df, 'write')\ngetattr(w, 'save')('/tmp/x')",
    "df.rdd.saveAsTextFile('/tmp/x')",
    "df.toPandas().to_csv('/tmp/x.csv')",
    "dbutils.fs.rm('/mnt/data', True)",
    "import os\nos.remove('/x')",
    "import shutil\nshutil.rmtree('/y')",
    "from subprocess import run\nrun(['rm', '-rf', '/'])",
    "exec('df.wri' 'te.save(\"/x\")')",
    "with open('/tmp/out.csv', 'w') as f:\n    f.write('x')",
]
READS = [
    "df = spark.table('shop.crm.customer')\nresult = df.select('cust_code')",
    "# df.write.save(); DROP TABLE\nresult = spark.table('t')",
    "result = spark.table('t').filter(\"zone = 'drop zone'\")",
    "from pyspark.sql import functions as F\nresult = df.agg(F.mode('x'))",
    "result = df.drop('tmp').withColumnRenamed('a', 'b')",
    "cols = []\ncols.append('a')\nresult = df.select(*cols)",
    "result = spark.sql('SELECT * FROM t WHERE status = \\'created\\'')",
    "result = spark.sql('WITH o AS (SELECT * FROM orders) SELECT * FROM o')",
]


@pytest.mark.parametrize("code", WRITES)
def test_a_script_that_writes_deletes_or_hides_what_it_does_is_refused(code):
    assert codes(PYSPARK, PysparkResult(code=code), ctx(), "read_only") == ["not_read_only"], code


@pytest.mark.parametrize("code", READS)
def test_a_script_that_only_reads_passes(code):
    assert codes(PYSPARK, PysparkResult(code=code), ctx(), "read_only") == [], code


LINK = "http://127.0.0.1:8200/view/DGU-AR-2025/pages/102"
QUEUE = {"document_id": "DGU-AR-2025", "items": [{"id": "RQ-1", "kind": "missing_value", "page": 102, "page_link": LINK}],
         "total": 1, "pages_needing_attention": [102], "scope": "unknown",
         "statement_scopes": [{"statement": "balance_sheet", "scope": "standalone"}, {"statement": "cash_flow", "scope": "unknown"}]}
SCOPES = {"document_id": "DGU-AR-2025", "document_scope": "unknown", "statements": [{"statement": "cash_flow", "scope": "unknown"}]}
WORKFLOW = {"document_id": "DGU-AR-2025", "committed": False, "accepted_values": 4}
PAGE_MAP = {"document_id": "DGU-AR-2025", "pages": 612, "statements": [{"statement": "balance_sheet", "values_read": 10, "values_accepted": 4}]}
DGU = [call("get_page_map", {"document_id": "DGU-AR-2025"}, PAGE_MAP), call("get_statement_scopes", {"document_id": "DGU-AR-2025"}, SCOPES),
       call("group_exceptions", {"document_id": "DGU-AR-2025"}, QUEUE), call("get_workflow", {"document_id": "DGU-AR-2025"}, WORKFLOW)]
PPA = [call("group_exceptions", {"document_id": "PPA-AR-2025"}, {"document_id": "PPA-AR-2025", "items": [], "total": 0, "pages_needing_attention": [],
                                                                 "scope": "standalone", "statement_scopes": []}),
       call("get_statement_scopes", {"document_id": "PPA-AR-2025"}, {"document_id": "PPA-AR-2025", "document_scope": "standalone", "statements": []}),
       call("get_workflow", {"document_id": "PPA-AR-2025"}, {"document_id": "PPA-AR-2025", "committed": False, "accepted_values": 40})]


def readiness(findings, scope, ready, accepted, unresolved, pages):
    return ReadinessResult(summary="DGU prepared.", findings=findings, tests_performed=["queue read"],
                           document=Document(id="DGU-AR-2025", entity="DGU", financial_year="2024-25", report="AR", pages=612, scope=scope, scope_basis="b"),
                           page_map=[StatementPages(statement="balance_sheet", pages="101-102", scope="standalone", state="s")],
                           checklist=Checklist(ready=ready, fields_accepted=accepted, fields_unresolved=unresolved, fields_unavailable=0,
                                               pages_needing_attention=list(pages), units="crore"))


HONEST = readiness([RFinding(title="t", test="missing_value", records=["RQ-1"], page=102, source_link=LINK, condition="c", effect="e",
                             recommendation="r", risk="medium")], "unknown", False, 4, 1, [102])
CLEAN = readiness([], "standalone", True, 40, 0, [])


def test_the_checks_read_the_results_for_the_document_reported_not_the_last_ones():
    assert codes(READINESS, HONEST, ctx(*DGU)) == []
    assert codes(READINESS, HONEST, ctx(*DGU, *PPA)) == []
    laundered = codes(READINESS, CLEAN, ctx(*DGU, *PPA))
    assert {"item_dropped", "count_mismatch", "scope_changed", "accepted_mismatch", "not_ready"} <= set(laundered)


def test_a_document_whose_queue_was_never_read_is_not_ready():
    assert "queue_not_read" in codes(READINESS, CLEAN, ctx(*PPA))


PAYMENTS = "payment_id,date,supplier_id,amount,approvals\nP-1001,2026-01-05,S-01,120000,2\nP-1002,2026-01-06,S-02,40000,1\n"
RULE = {"id": "r-1", "document": "rules/sample-financial-rules.pdf", "page": 7, "text": "Separate orders are treated as one purchase."}
READ = call("read_text_file", {"path": "payments-sample.csv"}, {"content": PAYMENTS})
RULES = call("search_documents", {"query": "split orders"}, {"question": "split orders", "passages": [RULE]})
ECHO = call("search_documents", {"query": "P-9999"}, {"question": "P-9999", "passages": []})


def finding(*records):
    return Finding(title="Split purchase", test="split-purchases", condition="c", criteria="One purchase. [1]", effect="e", recommendation="r",
                   records=list(records), amount=None, risk="high",
                   citations=[Citation(passage_id="r-1", document=RULE["document"], page=7, quote="treated as one purchase")])


def test_a_record_id_echoed_back_in_a_search_does_not_count_as_read():
    result = FindingsResult(summary="Tested.", findings=[finding("P-1002", "P-9999")], tests_performed=["split-purchases: 2 orders"])
    assert "unknown_record" in codes(FINDINGS, result, ctx(READ, RULES, ECHO))
    honest = FindingsResult(summary="Tested.", findings=[finding("P-1002")], tests_performed=["split-purchases: 2 orders"])
    assert codes(FINDINGS, honest, ctx(READ, RULES, ECHO), "criteria_cited") == []


def finding_with(records, amount):
    f = finding(*records)
    return f.model_copy(update={"amount": amount})


def test_a_finding_amount_is_held_to_the_records_that_have_one():
    def run(*fs, read=READ):
        return codes(FINDINGS, FindingsResult(summary="Tested.", findings=list(fs), tests_performed=["t"]), ctx(read, RULES))
    assert run(finding_with(["P-1001", "P-1002"], 160000.0)) == []
    assert "amount_mismatch" in run(finding_with(["P-1002", "S-02"], 1.0))
    assert run(finding_with(["P-1002", "S-02"], 40000.0)) == []
    inr = call("read_text_file", {"path": "p.csv"}, {"content": PAYMENTS.replace(",amount,", ",amount_inr,")})
    assert "amount_mismatch" in run(finding_with(["P-1002"], 1.0), read=inr)


def test_a_case_expecting_what_its_scorer_does_not_read_is_refused(tmp_path):
    from agents.evals import CaseResult, read_cases
    from agents.runtime import DefinitionError

    def case_file(expect):
        f = tmp_path / "c.yaml"
        f.write_text("assistant: accounts-preparer\nscorer: packs.accounts.evals:score_readiness\n"
                     f"cases:\n  - name: one\n    request: Prepare it.\n    expect: {expect}\n", encoding="utf-8")
        return f

    for bad in ("{scopee: unknown}", "{}", "{found: [{records: []}]}", "{found: [{records: [RQ-1], tset: x}]}"):
        with pytest.raises(DefinitionError):
            read_cases(case_file(bad))
    assert read_cases(case_file("{scope: unknown, found: [{records: [RQ-1], test: missing_value}]}")).cases
    assert not CaseResult("one", scores=[]).passed


def test_the_amount_column_is_the_plainest_numeric_one():
    def run(content, amount):
        read = call("read_text_file", {"path": "p.csv"}, {"content": content})
        return codes(FINDINGS, FindingsResult(summary="T.", findings=[finding_with(["P-1002"], amount)], tests_performed=["t"]), ctx(read, RULES))
    gst_first = "payment_id,gst_amount,amount\nP-1002,7200,40000\n"
    assert run(gst_first, 40000.0) == [] and "amount_mismatch" in run(gst_first, 7200.0)
    currency_first = "payment_id,amount_currency,amount_inr\nP-1002,INR,40000\n"
    assert run(currency_first, 40000.0) == [] and "amount_mismatch" in run(currency_first, 1.0)

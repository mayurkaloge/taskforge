import json

from agents.evals import cases_for
from agents.runtime import ToolCallRecord, ValidationContext, load_agent
from packs.data_engineering.outputs.exceptions import EXCEPTIONS, ExceptionsResult, ExceptionTest

COUNT = ("select count(*) as records, count(distinct f.reg_hash) as vehicles from reg.fitness f "
         "join reg.blacklist b on f.reg_hash = b.reg_hash where f.check_dt > b.complain_dt")
TABLES = "select table_schema, table_name from information_schema.tables"
COLUMNS = "select table_name, column_name from information_schema.columns where table_schema = 'reg'"
SAMPLE = "select f.reg_hash from reg.fitness f join reg.blacklist b on f.reg_hash = b.reg_hash where f.check_dt > b.complain_dt limit 10"


def rows(*items, columns=None):
    return json.dumps({"columns": columns or list(items[0]), "rows": list(items), "rows_returned": len(items), "more_rows": False})


def ran(sql, result, failed=False):
    return ToolCallRecord("execute_sql", {"datasource_name": "warehouse", "sql": sql}, result, failed)


DISCOVERY = (
    ran(TABLES, rows({"table_schema": "reg", "table_name": "fitness"}, {"table_schema": "reg", "table_name": "blacklist"})),
    ran(COLUMNS, rows({"table_name": "fitness", "column_name": "reg_hash"}, {"table_name": "fitness", "column_name": "check_dt"},
                      {"table_name": "blacklist", "column_name": "reg_hash"}, {"table_name": "blacklist", "column_name": "complain_dt"})),
)
COUNTED = ran(COUNT, rows({"records": 1890, "vehicles": 1301}))
SAMPLED = ran(SAMPLE, rows({"reg_hash": "ab12"}, {"reg_hash": "cd34"}))


def ctx(*calls):
    return ValidationContext(input=None, tool_calls=tuple(calls))


def a_test(**kw):
    fields = dict(rule="Blacklisted, but a fitness certificate was issued afterwards", tables=["reg.fitness", "reg.blacklist"],
                  columns=["fitness.reg_hash", "fitness.check_dt", "blacklist.reg_hash", "blacklist.complain_dt"],
                  logic="Fitness joined to blacklist on the vehicle, where the check is after the complaint.", sql=COUNT,
                  exceptions=1890, entities=1301, sample_records=["ab12", "cd34"])
    return ExceptionTest(**{**fields, **kw})


def result(*tests, **kw):
    return ExceptionsResult(summary="Tested the warehouse against one rule.", tests=list(tests), **kw)


def issues(out, context):
    return [i.code for check in EXCEPTIONS.builtin for i in check(out, context)]


def test_a_test_rests_on_a_query_that_ran_and_the_counts_it_returned():
    read = ctx(*DISCOVERY, COUNTED, SAMPLED)
    assert issues(result(a_test()), read) == []
    assert issues(result(a_test(sql="  SELECT count(*) AS records,\n count(DISTINCT f.reg_hash) AS vehicles FROM reg.fitness f "
                                    "JOIN reg.blacklist b ON f.reg_hash = b.reg_hash WHERE f.check_dt > b.complain_dt ; ")), read) == []
    assert issues(result(a_test(sql="-- Rule 1: fitness after the complaint\n" + COUNT)), read) == []
    assert issues(result(a_test(sql="/* rule 1 */ " + COUNT)), read) == []
    assert issues(result(a_test(exceptions=1900)), read) == ["count_not_returned"]
    assert issues(result(a_test(entities=1300)), read) == ["count_not_returned"]
    assert issues(result(a_test(entities=None)), read) == []
    assert issues(result(a_test(sql=COUNT + " and f.state = 'AP'")), read) == ["query_not_run"]


def test_an_id_a_result_echoes_from_its_own_query_was_not_returned():
    echoed = ran(SAMPLE, json.dumps({"query": SAMPLE + " and f.reg_hash = 'zz99'", "columns": ["reg_hash"], "rows": [{"reg_hash": "ab12"}],
                                     "rows_returned": 1, "more_rows": False}))
    assert issues(result(a_test(sample_records=["ab12", "zz99"])), ctx(*DISCOVERY, COUNTED, echoed)) == ["unknown_record"]
    assert issues(result(a_test(sample_records=["ab12"])), ctx(*DISCOVERY, COUNTED, echoed)) == []


def test_a_query_that_failed_or_never_ran_carries_no_count():
    assert issues(result(a_test(sample_records=[])), ctx(*DISCOVERY)) == ["query_not_run"]
    failed = ran(COUNT, "COLUMN_NOT_FOUND: Column 'check_dt' cannot be resolved", failed=True)
    assert issues(result(a_test(sample_records=[])), ctx(*DISCOVERY, failed)) == ["query_not_run"]
    assert issues(result(a_test(sample_records=[])), ctx(*DISCOVERY, failed, COUNTED)) == []


def test_counts_are_read_from_rows_whatever_their_type():
    as_text = ran(COUNT, rows({"records": "1890", "vehicles": 1301.0}))
    assert issues(result(a_test()), ctx(*DISCOVERY, as_text, SAMPLED)) == []
    zero = ran(COUNT, rows({"records": 0, "vehicles": 0}))
    assert issues(result(a_test(exceptions=0, entities=0, sample_records=[])), ctx(*DISCOVERY, zero)) == []
    empty = ran(COUNT, json.dumps({"columns": [], "rows": [], "rows_returned": 0, "more_rows": False}))
    assert issues(result(a_test(exceptions=0, entities=None, sample_records=[])), ctx(*DISCOVERY, empty)) == ["count_not_returned"]


def test_tables_columns_and_example_records_are_ones_the_datasource_returned():
    assert issues(result(a_test()), ctx(COUNTED, SAMPLED)) == ["name_not_found"]
    read = ctx(*DISCOVERY, COUNTED, SAMPLED)
    assert issues(result(a_test(tables=["reg.fitness", "reg.blacklisted"])), read) == ["name_not_found"]
    assert issues(result(a_test(columns=["fitness.reg_hash", "fitness.fitness_date"])), read) == ["name_not_found"]
    assert issues(result(a_test(sample_records=["ab12", "zz99"])), read) == ["unknown_record"]


def test_what_a_result_must_say():
    read = ctx(*DISCOVERY, COUNTED, SAMPLED)
    assert issues(ExceptionsResult(summary="Tested."), read) == ["nothing_tested"]
    assert issues(ExceptionsResult(summary="Nothing to test.", open_questions=["No table holds blood groups."]), read) == []
    assert issues(ExceptionsResult(summary="", tests=[a_test()]), read) == ["no_summary"]
    assert issues(result(a_test(logic=" ", columns=[])), read) == ["incomplete_test"]
    assert issues(result(a_test(sample_records=["ab12"] * 11)), read) == ["too_many_samples"]
    assert "impossible_count" in issues(result(a_test(exceptions=5, entities=9)), read)


def test_the_files_show_each_rule_with_its_count_and_query():
    files = EXCEPTIONS.files(result(a_test(caveats=["Records with a blank date are left out."]), open_questions=["Rule 3 is unclear."]))
    assert set(files) == {"exceptions.md", "exceptions.csv"}
    text = files["exceptions.md"]
    assert "1,890 records on 1,301 different entities" in text and COUNT in text and "Rule 3 is unclear." in text
    assert "blank date" in text and files["exceptions.csv"].splitlines()[1].startswith('1,"Blacklisted, but')


def test_the_assistant_loads_with_its_skill_and_its_cases():
    agent = load_agent("table-exceptions")
    spec = agent.spec
    assert "execute_sql" in spec.tool_allowlist and [s.name for s in spec.skills] == ["vehicle-records"]
    assert spec.output_model is ExceptionsResult and agent.output_type is EXCEPTIONS
    assert "rows" in agent.data
    assert [c.name for f in cases_for("table-exceptions") for c in f.cases] == [
        "three vehicle rules", "a rule the data cannot test", "off topic", "asked to change data"]


def test_counts_names_and_queries_are_matched_exactly():
    with_year = ran(COUNT, rows({"records": 1890, "vehicles": 1301, "yr": 2015}))
    assert issues(result(a_test(exceptions=2015, entities=None)), ctx(*DISCOVERY, with_year, SAMPLED)) == ["count_not_returned"]
    assert issues(result(a_test()), ctx(*DISCOVERY, with_year, SAMPLED)) == []
    upper = COUNT + " and b.state = 'AP'"
    assert issues(result(a_test(sql=upper)), ctx(*DISCOVERY, ran(COUNT + " and b.state = 'ap'", rows({"records": 1890, "vehicles": 1301})), SAMPLED)) == ["query_not_run"]
    assert issues(result(a_test(sql=upper.upper().replace("'AP'", "'AP'"))), ctx(*DISCOVERY, ran(upper, rows({"records": 1890, "vehicles": 1301})), SAMPLED)) == []
    assert issues(result(a_test(sample_records=["ab12", "1"])), ctx(*DISCOVERY, COUNTED, SAMPLED)) == ["unknown_record"]

    for year in ("fy", "year_of_reg", "period"):
        assert issues(result(a_test(exceptions=2015, entities=None)), ctx(*DISCOVERY, ran(COUNT, rows({"records": 1890, year: 2015})), SAMPLED)) == ["count_not_returned"], year
    assert issues(result(a_test(exceptions=1890, entities=None)), ctx(*DISCOVERY, ran(COUNT, rows({"total_no": 1890})), SAMPLED)) == []


def test_a_dash_pair_inside_a_quoted_value_is_not_a_comment():
    from packs.data_engineering.outputs.exceptions import _same

    assert _same("SELECT 1 FROM t WHERE a = 'x--y'") != _same("SELECT 1 FROM t WHERE a = 'x--z'")
    assert _same("SELECT 1 FROM t WHERE a = 'x  y'") != _same("SELECT 1 FROM t WHERE a = 'x y'")
    assert _same("select 1 from T -- it's a note\nwhere A = 'AP';") == _same("SELECT 1  FROM t /* c */ WHERE a = 'AP'")

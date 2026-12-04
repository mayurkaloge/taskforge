import pytest

from agents.outputs import output_modules
from packs.data_engineering.outputs.mapping_sheet import MAPPING_SHEET, MappingSheetResult
from packs.data_engineering.outputs.pyspark import PYSPARK, PysparkResult
from packs.data_engineering.outputs.sql import SQL, SqlResult
from agents.runtime import AgentRequest, DefinitionError, OutputType, ToolCallRecord, ValidationContext, discover, load_definition

DEF = """
name: demo
model: openai:gpt-4.1
output: packs.data_engineering.outputs.sql:SQL
tools: [find_tables, get_table_columns]
prompt: Write SQL.
"""


def ctx(*calls):
    return ValidationContext(input=AgentRequest(request="x"), tool_calls=tuple(calls))


def codes(output_type, output, context=None):
    return [i.code for v in output_type.default_checks for i in v(output, context or ctx())]


def test_every_output_module_defines_one_output_type_with_descriptions():
    for _, module in output_modules():
        found = discover(module, OutputType)
        assert len(found) == 1, module.__name__
        path, t = found[0]
        assert path.endswith(f":{t.name.upper()}") and t.description and all(p.description for p in t.optional)


def test_sql_type_checks_without_any_input_schema():
    cols = '[{"fqn": "db.s.t", "columns": "A STRING\\nB STRING"}, {"fqn": "db.s.u", "columns": "A STRING"}]'
    looked = ToolCallRecord("get_table_columns", {"fqns": ["db.s.t", "db.s.u"]}, cols, False)
    assert codes(SQL, SqlResult(sql="SELECT A FROM db.s.t"), ctx(looked)) == []
    assert codes(SQL, SqlResult(sql="SELECT A FROM db.s.t")) == ["table_not_looked_up"]
    assert codes(SQL, SqlResult(sql="DELETE FROM db.s.t")) == ["not_read_only"]
    assert codes(SQL, SqlResult(sql="SELECT t.A FROM db.s.t t LEFT JOIN db.s.u u ON u.A = t.A"), ctx(looked)) == ["join_not_reduced"]


def test_pyspark_type():
    assert codes(PYSPARK, PysparkResult(code="df = spark.table('a')\nresult = df.select('x')")) == []
    assert codes(PYSPARK, PysparkResult(code="df = spark.table('a'")) == ["syntax_error"]
    assert codes(PYSPARK, PysparkResult(code="spark.table('a').write.saveAsTable('b')")) == ["not_read_only"]
    assert codes(PYSPARK, PysparkResult(code="spark.sql('drop table a')")) == ["not_read_only"]


def test_mapping_sheet_type():
    rows = [{"target_column": "X", "source_tables": "db.s.t", "source_columns": "A"}]
    assert codes(MAPPING_SHEET, MappingSheetResult(rows=rows)) == ["source_not_looked_up"]
    looked = ToolCallRecord("get_table_columns", {"fqns": ["db.s.t"]}, '[{"fqn": "db.s.t", "columns": "A STRING"}]', False)
    assert codes(MAPPING_SHEET, MappingSheetResult(rows=rows), ctx(looked)) == []
    assert codes(MAPPING_SHEET, MappingSheetResult(rows=[])) == ["no_rows"]
    assert MAPPING_SHEET.files(MappingSheetResult(rows=rows))["mapping.csv"].splitlines()[1].startswith(",X,db.s.t,A")


def write(tmp_path, body):
    p = tmp_path / "demo.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_definition_on_an_output_type_gets_its_default_checks_and_a_request_input(tmp_path):
    d = load_definition(write(tmp_path, DEF))
    assert d.spec.input_model is AgentRequest and d.spec.output_model is SqlResult and d.output_type is SQL
    assert d.spec.validators == SQL.default_checks
    assert d.output_files(SqlResult(sql="SELECT 1")) == {"output.sql": "SELECT 1"}


def test_checks_can_be_chosen_by_name_and_mixed_with_import_paths(tmp_path):
    d = load_definition(write(tmp_path, DEF + "checks: [safe_conversions, packs.data_engineering.specs.ssm_branch_sql:OUTPUTS_MATCH_TARGET]\n"))
    names = [v.__name__ for v in d.spec.validators]
    assert names == ["is_one_query", "safe_conversions", "outputs_match_target"]


def test_unknown_policy_name_is_refused(tmp_path):
    with pytest.raises(DefinitionError, match="no check 'nope'"):
        load_definition(write(tmp_path, DEF + "checks: [nope]\n"))
    with pytest.raises(DefinitionError, match="no check 'safe_conversions'"):
        load_definition(write(tmp_path, DEF.replace("packs.data_engineering.outputs.sql:SQL", "packs.data_engineering.outputs.sql:SqlResult") + "checks: [safe_conversions]\n"))

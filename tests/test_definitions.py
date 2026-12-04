import re

import pytest
import yaml
from pydantic import BaseModel

from agents.runtime.definition import default_domain, domain_preamble, named_domain
from agents.runtime import AgentSpec, Check, DefinitionError, ToolRegistry, definition_files, load_agent, load_definition, load_tools

GOOD = """
name: demo
model: openai:gpt-4.1
input: tests.test_definitions:In
output: tests.test_definitions:Out
tools: [lookup]
checks: [tests.test_definitions:NEVER_EMPTY]
prompt: Answer with the text.
limits: {requests: 3, cost_usd: 0.01}
"""


class In(BaseModel):
    text: str


class Out(BaseModel):
    text: str


def never_empty(output, ctx):
    return []


NEVER_EMPTY = Check("never_empty", "The text is not empty", never_empty, reads=Out)
TOOLS = ToolRegistry.of("lookup")


def write(tmp_path, body, name="demo.yaml"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.parametrize("path", definition_files(), ids=lambda p: p.stem)
def test_shipped_definitions_load(path):
    d = load_agent(path.stem)
    assert isinstance(d.spec, AgentSpec) and d.spec.tool_allowlist and d.spec.validators and d.spec.system_prompt
    assert d.usage_limits.cost_limit is not None, "every shipped agent has a cost limit"


def test_definition_is_resolved_into_a_spec(tmp_path):
    d = load_definition(write(tmp_path, GOOD), TOOLS)
    assert (d.spec.name, d.spec.input_model, d.spec.output_model) == ("demo", In, Out)
    assert d.spec.tool_allowlist == {"lookup"} and d.spec.validators == (never_empty,)
    assert d.spec.system_prompt == domain_preamble() + "\n\nAnswer with the text." and d.model == "openai:gpt-4.1"
    assert (d.usage_limits.request_limit, d.usage_limits.total_tokens_limit, str(d.usage_limits.cost_limit)) == (3, 50000, "0.01")


def test_prompt_can_come_from_a_file(tmp_path):
    (tmp_path / "demo.md").write_text("From a file.\n", encoding="utf-8")
    d = load_definition(write(tmp_path, GOOD.replace("prompt: Answer with the text.", "prompt_file: demo.md")), TOOLS)
    assert d.spec.system_prompt.endswith("\n\nFrom a file.")


@pytest.mark.parametrize("old, new, expect", [
    ("tools: [lookup]", "typo_tools: [lookup]", "typo_tools"),
    ("model: openai:gpt-4.1", "", "model"),
    ("prompt: Answer with the text.", "prompt: a\nprompt_file: b", "exactly one of prompt"),
    ("tests.test_definitions:Out", "tests.test_definitions:Nope", "has no 'Nope'"),
    ("tests.test_definitions:In", "tests.nowhere:In", "cannot import"),
    ("tests.test_definitions:In", "tests.test_definitions:never_empty", "not a pydantic model"),
    ("tests.test_definitions:NEVER_EMPTY", "tests.test_definitions:GOOD", "is not a Check"),
    ("tests.test_definitions:NEVER_EMPTY", "never_empty", "no check 'never_empty'"),
    ("requests: 3", "requests: 0", "requests"),
], ids=["unknown_key", "missing_model", "two_prompts", "missing_attr", "missing_module", "not_a_schema", "not_callable", "bare_name", "bad_limit"])
def test_bad_definitions_fail_with_the_field_named(tmp_path, old, new, expect):
    with pytest.raises(DefinitionError) as e:
        load_definition(write(tmp_path, GOOD.replace(old, new)), TOOLS)
    assert expect in str(e.value)


def test_unknown_agent_lists_the_known_ones(tmp_path):
    write(tmp_path, GOOD)
    with pytest.raises(DefinitionError, match=r"no agent 'other'.*known: demo"):
        load_agent("other", tmp_path)


def test_file_name_must_match_agent_name(tmp_path):
    write(tmp_path, GOOD, name="other-name.yaml")
    with pytest.raises(DefinitionError, match="match the file name"):
        load_agent("other-name", tmp_path, TOOLS)


@pytest.mark.parametrize("prompt", ["Call lookup first.", "Use `lookup` on it.", "1. lookup, then answer."])
def test_a_prompt_that_names_an_allowed_tool_is_refused(tmp_path, prompt):
    with pytest.raises(DefinitionError, match=r"prompt: names the tools \['lookup'\]"):
        load_definition(write(tmp_path, GOOD.replace("prompt: Answer with the text.", f"prompt: {prompt}")), TOOLS)


def test_words_that_only_contain_a_tool_name_are_fine(tmp_path):
    d = load_definition(write(tmp_path, GOOD.replace("Answer with the text.", "Answer from the lookups; see db.lookup docs.")), TOOLS)
    assert d.spec.tool_allowlist == {"lookup"}


SQL_AGENT = """
name: demo
model: openai:gpt-4.1
output: packs.data_engineering.outputs.sql:SQL
tools: [find_tables]
checks: [tables_exist]
prompt: Write the query.
"""


def test_a_check_needs_the_tool_whose_results_it_reads(tmp_path):
    with pytest.raises(DefinitionError, match=r"tables_exist reads the results of \['get_table_columns'\]"):
        load_definition(write(tmp_path, SQL_AGENT))
    with pytest.raises(DefinitionError, match="tables_exist"):
        load_definition(write(tmp_path, SQL_AGENT.replace("checks: [tables_exist]\n", "")))
    assert load_definition(write(tmp_path, SQL_AGENT.replace("[find_tables]", "[find_tables, get_table_columns]")))
    assert load_definition(write(tmp_path, SQL_AGENT.replace("[tables_exist]", "[safe_conversions]")))


def test_shipped_prompts_describe_the_task_not_the_tools():
    for path in definition_files():
        d = load_agent(path.stem)
        assert "call " not in d.spec.system_prompt.lower(), path.stem


def test_only_approved_tools_can_be_named(tmp_path):
    with pytest.raises(DefinitionError, match=r"tools: \['lookup'\] are not approved tools"):
        load_definition(write(tmp_path, GOOD))
    with pytest.raises(DefinitionError, match=r"\['find_tabels'\] are not approved"):
        load_definition(write(tmp_path, SQL_AGENT.replace("[find_tables]", "[find_tabels, get_table_columns]")))


def test_a_check_from_code_must_be_a_declared_check(tmp_path):
    with pytest.raises(DefinitionError, match="'tests.test_definitions:never_empty' is not a Check"):
        load_definition(write(tmp_path, GOOD.replace("NEVER_EMPTY", "never_empty")), TOOLS)


def test_a_check_written_for_another_result_is_refused(tmp_path):
    pyspark = SQL_AGENT.replace("packs.data_engineering.outputs.sql:SQL", "packs.data_engineering.outputs.pyspark:PYSPARK")
    with pytest.raises(DefinitionError, match="outputs_match_target is written for SqlResult results, but this agent produces PysparkResult"):
        load_definition(write(tmp_path, pyspark.replace("[tables_exist]", "[packs.data_engineering.specs.ssm_branch_sql:OUTPUTS_MATCH_TARGET]")))


GENERATING = SQL_AGENT.replace("[find_tables]", "[find_tables, get_table_columns, ssm_to_sql]")


def test_a_tools_checks_come_with_it(tmp_path):
    d = load_definition(write(tmp_path, GENERATING.replace("checks: [tables_exist]\n", "")))
    assert "sql_is_the_generators" in [c.name for c in d.checks]
    d = load_definition(write(tmp_path, GENERATING.replace("[tables_exist]", "[tables_exist, sql_is_the_generators]")))
    assert [c.name for c in d.checks] == ["tables_exist", "sql_is_the_generators"]
    d = load_definition(write(tmp_path, SQL_AGENT.replace("[find_tables]", "[find_tables, get_table_columns]").replace("checks: [tables_exist]\n", "")))
    assert "sql_is_the_generators" not in [c.name for c in d.checks]
    with pytest.raises(DefinitionError, match=r"sql_is_the_generators comes with \['ssm_to_sql'\], which is not in tools"):
        load_definition(write(tmp_path, SQL_AGENT.replace("[find_tables]", "[find_tables, get_table_columns]")
                              .replace("[tables_exist]", "[sql_is_the_generators]")))
    pyspark = GENERATING.replace("packs.data_engineering.outputs.sql:SQL", "packs.data_engineering.outputs.pyspark:PYSPARK")
    assert "sql_is_the_generators" not in [c.name for c in load_definition(write(tmp_path, pyspark.replace("checks: [tables_exist]\n", ""))).checks]
    with pytest.raises(DefinitionError, match="written for another kind of result"):
        load_definition(write(tmp_path, pyspark.replace("[tables_exist]", "[sql_is_the_generators]")))


def test_the_shipped_registry_is_consistent():
    registry = load_tools()
    for tool in registry.tools.values():
        if tool.runs:
            assert load_agent(tool.runs).usage_limits.cost_limit is not None, f"{tool.name} runs {tool.runs}, which needs a cost cap"
    assert registry.tools["ssm_to_sql"].paid and not registry.tools["find_tables"].paid


@pytest.mark.parametrize("body, expect", [
    ("groups:\n  - title: A\n    module: m:f\n    data: metadata\n    tools: {x: X, y: {label: Y, price: 1}}\n", r"y: unknown fields \['price'\]"),
    ("groups:\n  - title: A\n    module: m:f\n    data: metadata\n    tools: {x: X}\n  - title: B\n    module: m:f\n    tools: {x: X}\n", "x: listed twice"),
    ("groups:\n  - title: A\n    module: m:f\n    tools: {x: {checks: [packs.data_engineering.tools.mapping:sql_is_the_generators]}}\n", "is not a Check"),
    ("groups:\n  - title: A\n    module: m:f\n    data: metadata\n    tools: {x: X}\nsuggested: {sql: [x, z]}\n", r"suggested.sql: \['z'\]"),
    ("groups:\n  - title: A\n    module: m:f\n    tools: {x: X}\n", "x: say what kind of data its results carry"),
    ("groups:\n  - title: A\n    module: m:f\n    tools: {x: {label: X, data: secrets}}\n", r"x.data: \['secrets'\] are not kinds of data"),
    ("groups:\n  - title: A\n    module: m:f\n    tools: {x: {label: X, runs: echo, data: rows}}\n", "data comes from the tools of the assistant it runs"),
], ids=["unknown_field", "twice", "plain_function", "unknown_suggested", "no_data", "unknown_data", "data_on_runs"])
def test_a_bad_registry_fails_naming_the_tool(tmp_path, body, expect):
    path = tmp_path / "tools.yaml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(DefinitionError, match=expect):
        load_tools(path)


def test_every_agent_starts_with_the_domain_preamble(tmp_path):
    preamble = domain_preamble()
    assert "out_of_scope" in preamble and not re.search(r"data-engineering|audit|SQL", preamble)
    for path in definition_files():
        named = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("domain")
        expected = named_domain(path, named) if named else default_domain(path)
        assert load_agent(path.stem).spec.system_prompt.startswith(expected + "\n\n"), path.stem
    assert load_definition(write(tmp_path, GOOD), TOOLS, domain="").spec.system_prompt == "Answer with the text."


def test_the_preamble_may_not_name_tools_either(tmp_path):
    with pytest.raises(DefinitionError, match=r"names the tools \['lookup'\]"):
        load_definition(write(tmp_path, GOOD), TOOLS, domain="Always start with lookup.")


def test_a_title_is_shown_only_so_changing_it_keeps_the_fingerprint(tmp_path):
    plain = load_definition(write(tmp_path, GOOD), TOOLS)
    titled = load_definition(write(tmp_path, GOOD.replace("name: demo\n", "name: demo\ntitle: Answer questions\n")), TOOLS)
    assert titled.title == "Answer questions" and plain.title == ""
    assert titled.fingerprint() == plain.fingerprint()
    with pytest.raises(DefinitionError):
        load_definition(write(tmp_path, GOOD.replace("name: demo\n", f"name: demo\ntitle: {'x' * 81}\n")), TOOLS)

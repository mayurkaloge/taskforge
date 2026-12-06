import pytest

from agents.__main__ import main
from agents.runtime import DataPolicy, DefinitionError, Tool, ToolRegistry, definition_files, load_agent, load_data_policy, load_definition, load_tools
from agents.runtime.definition import reachable_data
from agents.runtime.definition import DEFAULT_FOLDER
from tests.conftest import copy_assistants

POLICY = DataPolicy({"metadata": "names", "rows": "values"}, {"cloud": frozenset({"metadata"}), "local": frozenset({"metadata", "rows"})})
REGISTRY = ToolRegistry.of(Tool("names", data=("metadata",)), Tool("preview", data=("rows",)), Tool("gen", runs="inner"))

DEFINITION = """
name: {name}
model: {model}
output: agents.outputs.answer:ANSWER
tools: {tools}
checks: []
prompt: Answer the question.
"""


def write(folder, name, model, tools):
    path = folder / f"{name}.yaml"
    path.write_text(DEFINITION.format(name=name, model=model, tools=tools), encoding="utf-8")
    return path


UNDECIDED = {"document-qa", "exception-hunter",
             "table-exceptions"}


def test_every_approved_tool_says_what_data_it_carries_and_the_shipped_assistants_satisfy_the_policy(monkeypatch):
    registry, policy = load_tools(), load_data_policy()
    for name, tool in registry.tools.items():
        assert tool.data or tool.runs, name
        assert set(tool.data) <= set(policy.classes), name
    for path in definition_files():
        load_agent(path.stem)
    monkeypatch.setenv("DATA_POLICY_ENFORCE", "true")
    refused = set()
    for path in definition_files():
        try:
            load_agent(path.stem)
        except DefinitionError as e:
            assert "may not receive" in str(e)
            refused.add(path.stem)
    assert refused == UNDECIDED
    assert registry.tools["preview_data_asset"].data == ("rows",) and registry.tools["read_mapping_sheet"].data == ("rules",)
    assert load_agent("ssm-to-sql").data == {"metadata", "rules"}


def test_the_cloud_provider_receives_only_rules_and_metadata():
    policy = load_data_policy()
    assert policy.allowed("openai:gpt-4.1") == {"metadata", "rules", "public"}
    assert "rows" in policy.problem("openai:gpt-4.1-mini", load_agent("asset-summary").data)
    assert policy.problem("ollama:gemma4", {"rows", "profile"}) is None
    assert "not in the data policy" in policy.problem("elsewhere:x", set())


def test_an_assistant_whose_tools_bring_data_its_model_may_not_receive_does_not_load(tmp_path):
    assert load_definition(write(tmp_path, "ok", "cloud:m", "[names]"), REGISTRY, policy=POLICY).data == {"metadata"}
    with pytest.raises(DefinitionError, match=r"model: cloud:m may not receive \['rows'\]"):
        load_definition(write(tmp_path, "peek", "cloud:m", "[names, preview]"), REGISTRY, policy=POLICY)
    assert load_definition(write(tmp_path, "peek", "local:m", "[names, preview]"), REGISTRY, policy=POLICY).data == {"metadata", "rows"}
    with pytest.raises(DefinitionError, match="not in the data policy"):
        load_definition(write(tmp_path, "other", "elsewhere:m", "[]"), REGISTRY, policy=POLICY)


def test_a_tool_that_runs_an_assistant_carries_what_that_assistants_tools_bring(tmp_path):
    write(tmp_path, "inner", "local:m", "[preview]")
    assert reachable_data(REGISTRY, ["gen"], tmp_path) == {"rows"}
    with pytest.raises(DefinitionError, match=r"cloud:m may not receive \['rows'\]"):
        load_definition(write(tmp_path, "outer", "cloud:m", "[gen]"), REGISTRY, policy=POLICY)
    write(tmp_path, "inner", "local:m", "[gen]")
    assert reachable_data(REGISTRY, ["gen"], tmp_path) == set()
    assert reachable_data(load_tools(), ["ssm_to_sql"], DEFAULT_FOLDER) == {"metadata"}


NESTED = """
name: inner
model: local:m
output: agents.outputs.answer:ANSWER
tools: []
skills: [row-sums]
checks: []
prompt: Answer the question.
"""


def test_a_nested_assistants_skill_scripts_data_counts_towards_the_callers_policy(tmp_path, monkeypatch):
    import agents.runtime.skills as skills_module

    skill = tmp_path / "skills" / "row-sums"
    (skill / "scripts").mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: row-sums\ndescription: Total rows when the answer needs one sum over a table.\n---\n"
        "Run the script on the rows.\n", encoding="utf-8")
    (skill / "scripts" / "sums.py").write_text(
        '"""Total the rows given."""\n'
        'INPUTS = {"rows": {"kind": "table", "about": "the rows to total"}}\n'
        'DATA = ["rows"]\n'
        '\n'
        'def run(rows):\n'
        '    return {"total": len(rows)}\n', encoding="utf-8")
    monkeypatch.setattr(skills_module, "DEFAULT_SKILLS", tmp_path / "skills")

    (tmp_path / "inner.yaml").write_text(NESTED.lstrip(), encoding="utf-8")
    outer = write(tmp_path, "outer", "cloud:m", "[gen]")
    assert reachable_data(REGISTRY, ["gen"], tmp_path) == {"rows"}
    with pytest.raises(DefinitionError, match=r"model: cloud:m may not receive \['rows'\]"):
        load_definition(outer, REGISTRY, policy=POLICY)


def test_a_group_or_server_kind_applies_and_a_bad_policy_fails(tmp_path):
    from agents.runtime.data_policy import _load
    from agents.runtime.definition import _load_tools

    (tmp_path / "servers.yaml").write_text("servers:\n  docs: {url: http://h/mcp, data: [documents]}\n", encoding="utf-8")
    (tmp_path / "data_policy.yaml").write_text("classes: {metadata: m, documents: d}\nproviders: {local: [metadata, documents]}\n", encoding="utf-8")
    tools = tmp_path / "tools.yaml"
    tools.write_text("groups:\n  - title: A\n    module: m:f\n    data: metadata\n    tools: {a: A, b: {label: B, data: documents}}\n"
                     "  - title: Docs\n    server: docs\n    tools: {search: Search}\n", encoding="utf-8")
    registry = _load_tools(str(tools), 0)
    assert [registry.tools[n].data for n in ("a", "b", "search")] == [("metadata",), ("documents",), ("documents",)]
    bad = tmp_path / "bad.yaml"
    bad.write_text("classes: {metadata: m}\nproviders: {cloud: [metadata, rows]}\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match=r"providers.cloud: \['rows'\] are not classes"):
        _load(str(bad), 0)


def test_a_run_on_a_model_that_may_not_receive_the_data_is_refused_before_anything_starts(capsys, enforced):
    assert main(["run", "asset-summary", "x", "--model", "openai:gpt-4.1-mini", "--tools", "ddl:", "--skip-preflight"]) == 2
    assert "Refused: openai:gpt-4.1-mini may not receive ['rows']" in capsys.readouterr().out


def test_the_studio_refuses_such_a_run_and_shows_the_policy(tmp_path, monkeypatch, enforced):
    import shutil

    from starlette.testclient import TestClient

    from agents.ui import server as ui_server
    from agents.ui.server import Studio, create_app

    folder = tmp_path / "definitions"
    copy_assistants(folder)
    monkeypatch.setattr(ui_server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ui_server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    with TestClient(create_app(Studio("ddl:", folder=folder))) as c:
        parts = c.get("/api/parts").json()
        assert parts["data_policy"]["providers"]["openai"]["receives"] == ["metadata", "rules", "public"]
        tools = {t["name"]: t for g in parts["tool_groups"] for t in g["tools"]}
        assert tools["preview_data_asset"]["data"] == ["rows"] and tools["ssm_to_sql"]["data"] == ["metadata"]
        agents = {a["name"]: a for a in c.get("/api/agents").json()}
        assert agents["asset-summary"]["data"] == ["metadata", "rows"] and agents["asset-summary"]["error"] is None
        r = c.post("/api/runs", json={"agent": "asset-summary", "input": {"fqn": "a.b.c"}, "model": "openai:gpt-4.1"})
        assert r.status_code == 400 and "may not receive ['rows']" in r.text


def test_the_policy_is_written_keeping_its_comments_and_classes(tmp_path):
    import shutil

    from agents.runtime.data_policy import DEFAULT_POLICY, write_policy

    path = tmp_path / "data_policy.yaml"
    shutil.copy(DEFAULT_POLICY, path)
    before = path.read_text(encoding="utf-8")
    write_policy({"openai": ["rules", "metadata", "documents"]}, {"openai": "Documents approved by the audit head, 2026-11-02."}, True, path)
    after = path.read_text(encoding="utf-8")
    assert after.split("enforce:")[0] == before.split("enforce:")[0] and "enforce: true\n" in after
    policy = load_data_policy(path)
    assert policy.enforce and policy.providers["openai"] == {"metadata", "rules", "documents"}
    assert policy.notes["openai"] == "Documents approved by the audit head, 2026-11-02."
    assert policy.classes == load_data_policy(DEFAULT_POLICY).classes and policy.providers["ollama"] == load_data_policy(DEFAULT_POLICY).providers["ollama"]
    with pytest.raises(DefinitionError, match="aren't in the policy"):
        write_policy({"newcloud": ["public"]}, {}, True, path)


def test_an_admin_previews_and_changes_the_policy_from_the_studio(tmp_path, monkeypatch):
    import shutil

    from starlette.testclient import TestClient

    from agents.runtime import data_policy as policy_module
    from agents.ui import server as ui_server
    from agents.ui.server import Studio, create_app

    monkeypatch.delenv("DATA_POLICY_ENFORCE", raising=False)
    path = tmp_path / "data_policy.yaml"
    shutil.copy(policy_module.DEFAULT_POLICY, path)
    monkeypatch.setattr(policy_module, "DEFAULT_POLICY", path)
    folder = tmp_path / "definitions"
    copy_assistants(folder)
    monkeypatch.setattr(ui_server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ui_server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    with TestClient(create_app(Studio("ddl:", folder=folder, db=f"sqlite:///{(tmp_path / 's.db').as_posix()}"))) as c:
        c.post("/api/auth/dev", json={"user": "builder"})
        assert c.post("/api/policy/preview", json={"enforce": True}).status_code == 403
        c.post("/api/auth/dev", json={"user": "admin"})
        on = c.post("/api/policy/preview", json={"enforce": True}).json()
        assert on["enforce"] and not on["would"] and all(r["after"] for r in on["stops"])
        off = c.post("/api/policy/preview", json={"providers": {"openai": {"receives": ["rules", "public"]}}}).json()
        assert off["changes"] == [{"provider": "openai", "added": [], "removed": ["metadata"]}] and not off["stops"]
        assert any(r["model"].startswith("openai:") and "metadata" in r["data"] for r in off["would"])
        form = {"providers": {"openai": {"receives": ["rules", "public"], "note": ""}}}
        refused = c.post("/api/policy/save", json=form)
        assert refused.status_code == 400 and "who approved" in refused.json()["error"]
        form["providers"]["openai"]["note"] = "Metadata withdrawn by the CISO, 2026-11-02."
        assert c.post("/api/policy/save", json=form).status_code == 200
        assert load_data_policy().providers["openai"] == {"rules", "public"}
        assert c.get("/api/parts").json()["data_policy"]["providers"]["openai"]["note"] == "Metadata withdrawn by the CISO, 2026-11-02."
        logged = next(a for a in c.get("/api/users").json()["actions"] if a["action"] == "change_data_policy")
        assert logged["detail"]["changes"] == [{"provider": "openai", "added": [], "removed": ["metadata"]}] and logged["user_name"] == "Admin"
        assert c.post("/api/policy/save", json=form).status_code == 400

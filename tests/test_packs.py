import pytest

from agents.runtime import DefinitionError, definition_files, load_agent, load_servers, load_tools
from agents.runtime import packs as packs_module
from agents.runtime.definition import default_domain, domain_preamble
from agents.runtime.packs import PackError, enabled_packs, pack_of


@pytest.fixture
def fresh(monkeypatch):
    packs_module._enabled.cache_clear()
    yield monkeypatch
    packs_module._enabled.cache_clear()


def write_pack(root, name, *, requires=(), tools="", assistant=None, domain=None):
    folder = root / name
    (folder / "assistants").mkdir(parents=True)
    (folder / "pack.yaml").write_text(f"name: {name}\nlabel: {name.title()}\nrequires: {list(requires)}\n", encoding="utf-8")
    if tools:
        (folder / "tools.yaml").write_text(tools, encoding="utf-8")
    if assistant:
        (folder / "assistants" / f"{assistant[0]}.yaml").write_text(assistant[1], encoding="utf-8")
    if domain:
        (folder / "domain.md").write_text(domain, encoding="utf-8")
    return folder


def assistant(name, tools=()):
    return name, f"name: {name}\nmodel: test\noutput: agents.outputs.answer:ANSWER\ntools: {list(tools)}\nprompt: Do the task.\n"


def group(title, *names):
    return f"groups:\n  - title: {title}\n    module: x.y:toolset\n    data: public\n    tools:\n" + "".join(f"      {n}: {n}\n" for n in names)


def test_the_shipped_packs_are_on_each_after_what_it_requires(fresh):
    names = [p.name for p in enabled_packs()]
    assert names.index("documents") < names.index("audit") and "data_engineering" in names
    for path in definition_files():
        pack = pack_of(path)
        assert pack is not None and path.is_relative_to(pack.assistants), path
        assert load_agent(path.stem).spec.system_prompt.startswith(default_domain(path))
    assert load_tools().tools["find_tables"].pack == "data_engineering" and load_tools().tools["sequentialthinking"].pack is None
    assert load_servers()["knowledge"].pack == "documents" and load_servers()["petstore"].pack is None


def test_a_pack_switched_off_takes_its_assistants_tools_and_sources_with_it(fresh):
    fresh.setenv("AGENT_PACKS", "documents")
    assert [p.stem for p in definition_files()] == ["document-qa"]
    assert "find_tables" not in load_tools().tools and "search_documents" in load_tools().tools
    assert "meridian" not in load_servers() and "files" not in load_servers() and "thinking" in load_servers()
    with pytest.raises(DefinitionError, match="no agent 'ssm-to-sql'"):
        load_agent("ssm-to-sql")


def test_a_pack_needs_the_packs_it_requires(fresh):
    fresh.setenv("AGENT_PACKS", "audit")
    with pytest.raises(PackError, match="requires pack documents"):
        enabled_packs()
    fresh.setenv("AGENT_PACKS", "nowhere")
    with pytest.raises(PackError, match="not in packs/"):
        enabled_packs()


def test_an_assistant_uses_only_its_own_and_its_required_packs_tools(fresh, tmp_path):
    write_pack(tmp_path, "base", tools=group("Base", "base_tool"))
    write_pack(tmp_path, "other", tools=group("Other", "other_tool"))
    write_pack(tmp_path, "uses_base", requires=["base"], assistant=assistant("good", ["base_tool", "sequentialthinking"]),
               domain="You work on base things.\n\nYour task:")
    write_pack(tmp_path, "strays", assistant=assistant("bad", ["other_tool"]))
    fresh.setattr(packs_module, "PACKS_DIR", tmp_path)
    fresh.setenv("AGENT_PACKS", "base,other,uses_base,strays")
    good = load_agent("good")
    assert good.spec.system_prompt.startswith("You work on base things.") and good.spec.system_prompt != domain_preamble()
    with pytest.raises(DefinitionError, match=r"\['other_tool'\] come with the packs \['other'\], which pack strays doesn't require"):
        load_agent("bad")


def test_a_name_is_used_once_across_the_core_and_the_packs(fresh, tmp_path):
    write_pack(tmp_path, "one", tools=group("One", "same_tool"), assistant=assistant("twin"))
    write_pack(tmp_path, "two", tools=group("Two", "same_tool"), assistant=assistant("twin"))
    fresh.setattr(packs_module, "PACKS_DIR", tmp_path)
    fresh.setenv("AGENT_PACKS", "one,two")
    with pytest.raises(DefinitionError, match="tool 'same_tool' is already listed by pack one"):
        load_tools()
    with pytest.raises(DefinitionError, match="assistant 'twin' is defined twice"):
        definition_files()


def test_only_settings_a_pack_reads_are_accepted_at_start(fresh):
    from agents.__main__ import parse_tools

    assert parse_tools("live,ddl:runs/x") == (True, {"ddl": "runs/x"})
    with pytest.raises(SystemExit, match="ddl:<a folder of exported CREATE TABLE files> \\(pack data_engineering\\)"):
        parse_tools("live,colour:blue")
    fresh.setenv("AGENT_PACKS", "documents")
    with pytest.raises(SystemExit, match="none"):
        parse_tools("ddl:runs/x")

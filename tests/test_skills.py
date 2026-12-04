import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from agents.runtime import DefinitionError, load_agent, load_definition, run_agent
from agents.runtime import packs as packs_module
from agents.runtime.skills import TOOL, SkillError, available_skills, read_skill
from agents.runtime.packs import enabled_packs


def skill(folder, name, description="When testing things", body="1. Do the first step.\n2. Then the second.", front=None):
    path = folder / name
    path.mkdir(parents=True)
    head = front if front is not None else f"---\nname: {name}\ndescription: {description}\n---\n"
    (path / "SKILL.md").write_text(head + body, encoding="utf-8")
    return path


def test_a_skill_is_its_folder_with_a_name_a_description_and_a_procedure(tmp_path):
    s = read_skill(skill(tmp_path, "approvals"))
    assert (s.name, s.description, s.text) == ("approvals", "When testing things", "1. Do the first step.\n2. Then the second.")
    assert len(s.version) == 12 and s.ref == "approvals"
    for bad, why in [(skill(tmp_path, "nofront", front=""), "front matter"),
                     (skill(tmp_path, "other", front="---\nname: different\ndescription: x\n---\n"), "its name is its folder's"),
                     (skill(tmp_path, "nodesc", front="---\nname: nodesc\n---\n"), "say in description"),
                     (skill(tmp_path, "empty", body=""), "procedure is empty")]:
        with pytest.raises(SkillError, match=why):
            read_skill(bad)


def test_the_audit_assistant_sees_the_skills_by_name_and_description_only():
    d = load_agent("exception-hunter")
    assert [s.name for s in d.spec.skills] == ["approval-limits", "split-purchases", "supplier-overlaps"]
    prompt = d.spec.system_prompt
    assert "- approval-limits: Testing that payments above the delegated financial limit" in prompt
    assert "Run the script approvals" not in prompt
    audit = next(p for p in enabled_packs() if p.name == "audit")
    assert {s.ref for s in available_skills(audit)} >= {"audit/approval-limits"}


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_the_model_loads_a_skill_through_its_tool(anyio_backend):
    d = load_agent("document-qa")
    from dataclasses import replace

    audit = next(p for p in enabled_packs() if p.name == "audit")
    spec = replace(d.spec, skills=tuple(s for s in available_skills(audit) if s.name == "approval-limits"), validators=())
    seen = {}

    def model(messages, info):
        returned = [p for m in messages for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
        if not returned:
            assert TOOL in [t.name for t in info.function_tools]
            return ModelResponse(parts=[ToolCallPart(TOOL, {"name": "approval-limits"})])
        seen["text"] = returned[-1].content
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": "loaded"})])

    result = await run_agent(spec, {"request": "x"}, model=FunctionModel(model), toolsets=[])
    assert seen["text"].startswith("Skill approval-limits (version ") and "Run the script approvals" in seen["text"]
    assert [c.name for c in result.tool_calls] == [TOOL]


def test_a_definition_names_only_skills_within_its_reach(tmp_path, monkeypatch):
    path = tmp_path / "x.yaml"
    path.write_text("name: x\nmodel: test\noutput: agents.outputs.answer:ANSWER\nskills: [no-such-skill]\nprompt: Do it.\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="no skill 'no-such-skill'"):
        load_definition(path)
    path.write_text("name: x\nmodel: test\noutput: agents.outputs.answer:ANSWER\nskills: [approval-limits]\nprompt: Do it.\n", encoding="utf-8")
    assert [s.ref for s in load_definition(path).spec.skills] == ["audit/approval-limits"]
    packs_module._enabled.cache_clear()
    monkeypatch.setenv("AGENT_PACKS", "documents")
    with pytest.raises(DefinitionError, match="no skill 'approval-limits'"):
        load_definition(path)
    packs_module._enabled.cache_clear()

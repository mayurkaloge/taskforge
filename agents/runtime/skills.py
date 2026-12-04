from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.toolsets import FunctionToolset

from .yamlfast import safe_load
from . import scripts as scripting
from .packs import Pack, visible_packs
from .scripts import Script, ScriptError, scripts_in

DEFAULT_SKILLS = Path(__file__).resolve().parents[1] / "config" / "skills"
TOOL = "load_skill"
NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}$")
FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)


class SkillError(ValueError):
    """A skill file is malformed, or a definition names a skill it can't use."""


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    text: str
    path: Path
    pack: str | None = None
    scripts: tuple[Script, ...] = field(default=(), repr=False)

    @property
    def version(self) -> str:
        texts = [self.text, *(f"{s.name}:{s.version}" for s in self.scripts)]
        return hashlib.sha256("\n".join(texts).encode("utf-8")).hexdigest()[:12]

    @property
    def ref(self) -> str:
        return f"{self.pack}/{self.name}" if self.pack else self.name


def read_skill(folder: Path, pack: str | None = None) -> Skill:
    path = folder / "SKILL.md"
    try:
        match = FRONT.match(path.read_text(encoding="utf-8").replace("\r\n", "\n"))
        front = safe_load(match.group(1)) if match else None
    except (OSError, yaml.YAMLError) as e:
        raise SkillError(f"skill {folder.name}: {e}") from e
    if not isinstance(front, dict) or not match:
        raise SkillError(f"skill {folder.name}: SKILL.md starts with a front matter (--- name, description ---)")
    name, description = str(front.get("name") or ""), " ".join(str(front.get("description") or "").split())
    if name != folder.name or not NAME.match(name):
        raise SkillError(f"skill {folder.name}: its name is its folder's, lower case letters, digits and dashes (front matter says {name!r})")
    if not description:
        raise SkillError(f"skill {name}: say in description when it applies; that is all a model sees before loading it")
    if not match.group(2).strip():
        raise SkillError(f"skill {name}: the procedure is empty")
    try:
        scripts = scripts_in(folder)
    except ScriptError as e:
        raise SkillError(f"skill {name}: {e}") from e
    return Skill(name, description, match.group(2).strip(), path, pack, scripts)


def skills_in(folder: Path, pack: str | None = None) -> list[Skill]:
    if not folder.is_dir():
        return []
    return [read_skill(p, pack) for p in sorted(folder.iterdir()) if (p / "SKILL.md").is_file()]


def available_skills(pack: Pack | None) -> list[Skill]:
    """What an assistant may use: the deployment's own skills and those of its pack and the packs it requires (every
    pack's, for one of the deployment's own)."""
    found = skills_in(DEFAULT_SKILLS)
    for p in visible_packs(pack):
        found += skills_in(p.skills, p.name)
    return found


def resolve_skills(refs: list[str], pack: Pack | None) -> tuple[Skill, ...]:
    """The skills a definition names, by ``name`` or ``pack/name``."""
    if not refs:
        return ()
    available = available_skills(pack)
    chosen: list[Skill] = []
    for ref in refs:
        matches = [s for s in available if ref in (s.name, s.ref)]
        if not matches:
            known = sorted({s.ref for s in available})
            raise SkillError(f"skills: no skill {ref!r} for this assistant (it may use: {known or 'none'})")
        if len(matches) > 1:
            raise SkillError(f"skills: {ref!r} is in more than one pack; name it as one of {[s.ref for s in matches]}")
        if matches[0] in chosen:
            raise SkillError(f"skills: {ref!r} is listed twice")
        chosen.append(matches[0])
    return tuple(chosen)


def skills_section(skills: tuple[Skill, ...]) -> str:
    """What the instructions say about the skills: when to load one, and each one's name and description."""
    if not skills:
        return ""
    lines = "\n".join(f"- {s.name}: {s.description}" for s in skills)
    return ("Skills: procedures for particular kinds of work, written by the people who do it. Before doing a kind of "
            "work a skill below covers, load that skill by its name and follow it; load only the ones the task needs.\n"
            + lines)


def skills_toolset(skills: tuple[Skill, ...], files: dict[str, Path] | None = None) -> FunctionToolset[Any]:
    """The tool that hands a skill's text to the model and, when its skills have scripts, the one that runs them on
    the tables the run may read (``files``: those uploaded for it, by name)."""
    by_name = {s.name: s for s in skills}
    toolset: FunctionToolset[Any] = FunctionToolset()

    @toolset.tool_plain(name=TOOL)
    def load_skill(name: str) -> str:
        """Load a skill: the step-by-step procedure for one kind of work, by its name as listed in your instructions.
        Load the skill before doing that kind of work, then follow it."""
        skill = by_name.get(name.strip())
        if skill is None:
            raise ModelRetry(f"no skill {name!r}; the skills are: {sorted(by_name)}")
        return f"Skill {skill.name} (version {skill.version}):\n\n{skill.text}"

    if any(s.scripts for s in skills):
        tables = scripting.tables_for(skills, dict(files or {}))

        async def run_script(ctx: RunContext[Any], skill: str, script: str, inputs: dict[str, Any]) -> dict[str, Any]:
            """Args:
                skill: The skill the script comes with, by name.
                script: The script's name.
                inputs: Its inputs by name: a table by its file name, a number as a plain number.
            """
            owner = by_name.get(skill.strip())
            found = next((s for s in owner.scripts if s.name == script.strip()), None) if owner else None
            if found is None:
                known = [f"{s.name}/{sc.name}" for s in skills for sc in s.scripts]
                raise ModelRetry(f"no script {skill}/{script}; the scripts are {known}")
            plain, files_, problems = scripting.check_inputs(found, inputs or {}, tables)
            if problems:
                raise ModelRetry(f"{found.name}: " + "; ".join(problems))
            if missing := scripting.ungrounded(found, inputs, read_so_far(ctx.messages)):
                raise ModelRetry(f"{found.name}: {', '.join(missing)} must be values you read in the documents or the "
                                 "request, and they are not in anything this run read. Find them first (or ask in open "
                                 "questions), then run the script with them as written there")
            result = await scripting.execute(found, plain, files_)
            if "error" in result:
                raise ModelRetry(f"{found.name} could not run: {result['error']}. Say so in open questions; "
                                 "don't do its calculation yourself")
            return {"result": result, "provenance": scripting.provenance(owner, found, plain, files_)}

        toolset.add_function(run_script, name=scripting.TOOL, description=scripting.script_description(skills, tables))

    return toolset


def read_so_far(messages: Any) -> str:
    """What the run has read: the request and every tool result but a script's."""
    parts = []
    for m in messages or ():
        if isinstance(m, ModelRequest):
            for p in m.parts:
                if isinstance(p, UserPromptPart):
                    parts.append(p.content if isinstance(p.content, str) else str(p.content))
                elif isinstance(p, ToolReturnPart) and p.tool_name != scripting.TOOL:
                    parts.append(p.model_response_str())
    return "\n".join(parts)

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_ai.usage import UsageLimits

from .yamlfast import safe_load
from .data_policy import DEFAULT_POLICY, DataPolicy, load_data_policy
from .packs import Pack, enabled_packs, pack_files, pack_of, visible_packs
from .parts import Check, OutputType, Tool, ToolGroup, ToolRegistry
from .request import AgentRequest
from .skills import TOOL as SKILL_TOOL
from .scripts import TOOL as SCRIPT_TOOL
from .skills import SkillError, resolve_skills, skills_section
from .spec import AgentSpec, declined

DEFAULT_FOLDER = (Path(os.environ["AGENT_DEFINITIONS"]).resolve() if os.environ.get("AGENT_DEFINITIONS", "").strip()
                  else Path(__file__).resolve().parents[1] / "definitions")
DEFAULT_TOOLS = Path(__file__).resolve().parents[1] / "config" / "tools.yaml"
DEFAULT_DOMAIN = Path(__file__).resolve().parents[1] / "config" / "domain.md"


class DefinitionError(ValueError):
    """The definition file is wrong; the message says which field and why."""


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requests: int = Field(default=10, ge=1)
    total_tokens: int = Field(default=50_000, ge=1)
    cost_usd: Decimal | None = Field(default=None, gt=0)

    def to_usage_limits(self) -> UsageLimits:
        return UsageLimits(request_limit=self.requests, total_tokens_limit=self.total_tokens, cost_limit=self.cost_usd)


class DefinitionFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1)
    title: str = Field(default="", max_length=80, pattern=r"^[^\n]*$",
                       description="What people see it as: what it does, in a few words. Shown only: it is left out of the "
                                   "fingerprint, so changing it keeps the assistant's evaluation")
    description: str = ""
    example: str = Field(default="", description="An example request, shown to people starting a run; the model never reads it")
    model: str = Field(min_length=1, description="Default model, e.g. openai:gpt-4.1; a run may override it")
    input: str | None = Field(default=None, description="package.module:Class of the input schema; default: a request plus files")
    output: str = Field(description="package.module:Name of an OutputType (what the agent produces) or of an output schema")
    tools: list[str] = Field(default=[], description="Tool allowlist; the model never sees anything else")
    checks: list[str] | None = Field(default=None, description="Policy checks by name (from the output type) or package.module:function; "
                                     "default: the output type's default checks")
    skills: list[str] = Field(default=[], description="Skills it may load when a task needs one: a name, or pack/name "
                              "(its pack's, the packs that one requires, or the deployment's own; see skills.py)")
    domain: str | None = Field(default=None, description="The preamble read before the prompt: a name in "
                               "agents/config/domains (without .md) or a path relative to this file; default: domain.md")
    prompt: str | None = None
    prompt_file: str | None = Field(default=None, description="Path relative to this file, instead of prompt")
    max_retries: int = Field(default=2, ge=0)
    limits: Limits = Limits()

    @model_validator(mode="after")
    def _one_prompt(self) -> DefinitionFile:
        if (self.prompt is None) == (self.prompt_file is None):
            raise ValueError("give exactly one of prompt / prompt_file")
        return self


_TITLE = re.compile(r"^title:[^\n]*\n", re.M)


@dataclass(frozen=True)
class AgentDefinition:
    spec: AgentSpec[Any, Any]
    model: str
    usage_limits: UsageLimits
    description: str
    path: Path
    output_type: OutputType | None = None
    checks: tuple[Check, ...] = ()
    data: frozenset[str] = frozenset()
    policy: DataPolicy | None = None
    pack: Pack | None = None
    text: str = ""

    def fingerprint(self, model: str | None = None) -> str:
        """What this assistant is, as a short hash: its definition, the instructions its model reads (its domain's
        introduction included), the version of every skill it may load, its pack's version, the model, and the code its
        result is checked by (the modules of its result schema and of every check). An eval result holds for this
        fingerprint only: change one of these and it must be evaluated again."""
        parts = {"definition": _TITLE.sub("", self.text), "instructions": self.spec.system_prompt, "model": model or self.model,
                 "skills": [[s.ref, s.version] for s in self.spec.skills],
                 "pack": [self.pack.name, self.pack.version] if self.pack else None, "code": self._code_hashes()}
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()[:16]

    @property
    def title(self) -> str:
        return (safe_load(self.text) or {}).get("title") or ""

    def data_problem(self, model: str) -> str | None:
        """Why this assistant is refused ``model`` (its tools could bring it data that provider may not receive), when
        the data policy is enforced."""
        return (self.policy or load_data_policy()).refusal(model, self.data)

    def data_warning(self, model: str) -> str | None:
        """What the data policy would refuse on ``model`` were it enforced; None when it is, or when nothing would be."""
        policy = self.policy or load_data_policy()
        return None if policy.enforce else policy.problem(model, self.data)

    def _code_hashes(self) -> list[list[str]]:
        """The source files of its result schema, its declining rule and its checks, each with a hash of its text."""
        import inspect
        import sys

        from . import spec as spec_module

        modules = {self.spec.output_model.__module__, spec_module.__name__} | {getattr(v, "__module__", "") for v in self.spec.validators}
        found = []
        for name in sorted(m for m in modules if m):
            try:
                path = inspect.getsourcefile(sys.modules[name])
                found.append([name, hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]])
            except (KeyError, TypeError, OSError):
                found.append([name, "?"])
        return found

    def output_files(self, output: Any) -> dict[str, str]:
        if declined(output) or not (self.output_type and self.output_type.files):
            return {}
        return self.output_type.files(output)


CODE_PREFIXES: tuple[str, ...] = ("agents.", "packs.")


def resolve(ref: str, *, field: str) -> Any:
    """Import ``package.module:name``, from the platform's or a pack's code only: a definition is configuration, and must
    not reach any other module installed on the server."""
    module_name, _, attr = ref.partition(":")
    if not module_name or not attr:
        raise DefinitionError(f"{field}: {ref!r} must look like package.module:Name")
    if not module_name.startswith(CODE_PREFIXES):
        raise DefinitionError(f"{field}: {ref!r} must be in the platform (agents.<module>) or a pack (packs.<pack>.<module>)")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise DefinitionError(f"{field}: cannot import {module_name!r} ({e})") from e
    try:
        return getattr(module, attr)
    except AttributeError:
        raise DefinitionError(f"{field}: {module_name!r} has no {attr!r}") from None


def _schema(ref: str, field: str) -> type[BaseModel]:
    obj = resolve(ref, field=field)
    if not (isinstance(obj, type) and issubclass(obj, BaseModel)):
        raise DefinitionError(f"{field}: {ref!r} is not a pydantic model")
    return obj


def load_tools(path: str | Path = DEFAULT_TOOLS) -> ToolRegistry:
    """The tool registry file: groups of approved tools, each a label or a mapping with label, server (the MCP server it
    comes from; a group's server applies to its tools), runs (the definition a model-backed tool runs), calls_per_run and
    checks (import paths of Checks), data (the kinds of data its results carry; a group's or server's applies); plus
    suggested tools per output type. Servers and the data policy are those in servers.yaml and data_policy.yaml beside it.
    The default registry comes with the tools of every pack that is on (each pack's tools.yaml); a name may be used once."""
    path = Path(path)
    files = [path, *pack_files("tools.yaml")] if path.resolve() == DEFAULT_TOOLS.resolve() else [path]
    return _merged_tools(tuple((str(f.resolve()), f.stat().st_mtime_ns) for f in files), _servers_stamp())


@functools.lru_cache(maxsize=8)
def _merged_tools(files: tuple[tuple[str, int], ...], stamp: tuple) -> ToolRegistry:
    tools: dict[str, Tool] = {}
    groups: list[ToolGroup] = []
    suggested: dict[str, tuple[str, ...]] = {}
    for name, mtime in files:
        f = Path(name)
        pack = pack_of(f)
        registry = _load_tools(name, mtime, stamp)
        for name, tool in registry.tools.items():
            if name in tools:
                where = f"pack {tools[name].pack}" if tools[name].pack else "the core's tools.yaml"
                raise DefinitionError(f"{f.name} ({pack.name if pack else 'core'}): tool {name!r} is already listed by {where}")
            tools[name] = replace(tool, pack=pack.name if pack else None)
        groups += [replace(g, pack=pack.name if pack else None) for g in registry.groups]
        for kind, names in registry.suggested.items():
            suggested[kind] = tuple(dict.fromkeys((*suggested.get(kind, ()), *names)))
    return ToolRegistry(tools, tuple(groups), suggested)


def _servers_stamp() -> tuple:
    """What the tool files' servers depend on: which packs are on and when each servers.yaml last changed."""
    from .servers import DEFAULT_SERVERS

    files = [DEFAULT_SERVERS, *pack_files("servers.yaml")]
    return tuple((str(f), f.stat().st_mtime_ns if f.is_file() else 0) for f in files)


@functools.lru_cache(maxsize=16)
def _load_tools(path: str, _mtime: int, _servers: tuple = ()) -> ToolRegistry:
    where = Path(path).name
    try:
        raw = safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise DefinitionError(f"{where}: {e}") from e
    from .servers import DEFAULT_SERVERS, load_servers

    beside = Path(path).with_name("servers.yaml")
    servers = load_servers(beside if beside.is_file() else DEFAULT_SERVERS)
    beside = Path(path).with_name("data_policy.yaml")
    policy = load_data_policy(beside if beside.is_file() else DEFAULT_POLICY)
    tools: dict[str, Tool] = {}
    groups = []
    for g in raw.get("groups") or []:
        names = []
        for name, entry in (g.get("tools") or {}).items():
            entry = {"label": entry} if isinstance(entry, str) else dict(entry or {})
            unknown = set(entry) - {"label", "server", "module", "runs", "calls_per_run", "checks", "part", "part_name", "data", "tool"}
            if unknown or name in tools:
                raise DefinitionError(f"{where}: {name}: " + (f"unknown fields {sorted(unknown)}" if unknown else "listed twice"))
            checks = []
            for ref in entry.get("checks") or []:
                check = resolve(ref, field=f"{where}: {name}.checks")
                if not isinstance(check, Check):
                    raise DefinitionError(f"{where}: {name}.checks: {ref!r} is not a Check")
                checks.append(check)
            if entry.get("part") and not entry.get("runs"):
                raise DefinitionError(f"{where}: {name}: part is for tools that run an assistant (runs)")
            server = entry.get("server", g.get("server"))
            if server is not None and server not in servers:
                raise DefinitionError(f"{where}: {name}: no server {server!r} in servers.yaml (known: {sorted(servers)})")
            if server is not None and entry.get("runs"):
                raise DefinitionError(f"{where}: {name}: a tool that runs an assistant is ours, not a server's")
            module = entry.get("module", g.get("module")) if server is None else None
            if server is None and not module:
                raise DefinitionError(f"{where}: {name}: say where it comes from: server (servers.yaml) or module "
                                      "(package.module:name, the Python function that builds our tools)")
            if server is not None and entry.get("module"):
                raise DefinitionError(f"{where}: {name}: a server's tool has no module")
            if entry.get("tool") is not None and (server is None or not str(entry["tool"]).strip()):
                raise DefinitionError(f"{where}: {name}: tool is the server's own name for it, for a server's tool")
            data = _tool_data(where, name, entry, g, servers.get(server) if server else None, policy)
            tools[name] = Tool(name, entry.get("label") or name, g.get("title", ""), entry.get("runs"), int(entry.get("calls_per_run", 2)),
                               tuple(checks), entry.get("part"), entry.get("part_name") or "part", server, data, module,
                               tool=str(entry["tool"]).strip() if entry.get("tool") else None)
            names.append(name)
        groups.append(ToolGroup(g.get("title", ""), g.get("note", ""), tuple(names)))
    suggested = {k: tuple(v or ()) for k, v in (raw.get("suggested") or {}).items()}
    for kind, names in suggested.items():
        if missing := [n for n in names if n not in tools]:
            raise DefinitionError(f"{where}: suggested.{kind}: {missing} are not listed under groups")
    return ToolRegistry(tools, tuple(groups), suggested)


def _tool_data(where: str, name: str, entry: dict, group: dict, server: Any, policy: DataPolicy) -> tuple[str, ...]:
    """The kinds of data a tool's results carry: its own ``data``, else its group's, else its server's. Required, except
    for a tool that runs an assistant (it carries what that assistant's tools bring)."""
    if entry.get("runs"):
        if "data" in entry:
            raise DefinitionError(f"{where}: {name}: data comes from the tools of the assistant it runs; don't set it")
        return ()
    data = entry.get("data", group.get("data", server.data if server is not None else None))
    data = [data] if isinstance(data, str) else list(data or [])
    if not data:
        raise DefinitionError(f"{where}: {name}: say what kind of data its results carry (data: [...], one of "
                              f"{sorted(policy.classes)}), on the tool, its group or its server")
    if bad := [c for c in data if c not in policy.classes]:
        raise DefinitionError(f"{where}: {name}.data: {bad} are not kinds of data in data_policy.yaml (known: {sorted(policy.classes)})")
    return tuple(data)


def reachable_data(registry: ToolRegistry, tools: Iterable[str], folder: Path | None = None,
                   _seen: frozenset[str] = frozenset()) -> frozenset[str]:
    """The kinds of data these tools can bring a model, including what the tools and the skills' scripts of the
    assistants they run bring (that assistant's result goes back to the caller). Reads only the ``tools`` and
    ``skills`` of those definitions, so no cycle."""
    found: set[str] = set()
    for name in tools:
        tool = registry.tools.get(name)
        if tool is None:
            continue
        found |= set(tool.data)
        if tool.runs and tool.runs not in _seen:
            path = find_definition(tool.runs, folder) or find_definition(tool.runs) or Path(folder or DEFAULT_FOLDER) / f"{tool.runs}.yaml"
            try:
                raw = safe_load(path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError, AttributeError) as e:
                raise DefinitionError(f"tools: {name} runs {tool.runs!r}, which can't be read from {path.name} ({e})") from e
            try:
                found |= {d for s in resolve_skills([str(r) for r in raw.get("skills") or []], pack_of(path))
                          for sc in s.scripts for d in sc.data}
            except SkillError as e:
                raise DefinitionError(f"tools: {name} runs {tool.runs!r}: {e}") from e
            found |= reachable_data(registry, raw.get("tools") or [], folder, _seen | {tool.runs})
    return frozenset(found)


DOMAINS = DEFAULT_DOMAIN.parent / "domains"


def named_domain(definition: Path, name: str) -> str:
    """The preamble a definition names: a file beside it, ``<name>.md`` in DOMAINS, or the pack ``name``'s."""
    packs = {p.name: p.folder / "domain.md" for p in enabled_packs() if (p.folder / "domain.md").is_file()}
    for candidate in (definition.parent / name, DOMAINS / f"{name}.md", packs.get(name)):
        if candidate is not None and candidate.is_file():
            return domain_preamble(candidate)
    known = sorted({p.stem for p in DOMAINS.glob("*.md")} | set(packs))
    raise DefinitionError(f"{definition.name}: domain: no {name!r} beside it, in {DOMAINS.name}/ or among the packs' "
                          f"(known: {known})")


def default_domain(definition: Path) -> str:
    """The preamble of a definition that names none: its pack's, else the core's."""
    pack = pack_of(definition)
    if pack is not None and (pack.folder / "domain.md").is_file():
        return domain_preamble(pack.folder / "domain.md")
    return domain_preamble()


def domain_preamble(path: str | Path = DEFAULT_DOMAIN) -> str:
    path = Path(path)
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def load_definition(path: str | Path, tools: ToolRegistry | None = None, domain: str | None = None,
                    policy: DataPolicy | None = None, home: str | Path | None = None) -> AgentDefinition:
    """Load one definition file. ``tools`` is the tool registry it may draw on (default: ``DEFAULT_TOOLS``);
    ``domain`` the preamble put before its prompt (default: ``DEFAULT_DOMAIN``); ``policy`` the data policy its model
    must satisfy (default: ``DEFAULT_POLICY``); ``home`` where the file is meant to live, when it is being checked
    elsewhere before it is saved (its pack, and so its preamble and the tools it may use, follow from there)."""
    path = Path(path)
    home = Path(home) if home is not None else path
    registry = tools if tools is not None else load_tools()
    policy = policy if policy is not None else load_data_policy()
    try:
        raw = safe_load(path.read_text(encoding="utf-8"))
        data = DefinitionFile.model_validate(raw if raw is not None else {})
    except UnicodeDecodeError:
        raise DefinitionError(f"{path.name}: not a UTF-8 text file") from None
    except (OSError, yaml.YAMLError) as e:
        raise DefinitionError(f"{path.name}: {e}") from e
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'file'}: {err['msg']}" for err in e.errors())
        raise DefinitionError(f"{path.name}: {problems}") from e
    preamble = domain if domain is not None else named_domain(home, data.domain) if data.domain else default_domain(home)

    if data.prompt is not None:
        prompt = data.prompt
    else:
        prompt_path = (path.parent / str(data.prompt_file)).resolve()
        if not prompt_path.is_relative_to(path.parent.resolve()):
            raise DefinitionError(f"{path.name}: prompt_file must be a file in the definition's own folder")
        prompt = prompt_path.read_text(encoding="utf-8")

    output = resolve(data.output, field="output")
    output_type = output if isinstance(output, OutputType) else None
    output_model = output_type.model if output_type else _schema(data.output, "output")

    if unknown := [t for t in data.tools if t not in registry.tools]:
        raise DefinitionError(f"tools: {unknown} are not approved tools (approved: {sorted(registry.tools)})")
    pack = pack_of(home)
    if pack is not None:
        visible = {p.name for p in visible_packs(pack)}
        if outside := {t: registry.tools[t].pack for t in data.tools if registry.tools[t].pack not in (None, *visible)}:
            raise DefinitionError(f"tools: {sorted(outside)} come with the packs {sorted(set(outside.values()))}, which pack "
                                  f"{pack.name} doesn't require; add them to requires in its pack.yaml")
    named = sorted(t for t in data.tools if re.search(rf"(?<![\w.]){re.escape(t)}(?!\w)", f"{preamble}\n{prompt}"))
    if named:
        raise DefinitionError(f"prompt: names the tools {named}. Describe the task and the result instead; the model "
                              "chooses among the allowed tools by their descriptions")

    try:
        skills = resolve_skills(data.skills, pack)
    except SkillError as e:
        raise DefinitionError(str(e)) from None
    for name in (SKILL_TOOL, SCRIPT_TOOL):
        if skills and name in data.tools:
            raise DefinitionError(f"tools: {name} is the platform's tool for skills; a tool of that name can't be allowed too")
    from_scripts = {d for s in skills for sc in s.scripts for d in sc.data}
    if bad := sorted(from_scripts - set(policy.classes)):
        raise DefinitionError(f"skills: their scripts' DATA {bad} are not kinds of data in data_policy.yaml (known: {sorted(policy.classes)})")
    reached = reachable_data(registry, data.tools, path.parent) | frozenset(from_scripts)
    if problem := policy.refusal(data.model, reached):
        raise DefinitionError(f"model: {problem}")

    optional = {p.name: p for p in output_type.optional} if output_type else {}
    from_tools = {name: check for name, (_, check) in registry.checks_with(data.tools).items() if check.fits(output_model)}
    if data.checks is None:
        chosen = [p for p in optional.values() if p.default_on] + [c for c in from_tools.values() if c.default_on]
    else:
        chosen = [_check(ref, f"checks[{i}]", optional, from_tools, registry, output_model) for i, ref in enumerate(data.checks)]

    for check in chosen:
        if not check.fits(output_model):
            raise DefinitionError(f"checks: {check.name} is written for {check.reads.__name__} results, but this agent "
                                  f"produces {output_model.__name__}")
        if missing := [t for t in check.needs if t not in data.tools]:
            raise DefinitionError(f"checks: {check.name} reads the results of {missing}, which is not in tools; "
                                  "allow it or turn the check off")
    checks = [*(output_type.builtin if output_type else ()), *(c.run for c in chosen)]

    spec = AgentSpec(
        name=data.name,
        input_model=_schema(data.input, "input") if data.input else AgentRequest,
        output_model=output_model,
        tool_allowlist=frozenset(data.tools),
        system_prompt="\n\n".join(p for p in (preamble, prompt.strip(), skills_section(skills)) if p),
        validators=tuple(checks),
        max_retries=data.max_retries,
        skills=skills,
    )
    return AgentDefinition(spec=spec, model=data.model, usage_limits=data.limits.to_usage_limits(), description=data.description,
                           path=path, output_type=output_type, checks=tuple(chosen), data=reached, policy=policy, pack=pack,
                           text=path.read_text(encoding="utf-8"))


def _check(ref: str, field: str, optional: dict[str, Check], from_tools: dict[str, Check], registry: ToolRegistry,
           output_model: type[BaseModel]) -> Check:
    """A check named in a definition: the output type's, an allowed tool's, or a Check by import path."""
    if ":" in ref:
        check = resolve(ref, field=field)
        if not isinstance(check, Check):
            raise DefinitionError(f"{field}: {ref!r} is not a Check. Declare it as Check(name, description, function, "
                                  "reads=<result schema>, needs=<tools it reads>) so the loader can verify where it applies")
        return check
    if ref in optional:
        return optional[ref]
    if ref in from_tools:
        return from_tools[ref]
    owners = [t for t in registry.tools.values() if any(c.name == ref for c in t.checks)]
    if any(c.name == ref and c.fits(output_model) for t in owners for c in t.checks):
        raise DefinitionError(f"{field}: {ref} comes with {[t.name for t in owners]}, which is not in tools; "
                              "allow it or drop the check")
    if owners:
        raise DefinitionError(f"{field}: {ref} is written for another kind of result than {output_model.__name__}")
    known = sorted(optional) + sorted(from_tools)
    raise DefinitionError(f"{field}: no check {ref!r} for this output and these tools; known: {known}")


def assistant_folders(folder: str | Path | None = None) -> list[Path]:
    """Where assistants are looked for: the default folder and the assistants of every pack that is on; any other
    folder alone."""
    folder = Path(folder) if folder is not None else DEFAULT_FOLDER
    if folder.resolve() != DEFAULT_FOLDER.resolve():
        return [folder]
    return [DEFAULT_FOLDER, *(p.assistants for p in enabled_packs() if p.assistants.is_dir())]


def definition_files(folder: str | Path | None = None, listing: bool = False) -> list[Path]:
    """Every assistant's file, by name. A name defined twice is refused: which one runs would be a guess. For a
    ``listing``, the first file of such a name is returned instead, and loading it says it is defined twice; the
    other assistants still show."""
    found: dict[str, Path] = {}
    for f in assistant_folders(folder):
        for path in sorted(p for p in f.glob("*.yaml") if p.is_file()):
            if path.stem in found:
                if listing:
                    continue
                raise DefinitionError(f"assistant {path.stem!r} is defined twice: {found[path.stem]} and {path}")
            found[path.stem] = path
    return sorted(found.values(), key=lambda p: p.stem)


def find_definition(name: str, folder: str | Path | None = None) -> Path | None:
    """The file of the assistant ``name``, or None. A name in two folders (the deployment's and a pack's) is refused, as
    the listing refuses it: otherwise a file dropped in the deployment's folder would quietly replace a pack's agent."""
    found = [f / f"{name}.yaml" for f in assistant_folders(folder) if (f / f"{name}.yaml").is_file()]
    if len(found) > 1:
        raise DefinitionError(f"assistant {name!r} is defined twice: {found[0]} and {found[1]}; remove or rename one")
    return found[0] if found else None


def load_agent(name: str, folder: str | Path | None = None, tools: ToolRegistry | None = None) -> AgentDefinition:
    """Load the assistant ``name`` (``<name>.yaml`` in ``folder``, or in a pack's when it is the default folder); the
    file's own ``name`` must agree."""
    path = find_definition(name, folder)
    if path is None:
        known = ", ".join(p.stem for p in definition_files(folder)) or "none"
        raise DefinitionError(f"no agent {name!r} in {folder or DEFAULT_FOLDER} (known: {known})")
    definition = load_definition(path, tools)
    if definition.spec.name != name:
        raise DefinitionError(f"{path.name}: name is {definition.spec.name!r}, expected {name!r} to match the file name")
    return definition

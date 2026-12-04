from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "agents" / "library"
HOST = Path(__file__).resolve().parent / "script_host.py"
TOOL = "run_script"
KINDS = {"table", "number", "text"}
STANDARD = {"__future__", "collections", "dataclasses", "datetime", "decimal", "functools", "itertools", "json", "math",
            "operator", "re", "statistics", "typing"}
TIMEOUT = 60.0
MAX_RESULT = 200_000


class ScriptError(ValueError):
    """A script file is malformed or imports what scripts may not."""


@dataclass(frozen=True)
class Input:
    name: str
    kind: str
    about: str
    grounded: bool = False


@dataclass(frozen=True)
class Script:
    name: str
    path: Path
    description: str
    inputs: tuple[Input, ...]
    data: tuple[str, ...]
    text: str = field(repr=False)

    @property
    def version(self) -> str:
        return hashlib.sha256((self.text + library_version()).encode("utf-8")).hexdigest()[:12]


def library_version() -> str:
    """A hash of the platform library's code: every script's result depends on it."""
    files = sorted(LIBRARY.rglob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(LIBRARY).as_posix().encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:12]


def _literal(tree: ast.Module, name: str) -> Any:
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            try:
                return ast.literal_eval(node.value)
            except ValueError:
                return None
    return None


def read_script(path: Path) -> Script:
    """A script's description, inputs and data, read without running it; its imports checked."""
    where = f"script {path.parent.parent.name}/{path.stem}"
    try:
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
    except (OSError, SyntaxError) as e:
        raise ScriptError(f"{where}: {e}") from e
    doc = (ast.get_docstring(tree) or "").strip()
    if not doc:
        raise ScriptError(f"{where}: start it with a docstring saying what it computes (its first line is what a model sees)")
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        if bad := [n for n in names if n.split(".")[0] not in STANDARD and not (n == "agents.library" or n.startswith("agents.library."))]:
            raise ScriptError(f"{where}: imports {bad}; a script may import only agents.library and {sorted(STANDARD)}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        raise ScriptError(f"{where}: define run(...), taking its inputs by name and returning a dict")
    raw_inputs, data = _literal(tree, "INPUTS"), _literal(tree, "DATA")
    if not isinstance(raw_inputs, dict) or not raw_inputs:
        raise ScriptError(f"{where}: give INPUTS = {{name: {{kind: table|number|text, about: ...}}}}")
    inputs = []
    for name, spec in raw_inputs.items():
        if not isinstance(spec, dict) or spec.get("kind") not in KINDS or not str(spec.get("about") or "").strip():
            raise ScriptError(f"{where}: input {name!r}: give kind (one of {sorted(KINDS)}) and about")
        if spec.get("from") not in (None, "documents"):
            raise ScriptError(f"{where}: input {name!r}: from is 'documents' or left out")
        inputs.append(Input(str(name), spec["kind"], " ".join(str(spec["about"]).split()), spec.get("from") == "documents"))
    data = [data] if isinstance(data, str) else data
    if not isinstance(data, list) or not data:
        raise ScriptError(f"{where}: say what kind of data its result carries: DATA = [...] (data_policy.yaml)")
    return Script(path.stem, path, doc.splitlines()[0].strip(), tuple(inputs), tuple(str(d) for d in data), text)


def scripts_in(skill_folder: Path) -> tuple[Script, ...]:
    folder = skill_folder / "scripts"
    return tuple(read_script(p) for p in sorted(folder.glob("*.py")) if not p.name.startswith("_")) if folder.is_dir() else ()


SCALE = {"thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "crore": 10**7, "crores": 10**7,
         "million": 10**6, "billion": 10**9}
WORDS = {w: n for n, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())} | \
        {"fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "sixty": 60, "ninety": 90, "hundred": 100}
NUMBER = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:\s*(thousand|lakhs?|lac|crores?|million|billion)\b)?", re.IGNORECASE)


def numbers_in(text: str) -> set[Decimal]:
    """Every number written in a text: 25,00,000 and 2500000 and 25 lakh are the same; small numbers as words too."""
    found: set[Decimal] = set()
    for digits, scale in NUMBER.findall(text):
        try:
            value = Decimal(digits.replace(",", ""))
        except InvalidOperation:
            continue
        found.add(value)
        if scale:
            found.add(value * SCALE[scale.lower()])
    for word in re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower()):
        if word in WORDS:
            found.add(Decimal(WORDS[word]))
    return found


def ungrounded(script: Script, inputs: dict[str, Any], read: str) -> list[str]:
    """The inputs taken from the documents whose values the run never read."""
    numbers, missing = numbers_in(read), []
    for i in script.inputs:
        if not i.grounded or i.name not in inputs:
            continue
        value = inputs[i.name]
        if i.kind == "number":
            try:
                ok = Decimal(str(value)) in numbers
            except InvalidOperation:
                ok = False
        else:
            ok = " ".join(str(value).lower().split()) in " ".join(read.lower().split())
        if not ok:
            missing.append(f"{i.name}={value!r}")
    return missing


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def check_inputs(script: Script, inputs: dict[str, Any], tables: dict[str, Path]) -> tuple[dict[str, Any], dict[str, Path], list[str]]:
    """(plain inputs, table inputs as files, problems)."""
    plain, files, problems = {}, {}, []
    if unknown := sorted(set(inputs) - {i.name for i in script.inputs}):
        problems.append(f"{script.name} takes no inputs {unknown}")
    for i in script.inputs:
        if i.name not in inputs or inputs[i.name] in (None, ""):
            problems.append(f"give {i.name}: {i.about}")
            continue
        value = inputs[i.name]
        if i.kind == "table":
            name = Path(str(value).replace("\\", "/")).name
            if name not in tables:
                problems.append(f"{i.name}: no table {value!r}; the tables are {sorted(tables) or 'none'}")
            else:
                files[i.name] = tables[name]
        elif i.kind == "number":
            try:
                plain[i.name] = float(Decimal(str(value).replace(",", "")))
            except InvalidOperation:
                problems.append(f"{i.name}: {value!r} is not a number; give it as a plain number")
        else:
            plain[i.name] = str(value)
    return plain, files, problems


def _environment() -> dict[str, str]:
    """What the script's process may see of ours: only what Python needs to start on this system."""
    return {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR", "TEMP", "TMP"}}


async def execute(script: Script, plain: dict[str, Any], files: dict[str, Path], timeout: float = TIMEOUT) -> dict[str, Any]:
    """Run a script on checked inputs in a process of its own; its result, or {"error"}."""
    job = json.dumps({"path": str(script.path), "inputs": plain, "tables": {k: str(v) for k, v in files.items()}})

    def call() -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-I", "-S", str(HOST)], input=job, capture_output=True, text=True,
                              timeout=timeout, env=_environment(), cwd=str(script.path.parent), encoding="utf-8")

    try:
        done = await asyncio.to_thread(call)
    except subprocess.TimeoutExpired:
        return {"error": f"{script.name} took longer than {timeout:.0f} seconds and was stopped"}
    try:
        result = json.loads(done.stdout or "{}")
    except ValueError:
        return {"error": f"{script.name} failed: {(done.stderr or done.stdout).strip()[-500:]}"}
    return result if isinstance(result, dict) else {"result": result}


def provenance(skill: Any, script: Script, plain: dict[str, Any], files: dict[str, Path]) -> dict[str, Any]:
    return {"skill": skill.ref, "script": script.name, "version": script.version, "library": library_version(),
            "inputs": {**plain, **{k: p.name for k, p in files.items()}},
            "tables": {p.name: _hash(p) for p in files.values()}, "data": list(script.data)}


def tables_for(skills: tuple[Any, ...], uploads: dict[str, Path]) -> dict[str, Path]:
    """The tables a run's scripts may read, by file name: those uploaded for it, then those in its skills' packs'
    data folders."""
    from .packs import available_packs

    found = dict(uploads)
    packs = available_packs()
    for name in sorted({s.pack for s in skills if s.pack}):
        pack = packs.get(name)
        for folder in pack.data_folders if pack else ():
            for path in sorted((pack.folder / folder).glob("*.csv")):
                found.setdefault(path.name, path)
    return found


def script_description(skills: tuple[Any, ...], tables: dict[str, Path]) -> str:
    lines = []
    for s in skills:
        for sc in s.scripts:
            args = ", ".join(f"{i.name} ({i.kind}{', from the documents' if i.grounded else ''}): {i.about}" for i in sc.inputs)
            lines.append(f"- {s.name} / {sc.name}: {sc.description} Inputs: {args}.")
    return ("Run a skill's script: an exact calculation that comes with a skill. Use it whenever the skill you follow "
            "says to; never compute what a script computes yourself, and use its figures as they are. Inputs taken "
            "from the documents must be values you read there. Scripts:\n" + "\n".join(lines)
            + f"\nTables you can give: {', '.join(sorted(tables)) or 'none'}.")

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from agents.runtime.definition import DefinitionError, resolve
from agents.runtime.packs import enabled_packs

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "agents" / "config" / "cases"
REPORTS = ROOT / "runs" / "evals"
GENERIC = "agents.evals.expect:score"
NAME = re.compile(r"^[a-z0-9][a-z0-9 _-]{0,62}$", re.IGNORECASE)


@dataclass(frozen=True)
class Score:
    criterion: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class Case:
    name: str
    request: str
    expect: Any
    files: tuple[Path, ...] = ()
    references: tuple[Path, ...] = ()


@dataclass(frozen=True)
class CaseFile:
    assistant: str
    scorer: Callable[[dict[str, Any], Any], list[Score]]
    cases: tuple[Case, ...]
    path: Path
    pack: str | None = None
    scorer_ref: str = GENERIC

    @property
    def editable(self) -> bool:
        return self.pack is None


@dataclass
class CaseResult:
    case: str
    scores: list[Score] = field(default_factory=list)
    error: str | None = None
    cost: float | None = None
    seconds: float | None = None
    folder: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and bool(self.scores) and all(s.passed for s in self.scores)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed}


_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_CASES: dict[tuple[str, str | None], tuple[int, CaseFile]] = {}


def read_cases(path: Path, pack: str | None = None) -> CaseFile:
    """A case file, parsed; kept until the file changes, since the Studio asks for every pack's cases for every agent
    on every page."""
    where = path.name
    try:
        stamp = path.stat().st_mtime_ns
        cached = _CASES.get((str(path), pack))
        if cached is not None and cached[0] == stamp:
            return cached[1]
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_LOADER) or {}
    except (OSError, yaml.YAMLError) as e:
        raise DefinitionError(f"{where}: {e}") from e
    parsed = parse_cases(raw, path, pack)
    _CASES[(str(path), pack)] = (stamp, parsed)
    return parsed


def _unread(scorer: Any, expect: Any) -> list[str]:
    """What a case expects that its pack's scorer doesn't read (the scorer lists its ``keys``): a misspelt key gives no
    score, and a case with no scores used to pass."""
    keys, item_keys = getattr(scorer, "keys", None), getattr(scorer, "item_keys", None)
    shapes = getattr(scorer, "shapes", None) or {}
    if keys is None:
        return []
    if not isinstance(expect, dict) or not expect:
        return ["expect is a mapping of what the result must show; it is empty"]
    bad = [f"{k!r} is not something this scorer checks (it checks {sorted(keys)})" for k in expect if k not in keys]
    for k, v in expect.items():
        kind = shapes.get(k)
        if kind is not None and (not isinstance(v, kind) or (isinstance(v, bool) and bool not in (kind if isinstance(kind, tuple) else (kind,)))):
            names = " or ".join(t.__name__ for t in (kind if isinstance(kind, tuple) else (kind,)))
            bad.append(f"{k!r} is a {names}, not {v!r}")
    found = expect.get("found")
    for item in found if isinstance(found, list) else []:
        if not isinstance(item, dict) or not item.get("records"):
            bad.append("each found item names its records")
        elif not isinstance(item["records"], list):
            bad.append(f"a found item's records are a list of ids, not {item['records']!r}")
        elif item_keys is not None and (extra := [k for k in item if k not in item_keys]):
            bad.append(f"a found item has {extra}, which the scorer doesn't read")
    return bad


CASE_FIELDS = ("name", "request", "expect", "files")


def parse_cases(raw: dict[str, Any], path: Path, pack: str | None = None) -> CaseFile:
    where = path.name
    if not raw.get("assistant") or not isinstance(raw.get("cases"), list):
        raise DefinitionError(f"{where}: give assistant and cases")
    ref = str(raw.get("scorer") or GENERIC)
    scorer = resolve(ref, field=f"{where}: scorer")
    cases = []
    for i, c in enumerate(raw["cases"]):
        if not isinstance(c, dict) or not str(c.get("name") or "").strip() or not str(c.get("request") or "").strip():
            raise DefinitionError(f"{where}: case {i + 1}: give a name and a request")
        if extra := sorted(set(c) - set(CASE_FIELDS)):
            raise DefinitionError(f"{where}: case {c['name']!r}: unknown fields {extra}; a case has {', '.join(CASE_FIELDS)}")
        if not NAME.match(str(c["name"]).strip()):
            raise DefinitionError(f"{where}: case {c['name']!r}: a name is letters, digits, spaces, - and _")
        if ref == GENERIC:
            from .expect import problems

            if bad := problems(c.get("expect")):
                raise DefinitionError(f"{where}: case {c['name']!r}: " + "; ".join(bad))
        elif bad := _unread(scorer, c.get("expect")):
            raise DefinitionError(f"{where}: case {c['name']!r}: " + "; ".join(bad))
        files = tuple((path.parent / f).resolve() for f in c.get("files") or [])
        names = [f.name.casefold() for f in files]
        if twice := sorted({n for n in names if names.count(n) > 1}):
            raise DefinitionError(f"{where}: case {c['name']!r}: two files are named {twice[0]}; rename one")
        references = tuple((path.parent / str(e["matches"]).strip()).resolve() for e in (c.get("expect") if ref == GENERIC else [])
                           if "matches" in e)
        if missing := [str(f) for f in (*files, *references) if not f.is_file()]:
            raise DefinitionError(f"{where}: {c['name']}: no such files {missing}")
        cases.append(Case(str(c["name"]).strip(), str(c["request"]).strip(), c.get("expect") or {}, files, references))
    if len({c.name for c in cases}) != len(cases):
        raise DefinitionError(f"{where}: two cases share a name")
    return CaseFile(str(raw["assistant"]), scorer, tuple(cases), path, pack, ref)


def case_files(deployment: Path | None = None) -> list[CaseFile]:
    """The case files of every pack that is on, then the deployment's own."""
    folder = deployment or DEFAULT_CASES
    found = [read_cases(p, pack.name) for pack in enabled_packs() if pack.cases.is_dir() for p in sorted(pack.cases.glob("*.yaml"))]
    if folder.is_dir():
        found += [read_cases(p) for p in sorted(folder.glob("*.yaml"))]
    return found


def cases_for(assistant: str, deployment: Path | None = None) -> list[CaseFile]:
    """Every case file for an assistant (its pack's and the deployment's); a case name may be used once among them."""
    files = [f for f in case_files(deployment) if f.assistant == assistant]
    names = [c.name for f in files for c in f.cases]
    if dupes := sorted({n for n in names if names.count(n) > 1}):
        raise DefinitionError(f"assistant {assistant!r}: test cases {dupes} are in more than one case file")
    return files


def all_cases(assistant: str, deployment: Path | None = None) -> list[tuple[CaseFile, Case]]:
    return [(f, c) for f in cases_for(assistant, deployment) for c in f.cases]


def cases_fingerprint(pairs: list[tuple[CaseFile, Case]]) -> str:
    """What the cases ask and expect, as a short hash: a result on other cases says nothing about these."""
    parts = sorted([c.name, c.request, json.dumps(c.expect, sort_keys=True, default=str), f.scorer_ref,
                    [hashlib.sha256(p.read_bytes()).hexdigest() for p in (*c.files, *c.references)]] for f, c in pairs)
    return hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:16]


def score(case_file: CaseFile, case: Case, output: dict[str, Any]) -> list[Score]:
    """The scorer's verdict on one result; a scorer that fails is a failed score, not a crash."""
    try:
        if case_file.scorer_ref == GENERIC:
            return list(case_file.scorer(output, case.expect, case_file.path.parent))
        return list(case_file.scorer(output, case.expect))
    except Exception as e:
        return [Score("the scorer runs", False, f"{type(e).__name__}: {e}")]


def summary(results: list[CaseResult]) -> dict[str, Any]:
    scores = [s for r in results for s in r.scores]
    costs = [r.cost for r in results if r.cost is not None]
    return {"cases": len(results), "cases_passed": sum(r.passed for r in results),
            "scores": len(scores), "scores_passed": sum(s.passed for s in scores),
            "cost": round(sum(costs), 4) if costs else None, "results": [r.as_dict() for r in results]}


def save_report(report: dict[str, Any], folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def reports(assistant: str, root: Path | None = None) -> list[dict[str, Any]]:
    """An assistant's eval reports, newest first, each with the folder it is in."""
    folder = (root or REPORTS) / assistant
    found = []
    for path in folder.glob("*/report.json") if folder.is_dir() else []:
        try:
            found.append({**json.loads(path.read_text(encoding="utf-8")), "folder": str(path.parent)})
        except (OSError, ValueError):
            continue
    return sorted(found, key=lambda r: r.get("finished") or 0, reverse=True)


STATUS = {"experimental": "Experimental", "not_evaluated": "Not evaluated", "changed": "Changed since evaluated",
          "failing": "Failing", "certified": "Certified"}


def trust(definition: Any, deployment: Path | None = None, root: Path | None = None, served: str | None = None) -> dict[str, Any]:
    """What an assistant's test cases and its last result on them say about it (see the module's description).
    ``served``: which model answered its latest run on its model, when known; a certification made on another says
    nothing about this one."""
    name = definition.spec.name
    try:
        pairs = all_cases(name, deployment)
    except DefinitionError as e:
        return {"status": "experimental", "label": STATUS["experimental"], "cases": 0, "problem": str(e)}
    pass_rate = definition.pack.pass_rate if definition.pack else 1.0
    out: dict[str, Any] = {"cases": len(pairs), "pack_cases": sum(1 for f, _ in pairs if not f.editable),
                           "own_cases": sum(1 for f, _ in pairs if f.editable), "pass_rate": pass_rate,
                           "fingerprint": definition.fingerprint(), "last": None}
    if not pairs:
        return {**out, "status": "experimental", "label": STATUS["experimental"]}
    current, cases_fp = out["fingerprint"], cases_fingerprint(pairs)
    history = reports(name, root)
    match = next((r for r in history if r.get("fingerprint") == current and r.get("cases_fingerprint") == cases_fp
                  and r.get("complete")), None)
    if match is not None:
        passed = match["cases_passed"] / match["cases"] if match["cases"] else 0
        status = "certified" if passed >= pass_rate else "failing"
        out["last"] = _brief(match)
        if status == "certified" and served and match.get("served") and served != match["served"]:
            status = "changed"
            out["served_change"] = {"certified_on": match["served"], "now": served}
    else:
        status = "changed" if any(r.get("complete") for r in history) else "not_evaluated"
        out["last"] = _brief(history[0]) if history else None
    return {**out, "status": status, "label": STATUS[status]}


def _brief(report: dict[str, Any]) -> dict[str, Any]:
    return {k: report.get(k) for k in ("finished", "model", "served", "cases", "cases_passed", "cost", "complete", "run_by")}


def served_in(served: list[str | None]) -> str | None:
    """What a report records as ``served``: the model ids the cases' runs were answered by, as one comma separated
    string, or None when no run said."""
    ids = sorted({s for one in served for s in (one or "").split(",") if s})
    return ",".join(ids) or None


def new_report(definition: Any, model: str, pairs: list[tuple[CaseFile, Case]], source: str) -> dict[str, Any]:
    return {"assistant": definition.spec.name, "model": model, "fingerprint": definition.fingerprint(model),
            "cases_fingerprint": cases_fingerprint(pairs), "source": source, "started": time.time(),
            "case_files": sorted({str(f.path) for f, _ in pairs})}


def write_cases(assistant: str, cases: list[dict[str, Any]], deployment: Path | None = None) -> Path:
    """Replace the deployment's own test cases for an assistant (generic expectations only), checked before writing."""
    folder = deployment or DEFAULT_CASES
    path = folder / f"{assistant}.yaml"
    if with_files := [str(c.get("name", "")) for c in cases if isinstance(c, dict) and c.get("files")]:
        raise DefinitionError(f"test cases {with_files} name files: cases written in the Studio take none (a pack's case "
                              "file can attach files beside it)")
    for c in cases:
        if isinstance(c, dict) and (extra := sorted(set(c) - set(CASE_FIELDS))):
            raise DefinitionError(f"test case {str(c.get('name', ''))!r}: unknown fields {extra}; a case has name, request and expect")
    raw = {"assistant": assistant, "cases": [{"name": str(c.get("name", "")).strip(), "request": str(c.get("request", "")).strip(),
                                             "expect": c.get("expect")} for c in cases]}
    parse_cases(raw, path)
    others = [c.name for f in case_files(deployment) if f.assistant == assistant and f.pack for c in f.cases]
    if clash := sorted({c["name"] for c in raw["cases"]} & set(others)):
        raise DefinitionError(f"test cases {clash} already exist in the pack; use other names")
    folder.mkdir(parents=True, exist_ok=True)
    if not raw["cases"]:
        path.unlink(missing_ok=True)
        return path
    path.write_text("# Test cases written in the Studio. Expectations: see agents/evals/expect.py\n"
                    + yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")
    return path

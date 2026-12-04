from __future__ import annotations

import functools
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_POLICY = Path(__file__).resolve().parents[1] / "config" / "data_policy.yaml"


@dataclass(frozen=True)
class DataPolicy:
    classes: dict[str, str] = field(default_factory=dict)
    providers: dict[str, frozenset[str]] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    enforce: bool = True

    def allowed(self, model: str) -> frozenset[str] | None:
        """The kinds a model may receive (by its provider: ``openai`` in ``openai:gpt-4.1``); None if not in the policy."""
        return self.providers.get(provider(model))

    def problem(self, model: str, data: Iterable[str]) -> str | None:
        """Why ``model`` may not receive data of these kinds, or None if it may."""
        allowed = self.allowed(model)
        if allowed is None:
            return (f"the model provider {provider(model)!r} is not in the data policy (data_policy.yaml), so it may "
                    f"receive nothing; known providers: {sorted(self.providers)}")
        if extra := sorted(set(data) - allowed):
            return (f"{model} may not receive {extra} data ({provider(model)} may receive {sorted(allowed) or 'nothing'}); "
                    "drop the tools that bring it or use a model that may")
        return None

    def refusal(self, model: str, data: Iterable[str]) -> str | None:
        """Why ``model`` is refused this data: the problem, when the policy is enforced."""
        return self.problem(model, data) if self.enforce else None


def provider(model: str) -> str:
    from agents.models import resolve_model

    return resolve_model(model).partition(":")[0]


def write_policy(receives: dict[str, list[str]], notes: dict[str, str], enforce: bool, path: str | Path | None = None) -> None:
    """Write the providers' lists, their notes and the enforce switch into the policy file, keeping its comments and its
    classes as they are. Only providers already listed: adding one is a decision for the file's own review. Checked by
    loading the result before it is written."""
    import tempfile

    from .definition import DefinitionError

    path = Path(path if path is not None else DEFAULT_POLICY)
    raw_bytes = path.read_bytes()
    text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    current = load_data_policy(path)
    if unknown := sorted(set(receives) - set(current.providers)):
        raise DefinitionError(f"providers {unknown} aren't in the policy; a new provider is added in data_policy.yaml")
    head, sep, _ = text.partition("\nproviders:")
    if not sep:
        raise DefinitionError("data_policy.yaml has no providers: section to change")
    lines = head.splitlines(keepends=True)
    at = next((i for i, l in enumerate(lines) if l.startswith("enforce:")), None)
    switch = f"enforce: {'true' if enforce else 'false'}\n"
    if at is None:
        lines.insert(0, switch)
    else:
        lines[at] = switch
    providers = {}
    for name in current.providers:
        kinds = receives.get(name, sorted(current.providers[name]))
        entry: dict = {"receives": [k for k in current.classes if k in kinds]}
        if note := " ".join(str(notes.get(name, current.notes.get(name, "")) or "").split()):
            entry["note"] = note
        providers[name] = entry
    body = yaml.safe_dump({"providers": providers}, sort_keys=False, allow_unicode=True, width=116, default_flow_style=None)
    new = "".join(lines).rstrip("\n") + "\n\n" + body
    with tempfile.TemporaryDirectory() as tmp:
        trial = Path(tmp) / "data_policy.yaml"
        trial.write_text(new, encoding="utf-8")
        _load(str(trial), trial.stat().st_mtime_ns, "")
    path.write_bytes((new.replace("\n", "\r\n") if b"\r\n" in raw_bytes else new).encode("utf-8"))


def load_data_policy(path: str | Path | None = None) -> DataPolicy:
    """The policy file (default: ``DEFAULT_POLICY``); a missing file is a policy that allows nothing."""
    path = Path(path if path is not None else DEFAULT_POLICY)
    if not path.is_file():
        return DataPolicy(enforce=_enforce_env(True))
    return _load(str(path.resolve()), path.stat().st_mtime_ns, os.environ.get(ENFORCE_ENV, ""))


ENFORCE_ENV = "DATA_POLICY_ENFORCE"


def _enforce_env(default: bool) -> bool:
    value = os.environ.get(ENFORCE_ENV, "").strip().lower()
    return default if not value else value in ("1", "true", "yes", "on")


@functools.lru_cache(maxsize=8)
def _load(path: str, _mtime: int, _env: str = "") -> DataPolicy:
    from .definition import DefinitionError

    where = Path(path).name
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise DefinitionError(f"{where}: {e}") from e
    if unknown := set(raw) - {"classes", "providers", "enforce"}:
        raise DefinitionError(f"{where}: unknown fields {sorted(unknown)}")
    classes = {str(k): " ".join(str(v or "").split()) for k, v in (raw.get("classes") or {}).items()}
    providers, notes = {}, {}
    for name, entry in (raw.get("providers") or {}).items():
        entry = {"receives": entry} if isinstance(entry, list) else dict(entry or {})
        if unknown := set(entry) - {"receives", "note"}:
            raise DefinitionError(f"{where}: providers.{name}: unknown fields {sorted(unknown)}")
        receives = list(entry.get("receives") or [])
        if bad := [c for c in receives if c not in classes]:
            raise DefinitionError(f"{where}: providers.{name}: {bad} are not classes (known: {sorted(classes)})")
        providers[str(name)] = frozenset(receives)
        notes[str(name)] = " ".join(str(entry.get("note") or "").split())
    return DataPolicy(classes, providers, notes, _enforce_env(bool(raw.get("enforce", True))))

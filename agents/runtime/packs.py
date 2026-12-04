from __future__ import annotations

import functools
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .yamlfast import safe_load

ROOT = Path(__file__).resolve().parents[2]
PACKS_DIR = ROOT / "packs"
DEFAULT_PACKS = Path(__file__).resolve().parents[1] / "config" / "packs.yaml"
PACKS_ENV = "AGENT_PACKS"
NAME = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
FIELDS = {"name", "label", "description", "version", "requires", "settings", "outputs", "certify", "data_folders"}


@dataclass(frozen=True)
class Pack:
    name: str
    folder: Path
    label: str = ""
    description: str = ""
    version: str = ""
    requires: tuple[str, ...] = ()
    settings: dict[str, str] = field(default_factory=dict)
    outputs: tuple[str, ...] = ()
    pass_rate: float = 1.0
    data_folders: tuple[str, ...] = ()

    def file(self, name: str) -> Path | None:
        path = self.folder / name
        return path if path.exists() else None

    @property
    def assistants(self) -> Path:
        return self.folder / "assistants"

    @property
    def skills(self) -> Path:
        return self.folder / "skills"

    @property
    def cases(self) -> Path:
        return self.folder / "cases"


class PackError(ValueError):
    """A pack is missing, malformed, or needs a pack that is not on."""


def read_pack(folder: Path) -> Pack:
    path = folder / "pack.yaml"
    try:
        raw = safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise PackError(f"pack {folder.name}: {e}") from e
    if unknown := set(raw) - FIELDS:
        raise PackError(f"pack {folder.name}: unknown fields {sorted(unknown)} in pack.yaml")
    if raw.get("name", folder.name) != folder.name:
        raise PackError(f"pack {folder.name}: pack.yaml names it {raw.get('name')!r}; the name is its folder's")
    return Pack(folder.name, folder, str(raw.get("label") or folder.name), str(raw.get("description") or "").strip(),
                str(raw.get("version") or ""), tuple(raw.get("requires") or ()),
                {str(k): str(v) for k, v in (raw.get("settings") or {}).items()}, tuple(raw.get("outputs") or ()),
                _pass_rate(folder.name, raw.get("certify")), _data_folders(folder, raw.get("data_folders")))


def _data_folders(folder: Path, raw: object) -> tuple[str, ...]:
    names = [raw] if isinstance(raw, str) else list(raw or [])
    for name in names:
        path = (folder / str(name)).resolve()
        if folder.resolve() not in path.parents or not path.is_dir():
            raise PackError(f"pack {folder.name}: data_folders: {name!r} is not a folder in the pack")
    return tuple(str(n) for n in names)


def _pass_rate(name: str, certify: object) -> float:
    rate = (certify or {}).get("pass_rate", 1.0) if isinstance(certify, dict) or certify is None else None
    if not isinstance(rate, (int, float)) or not 0 < rate <= 1:
        raise PackError(f"pack {name}: certify.pass_rate is a share of the test cases, above 0 and at most 1")
    return float(rate)


def available_packs(packs_dir: Path | None = None) -> dict[str, Pack]:
    """Every pack in the packs folder, on or not."""
    packs_dir = packs_dir or PACKS_DIR
    if not packs_dir.is_dir():
        return {}
    return {p.name: read_pack(p) for p in sorted(packs_dir.iterdir()) if (p / "pack.yaml").is_file()}


def enabled_names(path: Path = DEFAULT_PACKS) -> tuple[str, ...]:
    if env := os.environ.get(PACKS_ENV, "").strip():
        return tuple(n.strip() for n in env.split(",") if n.strip())
    return _listed(str(path), path.stat().st_mtime_ns if path.is_file() else 0)


@functools.lru_cache(maxsize=4)
def _listed(path: str, mtime: int) -> tuple[str, ...]:
    if not mtime:
        return ()
    try:
        raw = safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise PackError(f"{Path(path).name}: {e}") from e
    return tuple(raw.get("enabled") or ())


def enabled_packs() -> tuple[Pack, ...]:
    """The packs that are on, each after the packs it requires."""
    names = enabled_names()
    stamp = DEFAULT_PACKS.stat().st_mtime_ns if DEFAULT_PACKS.is_file() else 0
    return _enabled(names, stamp, _folder_stamp())


def _folder_stamp() -> tuple[str, int]:
    """Which packs folder, and when it last changed (a copied folder keeps its time: the path tells them apart)."""
    return str(PACKS_DIR), PACKS_DIR.stat().st_mtime_ns if PACKS_DIR.is_dir() else 0


@functools.lru_cache(maxsize=8)
def _enabled(names: tuple[str, ...], _stamp: int, _folder: tuple[str, int]) -> tuple[Pack, ...]:
    available = available_packs()
    if unknown := [n for n in names if n not in available]:
        raise PackError(f"packs {unknown} are switched on but not in {PACKS_DIR.name}/ (there: {sorted(available)})")
    if bad := [n for n in names if not NAME.match(n)]:
        raise PackError(f"pack names are lower case letters, digits and _: {bad}")
    ordered: list[Pack] = []

    def add(name: str, chain: tuple[str, ...]) -> None:
        if name in chain:
            raise PackError(f"packs require each other in a circle: {' -> '.join((*chain, name))}")
        if any(p.name == name for p in ordered):
            return
        pack = available[name]
        for dep in pack.requires:
            if dep not in names:
                raise PackError(f"pack {name} requires pack {dep}; switch it on too")
            add(dep, (*chain, name))
        ordered.append(pack)

    for name in names:
        add(name, ())
    return tuple(ordered)


def pack_files(name: str) -> list[Path]:
    """The file ``name`` (e.g. tools.yaml) of every pack that is on and has one, in pack order."""
    return [p.folder / name for p in enabled_packs() if (p.folder / name).is_file()]


def pack_of(path: str | Path) -> Pack | None:
    """The pack that is on and holds this file, or None (the core's or the deployment's own)."""
    path = Path(path)
    path = path if path.is_absolute() and ".." not in path.parts else path.resolve()
    for pack in enabled_packs():
        if path.is_relative_to(pack.folder):
            return pack
    return None


def visible_packs(pack: Pack | None) -> tuple[Pack, ...]:
    """What an assistant may draw on: its own pack and the packs that one requires (all, for one of the deployment's own)."""
    packs = enabled_packs()
    if pack is None:
        return packs
    by_name = {p.name: p for p in packs}
    seen: list[Pack] = []

    def add(p: Pack) -> None:
        if p not in seen:
            seen.append(p)
            for dep in p.requires:
                add(by_name[dep])

    add(pack)
    return tuple(seen)


def pack_settings() -> dict[str, tuple[str, str]]:
    """Every setting the packs that are on read: setting -> (pack, what it is)."""
    return {k: (p.name, about) for p in enabled_packs() for k, about in p.settings.items()}

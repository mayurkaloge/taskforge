from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

from .servers import DEFAULT_PINS, DEFAULT_SERVERS, listed_fingerprint, load_pins, save_pins

CONFIG = DEFAULT_SERVERS.parent
DEFAULT_TOOLS = CONFIG / "tools.yaml"
SNAPSHOTS = CONFIG / "tool_snapshots"
NAME = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")
ENV_NAME = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


class RegistryEditError(ValueError):
    """The edit would leave the registry unloadable, or asks for something that can't be done."""


def _read(path: Path) -> str:
    """The file's text with "\n" line ends, whatever it uses on disk."""
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def _write(path: Path, text: str) -> None:
    """Written back with the line ends the file already had, so a change is only the lines that changed."""
    crlf = path.is_file() and b"\r\n" in path.read_bytes()
    path.write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))


def _key(name: str) -> str:
    return name if re.match(r"^[A-Za-z_][\w-]*$", name) else json.dumps(name)


def _flow(value: Any) -> str:
    text = yaml.safe_dump(value, default_flow_style=True, sort_keys=False, allow_unicode=True, width=10_000)
    return text.removesuffix("\n...\n").strip()


def _validate(servers_text: str | None = None, tools_text: str | None = None, *, servers: Path = DEFAULT_SERVERS,
              tools: Path = DEFAULT_TOOLS) -> None:
    """Load the edited files together (in a scratch folder, with the data policy beside them)."""
    from .definition import DefinitionError, _load_tools
    from .servers import _load_servers

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "servers.yaml").write_text(servers_text if servers_text is not None else _read(servers), encoding="utf-8")
        (folder / "tools.yaml").write_text(tools_text if tools_text is not None else _read(tools), encoding="utf-8")
        policy = tools.with_name("data_policy.yaml")
        if policy.is_file():
            shutil.copy(policy, folder / "data_policy.yaml")
        try:
            _load_servers(str(folder / "servers.yaml"), -1)
            _load_tools(str(folder / "tools.yaml"), -1)
        except DefinitionError as e:
            raise RegistryEditError(str(e).replace(str(folder), "")) from None


def _block(lines: list[str], start: int, indent: int) -> int:
    """The end (exclusive) of the block that starts at ``start``: the lines after it that are blank or indented deeper
    than ``indent``, without trailing blank or comment lines (those belong to what follows)."""
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or len(lines[end]) - len(lines[end].lstrip()) > indent):
        end += 1
    while end > start + 1 and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")):
        end -= 1
    return end


def upsert_source(name: str, entry: dict[str, Any], *, path: Path = DEFAULT_SERVERS, tools: Path = DEFAULT_TOOLS) -> None:
    """Add a source, or replace an existing one's settings; comments elsewhere stay."""
    if not NAME.match(name):
        raise RegistryEditError("a source's name is lower case letters, digits, - and _, starting with a letter")
    for field in ("key_env", "url_env"):
        if entry.get(field) and not ENV_NAME.match(entry[field]):
            raise RegistryEditError(f"{field} is the NAME of a .env variable (like MY_API_KEY), never its value")
    if bad := [e for e in entry.get("env") or [] if not ENV_NAME.match(e)]:
        raise RegistryEditError(f"env lists names of .env variables, not values: {bad}")
    body = "".join(f"    {k}: {_flow(v)}\n" for k, v in entry.items() if v not in (None, "", [], ()))
    lines = _read(path).splitlines(keepends=True)
    head = next((i for i, l in enumerate(lines) if re.match(rf"^  {re.escape(name)}:\s*(#.*)?$", l)), None)
    if head is None:
        text = "".join(lines).rstrip("\n") + f"\n\n  {name}:\n{body}"
    else:
        end = _block(lines, head, 2)
        text = "".join(lines[:head + 1]) + body + "".join(lines[end:])
    _validate(servers_text=text, servers=path, tools=tools)
    _write(path, text)


def remove_source(name: str, *, path: Path = DEFAULT_SERVERS, tools: Path = DEFAULT_TOOLS, pins: Path = DEFAULT_PINS) -> None:
    """Remove a source none of whose tools is approved any more."""
    lines = _read(path).splitlines(keepends=True)
    head = next((i for i, l in enumerate(lines) if re.match(rf"^  {re.escape(name)}:\s*(#.*)?$", l)), None)
    if head is None:
        raise RegistryEditError(f"no source {name!r}")
    start = head - 1 if head > 0 and not lines[head - 1].strip() else head
    text = "".join(lines[:start]) + "".join(lines[_block(lines, head, 2):])
    _validate(servers_text=text, servers=path, tools=tools)
    _write(path, text)
    all_pins = load_pins(pins)
    all_pins.pop(name, None)
    save_pins(all_pins, pins)


def approve(server: str, group: str, chosen: dict[str, dict[str, Any]], listed: list[dict[str, Any]], *,
            path: Path = DEFAULT_TOOLS, servers: Path = DEFAULT_SERVERS, pins: Path = DEFAULT_PINS,
            snapshots: Path = SNAPSHOTS) -> dict[str, list[str]]:
    """Make ``chosen`` (tool -> {label, data}) the source's approved tools: add the new ones under ``group`` (made if
    missing), update the labels and data of the kept ones in place, remove the rest; then pin each as ``listed`` (the
    source's tool list from just now) shows it, and keep a snapshot. Returns what was added, updated and removed."""
    by_name = {t["name"]: t for t in listed}
    if missing := sorted(set(chosen) - set(by_name)):
        raise RegistryEditError(f"{server} does not offer {missing} (list its tools again)")
    for name, spec in chosen.items():
        if not spec.get("data"):
            raise RegistryEditError(f"{name}: say what kind of data its results carry")
    lines = _read(path).splitlines(keepends=True)
    current = _approved_lines(lines, server)

    from .definition import _load_tools, load_tools

    before = _load_tools(str(path), path.stat().st_mtime_ns).tools
    remote = {n: before[n].remote if n in before else n for n in current}
    taken = set(before) | (set(load_tools().tools) if path.resolve() == DEFAULT_TOOLS.resolve() else set())
    taken -= set(current)
    called: dict[str, str] = {r: n for n, r in remote.items() if r in chosen}
    for r in sorted(set(chosen) - set(called)):
        name, i = r, 1
        while name in taken or name in called.values():
            i += 1
            name = f"{server}_{r}" if i == 2 else f"{server}_{r}_{i - 1}"
        called[r] = name
    added = sorted(n for n in called.values() if n not in current)
    updated = sorted(n for n in called.values() if n in current)
    removed = sorted(set(current) - set(called.values()))
    server_name = {n: r for r, n in called.items()}

    def line(name: str) -> str:
        r = server_name[name]
        spec = chosen[r]
        data = list(spec["data"]) if isinstance(spec["data"], (list, tuple)) else [spec["data"]]
        entry = {'label': (spec.get('label') or r).strip(), 'data': data, **({'tool': r} if name != r else {})}
        return f"      {_key(name)}: {_flow(entry)}\n"

    def same(name: str) -> bool:
        r = server_name[name]
        spec, was = chosen[r], before.get(name)
        data = tuple(spec["data"]) if isinstance(spec["data"], (list, tuple)) else (spec["data"],)
        return was is not None and was.label == (spec.get("label") or r).strip() and tuple(was.data) == data and was.remote == r

    updated = [n for n in updated if not same(n)]
    for name, (start, end) in sorted(current.items(), key=lambda kv: -kv[1][0]):
        if name in server_name and same(name):
            continue
        lines[start:end] = [line(name)] if name in server_name else []
    if added:
        lines = _add_to_group(lines, server, group, [line(n) for n in added])
    text = _drop_empty_groups("".join(lines), server)
    _validate(tools_text=text, servers=servers, tools=path)
    _write(path, text)

    all_pins = load_pins(pins)
    all_pins[server] = {n: listed_fingerprint(by_name[n]) for n in chosen}
    save_pins(all_pins, pins)
    snapshots.mkdir(parents=True, exist_ok=True)
    (snapshots / f"{server}.json").write_text(json.dumps(
        {n: {"description": by_name[n].get("description", ""), "input_schema": by_name[n].get("input_schema", {}),
             **({"read_only": by_name[n]["read_only"]} if by_name[n].get("read_only") is not None else {})}
         for n in sorted(chosen)}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"added": added, "updated": updated, "removed": removed}


def snapshot(server: str, snapshots: Path = SNAPSHOTS) -> dict[str, dict[str, Any]]:
    """What each of a source's tools looked like when it was approved; empty if no snapshot was kept."""
    path = snapshots / f"{server}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _approved_lines(lines: list[str], server: str) -> dict[str, tuple[int, int]]:
    """Each tool of ``server`` in tools.yaml -> the lines it takes (start, end)."""
    out: dict[str, tuple[int, int]] = {}
    group_server, i = None, 0
    while i < len(lines):
        l = lines[i]
        if re.match(r"^  - ", l):
            group_server = None
            j = i
            while j < len(lines) and (j == i or (lines[j].startswith("    ") and not lines[j].startswith("  - "))):
                if m := re.match(r"^    server:\s*([^\s#]+)", lines[j]):
                    group_server = m.group(1)
                j += 1
        elif (m := re.match(r"^      ([^\s:#][^:]*):", l)):
            name = m.group(1).strip().strip('"')
            end = _block(lines, i, 6)
            tool_server = re.search(r"server:\s*([^\s,}#]+)", "".join(lines[i:end]))
            if (tool_server.group(1) if tool_server else group_server) == server:
                out[name] = (i, end)
            i = end
            continue
        i += 1
    return out


def _drop_empty_groups(text: str, server: str) -> str:
    """Remove the source's groups left with no tools (and the blank line after each)."""
    lines = text.splitlines(keepends=True)
    i = 0
    while i < len(lines):
        if re.match(r"^  - title:", lines[i]):
            end = _block(lines, i, 2)
            group = lines[i:end]
            mine = any(re.match(rf"^    server:\s*{re.escape(server)}\s*(#.*)?$", l) for l in group)
            if mine and not any(re.match(r"^      \S", l) for l in group):
                end += 1 if end < len(lines) and not lines[end].strip() else 0
                del lines[i:end]
                continue
        i += 1
    return "".join(lines)


def _add_to_group(lines: list[str], server: str, title: str, new: list[str]) -> list[str]:
    """Append tool lines to the group titled ``title`` for ``server``, or to a new group before ``suggested:``."""
    for i, l in enumerate(lines):
        if re.match(rf"^  - title:\s*{re.escape(title)}\s*$", l):
            end = _block(lines, i, 2)
            group = "".join(lines[i:end])
            if not re.search(rf"^    server:\s*{re.escape(server)}\s*$", group, re.M):
                raise RegistryEditError(f"the group {title!r} is not {server}'s; choose another title")
            tools_at = next((j for j in range(i, end) if re.match(r"^    tools:\s*$", lines[j])), None)
            if tools_at is None:
                return lines[:end] + ["    tools:\n", *new] + lines[end:]
            stop = _block(lines, tools_at, 4)
            return lines[:stop] + new + lines[stop:]
    group = [f"  - title: {_flow(title)}\n", f"    server: {server}\n", "    tools:\n", *new, "\n"]
    at = next((i for i, l in enumerate(lines) if re.match(r"^suggested:", l)), len(lines))
    while at > 0 and lines[at - 1].lstrip().startswith("#"):
        at -= 1
    if at > 0 and lines[at - 1].strip():
        group.insert(0, "\n")
    return lines[:at] + group + lines[at:]

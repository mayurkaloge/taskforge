from __future__ import annotations

import asyncio
import functools
import shutil
import hashlib
import json
import os
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx
import yaml

from .yamlfast import safe_load
from pydantic_ai import RunContext
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.toolsets import AbstractToolset, WrapperToolset
from pydantic_ai.toolsets.abstract import ToolsetTool

from . import mcp_compat
from .events import emit
from .addresses import GuardedSyncTransport, GuardedTransport, pinned
from .openapi import OpenApiToolset, base_address, load_spec
from .tool_policy import ToolNotAllowedError, allowlisted

DEFAULT_SERVERS = Path(__file__).resolve().parents[1] / "config" / "servers.yaml"
DEFAULT_PINS = Path(__file__).resolve().parents[1] / "config" / "tool_pins.json"
FIELDS = {"label", "url", "url_env", "path", "script", "command", "args", "openapi", "key_env", "key_header", "env", "timeout",
          "max_result_chars", "wrap", "data", "user", "health", "guarded"}
ROOT = Path(__file__).resolve().parents[2]


class ToolChangedError(ToolNotAllowedError):
    """The server describes this tool differently from when it was approved (or it was never pinned). Never retried."""

    def __init__(self, tool_name: str, server: str, reason: str):
        self.tool_name, self.server, self.reason = tool_name, server, reason
        PermissionError.__init__(self, f"Tool {tool_name!r} of server {server!r} is not usable: {reason}")


@dataclass(frozen=True)
class Server:
    name: str
    label: str = ""
    url: str | None = None
    url_env: str | None = None
    path: str = ""
    script: str | None = None
    key_env: str | None = None
    timeout: float = 60
    max_result_chars: int = 20_000
    wrap: type | None = None
    data: tuple[str, ...] = ()
    needs_env: tuple[str, ...] = ()
    command: str | None = None
    args: tuple[str, ...] = ()
    openapi: str | None = None
    key_header: str = "Authorization"
    home: str = ""
    pack: str | None = None
    user: bool = False
    health: str = ""
    guarded: bool = False

    @property
    def kind(self) -> str:
        return "openapi" if self.openapi else "mcp"

    @property
    def env(self) -> tuple[str, ...]:
        """The .env variables this server needs."""
        return tuple(v for v in (self.url_env, self.key_env, *self.needs_env) if v)

    def missing(self) -> list[str]:
        return [v for v in self.env if not os.environ.get(v, "").strip()]

    @property
    def configured(self) -> bool:
        return not self.missing()

    def address(self) -> str | None:
        if self.script:
            return self.script
        if self.command:
            return " ".join((self.command, *self.args))
        if self.url_env:
            base = os.environ.get(self.url_env, "").strip()
            return base.rstrip("/") + self.path if base else None
        return (self.url or "") + self.path or None

    @property
    def shown(self) -> str:
        """Where it is, safe to show: the .env variable's name, never its value."""
        where = self.script or (" ".join((self.command, *self.args)) if self.command else None)
        if where:
            return where
        address = f"${self.url_env}{self.path}" if self.url_env else f"{self.url}{self.path}" if self.url else ""
        return f"OpenAPI {self.openapi}" + (f" at {address}" if address else "") if self.openapi else address

    def key(self) -> str | None:
        return os.environ.get(self.key_env, "").strip() or None if self.key_env else None

    def headers(self) -> dict[str, str]:
        key = self.key()
        if not key:
            return {}
        return {self.key_header: f"Bearer {key}" if self.key_header.lower() == "authorization" else key}


def load_servers(path: str | Path = DEFAULT_SERVERS) -> dict[str, Server]:
    """The server registry file; for the default one, with the servers of every pack that is on (agents/runtime/packs.py).
    Raises DefinitionError naming the server and field on anything wrong, or a name listed twice."""
    path = Path(path)
    from .packs import pack_files

    files = [path, *pack_files("servers.yaml")] if path.resolve() == DEFAULT_SERVERS.resolve() else [path]
    return dict(_merged_servers(tuple((str(f.resolve()), f.stat().st_mtime_ns) for f in files if f.is_file())))


@functools.lru_cache(maxsize=8)
def _merged_servers(files: tuple[tuple[str, int], ...]) -> dict[str, Server]:
    from .packs import pack_of

    servers: dict[str, Server] = {}
    for name_, mtime in files:
        f = Path(name_)
        pack = pack_of(f)
        for name, server in _load_servers(name_, mtime).items():
            if name in servers:
                from .definition import DefinitionError

                raise DefinitionError(f"{f.name}: source {name!r} is listed twice ({servers[name].home} and {f})")
            servers[name] = replace(server, pack=pack.name if pack else None)
    return servers


@functools.lru_cache(maxsize=8)
def _load_servers(path: str, _mtime: int) -> dict[str, Server]:
    from .definition import DefinitionError, resolve

    where = Path(path).name
    try:
        raw = safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as e:
        raise DefinitionError(f"{where}: {e}") from e
    servers = {}
    for name, entry in (raw.get("servers") or {}).items():
        entry = dict(entry or {})
        if unknown := set(entry) - FIELDS:
            raise DefinitionError(f"{where}: {name}: unknown fields {sorted(unknown)}")
        if entry.get("openapi"):
            if sum(bool(entry.get(k)) for k in ("url", "url_env")) > 1 or entry.get("script") or entry.get("command"):
                raise DefinitionError(f"{where}: {name}: an openapi source takes at most one of url, url_env (the address to "
                                      "call; default: the one its description names), and no script or command")
        elif sum(bool(entry.get(k)) for k in ("url", "url_env", "script", "command")) != 1:
            raise DefinitionError(f"{where}: {name}: give exactly one of url, url_env, script, command (or openapi)")
        if entry.get("user") and not (entry.get("script") or entry.get("command")):
            raise DefinitionError(f"{where}: {name}: user: true is for a server started here (script or command), which is "
                                  "told who the run is for when it starts; a server at an address could not tell that from a "
                                  "claim anyone can make")
        wrap = None
        if entry.get("wrap"):
            wrap = resolve(entry["wrap"], field=f"{where}: {name}.wrap")
            if not (isinstance(wrap, type) and issubclass(wrap, WrapperToolset)):
                raise DefinitionError(f"{where}: {name}.wrap: {entry['wrap']!r} is not a WrapperToolset")
        servers[name] = Server(name, entry.get("label") or name, entry.get("url"), entry.get("url_env"), entry.get("path") or "",
                               entry.get("script"), entry.get("key_env"), float(entry.get("timeout", 60)),
                               int(entry.get("max_result_chars", 20_000)), wrap, tuple(entry.get("data") or ()),
                               tuple(entry.get("env") or ()), entry.get("command"), tuple(str(a) for a in entry.get("args") or ()),
                               entry.get("openapi"), entry.get("key_header") or "Authorization", path, user=bool(entry.get("user")),
                               health=str(entry.get("health") or ""), guarded=bool(entry.get("guarded")))
    return servers


def _normalise(text: str) -> str:
    return " ".join(text.split())


def fingerprint(description: str | None, schema: dict[str, Any] | None) -> str:
    """What a tool is, as the model would see it: its description and input schema. Whitespace within the description
    does not count: a docstring's indent differs across Python versions, and the words are what was approved."""
    text = json.dumps({"description": _normalise(description or ""), "input": schema or {}}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _legacy_fingerprint(description: str | None, schema: dict[str, Any] | None) -> str:
    """The fingerprint as pins made before descriptions were whitespace-normalised hold it (baseline: `.strip()` only)."""
    text = json.dumps({"description": (description or "").strip(), "input": schema or {}}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def pin_matches(pin: str, description: str | None, schema: dict[str, Any] | None,
                approved: dict[str, Any] | None = None) -> bool:
    """Whether a tool still matches its pin: the pin's hash of the description as listed today (whitespace within it
    does not count since normalisation, and matched exactly before it), or, for pins made before descriptions were
    whitespace-normalised, the approved words and schema from ``approved`` — the tool's snapshot, which keeps the
    description as it was approved, whatever indent this Python's docstrings carry. The snapshot is only needed for
    pins made on another Python's docstring indent; a pin matches outright when this Python lists the approved text."""
    if fingerprint(description, schema) == pin or _legacy_fingerprint(description, schema) == pin:
        return True
    if not approved:
        return False
    approved_schema = approved.get("input_schema", approved.get("inputSchema")) or {}
    approved_description = approved.get("description") or ""
    return (_legacy_fingerprint(approved_description, approved_schema) == pin
            and _normalise(description or "") == _normalise(approved_description) and (schema or {}) == approved_schema)


def listed_fingerprint(tool: Any) -> str:
    """The fingerprint of a tool as an MCP server lists it (an SDK Tool object, or a dict from a saved list)."""
    if isinstance(tool, dict):
        return fingerprint(tool.get("description"), tool.get("input_schema", tool.get("inputSchema")))
    return fingerprint(tool.description, getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None))


def load_pins(path: str | Path = DEFAULT_PINS) -> dict[str, dict[str, str]]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def save_pins(pins: dict[str, dict[str, str]], path: str | Path = DEFAULT_PINS) -> None:
    ordered = {s: dict(sorted(t.items())) for s, t in sorted(pins.items()) if t}
    Path(path).write_text(json.dumps(ordered, indent=2) + "\n", encoding="utf-8")


@dataclass
class PinnedToolset(WrapperToolset[Any]):
    """Shows the model only the tools whose description and schema still match their pins; refuses calls to others."""

    server: str = ""
    pins: dict[str, str] = field(default_factory=dict)
    approved: dict[str, dict[str, Any]] = field(default_factory=dict)
    _reported: set[str] = field(default_factory=set, repr=False)

    def _problem(self, name: str, tool: ToolsetTool[Any]) -> str | None:
        pin = self.pins.get(name)
        if pin is None:
            return "not pinned: approve it with `python -m agents servers --pin`"
        if not pin_matches(pin, tool.tool_def.description, tool.tool_def.parameters_json_schema, self.approved.get(name)):
            return "the server describes it differently than when it was approved; review it and pin it again"
        return None

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        tools = await super().get_tools(ctx)
        usable = {}
        for name, tool in tools.items():
            problem = self._problem(name, tool)
            if problem is None:
                usable[name] = tool
            elif name not in self._reported:
                self._reported.add(name)
                emit("tool_blocked", tool=name, server=self.server, reason=problem)
        return usable

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]) -> Any:
        if problem := self._problem(name, tool):
            raise ToolChangedError(name, self.server, problem)
        return await super().call_tool(name, tool_args, ctx, tool)


@dataclass
class ResultLimitToolset(WrapperToolset[Any]):
    """Cuts a result longer than ``max_chars`` (as text) and says so, so one large answer can't use up a run's budget."""

    max_chars: int = 20_000

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]) -> Any:
        return cut(await super().call_tool(name, tool_args, ctx, tool), self.max_chars)


def cut(result: Any, max_chars: int) -> Any:
    text = result if isinstance(result, str) else json.dumps(result, default=str, ensure_ascii=False)
    if len(text) <= max_chars:
        return result
    return (text[:max_chars] + f"\n[cut: the result has {len(text)} characters and only the first {max_chars} are shown. "
            "Ask for less, for example with a narrower search.]")


def _mcp(server: Server, client: Any = None, read_timeout: float | None = None, user: Mapping[str, Any] | None = None) -> MCPToolset:
    """``client`` replaces the address (an in-process server, for tests). ``user``: who the run is for, told to a
    server with ``user: true``."""
    target = client if client is not None else server.address()
    told = identity_env(user) if server.user and user else {}
    if client is None and server.script:
        target = Path(server.script) if Path(server.script).is_absolute() else ROOT / server.script
        if told:
            from fastmcp.client.transports import PythonStdioTransport

            target = PythonStdioTransport(target, env={**_child_env(server), **told}, cwd=str(ROOT), python_cmd=sys.executable)
    elif client is None and server.command:
        from fastmcp.client.transports import StdioTransport

        target = StdioTransport(command=shutil.which(server.command) or server.command, args=list(server.args),
                                env={**_child_env(server), **told}, cwd=str(ROOT))
    if target is None:
        raise RuntimeError(f"server {server.name}: set {server.missing()} in .env")
    http = isinstance(target, str) and target.startswith(("http://", "https://"))
    pin: dict[str, str] = {}
    if http and server.guarded and client is None:
        target, pin, sni = pinned(target)
        if sni:
            target, pin = server.address(), {}
    return MCPToolset(target, id=server.name, headers={**server.headers(), **pin} if http else None, init_timeout=60 if server.command else 20,
                      read_timeout=read_timeout or server.timeout, tool_error_behavior="failed")


def _child_env(server: Server) -> dict[str, str]:
    """What a server started as a command sees: what it needs to start (the system's path and the like) and the .env
    variables it names; never the rest of our environment, which holds other sources' keys."""
    passed = ("PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "HOME", "USERPROFILE",
              "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "NODE_PATH", "LANG")
    names = (*passed, *server.needs_env, *((server.key_env,) if server.key_env else ()))
    return {n: os.environ[n] for n in names if n in os.environ}


def identity_env(user: Mapping[str, Any]) -> dict[str, str]:
    """Who a run is for, as a server started for it is told: AGENT_USER_ID and AGENT_USER_NAME, and AGENT_USER_GROUPS
    (comma separated) when their groups are known. A server that applies its own permissions acts for that person
    (the knowledge server puts them in the token it sends), instead of for the platform's own identity."""
    env = {"AGENT_USER_ID": str(user.get("id") or ""), "AGENT_USER_NAME": str(user.get("name") or "")}
    if user.get("groups") is not None:
        env["AGENT_USER_GROUPS"] = ",".join(str(g) for g in user["groups"])
    return env if env["AGENT_USER_ID"] else {}


def _openapi(server: Server, client: Any = None) -> OpenApiToolset:
    """``client`` replaces the API (a ready OpenApiToolset, for tests)."""
    if isinstance(client, OpenApiToolset):
        return client
    guard = server.guarded or None
    spec = load_spec(str(server.openapi), base=ROOT, transport=GuardedSyncTransport() if guard else None)
    base = server.address() or base_address(spec, str(server.openapi))
    if not base:
        raise RuntimeError(f"source {server.name}: its description names no address; set url or url_env")
    return OpenApiToolset(spec, base, server.headers(), name=server.name, timeout=server.timeout,
                          transport=GuardedTransport() if guard else None)


def source_toolset(server: Server, client: Any = None, user: Mapping[str, Any] | None = None) -> AbstractToolset[Any]:
    """Every tool the source offers, unfiltered: an MCP server's, or an API's operations."""
    return _openapi(server, client) if server.kind == "openapi" else _mcp(server, client, user=user)


def _hint(notes: Any, name: str, old_name: str) -> bool | None:
    """An annotation hint under its current name, or the older one (asked only when the current one is missing)."""
    if notes is None:
        return None
    return getattr(notes, name) if hasattr(type(notes), name) or name in getattr(notes, "model_fields", {}) else getattr(notes, old_name, None)


async def list_source_tools(server: Server, client: Any = None, timeout: float = 20) -> list[dict[str, Any]]:
    """What the source offers: name, description, input schema, and whether a tool only reads (when it says)."""
    if server.kind == "openapi":
        return await asyncio.to_thread(lambda: _openapi(server, client).listed())
    tools = await _mcp(server, client, read_timeout=timeout).list_tools()
    out = []
    for t in tools:
        notes = getattr(t, "annotations", None)
        read_only = _hint(notes, "read_only_hint", "readOnlyHint")
        destructive = _hint(notes, "destructive_hint", "destructiveHint")
        out.append({"name": t.name, "description": t.description or "",
                    "input_schema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {},
                    "read_only": read_only, **({"destructive": destructive} if destructive is not None else {})})
    return out


def server_toolset(server: Server, allowed: Iterable[str], pins: dict[str, str], *, client: Any = None,
                   user: Mapping[str, Any] | None = None, renamed: Mapping[str, str] | None = None,
                   approved: Mapping[str, dict[str, Any]] | None = None) -> AbstractToolset[Any]:
    """One server's tools for a run: only the allowed ones, only while they match their pins, results size-limited.
    ``allowed`` and ``pins`` use the server's own names. ``user``: who the run is for (id, name, groups), told to a
    server with ``user: true``. ``renamed``: approved name -> the server's name, for tools approved under another.
    ``approved``: tool name -> its snapshot (the description as approved, for pins made before descriptions were
    whitespace-normalised); loaded from the server's snapshot when left out."""
    if approved is None and pins:
        from .registry_edit import snapshot

        approved = snapshot(server.name)
    toolset: AbstractToolset[Any] = PinnedToolset(wrapped=allowlisted(source_toolset(server, client, user), allowed), server=server.name,
                                                  pins=dict(pins), approved=dict(approved or {}))
    if server.wrap is not None:
        toolset = server.wrap(wrapped=toolset)
    toolset = ResultLimitToolset(wrapped=toolset, max_chars=server.max_result_chars)
    if renamed := {k: v for k, v in (renamed or {}).items() if k != v}:
        from pydantic_ai.toolsets import RenamedToolset

        toolset = RenamedToolset(wrapped=toolset, name_map=renamed)
    return toolset


@dataclass
class ServerCheck:
    server: str
    ok: bool
    detail: str
    listed: list[dict[str, Any]] = field(default_factory=list)


async def check_server(server: Server, needed: Iterable[str], pins: dict[str, str], *, client: Any = None,
                       timeout: float = 20, approved: Mapping[str, dict[str, Any]] | None = None) -> ServerCheck:
    """The free availability check: connect, list the tools, and compare the needed ones with their pins. ``approved``:
    tool name -> its snapshot (see server_toolset); loaded from the server's snapshot when left out."""
    if client is None and not server.configured:
        return ServerCheck(server.name, False, f"not configured: set {server.missing()} in .env")
    try:
        listed = await asyncio.wait_for(list_source_tools(server, client, timeout), timeout + (40 if server.command else 0))
    except (asyncio.TimeoutError, TimeoutError):
        return ServerCheck(server.name, False, f"no answer within {timeout:.0f} s")
    except Exception as e:
        root = _root(e)
        return ServerCheck(server.name, False, f"cannot connect: {type(root).__name__}: {root}"[:300])
    if server.kind == "openapi":
        try:
            why = await reach_api(_openapi(server, client), server.health, timeout)
        except Exception as e:
            why = f"{type(e).__name__}: {e}"[:300]
        if why:
            return ServerCheck(server.name, False, f"{len(listed)} tools described, but {why}", listed)
    by_name = {t["name"]: t for t in listed}
    needed = sorted(set(needed))
    missing = [n for n in needed if n not in by_name]
    unpinned = [n for n in needed if n in by_name and n not in pins]
    if approved is None and pins:
        from .registry_edit import snapshot

        approved = snapshot(server.name)
    changed = [n for n in needed if n in by_name and n in pins
               and not pin_matches(pins[n], by_name[n].get("description"), by_name[n].get("input_schema"), (approved or {}).get(n))]
    problems = [f"{label}: {names}" for label, names in (("missing", missing), ("not pinned", unpinned), ("changed", changed)) if names]
    detail = f"{len(listed)} tools listed; " + ("; ".join(problems) if problems else f"the {len(needed)} needed tools match their pins")
    return ServerCheck(server.name, not problems, detail, listed)


async def reach_api(api: OpenApiToolset, health: str = "", timeout: float = 20) -> str | None:
    """Whether an API answers at its address, with its key: None, or why not. Asks ``health`` (a path, e.g. /healthz),
    or else the base address itself, where any answer but a refused key or a server error means it is there."""
    url = api.base_url.rstrip("/") + (health if health.startswith("/") else f"/{health}")
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=api.transport) as client:
            r = await client.get(url, headers=api.headers)
    except httpx.HTTPError as e:
        return f"the application does not answer at its address ({type(e).__name__})"
    if r.status_code in (401, 403):
        return f"the application refused the key (HTTP {r.status_code})"
    if r.status_code >= 500 or (health and r.status_code >= 400):
        return f"the application answered HTTP {r.status_code} at {health or 'its address'}"
    return None


def _root(e: BaseException) -> BaseException:
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return e


mcp_compat.install()

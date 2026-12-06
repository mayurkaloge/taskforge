from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import html
import inspect
import itertools
import json
import logging
import os
import re
import secrets as pysecrets
import shutil
import socket
import sys
import tempfile
import threading
import time
from urllib.parse import quote
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import yaml
from pydantic import ValidationError
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route
from starlette.concurrency import run_in_threadpool

from agents.runtime import addresses as address_rules
from agents.__main__ import (
    ROOT, RUNS, build_model, build_toolsets, check_model, missing_env, check_servers, paid_tools, parse_tools, run_summary, save_tool_list, saved_tool_list, tool_budget,
)
from agents.runtime import (
    AgentRequest, DefinitionError, OutputType, RunResult, check_server, definition_files, discover, listen, load_agent, load_definition,
    load_data_policy, load_pins, load_servers, load_tools, reachable_data, redact, run_agent, server_toolset, total_cost,
)
from agents.runtime.definition import default_domain, domain_preamble, find_definition
from agents.ui import export
from agents.runtime.evidence import GENESIS, ChainRecord, SubRun, capture_payload, messages_json, redact_payload, to_json_line, tool_results_json
from agents.runtime.packs import enabled_packs, pack_of
from agents.runtime.yamlfast import safe_load
from agents.runtime.local import provided
from agents.runtime import tracing
from agents.runtime.durable import in_workflow_code
from agents.ui import durable
from agents.runtime.servers import listed_fingerprint
from agents.models import DEFAULT, DEFAULT_MODEL, correlation_headers, listed_models, load_gateways, model_folder, model_settings
from agents.state import FINISHED, Store
from agents.metrics import agent_metrics, signals
from agents.runtime.logs import run_context

log = logging.getLogger("agents.runs")
from agents.ui import prometheus, review
from agents.ui.users import SESSION_COOKIE, SIGNIN_COOKIE, TOKEN_PREFIX, TOKEN_ROLES, Auth, SignInError, User, from_claims, new_token, token_hash, token_user

STATIC = Path(__file__).resolve().parent / "static"
BRAND_FILE = ROOT / "agents" / "config" / "brand.yaml"


def load_brand(path: Path | None = None) -> dict[str, str]:
    """The deployment's brand (agents/config/brand.yaml), with neutral defaults when the file or a field is missing."""
    path = Path(path or BRAND_FILE)
    try:
        raw = (safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None) or {}
    except Exception:
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    brand = {"short": "", "product": "Agent Studio", "organisation": "", "mark": "", "logo": ""}
    brand.update({k: str(v).strip() for k, v in raw.items() if k in brand and v is not None})
    brand["folder"] = str(path.parent / "brand")
    return brand
UPLOADS = RUNS / "ui_uploads"
NAME = re.compile(r"^[a-z][a-z0-9-]{1,48}$")
RUN_ID = re.compile(r"^[a-z][a-z0-9-]{1,48}/ui-[A-Za-z0-9._-]{1,80}$")
UPLOAD_ID = re.compile(r"^[a-f0-9]{16}$")
UPLOAD_TYPES = ("xlsx", "csv", "txt", "md", "json", "pdf", "docx")
JOB_ID = re.compile(r"^j-[a-f0-9]{8}$")
MODELS = [DEFAULT, "test"]
MAX_UPLOAD = 20 * 1024 * 1024


class _Literal(str):
    pass


yaml.add_representer(_Literal, lambda dumper, s: dumper.represent_scalar("tag:yaml.org,2002:str", s, style="|"), Dumper=yaml.SafeDumper)


def _first_line(doc: str | None) -> str:
    return doc.strip().splitlines()[0] if doc and doc.strip() else ""


def _kind(d, check) -> str:
    """Where a chosen check comes from: the output type, an allowed tool, or the agent's own result schema."""
    if d.output_type and check in d.output_type.optional:
        return "output"
    tools = load_tools().tools
    return next((f"tool:{t}" for t in d.spec.tool_allowlist if t in tools and check in tools[t].checks), "own")


class Run:
    """One run's events, kept in memory while it runs and written to disk as it goes."""

    def __init__(self, run_id: str, folder: Path, redactor):
        self.id, self.folder, self.redactor = run_id, folder, redactor
        self.events: list[str] = []
        self.done = False
        self.state = "queued"
        self.reserved = 0.0
        self.outcome: dict[str, Any] = {"status": "interrupted"}
        self.trace = ""
        self.headers: dict[str, str] = {}
        self.callback: dict[str, Any] | None = None
        self.parked = False
        self.handed_on = False
        self.span: Any = None
        self.version = ""
        self.records: tuple[list, list] | None = None
        self.evidence: list[dict[str, Any]] | None = None
        self._wake = asyncio.Event()
        self._file: Any = None

    def push(self, event: dict[str, Any]) -> None:
        line = self.redactor(json.dumps(event, default=str))
        self.events.append(line)
        if self._file is None or self._file.closed:
            self._file = (self.folder / "events.jsonl").open("a", encoding="utf-8")
        self._file.write(line + "\n")
        self._file.flush()
        self._wake.set()

    def finish(self) -> None:
        self.done = True
        if self._file is not None:
            self._file.close()
        self._wake.set()

    async def follow(self):
        i = 0
        while True:
            while i < len(self.events):
                yield self.events[i]
                i += 1
            if self.done:
                return
            self._wake.clear()
            await self._wake.wait()


class Parts:
    """The parts of a job one run built, read from its events: each call of a tool that has a ``part`` in the
    registry, ended by the run_end or run_failed of the run inside it, or by the call failing before one started."""

    def __init__(self):
        self.tools = {n: t for n, t in load_tools().tools.items() if t.part}
        self.open: dict[int, dict[str, Any]] = {}
        self.done: list[dict[str, Any]] = []
        self.other_failures = 0

    def see(self, e: dict[str, Any]) -> None:
        kind = e.get("type")
        if kind == "tool_call" and e.get("tool") in self.tools:
            tool = self.tools[e["tool"]]
            key = str((e.get("args") or {}).get(tool.part) or "").strip() or "(unnamed)"
            self.open[e["id"]] = {"tool": tool.name, "name": tool.part_name, "key": key, "args": e.get("args")}
        elif kind in ("run_end", "run_failed") and e.get("depth", 0) > 1:
            call = self.open.pop(e.get("in_call"), None)
            if call is None:
                self.other_failures += kind == "run_failed"
                return
            status = "failed" if kind == "run_failed" else "declined" if e.get("declined") else "ok"
            self.done.append({**call, "status": status, "output": e.get("output"), "error": e.get("error"), "cost": e.get("cost")})
        elif kind == "tool_result" and e.get("id") in self.open:
            call = self.open.pop(e["id"])
            if not e.get("ok"):
                self.done.append({**call, "status": "failed", "output": None, "error": e.get("preview"), "cost": 0.0})

    @property
    def incomplete(self) -> bool:
        """A part's last attempt in this run failed, or a run inside a tool failed: the result is not the whole job."""
        last = {p["key"]: p["status"] for p in self.done}
        return self.other_failures > 0 or any(s != "ok" for s in last.values())


def _shown_path(path: Path) -> str:
    """A file's path from the project root, as people find it."""
    try:
        return path.resolve().relative_to(RUNS.parent).as_posix()
    except ValueError:
        return path.name


class Studio:
    def __init__(self, tools: str, folder: Path | None = None, secrets: list[str] | None = None, skip_preflight: bool = False,
                 max_parallel: int = 3, daily_budget: float = 5.0, db: str | None = None, auth: Auth | None = None):
        import agents.runtime.definition as definition_module

        self.tools, self.folder, self.skip_preflight = tools, Path(folder if folder is not None else definition_module.DEFAULT_FOLDER), skip_preflight
        self.auth = auth or Auth()
        self._seen: set[str] = set()
        self.live, self.settings = parse_tools(tools)
        self.secrets = secrets or []
        RUNS.mkdir(parents=True, exist_ok=True)
        self.store = Store(db or f"sqlite:///{(RUNS / 'studio.db').as_posix()}")
        self.instance = f"{socket.gethostname()}-{os.getpid()}-{pysecrets.token_hex(3)}"
        self.store.import_folders(RUNS, self.tool_origin())
        self.store.backfill_tool_calls(RUNS, self.tool_origin())
        self.store.backfill_checks(RUNS)
        self.max_parallel, self.daily_budget = max(1, max_parallel), daily_budget
        from agents.evals import DEFAULT_CASES, REPORTS
        from agents.runtime.skills import DEFAULT_SKILLS

        self.cases_dir, self.reports_dir, self.skills_dir = DEFAULT_CASES, REPORTS, DEFAULT_SKILLS
        self.evals: dict[str, dict[str, Any]] = {}
        self.slots = asyncio.Semaphore(self.max_parallel)
        self.runs: dict[str, Run] = {}
        self.forget_after = 120.0
        self.tasks: set[asyncio.Task] = set()
        self._booking = threading.Lock()
        self._held: dict[int, float] = {}
        self._tickets = itertools.count()
        self.started = time.time()
        self.scheduling = True
        self.webhook_transport: httpx.AsyncBaseTransport | None = None
        self._signalled: dict[tuple[str, str | None], dict[str, Any]] = {}
        tracing.configure()

    def redact(self, text: str) -> str:
        return redact(text, self.secrets)

    def saw(self, user: User, again: bool = False) -> None:
        """Record a person in the store (once per Studio start, or ``again`` at a sign-in)."""
        if again or user.id not in self._seen:
            self.store.seen(user.id, user.name, user.role, user.email, list(user.packs), list(user.permissions))
            self._seen.add(user.id)

    async def record(self, user: User, action: str, request: Request) -> None:
        """Log a change someone made: what they did, to what, and the few settings that say how."""
        body: Any = {}
        if request.method == "POST" and "json" in request.headers.get("content-type", ""):
            try:
                body = await request.json()
            except ValueError:
                body = {}
        body = body if isinstance(body, dict) else {}
        p = request.path_params
        target = getattr(request.state, "target", None) or (p.get("name") or (f"{p['agent']}/{p['folder']}" if "folder" in p else None)
                  or (f"{p['job']} part {p['part']}" if "part" in p else None) or (body.get("run") if "job" in p else None)
                  or body.get("name") or body.get("agent"))
        detail = {k: sorted(v) if isinstance(v, dict) else v for k, v in body.items()
                  if k in ("model", "group", "tools", "accepted", "overwrite", "max_cost", "key", "decision", "ready", "pack", "role") and v not in (None, "", [], {})}
        if body.get("name") and str(body["name"]) != str(target):
            detail["name"] = str(body["name"])[:80]
        self.store.log(user.id, user.name, action, str(target)[:200] if target else None, json.loads(self.redact(json.dumps(detail))) or None)

    def caller(self, token: str) -> User | None:
        """Who a bearer token stands for: a user ``token:<id>`` with the token's role; None for an unknown or revoked one."""
        token = token.strip()
        if not token.startswith(TOKEN_PREFIX):
            return None
        record = self.store.token_by_hash(token_hash(token))
        return token_user(record) if record else None

    def create_token(self, name: str, role: str, user: User | None = None) -> dict[str, Any]:
        """A new token for ``name`` (what it is for) with ``role``; its value is in the answer, this once."""
        name = str(name or "").strip()
        if not 1 <= len(name) <= 120:
            raise ValueError("name the token for what it is for, in up to 120 characters")
        if role not in TOKEN_ROLES:
            raise ValueError(f"a token's role is one of {list(TOKEN_ROLES)}")
        token, hash_ = new_token()
        token_id = self.store.add_token(name, role, hash_, by=user.id if user else None)
        return {"id": token_id, "name": name, "role": role, "token": token}

    def tokens(self) -> list[dict[str, Any]]:
        names = self.store.names()
        return [{**t, "created_by": names.get(t.get("created_by") or "", t.get("created_by")), "revoked": t.get("revoked_at") is not None}
                for t in self.store.tokens()]

    def log_error(self, where: str, error: str, refused: bool = False) -> None:
        """Kept in the store, redacted, so the Debug page's list survives a restart. ``refused``: bad input turned
        away (400), not a fault of the Studio."""
        self.store.add_error(where, self.redact(error)[:1500], refused)

    @property
    def errors(self) -> list[dict[str, Any]]:
        """The latest errors, newest first."""
        return self.store.errors(50)

    @property
    def offline(self) -> str:
        """The --tools of this Studio without live: our tools and the packs', with their settings; no source contacted."""
        return ",".join(f"{k}:{v}" for k, v in self.settings.items())

    def _local_toolsets(self, files: dict[str, Path] | None = None) -> list:
        """Our tools and the packs' (with the settings the Studio was started with); no source is contacted."""
        if files:
            return build_toolsets(frozenset(), self.offline, files, None)
        if not hasattr(self, "_toolsets_cache"):
            self._toolsets_cache = build_toolsets(frozenset(), self.offline, {}, None)
        return self._toolsets_cache

    def tool_origin(self) -> dict[str, tuple[str | None, str | None]]:
        """Each server tool in the registry -> (its server, its pin), as recorded with every call."""
        pins = load_pins()
        return {n: (t.server, pins.get(t.server, {}).get(t.remote)) for n, t in load_tools().tools.items() if t.server}

    def servers(self) -> list[dict[str, Any]]:
        """Each MCP server: configured or not, its approved tools and whether each is pinned, and its last check."""
        pins, registry = load_pins(), load_tools()
        out = []
        for name, server in load_servers().items():
            listed, checked = saved_tool_list(name)
            approved = sorted((n, t.remote) for n, t in registry.tools.items() if t.server == name)
            out.append({"name": name, "label": server.label, "configured": server.configured, "missing": server.missing(),
                        "address": server.shown, "built_in": self.built_in(server),
                        "tools": [{"name": n, "pinned": r in pins.get(name, {})} for n, r in approved],
                        "listed": len(listed), "checked": checked, "result": getattr(self, "_checks", {}).get(name)})
        return out

    async def check_servers(self) -> list[dict[str, Any]]:
        """The free check of every configured server: connect, list tools, compare the approved ones with their pins."""
        pins, registry = load_pins(), load_tools()
        self._checks = getattr(self, "_checks", {})
        for name, server in load_servers().items():
            approved = [t.remote for t in registry.tools.values() if t.server == name]
            result = await check_server(server, approved, pins.get(name, {}))
            save_tool_list(result)
            self._checks[name] = {"ok": result.ok, "detail": self.redact(result.detail), "t": time.time()}
        return self.servers()

    def tool_groups(self) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
        registry, servers, pins = load_tools(), load_servers(), load_pins()
        local = {n: (ts, t) for ts in self._local_toolsets() for n, t in provided(ts).items()}
        described = {s: {t.get("name"): t.get("description") or "" for t in saved_tool_list(s)[0]} for s in servers}
        groups = []
        for g in registry.groups:
            tools = []
            for name in g.tools:
                info, label = registry.tools[name], registry.tools[name].label
                params: dict[str, Any] = {}
                server = servers.get(info.server) if info.server else None
                if name in local:
                    toolset, tool = local[name]
                    source, description = "ours", tool.description or ""
                    unavailable = getattr(toolset, "unavailable", None)
                    available = unavailable is None
                    params = {p.name: [] if "list" in str(p.annotation) else "" for p in inspect.signature(tool.function).parameters.values()
                              if p.default is inspect.Parameter.empty}
                else:
                    pinned = info.remote in pins.get(info.server or "", {})
                    source, description = info.server or "ours", described.get(info.server, {}).get(info.remote, "")
                    available = bool(server and self.live and server.configured and pinned)
                    unavailable = None if available else (
                        f"not pinned: run python -m agents servers --pin {info.server}" if server and not pinned else
                        f"needs the {server.label} connection" if server else "not found in our code")
                tools.append({"name": name, "label": label, "source": source, "available": available, "unavailable": unavailable,
                              "server": info.server, "server_label": server.label if server else None, "params": params,
                              "description": " ".join(description.split())[:800], "paid": info.paid, "runs": info.runs,
                              "checks": [c.name for c in info.checks],
                              "data": sorted(reachable_data(registry, [name], self.folder)), "data_derived": info.runs is not None})
            groups.append({"title": g.title, "note": g.note, "pack": g.pack, "paid": any(t["paid"] for t in tools), "tools": tools})
        available = {t["name"] for g in groups for t in g["tools"] if t.get("available")}
        return groups, {k: [n for n in v if n in available] for k, v in registry.suggested.items()}

    def parts(self) -> dict[str, Any]:
        from agents.outputs import output_modules

        types = []
        for pack, module in output_modules():
            for path, t in discover(module, OutputType):
                types.append({"name": t.name, "path": path, "description": t.description, "pack": pack,
                              "builtin": [{"name": v.__name__, "description": (v.__doc__ or "").strip().splitlines()[0] if v.__doc__ else ""}
                                          for v in t.builtin],
                              "optional": [{"name": p.name, "description": p.description, "default_on": p.default_on, "needs": list(p.needs)}
                                           for p in t.optional],
                              "tool_checks": [{"name": c.name, "description": c.description, "default_on": c.default_on, "tool": tool.name,
                                               "needs": list(c.needs)}
                                              for tool in load_tools().tools.values() for c in tool.checks if c.fits(t.model)]})
        groups, suggested = self.tool_groups()
        policy = load_data_policy()
        listed, problems = listed_models()
        return {"data_policy": {"enforce": policy.enforce, "enforce_env": bool(os.environ.get("DATA_POLICY_ENFORCE", "").strip()),
                                "classes": policy.classes,
                                "providers": {n: {"receives": [k for k in policy.classes if k in kinds], "note": policy.notes.get(n, "")}
                                              for n, kinds in policy.providers.items()}},"types": types, "tool_groups": groups, "suggested": suggested, "models": [DEFAULT, *listed, "test"], "default_model": DEFAULT_MODEL,
                "models_problems": problems, "domain": domain_preamble(),
                "packs": self.packs(), "settings": self.settings, "live": self.live, "skills": self.skills(),
                "servers": {n: s.label for n, s in load_servers().items()}}

    @staticmethod
    def packs() -> list[dict[str, Any]]:
        return [{"name": p.name, "label": p.label, "description": p.description, "version": p.version, "requires": list(p.requires),
                 "settings": p.settings} for p in enabled_packs()]

    @staticmethod
    def skills() -> list[dict[str, Any]]:
        """Every skill an assistant could be given (the deployment's own and every pack's that is on)."""
        from agents.runtime.skills import available_skills

        return [{"name": s.name, "ref": s.ref, "description": s.description, "version": s.version, "pack": s.pack}
                for s in available_skills(None)]

    def origins(self) -> dict[str, dict[str, Any]]:
        """For the deployment's own assistants, from the activity log: who made each (its first save or copy), what it
        copies, and whether an admin made it ready for everyone."""
        out: dict[str, dict[str, Any]] = {}
        for a in reversed(self.store.actions(limit=5000, kinds=("save_assistant", "duplicate_assistant", "share_agent"))):
            detail = a.get("detail") or {}
            if a["action"] == "save_assistant" and a.get("target"):
                out.setdefault(a["target"], {}).setdefault("by", a.get("user_name"))
            elif a["action"] == "duplicate_assistant" and detail.get("name"):
                made = out.setdefault(detail["name"], {})
                made.setdefault("by", a.get("user_name"))
                made.setdefault("copy_of", a.get("target"))
            elif a["action"] == "share_agent" and a.get("target"):
                out.setdefault(a["target"], {})["ready"] = bool(detail.get("ready"))
        return out

    def for_everyone(self, d, origins: dict[str, dict[str, Any]] | None = None) -> bool:
        """Shown to people who only use agents: a pack's, one that passed its test cases, or one an admin made ready."""
        if d.pack is not None or self.trust(d)["status"] == "certified":
            return True
        return bool(((self.origins() if origins is None else origins).get(d.spec.name) or {}).get("ready"))

    def _proposed_policy(self, form: dict[str, Any]):
        """The data policy a form proposes: the current one with the providers' lists and the switch it gives."""
        from dataclasses import replace as _replace

        current = load_data_policy()
        if not isinstance(form, dict) or not isinstance(form.get("providers", {}), dict):
            raise ValueError("providers is {provider: {receives: [kinds], note}}")
        receives = {}
        for name, entry in (form.get("providers") or {}).items():
            if name not in current.providers:
                raise ValueError(f"no provider {name!r} in the policy; a new provider is added in data_policy.yaml")
            kinds = (entry or {}).get("receives") if isinstance(entry, dict) else None
            if not isinstance(kinds, list) or not all(isinstance(k, str) for k in kinds):
                raise ValueError(f"{name}: receives is a list of kinds of data")
            if bad := sorted(set(kinds) - set(current.classes)):
                raise ValueError(f"{name}: {bad} are not kinds of data (known: {sorted(current.classes)})")
            receives[name] = kinds
        enforce = form.get("enforce", current.enforce)
        if not isinstance(enforce, bool):
            raise ValueError("enforce is true or false")
        env = os.environ.get("DATA_POLICY_ENFORCE", "").strip().lower()
        effective = enforce if not env else env in ("1", "true", "yes", "on")
        providers = {**current.providers, **{n: frozenset(k) for n, k in receives.items()}}
        return current, _replace(current, providers=providers, enforce=effective), receives, enforce

    def policy_impact(self, form: dict[str, Any]) -> dict[str, Any]:
        """What a proposed data policy changes for each assistant on its own model: those it would stop, those it would
        let run again, and those it would stop once enforced. Free: nothing runs."""
        from dataclasses import replace as _replace

        current, proposed, receives, _ = self._proposed_policy(form)
        open_policy = _replace(current, enforce=False)
        rows = []
        for path in definition_files(self.folder):
            try:
                d = load_definition(path, policy=open_policy, home=path)
            except DefinitionError:
                continue
            now = current.problem(d.model, d.data) if current.enforce else None
            after = proposed.problem(d.model, d.data)
            rows.append({"name": d.spec.name, "title": d.title or d.spec.name, "model": d.model, "data": sorted(d.data),
                         "now": now is not None, "after": after is not None and proposed.enforce, "would": after})
        changes = [{"provider": n, "added": sorted(set(k) - current.providers[n]), "removed": sorted(current.providers[n] - set(k))}
                   for n, k in receives.items() if set(k) != current.providers[n]]
        return {"enforce": proposed.enforce, "changes": changes,
                "stops": [r for r in rows if r["after"] and not r["now"]], "starts": [r for r in rows if r["now"] and not r["after"]],
                "would": [r for r in rows if r["would"] and not proposed.enforce]}

    def save_policy(self, form: dict[str, Any], user: User) -> dict[str, Any]:
        """Change the data policy: each changed provider needs a note saying who approved it and when. Recorded."""
        from agents.runtime.data_policy import write_policy

        current, _, receives, enforce = self._proposed_policy(form)
        notes = {}
        for name, kinds in receives.items():
            note = " ".join(str((form["providers"][name] or {}).get("note") or "").split())
            if set(kinds) != current.providers[name]:
                if not note or note == current.notes.get(name, ""):
                    raise ValueError(f"{name}: say who approved this change and when, in its note")
                if len(note) > 300:
                    raise ValueError(f"{name}: keep its note to 300 characters")
            notes[name] = note or current.notes.get(name, "")
        impact = self.policy_impact(form)
        if not impact["changes"] and enforce == current.enforce and all(notes[n] == current.notes.get(n, "") for n in notes):
            raise ValueError("nothing changed")
        write_policy(receives, notes, enforce)
        self.store.log(user.id, user.name, "change_data_policy", "data_policy", {
            "enforce": enforce, "changes": impact["changes"], "stops": [r["name"] for r in impact["stops"]]})
        return {"saved": True, **impact}

    def share(self, name: str, ready: bool) -> dict[str, Any]:
        """An admin makes one of the deployment's own assistants ready for everyone, or takes it back to its builders
        (the action log keeps it: share_agent)."""
        d = self._agent(name)
        if d.pack is not None:
            raise ValueError("a pack's agents are for everyone already")
        if not isinstance(ready, bool):
            raise ValueError("ready is true or false")
        return {"name": d.spec.name, "ready": ready}

    def agents(self, user: User | None = None) -> list[dict[str, Any]]:
        """Every assistant; ``editable`` for ``user``: the deployment's own, and a pack's for its owners."""
        out = []
        origins = self.origins()
        for path in definition_files(self.folder, listing=True):
            raw: dict[str, Any] = {}
            try:
                loaded = safe_load(path.read_text(encoding="utf-8")) or {}
                if not isinstance(loaded, dict):
                    raise DefinitionError(f"{path.name}: the file is not a mapping of fields")
                raw = loaded
                d = load_agent(path.stem, self.folder)
                error = None
            except UnicodeDecodeError:
                d, error = None, f"{path.name}: not a UTF-8 text file"
            except (DefinitionError, OSError, yaml.YAMLError) as e:
                d, error = None, str(e)
            pack = pack_of(path)
            out.append({"name": path.stem, "title": str(raw.get("title") or ""), "raw": raw, "error": error,
                        "yaml": path.read_text(encoding="utf-8", errors="replace"),
                        "pack": pack.name if pack else None, "pack_label": pack.label if pack else None, "file": _shown_path(path),
                        "domain": (f"pack {raw['domain']}" if raw.get("domain") else f"the {pack.label} pack's" if pack and pack.file("domain.md")
                                   else "the platform's") + " introduction",
                        "domain_text": default_domain(path) if not raw.get("domain") else None,
                        "type": d.output_type.name if d and d.output_type else None,
                        "takes_request": bool(d and d.spec.input_model is AgentRequest),
                        "checks": [v.__name__ for v in d.spec.validators] if d else [],
                        "check_list": ([{"name": v.__name__, "description": _first_line(v.__doc__), "kind": "always"}
                                        for v in (d.output_type.builtin if d.output_type else ())]
                                       + [{"name": c.name, "description": c.description, "kind": _kind(d, c)} for c in d.checks]) if d else [],
                        "cost_cap": str(d.usage_limits.cost_limit) if d and d.usage_limits.cost_limit is not None else None,
                        "data": sorted(d.data) if d else [],
                        "skills": [{"name": s.name, "ref": s.ref, "description": s.description, "version": s.version, "pack": s.pack}
                                   for s in d.spec.skills] if d else [],
                        "editable": pack is None or (user is not None and may_change_pack(user, pack.name)), "trust": self.trust(d) if d else None,
                        "made_by": (origins.get(path.stem) or {}).get("by") if pack is None else None,
                        "copy_of": (origins.get(path.stem) or {}).get("copy_of") if pack is None else None,
                        "ready": bool((origins.get(path.stem) or {}).get("ready")) if pack is None else True,
                        "for_everyone": bool(d) and self.for_everyone(d, origins),
                        "requests": d.usage_limits.request_limit if d else None})
        return json.loads(self.redact(json.dumps(out, default=str)))

    def to_yaml(self, form: dict[str, Any]) -> tuple[str, str | None]:
        """The definition file for a form, and the loader's error if it isn't valid."""
        name = str(form.get("name", "")).strip()
        if not NAME.match(name):
            return "", "name: lower-case letters, digits and dashes, starting with a letter"
        for field, most in TEXT_LIMITS.items():
            if len(str(form.get(field) or "")) > most:
                return "", f"{field}: at most {most:,} characters"
        doc: dict[str, Any] = {"name": name}
        if " ".join(str(form.get("title") or "").split()):
            doc["title"] = " ".join(str(form["title"]).split())[:80]
        if form.get("description"):
            doc["description"] = str(form["description"]).strip()
        if str(form.get("example") or "").strip():
            doc["example"] = str(form["example"]).strip()
        if not str(form.get("model") or "").strip():
            return "", f"model: choose one ({', '.join(MODELS)} or a model of the platform)"
        doc["model"] = str(form["model"]).strip()
        if not known_model(doc["model"]):
            return "", f"model: one of {', '.join(MODELS)} or a model of the platform"
        if form.get("input"):
            doc["input"] = form["input"]
        doc["output"] = form.get("output") or ""
        doc["tools"] = [str(t).strip() for t in form.get("tools", []) if str(t).strip()]
        doc["checks"] = [str(c).strip() for c in form.get("checks", []) if str(c).strip()]
        for kept in ("domain", "skills"):
            if form.get(kept):
                doc[kept] = form[kept]
        limits = form.get("limits") or {}
        if not isinstance(limits, dict):
            return "", "limits: an object with requests, total_tokens and cost_usd"
        retries = form.get("max_retries", 2)
        if isinstance(retries, bool) or not (isinstance(retries, int) or (isinstance(retries, str) and re.fullmatch(r"\s*[0-9]+\s*", retries))):
            return "", "max_retries: a whole number"
        doc["max_retries"] = int(retries)
        try:
            cost = float(limits["cost_usd"]) if limits.get("cost_usd") not in (None, "") else None
        except (TypeError, ValueError):
            return "", "limits: stop at cost is a number of dollars"
        if doc["model"] != "test" and not (cost and cost > 0):
            return "", "limits: set a cost to stop at, above $0"
        whole = {}
        for k, default in (("requests", 10), ("total_tokens", 100000)):
            v = limits.get(k)
            if v in (None, ""):
                whole[k] = default
            elif isinstance(v, bool) or not (isinstance(v, int) or (isinstance(v, str) and re.fullmatch(r"\s*[0-9]+\s*", v))) or int(v) < 1:
                return "", "limits: requests and tokens are whole numbers from 1"
            else:
                whole[k] = int(v)
        doc["limits"] = {k: v for k, v in {**whole, "cost_usd": cost or None}.items() if v is not None}
        doc["prompt"] = _Literal(str(form.get("prompt", "")).strip() + "\n")
        text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=120)
        if not doc["output"]:
            return text, "output: choose what the assistant produces"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / f"{name}.yaml"
            p.write_text(text, encoding="utf-8")
            try:
                load_definition(p, home=self.home(name))
            except DefinitionError as e:
                return text, str(e)
        if not str(form.get("prompt", "")).strip():
            return text, "instructions: write what the assistant should do"
        return text, None

    def trust(self, d) -> dict[str, Any]:
        """What an assistant's test cases and its last result on them say about it, and what it is built from."""
        from agents.evals import trust

        t = trust(d, self.cases_dir, self.reports_dir, served=self.store.last_served(d.spec.name, d.model))
        own_checks = [c.name for c in d.checks]
        changed = (f"The model behind {d.model} now answers as {t['served_change']['now']}, not {t['served_change']['certified_on']} "
                   "it was certified on: run its evals again" if t.get("served_change")
                   else "Changed since it was last evaluated: run its evals again")
        t["readiness"] = [
            {"item": "domain", "ok": True, "text": "Starts with " + (f"the {named} introduction" if (named := (yaml.safe_load(d.text) or {}).get("domain"))
                                                                       else "its pack's introduction" if d.pack else "the platform's introduction")},
            {"item": "skills", "ok": bool(d.spec.skills), "text": f"{len(d.spec.skills)} skills written by people who do the work"
             if d.spec.skills else "No skills: nothing tells it how an expert does this work"},
            {"item": "checks", "ok": bool((d.output_type.builtin if d.output_type else ()) or own_checks),
             "text": f"{len(d.spec.validators)} checks on every result"},
            {"item": "cases", "ok": t["cases"] > 0, "text": f"{t['cases']} test cases with known answers" if t["cases"]
             else "No test cases: nobody has said yet what a correct result is"},
            {"item": "evaluated", "ok": t["status"] == "certified", "text": {
                "certified": "Passed its test cases on its current version",
                "failing": "Failed its test cases on its current version",
                "changed": changed,
                "not_evaluated": "Never evaluated: run its evals",
                "experimental": "Can't be evaluated without test cases"}[t["status"]]},
        ]
        return t

    def duplicate(self, name: str, new: str) -> str:
        """A copy of an assistant (a pack's, typically) among the deployment's own, to change freely. It keeps the
        introduction and the skills it had; it starts experimental, with no test cases."""
        new = new.strip()
        if not NAME.match(new):
            raise ValueError("name: lower-case letters, digits and dashes, starting with a letter")
        if find_definition(new, self.folder):
            raise ValueError(f"an assistant named {new!r} exists")
        d = self._agent(name)
        raw = yaml.safe_load(d.text) or {}
        raw["name"] = new
        raw["title"] = f"{(d.title or name)[:73]} (copy)"
        if d.pack is not None:
            if not raw.get("domain") and d.pack.file("domain.md"):
                raw["domain"] = d.pack.name
            raw["skills"] = [s.ref for s in d.spec.skills] or raw.get("skills")
            if not raw.get("skills"):
                raw.pop("skills", None)
            raw["description"] = f"{raw.get('description', '')} (copy of {name}, changed here)".strip()
        text = yaml.safe_dump(raw, sort_keys=False, allow_unicode=True, width=120)
        path = self.folder / f"{new}.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / f"{new}.yaml"
            p.write_text(text, encoding="utf-8")
            load_definition(p, home=path)
        path.write_text(text, encoding="utf-8")
        return new

    def home(self, name: str) -> Path:
        """Where the assistant ``name`` is saved: its file, wherever it is (a pack's included), or the Studio's folder."""
        return find_definition(name, self.folder) or self.folder / f"{name}.yaml"

    def skill_list(self, user: User | None = None) -> list[dict[str, Any]]:
        """Every skill, the Studio's own and the packs'; ``editable`` for ``user``: the Studio's own, and a pack's for its
        owners (without ``user``: the Studio's own only)."""
        from agents.runtime.skills import available_skills, skills_in

        own = {s.name for s in skills_in(self.skills_dir)}
        used = {a["name"]: [k["ref"] for k in a.get("skills") or []] + list((a.get("raw") or {}).get("skills") or []) for a in self.agents()}
        out = []
        for s in [*skills_in(self.skills_dir), *[k for k in available_skills(None) if k.pack]]:
            out.append({"name": s.name, "ref": s.ref, "description": s.description, "text": s.text, "version": s.version,
                        "pack": s.pack, "editable": (s.pack is None and s.name in own)
                        or (s.pack is not None and user is not None and may_change_pack(user, s.pack)),
                        "scripts": [{"name": sc.name, "description": sc.description, "version": sc.version, "data": list(sc.data),
                                     "inputs": [{"name": i.name, "kind": i.kind, "about": i.about, "grounded": i.grounded} for i in sc.inputs],
                                     "code": sc.text} for sc in s.scripts],
                        "used_by": sorted(n for n, refs in used.items() if s.ref in refs or s.name in refs)})
        return out

    def _skill_home(self, pack: str | None, user: User | None) -> Path:
        """Where a skill is written: the Studio's own folder, or a pack's for its owners."""
        if not pack:
            return self.skills_dir
        found = next((p for p in enabled_packs() if p.name == pack), None)
        if found is None:
            raise ValueError(f"no pack {pack!r} is on")
        if user is None or not may_change_pack(user, pack):
            raise PermissionError(f"the {found.label} pack's skills are changed by its owners")
        return found.skills

    def save_skill(self, form: dict[str, Any], user: User | None = None) -> dict[str, Any]:
        """Write a skill's procedure: the Studio's own, or (``pack``) one of a pack's, by its owners. A pack skill's
        scripts are kept as they are: they change with the pack's code."""
        from agents.runtime.skills import NAME as SKILL_NAME
        from agents.runtime.skills import available_skills, read_skill

        name, description, text = (str(form.get(k) or "").strip() for k in ("name", "description", "text"))
        pack = str(form.get("pack") or "").strip() or None
        if not SKILL_NAME.match(name):
            raise ValueError("a skill's name is lower-case letters, digits and dashes, starting with a letter")
        home = self._skill_home(pack, user)
        if (home / name).exists() and not form.get("overwrite"):
            raise Exists(f"a skill named {name!r} exists; choose another name")
        same = (home / name).exists()
        if any(k.name == name and not (same and k.pack == pack) for k in available_skills(None)):
            raise ValueError(f"another skill is named {name!r}; use another name")
        if "\n---" in "\n" + text:
            raise ValueError("the procedure can't contain a line of three dashes")
        if len(text) > TEXT_LIMITS["prompt"]:
            raise ValueError(f"the procedure is at most {TEXT_LIMITS['prompt']:,} characters")
        folder = home / name
        content = f"---\nname: {name}\ndescription: {yaml.safe_dump(description, width=10_000).strip().removesuffix('...').strip()}\n---\n\n{text}\n"
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / name).mkdir()
            (Path(tmp) / name / "SKILL.md").write_text(content, encoding="utf-8")
            read_skill(Path(tmp) / name)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(content, encoding="utf-8")
        return {"saved": name}

    def delete_skill(self, name: str, pack: str | None = None, user: User | None = None) -> dict[str, Any]:
        home = self._skill_home(pack, user)
        skill = next((k for k in self.skill_list(user) if k["name"] == name and k["pack"] == pack and k["editable"]), None)
        if skill is None:
            raise ValueError(f"no skill {name!r} you may remove" + (f" in the {pack} pack" if pack else " of this Studio's own"))
        if skill["used_by"]:
            raise ValueError(f"still used by {', '.join(skill['used_by'])}; take it off them first")
        if skill["scripts"]:
            raise ValueError("it brings scripts, which are the pack's code: a developer removes it")
        shutil.rmtree(home / name)
        return {"deleted": name}

    def case_list(self, agent: str) -> dict[str, Any]:
        from agents.evals import all_cases
        from agents.evals.expect import KINDS, describe

        self._agent(agent)
        out: dict[str, Any] = {"pack": [], "own": [], "kinds": list(KINDS)}
        for f, c in all_cases(agent, self.cases_dir):
            item = {"name": c.name, "request": c.request, "expect": c.expect, "files": [p.name for p in c.files],
                    "described": [describe(e) for e in c.expect] if isinstance(c.expect, list) else
                                 [f"scored by {f.scorer_ref.split(':')[0]}"]}
            out["own" if f.editable else "pack"].append(item)
        return out

    def save_cases(self, agent: str, cases: list[dict[str, Any]], user: User | None = None) -> dict[str, Any]:
        from agents.evals import write_cases

        if not isinstance(cases, list) or not all(isinstance(c, dict) for c in cases):
            raise ValueError("cases is a list of {name, request, expect}")
        d = self._agent(agent)
        if user and d.pack and not may_change_pack(user, d.pack.name):
            raise PermissionError(f"{agent} comes with the {d.pack.name} pack: only its owners or the pack superadmin change its test cases")
        write_cases(agent, cases, self.cases_dir)
        return self.case_list(agent)

    def eval_state(self, agent: str, user: User | None = None) -> dict[str, Any]:
        """An assistant's evaluations. Each case ran as a run of whoever started it: its steps are linked for them (and
        admins) only, like any run."""
        from agents.evals import reports

        d = self._agent(agent)

        def seen(run_id: Any) -> bool:
            try:
                return bool(run_id) and bool(self.own_run(str(run_id), user))
            except ValueError:
                return False

        running = self.evals.get(agent)
        return {"trust": self.trust(d), "running": {**running, "runs": [r for r in running.get("runs", []) if seen(r.get("run"))]} if running else None,
                "reports": [{**{k: r.get(k) for k in ("finished", "model", "served", "cases", "cases_passed", "cost", "complete", "source",
                                                       "fingerprint", "run_by")},
                             "results": [{**x, "folder": x.get("folder") if seen(x.get("folder")) else None} for x in r.get("results") or []]}
                            for r in reports(agent, self.reports_dir)[:10]]}

    def start_evals(self, agent: str, model: str | None, max_cost: float, user: User | None = None) -> dict[str, Any]:
        """Run an assistant's test cases, each as an ordinary run of this Studio (queued, budgeted, traced, replayable),
        in one job; then score them and save the report its status is read from. A pack's assistant is evaluated (and
        so certified) only by an owner of that pack or an admin; the report names who ran it."""
        from agents.evals import all_cases

        if (state := self.evals.get(agent)) and not state.get("done"):
            raise ValueError(f"an evaluation of {agent} is already running")
        d = self._agent(agent)
        if user and d.pack and not may_certify_pack(user, d.pack.name):
            raise PermissionError(f"{agent} comes with the {d.pack.name} pack: only its owners (pack:{d.pack.name}) or the pack "
                                  "superadmin evaluate it, since a pass certifies it for everyone")
        pairs = all_cases(agent, self.cases_dir)
        if not pairs:
            raise ValueError(f"{agent} has no test cases yet; write some first")
        model = model or d.model
        cap = float(d.usage_limits.cost_limit) if d.usage_limits.cost_limit is not None else 0.0
        if model != "test" and cap * len(pairs) > max_cost:
            raise ValueError(f"{len(pairs)} cases could cost up to ${cap * len(pairs):.2f} at ${cap:.2f} each, more than the "
                             f"${max_cost:.2f} allowed; raise the limit or run fewer cases")
        state = {"model": model, "total": len(pairs), "done_cases": 0, "runs": [], "started": time.time(), "done": False}
        self.evals[agent] = state
        task = asyncio.create_task(self._evaluate(d, model, pairs, state, user))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return state

    async def _evaluate(self, d, model: str, pairs, state: dict[str, Any], user: User | None = None) -> None:
        from agents.evals import CaseResult, new_report, save_report, score, served_in, summary

        report = new_report(d, model, pairs, "studio")
        report["run_by"] = {"id": user.id, "name": user.name} if user else None
        job = self.store.create_job(f"Evaluation of {d.spec.name} ({len(pairs)} test cases)", d.spec.name, by=user.id if user else None,
                                    kind="evaluation")
        results: list[CaseResult] = []
        try:
            for case_file, case in pairs:
                result = CaseResult(case.name)
                try:
                    uploads = [self._upload_copy(case.files)] if case.files else []
                    run = self.start(d.spec.name, case.request, uploads, model, None, job=job, user=user)
                    result.folder = run.id
                    state["runs"].append({"case": case.name, "run": run.id})
                    await run.task
                    record = self.store.run(run.id) or {}
                    output = RUNS / run.id / "output.json"
                    if output.is_file():
                        result.scores = score(case_file, case, json.loads(output.read_text(encoding="utf-8")))
                    else:
                        result.error = record.get("error") or f"the run ended {record.get('status', 'without a result')}"
                    result.cost = record.get("cost")
                except Exception as e:
                    result.error = self.redact(f"{type(e).__name__}: {e}")[:800]
                    results.append(result)
                    break
                results.append(result)
                state["done_cases"] = len(results)
            report["served"] = served_in([(self.store.run(r.folder) or {}).get("served") for r in results if r.folder])
            report.update(summary(results), finished=time.time(), complete=len(results) == len(pairs) and not any(
                r.error and not r.folder for r in results), job=job)
            save_report(report, self.reports_dir / d.spec.name / f"{model_folder(model)}-{time.strftime('%Y%m%d-%H%M%S')}")
        except Exception as e:
            state["error"] = self.redact(f"{type(e).__name__}: {e}")[:800]
            self.log_error(f"evaluating {d.spec.name}", str(e))
        finally:
            state.update(done=True, passed=sum(r.passed for r in results), finished=time.time())

    def _upload_copy(self, paths) -> str:
        """A test case's files, given to its run as an upload is."""
        uid = pysecrets.token_hex(8)
        (UPLOADS / uid).mkdir(parents=True)
        for p in paths:
            shutil.copy(p, UPLOADS / uid / Path(p).name)
        return uid

    FAILURES_TO_PAUSE = 3

    def _schedule_view(self, s: dict[str, Any], user: User | None = None) -> dict[str, Any]:
        from agents.ui.schedules import describe

        names = self.store.names()
        return json.loads(self.redact(json.dumps({**s, "when": describe(s), "by": names.get(s["created_by"], s["created_by"]),
                                                  "mine": user is not None and s["created_by"] == user.id, "files": len(s.get("uploads") or [])},
                                                 default=str)))

    def schedules(self, agent: str, user: User | None = None) -> list[dict[str, Any]]:
        self._agent(agent)
        return [self._schedule_view(s, user) for s in self.store.schedules(agent)]

    def _schedule_fields(self, d, form: dict[str, Any]) -> dict[str, Any]:
        """A schedule's settings from a form, checked: what to start, and when."""
        from agents.ui.schedules import clean

        name = " ".join(str(form.get("name") or "").split())
        if not name or len(name) > 120:
            raise ValueError("give the schedule a name, up to 120 characters")
        if d.spec.input_model is not AgentRequest:
            raise ValueError(f"{d.spec.name} takes structured input, so it isn't scheduled; schedule an agent that takes a request")
        request = str(form.get("request") or "").strip()
        if not request:
            raise ValueError("say what it should do each time: the request")
        uploads = form.get("uploads") or []
        if not isinstance(uploads, list) or not all(isinstance(u, str) for u in uploads):
            raise ValueError("uploads is a list of uploaded files")
        self._files(uploads)
        model = str(form.get("model") or d.model)
        if model not in (d.model, "test"):
            raise ValueError(f"a schedule runs on the agent's own model ({d.model}) or the free test model")
        if model != "test" and self.trust(d)["status"] != "certified":
            raise ValueError(f"a schedule on a paid model needs the agent Certified (passing its test cases) first, so a "
                             f"change can't run unattended untested; it is {self.trust(d)['label'].lower()}")
        return {"name": name, "request": request, "uploads": uploads, "model": model, **clean(form)}

    def save_schedule(self, agent: str, form: dict[str, Any], user: User) -> dict[str, Any]:
        """Make a schedule, or (``id``) change one: its maker may, an admin may pause, resume or remove it."""
        from agents.ui.schedules import next_time

        d = self._agent(agent)
        sid = form.get("id")
        if sid:
            s = self.store.schedule(str(sid))
            if s is None or s["agent"] != d.spec.name:
                raise ValueError("no such schedule")
            if s["created_by"] != user.id:
                raise PermissionError("a schedule is changed by the person who made it (an admin may pause or remove it)")
        if len(str(form.get("request") or "")) > TEXT_LIMITS["prompt"]:
            raise ValueError(f"request: at most {TEXT_LIMITS['prompt']:,} characters")
        fields = self._schedule_fields(d, form)
        enabled = form.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("enabled is true or false")
        fields.update(enabled=enabled, next_at=next_time(fields, _utcnow()) if enabled else None, failures=0, last_note=None)
        if sid:
            self.store.update_schedule(str(sid), **fields)
        else:
            sid = self.store.add_schedule(agent=d.spec.name, created_by=user.id, **fields)
        self.store.log(user.id, user.name, "save_schedule", d.spec.name, {"schedule": sid, "enabled": enabled, "every": fields["every"]})
        return self._schedule_view(self.store.schedule(sid), user)

    def switch_schedule(self, sid: str, enabled: bool, user: User) -> dict[str, Any]:
        """Pause or resume: its maker, or an admin."""
        from agents.ui.schedules import next_time

        s = self.store.schedule(sid)
        if s is None:
            raise ValueError("no such schedule")
        if s["created_by"] != user.id and not user.can("admin"):
            raise PermissionError("a schedule is paused or resumed by the person who made it, or an admin")
        if not isinstance(enabled, bool):
            raise ValueError("enabled is true or false")
        if enabled:
            d = self._agent(s["agent"])
            if s["model"] != "test" and self.trust(d)["status"] != "certified":
                raise ValueError(f"{s['agent']} isn't Certified on its current version: evaluate it before resuming a paid schedule")
        self.store.update_schedule(sid, enabled=enabled, next_at=next_time(s, _utcnow()) if enabled else None,
                                   **({"failures": 0, "last_note": None} if enabled else {}))
        self.store.log(user.id, user.name, "resume_schedule" if enabled else "pause_schedule", s["agent"], {"schedule": sid})
        return self._schedule_view(self.store.schedule(sid), user)

    def delete_schedule(self, sid: str, user: User) -> dict[str, Any]:
        s = self.store.schedule(sid)
        if s is None:
            raise ValueError("no such schedule")
        if s["created_by"] != user.id and not user.can("admin"):
            raise PermissionError("a schedule is removed by the person who made it, or an admin")
        self.store.delete_schedule(sid)
        self.store.log(user.id, user.name, "delete_schedule", s["agent"], {"schedule": sid, "name": s["name"]})
        return {"deleted": sid}

    async def scheduler(self, every: float = 30) -> None:
        """Start what is due, every ``every`` seconds, for as long as the Studio runs."""
        while True:
            try:
                if self.scheduling:
                    self.fire_due()
            except Exception as e:
                self.log_error("scheduler", str(e))
            await asyncio.sleep(every)

    def fire_due(self, now: datetime | None = None) -> list[str]:
        """Start each schedule whose time has come (one run, however long the Studio was off). Returns their ids."""
        from agents.ui.schedules import next_time

        now = now or _utcnow()
        fired = []
        for s in self.store.due_schedules(now):
            if self.store.claim_schedule(s["id"], now, next_time(s, now)):
                self._fire(s, now)
                fired.append(s["id"])
        return fired

    def _skip(self, s: dict[str, Any], now: datetime, why: str, failed: bool = True, who: str = "") -> None:
        """A due time not run: said on the schedule, and in the activity log as "skipped a scheduled run" (every reason)."""
        self.store.log(None, f"Scheduler, for {who or s.get('created_by') or 'its maker'}", "scheduled_run", s["agent"],
                       {"schedule": s["id"], "started": False, "why": self.redact(why)[:200]})
        failures = (s.get("failures") or 0) + (1 if failed else 0)
        pause = failed and failures >= self.FAILURES_TO_PAUSE
        self.store.update_schedule(s["id"], last_at=now, last_status="skipped", failures=failures,
                                   last_note=self.redact(why)[:500] + (f" Paused after {failures} failed runs in a row." if pause else ""),
                                   **({"enabled": False, "next_at": None} if pause else {}))

    def _fire(self, s: dict[str, Any], now: datetime) -> None:
        """Start one schedule's run as the person who made it, as they could themselves, or say why it was skipped."""
        owner = next((u for u in self.store.users() if u["id"] == s["created_by"]), None)
        if owner is None or owner["role"] not in ("builder", "admin"):
            self._skip(s, now, "Its maker no longer builds agents here, so it doesn't run.", who=(owner or {}).get("name", ""))
            self.store.update_schedule(s["id"], enabled=False, next_at=None)
            return
        user = User(owner["id"], owner["name"], owner["role"], tuple(owner.get("packs") or ()), None, owner.get("email") or "",
                    tuple(owner.get("permissions") or ()))
        if s.get("last_job"):
            last = self.store.job(s["last_job"])
            if last and any(r["status"] in ("queued", "running") for r in last.get("runs") or []):
                self._skip(s, now, "The previous run was still going.", failed=False, who=user.name)
                return
        try:
            d = self._agent(s["agent"])
            if s["model"] != "test" and self.trust(d)["status"] != "certified":
                raise ValueError(f"{s['agent']} isn't Certified on its current version (it changed, or failed its tests)")
            stamp = now.astimezone(ZoneInfo(s["tz"])).strftime("%d %b %H:%M")
            run = self.start(s["agent"], s["request"], list(s.get("uploads") or []), s["model"], None, user=user,
                             title=f"{s['name']} · {stamp}")
        except Exception as e:
            self._skip(s, now, f"Not started: {e}", who=user.name)
            return
        self.store.update_schedule(s["id"], last_at=now, last_job=run.job, last_status="started", last_note=None)
        self.store.log(None, f"Scheduler, for {user.name}", "scheduled_run", s["agent"], {"schedule": s["id"], "job": run.job, "started": True})

    def _schedule_outcome(self, job_id: str | None, run_id: str, status: str | None) -> None:
        """A scheduled run has ended: its schedule says how. Called where every run's outcome is saved (``_save_outcome``,
        ``_abandon``), so it holds for a run another Studio started, then resumed, carried on or failed after a restart.
        Only the schedule's own run counts (the first of its job; a change asked for later is another run), and only
        once (a conditional update), whichever Studio gets here."""
        if not job_id:
            return
        status = status or "ok"
        failed = status in ("failed", "interrupted")
        try:
            waiting = self.store.started_schedules(job_id)
            if not waiting or (self.store.job(job_id) or {}).get("runs", [{}])[0].get("id") != run_id:
                return
            for s in waiting:
                if not self.store.end_scheduled_run(s["id"], job_id, "failed" if failed else status, **({} if failed else {"failures": 0})):
                    continue
                if failed:
                    when = datetime.fromtimestamp(s["last_at"], timezone.utc) if s.get("last_at") else _utcnow()
                    self._skip(s, when, f"The run {status}: open its work to see why.")
                    self.store.update_schedule(s["id"], last_status="failed")
        except Exception as e:
            self.log_error(f"job {job_id}", self.redact(f"its schedule wasn't told how its run ended: {_plain(e)}")[:500])

    def _files(self, upload_ids: list[str]) -> dict[str, Path]:
        files: dict[str, Path] = {}
        for uid in upload_ids:
            if not UPLOAD_ID.match(uid) or not (UPLOADS / uid).is_dir():
                raise ValueError(f"unknown upload {uid!r}")
            for p in (UPLOADS / uid).iterdir():
                if p.name.casefold() in {n.casefold() for n in files}:
                    raise ValueError(f"two files are named {p.name}; rename one and upload it again")
                files[p.name] = p
        return files

    def start(self, *args: Any, **kw: Any) -> Run:
        """Start a run (see ``prepare``), from the event loop."""
        return self.launch(self.prepare(*args, **kw))

    def launch(self, run: Run) -> Run:
        """The prepared run's task, on the event loop: it waits for a slot, then runs."""
        task = asyncio.create_task(self._execute(run, *run.launch))
        run.task = task
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return run

    def prepare(self, agent: str, request: str | None, upload_ids: list[str], model: str | None, raw_input: dict | None,
                job: str | None = None, parent: str | None = None, user: User | None = None, title: str | None = None,
                callback: dict[str, Any] | None = None) -> Run:
        """Everything a start does but its task: checks, budget, folder, files, store; safe in a worker thread, so a
        burst of starts doesn't hold up everyone's requests. ``job`` adds it to that job (default: a new job). ``parent`` makes it a follow-up of that run:
        same job, same files unless others are given, and the agent gets that run's result as ``previous``. ``user``:
        who it is for; recorded with it, and told to the sources that apply a person's own permissions. ``callback``:
        ``{"url", "secret"}``, an address told when the run finishes (see ``_deliver``)."""
        d = self._agent(agent)
        callback = _callback(callback, self._reachable)
        if user is not None and not user.can("builder") and not parent and not job and not self.for_everyone(d):
            raise ValueError(f"no agent named {agent!r}")
        before = None
        if parent:
            before = self.own_run(parent, user)
            if d.spec.input_model is not AgentRequest:
                raise ValueError(f"{agent} takes structured input, so it can't follow up a run")
            if before["agent"] != d.spec.name:
                raise ValueError(f"a follow-up is made by the same agent as the attempt it follows ({before['agent']})")
            upload_ids = upload_ids or before.get("uploads") or []
            job = before.get("job_id") or job
        if job:
            existing = self.job(job, user, acting=True)
            if not before and existing["agent"] != d.spec.name:
                raise ValueError(f"this piece of work is {existing['agent']}'s; start {agent} on its own")
        files = self._files(upload_ids)
        if raw_input is not None:
            agent_input = raw_input
        else:
            agent_input = {"request": _said(request) if isinstance(request, str) else request or "", "files": sorted(files)}
            if before:
                agent_input["previous"] = self._previous(before)
        try:
            d.spec.input_model.model_validate(agent_input)
        except ValidationError as e:
            raise ValueError(_input_problem(e)) from None
        model = model or (before or {}).get("model") or d.model
        if not known_model(model):
            raise ValueError(f"model: {str(model)[:80]!r} is not one this Studio knows ({', '.join(MODELS)} or a model of the platform)")
        if user is not None and not user.can("builder") and model not in (d.model, "test", (before or {}).get("model")):
            raise PermissionError("choosing the model is for the people who build agents")
        if problem := d.data_problem(model):
            raise ValueError(problem)
        ticket = next(self._tickets)
        reserve = self._check_budget(d, model, ticket)
        try:
            with self.store.batch():
                run = self._register(d, model, reserve, ticket, before, job, title, request, files, user, parent, raw_input,
                                     agent_input, upload_ids, callback, agent)
            with self._booking:
                self.runs[run.id] = run
                self._held.pop(ticket, None)
            return run
        finally:
            with self._booking:
                self._held.pop(ticket, None)

    def _register(self, d, model, reserve, ticket, before, job, title, request, files, user, parent, raw_input, agent_input,
                  upload_ids, callback, agent) -> Run:
        if not job:
            job = self.store.create_job(title or _title((before or {}).get("request") or request, files, (before or {}).get("agent") or d.spec.name),
                                        (before or {}).get("agent") or d.spec.name, by=user.id if user else None)
            if before:
                self.store.update_run(before["id"], job_id=job)
        folder = RUNS / d.spec.name / f"ui-{model_folder(model)}-{time.strftime('%Y%m%d-%H%M%S')}-{pysecrets.token_hex(3)}"
        folder.mkdir(parents=True)
        run = Run(f"{d.spec.name}/{folder.name}", folder, self.redact)
        run.reserved = reserve
        run.job, run.user = job, user
        run.version = d.fingerprint(model)
        run.span = tracing.start_run(run.id, d.spec.name, run.version, model, user.id if user else "", job)
        run.trace, span_id = tracing.ids(run.span) or (pysecrets.token_hex(16), "")
        run.headers = correlation_headers(run.id, d.spec.name, run.version, user.id if user else "", run.trace, span_id)
        (folder / "input.json").write_text(self.redact(json.dumps({"agent": agent, "model": model, "job": job, "parent": parent,
                                                                   "user": {"id": user.id, "name": user.name, "groups": None if user.groups is None
                                                                            else list(user.groups)} if user else None,
                                                                   "trace": run.trace, "version": run.version, "input": agent_input}, indent=2)),
                                           encoding="utf-8")
        self.store.add_run(run.id, agent=d.spec.name, model=model, job_id=job, parent_id=parent, request=request if raw_input is None else None,
                           input=json.loads(self.redact(json.dumps(agent_input))), uploads=list(upload_ids), by=user.id if user else None)
        run.callback = callback
        self.store.update_run(run.id, trace_id=run.trace, version=run.version, owner=self.instance, lease_until=self._lease(), reserved=reserve,
                              callback={"url": callback["url"], "status": "pending", "signed": bool(callback["secret"])} if callback else None)
        run.launch = (d, agent_input, files, model)
        return run

    def _previous(self, before: dict[str, Any]) -> dict[str, Any]:
        """What a follow-up gets from the run it follows: its result, the parts that failed in it, or its error."""
        out: dict[str, Any] = {"status": before["status"]}
        output = RUNS / before["id"] / "output.json"
        if output.is_file():
            out["result"] = json.loads(output.read_text(encoding="utf-8"))
        if failed := [{"failed": f"{p['name']} {p['key']}", "error": p["error"]} for p in self.store.parts(run_id=before["id"])
                      if p["status"] != "ok"]:
            out["failed_parts"] = failed
        if before.get("error"):
            out["error"] = before["error"]
        return json.loads(self.redact(json.dumps(out)))

    async def _execute(self, run: Run, d, agent_input, files, model: str) -> None:
        with run_context(run.id, d.spec.name):
            log.info("run started", extra={"fields": {"event": "run_started", "model": model, "version": run.version, "job": run.job,
                                                       "trace_id": run.trace}})
            started = time.monotonic()
            try:
                await self._execute_run(run, d, agent_input, files, model)
            finally:
                if run.parked:
                    log.info("run handed on" if run.handed_on else "run left waiting",
                             extra={"fields": {"event": "run_handed_on" if run.handed_on else "run_parked"}})
                else:
                    o = run.outcome
                    log.log(logging.WARNING if o.get("status") in ("failed", "interrupted") else logging.INFO, "run finished",
                            extra={"fields": {"event": "run_finished", "status": o.get("status"), "cost": o.get("cost"),
                                              "requests": o.get("requests"), "seconds": round(time.monotonic() - started, 3),
                                              "served": o.get("served"), "error": (o.get("error") or None) and str(o["error"])[:300]}})
                    self.watch_signals(d.spec.name)

    def _capture(self, run: Run, d, model: str, result: RunResult | None, sub_runs: list[SubRun]) -> None:
        """A finished run's evidence inputs, prepared for the ledger: the run's own capture (complete model
        messages, tool results, the definition text and version that produced it), then one per assistant run
        inside it as a tool, each naming that assistant and its definition version. Written with the run's
        outcome in one transaction by ``_save_outcome``; a failure to prepare is logged, never raised: evidence
        must not break the run it describes. Failed runs are captured too — the runs that went wrong are the
        ones evidence is for — with what the run got through (``result`` None) and the error in the outcome."""
        try:
            definition = {"name": d.spec.name, "yaml": self.redact(d.text), "version": run.version}
            payloads = [capture_payload(run=run.id, agent=d.spec.name, definition=definition,
                                        messages=messages_json(result.messages) if result else [],
                                        tool_results=tool_results_json(result.tool_calls) if result else [])]
            for sub in sub_runs:
                inner = {"name": sub.definition.spec.name, "yaml": self.redact(sub.definition.text),
                         "version": sub.definition.fingerprint(model)}
                payloads.append(capture_payload(run=run.id, index=len(payloads), agent=sub.definition.spec.name,
                                                definition=inner, messages=messages_json(sub.result.messages),
                                                tool_results=tool_results_json(sub.result.tool_calls)))
            run.evidence = [json.loads(self.redact(json.dumps(redact_payload(p, self.secrets), default=str)))
                            for p in payloads]
        except Exception as e:
            self.log_error(f"run {run.id}", self.redact(f"its evidence wasn't captured: {_plain(e)}")[:500])

    async def _execute_run(self, run: Run, d, agent_input, files, model: str) -> None:
        push = run.push
        push({"type": "started", "agent": d.spec.name, "model": model, "files": sorted(files), "depth": 0, "t": time.time(), "job": run.job,
              "limits": {"requests": d.usage_limits.request_limit, "cost_usd": str(d.usage_limits.cost_limit)}, "trace": run.trace})
        if self.slots.locked():
            push({"type": "queued", "running": self.max_parallel, "depth": 0, "t": time.time()})
        try:
            async with self.slots:
                run.state = "running"
                self.store.update_run(run.id, status="running")
                await self._run(run, d, agent_input, files, model)
        finally:
            run.parked = run.state == "queued" or run.handed_on
            run.state = "done"
            run.reserved = 0.0
            if run.parked:
                if run.span is not None:
                    tracing.end_run(run.span, {"status": "interrupted"})
                run.finish()
                self.runs.pop(run.id, None)
            else:
                self._save_outcome(run)

    def _save_outcome(self, run: Run) -> None:
        """A finished run's records, evidence and outcome to the store, its trace ended, its callback posted."""
        try:
            with self.store.batch():
                if run.records is not None:
                    done, events = run.records
                    for p in done:
                        self.store.add_part(job_id=run.job, run_id=run.id, **p)
                    self.store.add_tool_calls(run.id, events, self.tool_origin())
                    self.store.add_checks(run.id, events)
                if run.evidence:
                    self.store.record_evidence(run.id, run.evidence)
                self.store.update_run(run.id, **run.outcome)
        except Exception as e:
            self.log_error(f"run {run.id}", self.redact(f"its tool calls and checks weren't saved: {_plain(e)}")[:1500])
            self.store.update_run(run.id, **run.outcome)
        if run.span is not None:
            tracing.end_run(run.span, run.outcome)
        run.finish()
        asyncio.get_running_loop().call_later(self.forget_after, self.runs.pop, run.id, None)
        self._schedule_outcome(run.job, run.id, run.outcome.get("status"))
        if run.callback:
            task = asyncio.create_task(self._deliver(run))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)

    async def _deliver(self, run: Run) -> None:
        """Post the run's result (as ``run_status`` gives it) to its callback address: up to three tries, signed with
        the caller's secret when one was given (X-Studio-Signature: sha256=<HMAC of the body>). How it went is kept
        with the run (``callback``), so a caller can see a delivery that failed."""
        url, secret = run.callback["url"], run.callback.get("secret")
        if run.callback.get("lost_secret"):
            outcome = {"url": url, "status": "failed", "attempts": 0, "http": None, "at": time.time(),
                       "error": "not posted: the Studio restarted before the run finished, and a callback's secret is never stored. "
                                f"Read the result with GET /api/runs/{run.id}"}
            self.store.update_run(run.id, callback=json.loads(self.redact(json.dumps(outcome))))
            return
        body = json.dumps({"event": "run.finished", **self.run_status(run.id)}, default=str).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-Run-Id": run.id, "X-Studio-Event": "run.finished"}
        if secret:
            headers["X-Studio-Signature"] = "sha256=" + hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
        outcome: dict[str, Any] = {"url": url, "status": "failed", "attempts": 0, "http": None, "error": None}
        for wait in (0, 1, 5):
            if wait:
                await asyncio.sleep(wait)
            outcome["attempts"] += 1
            try:
                target, host, extensions = _pinned(url, self._reachable)
            except ValueError as e:
                outcome["error"] = f"refused: {e}"[:300]
                break
            try:
                async with httpx.AsyncClient(timeout=15, transport=self.webhook_transport) as client:
                    r = await client.post(target, content=body, headers={**headers, **host}, extensions=extensions)
                outcome["http"] = r.status_code
                if r.status_code < 300:
                    outcome.update(status="delivered", error=None)
                    break
                outcome["error"] = f"HTTP {r.status_code}"
            except httpx.HTTPError as e:
                outcome["error"] = f"{type(e).__name__}: {e}"[:300]
        outcome["at"] = time.time()
        self.store.update_run(run.id, callback=json.loads(self.redact(json.dumps(outcome))))
        if outcome["status"] != "delivered":
            self.log_error(f"callback for {run.id}", f"{url}: {outcome['error']} after {outcome['attempts']} tries")
            agent = run.id.split("/", 1)[0]
            with run_context(run.id, agent):
                log.warning("callback failed", extra={"fields": {"event": "callback_failed", "attempts": outcome["attempts"],
                                                                 "http": outcome["http"], "error": outcome["error"]}})
            self.watch_signals(agent)

    METRIC_DAYS = 30

    def metrics(self, agent: str, days: int = METRIC_DAYS) -> dict[str, Any]:
        """An assistant's figures over the last ``days`` days: in total, per version, per served model and per day."""
        from agents.evals import reports

        if not 1 <= days <= 365:
            raise ValueError("days: between 1 and 365")
        now = time.time()
        since = now - days * 86400
        runs = self.store.metric_runs(datetime.fromtimestamp(since, timezone.utc), agent)
        return agent_metrics(agent, runs, reports(agent, self.reports_dir), since, now)

    def signals(self, agent: str | None = None) -> list[dict[str, Any]]:
        """What operations should know about now (agents/metrics.py: signals); ``agent``: its own and the Studio's."""
        now = time.time()
        runs = self.store.metric_runs(datetime.fromtimestamp(now - self.METRIC_DAYS * 86400, timezone.utc), agent)
        return [json.loads(self.redact(json.dumps(s, default=str)))
                for s in signals(runs, daily_budget=self.daily_budget, spent_today=self.spent_today(), reserved=self.reserved(), now=now)]

    def watch_signals(self, agent: str) -> None:
        """Log each signal about ``agent`` (and the budget) once when it starts, and again only if it ends and comes
        back: a warning line with ``event: signal`` that a log-based alert can match. Never fails the caller."""
        try:
            found = {(s["kind"], s["agent"]): s for s in self.signals(agent)}
            for key in [k for k in self._signalled if (k[1] in (agent, None)) and k not in found]:
                del self._signalled[key]
            for key, s in found.items():
                if key not in self._signalled:
                    self._signalled[key] = s
                    log.warning(s["message"], extra={"fields": {"event": "signal", "kind": s["kind"], "severity": s["severity"],
                                                                "signal_agent": s["agent"], "detail": s["detail"]}})
        except Exception as e:
            self.log_error("signals", self.redact(f"{type(e).__name__}: {e}"))

    def run_status(self, run_id: str, user: User | None = None) -> dict[str, Any]:
        """Where a run stands, for a machine that started it: its state and cost, and once it is finished its result,
        the files it wrote, or why it failed. ``user``: whose it must be (None: no check, for the webhook)."""
        r = self.own_run(run_id, user) if user is not None else self.store.run(run_id)
        if r is None:
            raise ValueError(f"unknown run {run_id!r}")
        done = r["status"] in FINISHED
        out = {"id": r["id"], "job": r["job_id"], "agent": r["agent"], "model": r["model"], "status": r["status"], "done": done,
               "ok": r["status"] in ("ok", "partial"), "declined": r["declined"], "cost": r["cost"], "cost_estimated": r["cost_estimated"],
               "requests": r["requests"], "served": r.get("served"), "trace": r.get("trace_id"), "version": r.get("version"), "started": r["created_at"],
               "finished": r["finished_at"], "accepted": r["accepted"], "error": r["error"], "callback": r.get("callback"),
               "parts": [_part_line(p) for p in self.store.parts(run_id=run_id)]}
        if done:
            out.update(self.run_result(run_id))
        return json.loads(self.redact(json.dumps(out, default=str)))

    async def _run(self, run: Run, d, agent_input, files, model: str) -> None:
        if durable.enabled() and not in_workflow_code():
            self.store.update_run(run.id, durable=True)
            await durable.run(run.id)
            return
        push = run.push
        called = False
        events: list[dict[str, Any]] = []
        parts = Parts()
        spans = tracing.Spans(run.span)
        sub_runs: list[SubRun] = []

        def listener(event: dict[str, Any]) -> None:
            event = json.loads(self.redact(json.dumps(event, default=str)))
            events.append(event)
            parts.see(event)
            spans.see(event)
            push(event)

        try:
            if model != "test" and not self.skip_preflight:
                ok, lines = await self._preflight(model, d)
                push({"type": "preflight", "ok": ok, "lines": lines, "depth": 0, "t": time.time()})
                if not ok:
                    raise RuntimeError("preflight failed: nothing was sent to the model")
            user = getattr(run, "user", None)
            toolsets = build_toolsets(d.spec.tool_allowlist, self.tools, files, build_model(model, run.headers), secrets=self.secrets,
                                      runs=sub_runs, user=user.identity() if user else None, run=True)
            called = True
            with listen(listener):
                result = await run_agent(d.spec, agent_input, model=build_model(model, run.headers), toolsets=toolsets,
                                         usage_limits=d.usage_limits, model_settings=model_settings(model), files=files)
            summary = run_summary(result, model, self.redact, [sub.result for sub in sub_runs])
            summary["total"]["cost"] = total_cost(events)
            summary["served"] = list(result.served)
            status = "declined" if result.declined else "partial" if parts.incomplete else "ok"
            summary["status"] = status
            output = result.output.model_dump()
            out_files = d.output_files(result.output)
            (run.folder / "output.json").write_text(self.redact(json.dumps(output, indent=2)), encoding="utf-8")
            for name, text in out_files.items():
                (run.folder / name).write_text(self.redact(text), encoding="utf-8")
            (run.folder / "run.json").write_text(self.redact(json.dumps(summary, indent=2)), encoding="utf-8")
            self._capture(run, d, model, result, sub_runs)
            run.outcome = {"status": status, "cost": summary["total"]["cost"], "requests": _requests(events), "declined": result.declined,
                           "served": _served(events)}
            push({"type": "done", "ok": True, "status": status, "declined": result.declined, "output": output, "files": out_files,
                  "total": summary["total"], "parts": [_part_line(p) for p in parts.done], "job": run.job, "depth": 0, "t": time.time()})
        except (Exception, asyncio.CancelledError) as e:
            if isinstance(e, asyncio.CancelledError) and in_workflow_code():
                run.handed_on = True
                raise
            msg = STOPPED_RUNNING if isinstance(e, asyncio.CancelledError) else self.redact(_plain(e))[:1500]
            (run.folder / "error.txt").write_text(msg, encoding="utf-8")
            self.log_error(f"run {run.id}", msg)
            cost, estimated = total_cost(events), False
            if called and model != "test" and cost is None and events:
                cost, estimated = run.reserved, True
            if cost is not None:
                (run.folder / "cost.json").write_text(json.dumps({"cost": cost, "estimated": estimated}), encoding="utf-8")
            run.outcome = {"status": "failed", "cost": cost, "cost_estimated": estimated, "requests": _requests(events), "error": msg,
                           "served": _served(events)}
            push({"type": "done", "ok": False, "status": "failed", "error": msg, "cost": cost, "parts": [_part_line(p) for p in parts.done],
                  "job": run.job, "depth": 0, "t": time.time()})
            self._capture(run, d, model, None, sub_runs)
            if isinstance(e, asyncio.CancelledError):
                raise
        finally:
            run.records = (list(parts.done), events)
            spans.close()

    def spent_today(self) -> float:
        """What finished UI runs started today (local time) cost: the real cost, failed runs inside tools included,
        or the cost cap when a paid run failed and what it spent is unknown."""
        midnight = time.mktime(time.strptime(time.strftime("%Y%m%d"), "%Y%m%d"))
        return self.store.spent_since(midnight)

    def reserved(self) -> float:
        """The cost caps held for unfinished runs: this Studio's, those being booked, and other Studios' on the same store."""
        own = sum(r.reserved for r in list(self.runs.values()) if not r.done) + sum(list(self._held.values()))
        return round(own + self.store.held_by_others(self.instance), 4)

    def _check_budget(self, d, model: str, ticket: int | None = None) -> float:
        """Refuse a paid run that could take today's spend over the budget; return what to hold for it, booked under
        ``ticket`` when one is given (until the run is registered)."""
        if model == "test":
            return 0.0
        cap = d.usage_limits.cost_limit
        if cap is None:
            raise ValueError(f"{d.spec.name} has no cost cap; set one before running it on a paid model")
        cap = float(cap)
        for tool in paid_tools(d.spec.tool_allowlist):
            cap += tool_budget(tool, self.folder)
        with self._booking:
            spent, held = self.spent_today(), self.reserved()
            if spent + held + cap > self.daily_budget:
                left = max(0.0, self.daily_budget - spent - held)
                raise ValueError(f"This could cost up to ${cap:.2f}, and only ${left:.2f} of today's ${self.daily_budget:.2f} spending limit "
                                 "is left, so it wasn't started. Try again tomorrow, or ask an admin to raise the limit.")
            if ticket is not None:
                self._held[ticket] = cap
        return cap

    def load(self) -> dict[str, Any]:
        live = [r for r in list(self.runs.values()) if not r.done]
        return {"max_parallel": self.max_parallel, "running": sum(r.state == "running" for r in live),
                "queued": sum(r.state == "queued" for r in live), "daily_budget": self.daily_budget,
                "spent_today": self.spent_today(), "reserved": self.reserved()}

    LEASE = 90.0
    HEARTBEAT = 20.0
    RESUME_WITHIN = 3600.0

    def _lease(self) -> datetime:
        return _utcnow() + timedelta(seconds=self.LEASE)

    async def keeper(self) -> None:
        """For as long as the Studio runs: renew the leases on its runs, and recover the runs a stopped Studio left."""
        while True:
            try:
                self.recover()
            except Exception as e:
                self.log_error("keeper", self.redact(f"{type(e).__name__}: {e}"))
            await asyncio.sleep(self.HEARTBEAT)

    def recover(self) -> dict[str, list[str]]:
        """Renew this Studio's leases, then claim each unfinished run nobody holds any more: one that was waiting for
        a slot (nothing of it ran) is started again; one that had started is failed, its cost counted at its cap, since
        it may already have used its tools or the model. Returns the ids of both. From the event loop."""
        now = _utcnow()
        self.store.renew_leases(self.instance, self._lease())
        out: dict[str, list[str]] = {"resumed": [], "continued": [], "failed": []}
        durable_left: dict[str, list[dict[str, Any]]] = {}
        for row in self.store.claim_orphans(self.instance, self._lease(), now):
            waited = now.timestamp() - (row.get("created_at") or 0)
            if row["status"] == "running" and row.get("durable") and durable.enabled() and row.get("previous_owner"):
                durable_left.setdefault(row["previous_owner"], []).append(row)
                out["continued"].append(row["id"])
                continue
            try:
                if row["status"] != "queued":
                    raise _Abandon(STOPPED_RUNNING)
                if waited > self.RESUME_WITHIN:
                    raise _Abandon(STOPPED_WAITING + f"it had waited more than {int(self.RESUME_WITHIN // 60)} minutes. "
                                   "Start it again if it is still needed.")
                self._resume(row)
                out["resumed"].append(row["id"])
            except Exception as e:
                error = str(e) if isinstance(e, _Abandon) else STOPPED_WAITING + self.redact(_plain(e))[:500]
                self._abandon(row, error)
                out["failed"].append(row["id"])
        for owner, rows in durable_left.items():
            task = asyncio.create_task(self._hand_to_dbos(owner, rows))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
        return out

    async def _hand_to_dbos(self, owner: str, rows: list[dict[str, Any]]) -> None:
        """Durable runs a gone Studio left while they were going: DBOS runs each again from its journal, in one Studio
        (``workflow``). One DBOS does not take on (no journal, or one of another shape) is failed as in step one."""
        try:
            taken = set(await durable.recover(owner))
        except Exception as e:
            self.log_error("durable recovery", self.redact(f"{type(e).__name__}: {e}"))
            taken = set()
        for row in rows:
            if row["id"] not in taken:
                self._abandon(row, STOPPED_RUNNING)

    async def workflow(self, run_id: str) -> None:
        """The body of a run's DBOS workflow (agents/ui/durable.py). Started here: the run goes on. Started by DBOS
        after the Studio running it stopped: the run is set up again from the store and its folder, and carried on."""
        run = self.runs.get(run_id)
        if run is not None and not run.done and getattr(run, "launch", None):
            await self._run(run, *run.launch)
            return
        await self._carry_on(run_id)

    async def _carry_on(self, run_id: str) -> None:
        row = self.store.run(run_id)
        if row is None or row["status"] in FINISHED:
            return
        task = asyncio.current_task()
        if task is not None:
            self.tasks.add(task)
        try:
            try:
                run = self._rebuild(row)
            except Exception as e:
                self._abandon(row, STOPPED_CONTINUING + self.redact(_plain(e))[:500])
                return
            self.store.update_run(run.id, owner=self.instance, lease_until=self._lease())
            run.push({"type": "resumed", "continued": True, "depth": 0, "t": time.time()})
            run.task = task
            with self._booking:
                self.runs[run.id] = run
            with run_context(run.id, row["agent"]):
                log.warning("run carried on", extra={"fields": {"event": "run_continued", "previous_owner": row.get("previous_owner", row.get("owner"))}})
            await self._execute(run, *run.launch)
        finally:
            if task is not None:
                self.tasks.discard(task)

    def _who(self, user_id: str | None, groups: list[str] | None) -> User | None:
        """Who a run left by a stopped Studio is for, as they are now; its groups as they were when it started."""
        if user_id is None:
            return None
        if user_id.startswith("token:"):
            record = next((t for t in self.store.tokens() if f"token:{t['id']}" == user_id and t.get("revoked_at") is None), None)
            if record is None:
                raise ValueError("the token it was started with is revoked")
            return token_user(record)
        u = next((u for u in self.store.users() if u["id"] == user_id), None)
        if u is None:
            raise ValueError("the person who started it isn't known here any more")
        return User(u["id"], u["name"], u["role"], tuple(u.get("packs") or ()), None if groups is None else tuple(groups),
                    u.get("email") or "", tuple(u.get("permissions") or ()))

    def _resume(self, row: dict[str, Any]) -> Run:
        """Start again a run that was waiting for a slot when its Studio stopped. Its cost cap was booked when it was
        asked for."""
        run = self._rebuild(row)
        self.store.update_run(run.id, resumed=(row.get("resumed") or 0) + 1)
        run.push({"type": "resumed", "depth": 0, "t": time.time(), "after": round(time.time() - (row.get("created_at") or time.time()))})
        with self._booking:
            self.runs[run.id] = run
        self.launch(run)
        with run_context(run.id, row["agent"]):
            log.warning("run resumed", extra={"fields": {"event": "run_resumed", "previous_owner": row.get("previous_owner", row.get("owner"))}})
        return run

    def _rebuild(self, row: dict[str, Any]) -> Run:
        """A run a stopped Studio left, set up again: the same run, folder, input, files and person, as long as its
        agent is still what it was (a changed one would not do the same thing)."""
        d, model = self._agent(row["agent"]), row["model"]
        version = d.fingerprint(model)
        if row.get("version") and version != row["version"]:
            raise ValueError(f"{row['agent']} has changed since it was asked for. Start it again if it is still needed.")
        if problem := d.data_problem(model):
            raise ValueError(problem)
        files = self._files(list(row.get("uploads") or []))
        folder = RUNS / row["id"]
        saved = json.loads((folder / "input.json").read_text(encoding="utf-8"))
        user = self._who(row.get("started_by"), (saved.get("user") or {}).get("groups"))
        run = Run(row["id"], folder, self.redact)
        run.reserved, run.job, run.user, run.version = float(row.get("reserved") or 0.0), row.get("job_id"), user, version
        run.span = tracing.start_run(run.id, d.spec.name, version, model, user.id if user else "", run.job)
        run.trace, span_id = tracing.ids(run.span) or (row.get("trace_id") or pysecrets.token_hex(16), "")
        run.headers = correlation_headers(run.id, d.spec.name, version, user.id if user else "", run.trace, span_id)
        callback = row.get("callback") or {}
        if callback.get("url"):
            run.callback = {"url": callback["url"], "secret": None, "lost_secret": bool(callback.get("signed"))}
        self.store.update_run(run.id, trace_id=run.trace)
        run.launch = (d, saved["input"], files, model)
        return run

    def _abandon(self, row: dict[str, Any], error: str) -> None:
        """End a run a stopped Studio left, as failed: why, its cost (its cap when a paid one had started, since what it
        spent is unknown), the tool calls and checks its events show, an end event for its replay, and its callback."""
        folder = RUNS / row["id"]
        events = []
        if (folder / "events.jsonl").is_file():
            for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines():
                with contextlib.suppress(ValueError):
                    events.append(json.loads(line))
        cost, estimated = total_cost(events), False
        if row["status"] == "running" and row["model"] != "test":
            cost, estimated = max(cost or 0.0, float(row.get("reserved") or 0.0)), True
        error = self.redact(error)[:1500]
        outcome = {"status": "failed", "error": error, "cost": cost, "cost_estimated": estimated, "requests": _requests(events),
                   "served": _served(events)}
        if folder.is_dir():
            (folder / "error.txt").write_text(error, encoding="utf-8")
            if cost is not None:
                (folder / "cost.json").write_text(json.dumps({"cost": cost, "estimated": estimated}), encoding="utf-8")
            ending = Run(row["id"], folder, self.redact)
            ending.push({"type": "done", "ok": False, "status": "failed", "error": error, "cost": cost, "parts": [],
                         "job": row.get("job_id"), "depth": 0, "t": time.time()})
            ending.finish()
        with self.store.batch():
            self.store.add_tool_calls(row["id"], events, self.tool_origin())
            self.store.add_checks(row["id"], events)
            self.store.update_run(row["id"], **outcome)
        self._schedule_outcome(row.get("job_id"), row["id"], "failed")
        with run_context(row["id"], row["agent"]):
            log.warning("run failed after a restart", extra={"fields": {"event": "run_abandoned", "was": row["status"],
                                                                        "previous_owner": row.get("previous_owner", row.get("owner")), "cost": cost}})
        callback = row.get("callback") or {}
        if callback.get("url"):
            run = Run(row["id"], folder, self.redact)
            run.callback = {"url": callback["url"], "secret": None, "lost_secret": bool(callback.get("signed"))}
            task = asyncio.create_task(self._deliver(run))
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
        self.watch_signals(row["agent"])

    async def shutdown(self, wait: float = 10.0) -> None:
        """The Studio stopping: its runs are stopped (one that had started fails, saying so; one still waiting stays
        waiting) and its leases released, so the next Studio on the store starts the waiting ones at once."""
        tasks = [t for t in list(self.tasks) if not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.wait(tasks, timeout=wait)
        self.store.release_leases(self.instance)
        durable.stop()

    async def _preflight(self, model: str, d=None) -> tuple[bool, list[str]]:
        """The free checks before a paid run: the model's key and access, and every MCP server the run may use."""
        from agents.preflight import Report

        lines: list[str] = []

        class Capture(Report):
            def line(self, passed: bool, check: str, detail: str) -> None:
                self.ok &= passed
                lines.append(f"{'PASS' if passed else 'FAIL'}  {check}: {detail}")

        report = Capture()
        if missing := missing_env(model):
            report.line(False, "secrets", f"missing in .env: {missing}")
        else:
            await asyncio.to_thread(check_model, report, model)
        if d is not None and self.live:
            await check_servers(d.spec.tool_allowlist, report)
        return report.ok, [self.redact(x) for x in lines]

    def _run_line(self, r: dict[str, Any], names: dict[str, str] | None = None) -> dict[str, Any]:
        live, names = self.runs.get(r["id"]), names or {}
        return {"id": r["id"], "agent": r["agent"], "model": r["model"], "status": r["status"],
                "request": self.redact(r["request"]) if r["request"] is not None else "(structured input)",
                "ok": r["status"] in ("ok", "partial"), "declined": r["declined"], "running": bool(live and not live.done),
                "state": live.state if live else "done", "cost": r["cost"], "cost_estimated": r["cost_estimated"],
                "when": r["created_at"], "job": r["job_id"], "parent": r["parent_id"], "accepted": r["accepted"], "error": r["error"],
                "version": r.get("version"), "served": r.get("served"),
                "by": names.get(r.get("started_by") or "", r.get("started_by")),
                "accepted_by": names.get(r.get("accepted_by") or "", r.get("accepted_by"))}

    @staticmethod
    def _mine(user: User | None) -> str | None:
        """Whose runs and jobs ``user`` sees: their own id, or None for all (an admin, or no user: the command line, tests)."""
        return None if user is None or user.can("admin") else user.id

    def own_run(self, run_id: str, user: User | None) -> dict[str, Any]:
        run = self.store.run(run_id) if RUN_ID.match(run_id) else None
        mine = self._mine(user)
        if run is None or mine not in (None, run.get("started_by"), (self.store.job(run["job_id"]) or {}).get("created_by") if run.get("job_id") else None):
            raise ValueError(f"unknown run {run_id!r}")
        return run

    def _acting(self, created_by: str | None, user: User | None) -> None:
        """Deciding, signing off and asking for changes are the owner's: an admin sees everyone's work, but only looks."""
        if user is not None and created_by is not None and created_by != user.id:
            raise PermissionError("this is someone else's work: you can look at it, not change its review")

    def _agent(self, name: str):
        """An agent by name; an unknown one is refused without listing the others or saying where they are kept."""
        if not NAME.match(str(name)) or find_definition(name, self.folder) is None:
            raise ValueError(f"no agent named {str(name)[:60]!r}")
        return load_agent(name, self.folder)

    def history(self, user: User | None = None) -> list[dict[str, Any]]:
        names = self.store.names()
        return [self._run_line(r, names) for r in self.store.runs(limit=50, by=self._mine(user))]

    def jobs(self, user: User | None = None) -> list[dict[str, Any]]:
        names = self.store.names()
        return json.loads(self.redact(json.dumps([{**j, "kind": _job_kind(j), "by": names.get(j.get("created_by") or "", j.get("created_by")),
                                                   "mine": user is None or j.get("created_by") in (None, user.id)}
                                                  for j in self.store.jobs(by=self._mine(user))], default=str)))

    def job(self, job_id: str, user: User | None = None, acting: bool = False) -> dict[str, Any]:
        """``acting``: for a change to it (a follow-up, a decision, a sign-off), which only its owner makes."""
        job = self.store.job(job_id) if JOB_ID.match(str(job_id)) else None
        if job is None or self._mine(user) not in (None, job.get("created_by")):
            raise ValueError("there is no such piece of work, or it isn't yours")
        if acting:
            self._acting(job.get("created_by"), user)
        job["mine"] = user is None or job.get("created_by") in (None, user.id)
        names = self.store.names()
        job["review"] = self._review(job_id, job["runs"], names)
        job["runs"] = [self._run_line(r, names) for r in job["runs"]]
        job["by"] = names.get(job.get("created_by") or "", job.get("created_by"))
        for p in job["parts"]:
            p["accepted_by"] = names.get(p.get("accepted_by") or "", p.get("accepted_by"))
        return json.loads(self.redact(json.dumps(job, default=str)))

    @staticmethod
    def _output(run_id: str) -> dict[str, Any] | None:
        p = RUNS / run_id / "output.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    def _review(self, job_id: str, runs: list[dict[str, Any]], names: dict[str, str]) -> dict[str, Any] | None:
        """The latest result of the job, if it has findings: each one's key, version and decision."""
        last = next((r for r in reversed(runs) if r["status"] in ("ok", "partial")), None)
        found = review.items(self._output(last["id"])) if last else None
        if found is None:
            return None
        lines = review.review(found, self.store.decisions(job_id))
        for line in lines:
            for d in (line, line["earlier"] or {}):
                if d.get("by"):
                    d["by"] = names.get(d["by"], d["by"])
        return {"run": last["id"], "items": lines}

    def decide(self, job_id: str, run_id: str, key: str, decision: str, reason: str | None, user: User | None) -> dict[str, Any]:
        """A decision on one finding of the job's result under review."""
        job = self.job(job_id, user, acting=True)
        if not isinstance(reason, (str, type(None))):
            raise ValueError("reason is text")
        under = job["review"]
        if not under or under["run"] != run_id:
            raise ValueError("that result is not the one under review in this job; reload the page")
        item = next((i for i in under["items"] if i["key"] == key), None)
        if item is None:
            raise ValueError("no such finding in this result")
        if any(r["accepted"] for r in job["runs"] if r["id"] == run_id):
            raise ValueError("this result is signed off; undo the sign-off to change a decision")
        self.store.decide(job_id, run_id, key, item["version"], decision, reason, by=user.id if user else None)
        return self.job(job_id, user)["review"]

    def sign_off(self, run_id: str, accepted: bool, user: User | None) -> None:
        """Accept a run's result (or take that back). A result with findings is signed off only once each has a decision."""
        run = self.own_run(run_id, user)
        if run.get("job_id"):
            job = self.job(run["job_id"], user, acting=True)
            latest = next((r for r in reversed(job["runs"]) if r["ok"]), None)
            if accepted and (latest is None or latest["id"] != run_id):
                raise ValueError("only the latest result of a piece of work can be signed off")
        else:
            self._acting(run.get("started_by"), user)
        if accepted and (found := review.items(self._output(run_id))) is not None:
            left = review.undecided(found, self.store.decisions(run["job_id"]) if run.get("job_id") else [])
            if left:
                raise ValueError(f"decide every finding before signing off: {left} still {'has' if left == 1 else 'have'} no decision")
        self.store.accept_run(run_id, accepted, by=user.id if user else None)

    def status(self) -> dict[str, Any]:
        local = self._local_toolsets()
        defs = self.agents()
        return {
            "packs": self.packs(), "settings": self.settings, "live": self.live,
            "openai_key_set": bool(os.environ.get("OPENAI_API_KEY", "").strip()),
            "gateways": [{"name": g.name, "label": g.label, "missing": missing_env(f"{g.name}:default"), "problem": listed_models()[1].get(g.name, "")}
                         for g in load_gateways().values()],
            "servers": self.servers(), "tool_stats": self.store.tool_stats(), "check_stats": self.store.check_stats(),
            "definitions_folder": str(self.folder), "definitions": len(defs), "definitions_broken": [d["name"] for d in defs if d["error"]],
            "our_tools": [{"module": getattr(ts, "module_ref", ""), "tools": sorted(provided(ts))} for ts in local],
            "runs_saved": len(list(RUNS.glob("*/ui-*/events.jsonl"))), "runs_live": sum(1 for r in list(self.runs.values()) if not r.done),
            "python": sys.version.split()[0], "up_seconds": int(time.time() - self.started), "errors": self.errors,
            "signals": self.signals(),
            **self.load(),
        }

    def run_input(self, run_id: str) -> dict[str, Any]:
        """What a run was given (input.json), for the run's own page."""
        p = RUNS / run_id / "input.json"
        return json.loads(self.redact(p.read_text(encoding="utf-8"))) if p.is_file() else {}

    RUN_RECORDS = ("input.json", "run.json", "output.json", "error.txt", "events.jsonl", "cost.json")

    def run_evidence(self, run_id: str) -> dict[str, Any]:
        """A run's full evidence: its capture record — the complete model messages, the tool results, and the
        definition text and version that produced it — with the chain position and hash it was written under,
        then ``nested``, one entry per assistant run inside it as a tool, each naming that assistant and its
        definition version, chained after the run's own capture under the same run identity."""
        records = self.store.run_evidence(run_id)
        own = next((r for r in records if r["payload"].get("kind") == "capture" and r["payload"].get("index", 0) == 0), None)
        if own is None:
            raise ValueError(f"run {run_id!r} has no evidence captured")
        payload = own["payload"]
        nested = [{"ref": r["ref"], "seq": r["seq"], "hash": r["hash"], "previous": r["previous"] or GENESIS,
                   "agent": r["payload"].get("agent"), "version": (r["payload"].get("definition") or {}).get("version"),
                   "definition": r["payload"].get("definition"), "messages": r["payload"].get("messages") or [],
                   "tool_results": r["payload"].get("tool_results") or []}
                  for r in records if r["payload"].get("kind") == "capture" and r["payload"].get("index", 0) != 0]
        return {"run": run_id, "seq": own["seq"], "hash": own["hash"], "previous": own["previous"] or GENESIS,
                "agent": payload.get("agent"), "version": (payload.get("definition") or {}).get("version"),
                "definition": payload.get("definition"), "messages": payload.get("messages") or [],
                "tool_results": payload.get("tool_results") or [], "nested": nested}

    def run_result(self, run_id: str) -> dict[str, Any]:
        """What a finished run produced, for the page of the work it belongs to: its result, the files it wrote (a query, a
        report), or why it failed."""
        folder = RUNS / run_id
        files = {p.name: self.redact(p.read_text(encoding="utf-8", errors="replace"))[:200_000]
                 for p in sorted(folder.iterdir()) if p.is_file() and p.name not in self.RUN_RECORDS} if folder.is_dir() else {}
        output = self._output(run_id)
        error = folder / "error.txt"
        return {"output": json.loads(self.redact(json.dumps(output))) if output is not None else None, "files": files,
                "error": self.redact(error.read_text(encoding="utf-8")) if error.is_file() else None}

    def run_files(self, run_id: str) -> dict[str, Any]:
        folder = RUNS / run_id
        out: dict[str, Any] = {}
        for name in ("input.json", "run.json", "output.json", "error.txt", "events.jsonl"):
            p = folder / name
            if p.is_file():
                out[name] = self.redact(p.read_text(encoding="utf-8"))[:200_000]
        return out

    def export_pack(self, run_id: str, user: User | None) -> tuple[bytes, str]:
        """A signed-off result as one verifiable bundle (agents/ui/export.py): the report as a Word document,
        the findings as an Excel sheet, the run's whole evidence — its capture and one per assistant run inside
        it — re-chained so the bundle verifies on its own, and a manifest of hashes over the lot. Refused before
        sign-off: an export is a receipt for a result someone has accepted."""
        run = self.own_run(run_id, user)
        if not run.get("accepted"):
            raise ValueError("sign off this result before exporting it")
        if (output := self._output(run_id)) is None:
            raise ValueError("this run has no result to export")
        rows = self.store.run_evidence(run_id)
        if not rows:
            raise ValueError("this run has no evidence captured: nothing to export")
        output = json.loads(self.redact(json.dumps(output)))
        job = self.store.job(run["job_id"]) if run.get("job_id") else None
        if job is not None:
            job = json.loads(self.redact(json.dumps(job, default=str)))
        found = review.items(output) or []
        names = self.store.names()
        lines = review.review(found, self.store.decisions(run["job_id"]) if run.get("job_id") else [])
        for line in lines:
            for d in (line, line["earlier"] or {}):
                if d.get("by"):
                    d["by"] = names.get(d["by"], d["by"])
        files = export.bundle(job=job, run=run, output=output, evidence_rows=rows, lines=lines,
                              signed_off_by=self.redact(names.get(run.get("accepted_by") or "", run.get("accepted_by") or "")),
                              exported_by=self.redact(names.get(user.id, user.id) if user else ""))
        manifest_sha256 = hashlib.sha256(files[export.MANIFEST]).hexdigest()
        self.store.log(user.id if user else None, user.name if user else None, "export_run", run_id,
                       {"manifest_sha256": manifest_sha256})
        return export.zip_bytes(files), run["id"].replace("/", "-") + ".zip"

    SOURCE_ENV = "SOURCE_"
    API_SPECS = ROOT / "agents" / "config" / "apis"

    @staticmethod
    def built_in(server: Any) -> bool:
        """A source that runs inside the Studio (a script or a command): set up by developers in servers.yaml, not here."""
        return bool(server.script or server.command)

    def _changeable(self, name: str) -> Any:
        """The saved source ``name``, refused when it is built in."""
        server = load_servers().get(name)
        if server is not None and self.built_in(server):
            raise PermissionError(f"{name} is built in: it is set up by developers, in servers.yaml")
        return server

    @staticmethod
    def _reachable(url: str, strict: bool = False) -> list:
        """Refuse addresses on the Studio's own machine and link-local ones (a cloud's metadata service). Private
        network addresses stay allowed: that's where a company's own APIs live. Returns the addresses checked; a name
        that doesn't resolve now is let through (looking at it will say so) unless ``strict`` (about to connect).
        The rules are agents/runtime/addresses.py's (an IPv6 form of a forbidden IPv4 address is forbidden too)."""
        return address_rules.check(url, strict, resolver=lambda host: _addresses(host))

    def _spec(self, spec: str) -> str:
        """An API description: an http(s) address, or a file in agents/config/apis (no other file on the server is read)."""
        if spec.startswith(("http://", "https://")):
            self._reachable(spec)
            return spec
        path = Path(spec) if Path(spec).is_absolute() else ROOT / spec
        folder = Path(self.API_SPECS).resolve()
        if not path.resolve().is_relative_to(folder) or path.suffix.lower() not in (".json", ".yaml", ".yml"):
            raise ValueError(f"an API description is an http(s) address, or a .json or .yaml file in {folder.relative_to(ROOT) if folder.is_relative_to(ROOT) else folder}")
        if not path.is_file():
            raise ValueError(f"there is no file {path.name} there")
        return spec

    def _source_entry(self, form: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        """A servers.yaml entry from the Tools page's form. Names of .env variables only, never values; a source added
        here is reached at an address (MCP or REST), never started as a command."""
        name, kind = str(form.get("name", "")).strip(), form.get("kind")
        if not re.match(r"^[a-z][a-z0-9_-]{1,48}$", name):
            raise ValueError("the source's name is 2-49 lower-case letters, digits, - or _, starting with a letter")
        saved = self._changeable(name)
        entry: dict[str, Any] = {"label": str(form.get("label") or name).strip()}
        address = str(form.get("address") or "").strip()

        def env_name(var: str) -> str:
            if re.match(r"^[A-Z][A-Z0-9_]*$", var) and not var.startswith(self.SOURCE_ENV) and (saved is None or var not in saved.env):
                raise ValueError(f"a source added here reads .env variables named {self.SOURCE_ENV}..., such as "
                                 f"{self.SOURCE_ENV}{name.upper().replace('-', '_')}_KEY, so the Studio's own keys are never sent")
            return var

        if address.startswith("$"):
            entry["url_env"] = env_name(address[1:])
        elif address:
            if not re.match(r"^https?://[^\s?#@]+$", address):
                raise ValueError("the address is http(s)://host/path with no query string or user name; an address "
                                 "holding a secret goes in .env, given here as $VARIABLE_NAME")
            self._reachable(address)
            entry["url"] = address
        entry["guarded"] = True
        if kind == "mcp-url":
            if not address:
                raise ValueError("give the server's address, or $VARIABLE_NAME of the .env variable holding it")
            if form.get("path"):
                entry["path"] = str(form["path"]).strip()
        elif kind == "openapi":
            spec = str(form.get("openapi") or "").strip()
            if not spec:
                raise ValueError("give the address (or project file) of the API's OpenAPI description")
            entry["openapi"] = self._spec(spec)
        elif kind == "mcp-command":
            raise PermissionError("a source that runs inside the Studio is built in: developers set it up in servers.yaml")
        else:
            raise ValueError("kind is mcp-url or openapi")
        if form.get("key_env"):
            entry["key_env"] = env_name(str(form["key_env"]).strip())
        if form.get("key_header"):
            entry["key_header"] = str(form["key_header"]).strip()
        return name, entry

    def _draft_server(self, name: str, entry: dict[str, Any]):
        """A Server from an entry not saved yet, checked as the loader checks a saved one."""
        from agents.runtime.servers import _load_servers

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "servers.yaml"
            path.write_text(yaml.safe_dump({"servers": {name: entry}}, sort_keys=False), encoding="utf-8")
            return _load_servers(str(path), -1)[name]

    async def look_source(self, form: dict[str, Any]) -> dict[str, Any]:
        """What a source offers (free: its tools are listed, none is called), next to what is approved and pinned:
        each tool's description, inputs, whether it only reads, and, for an approved tool that changed, what it was."""
        from agents.runtime.registry_edit import snapshot
        from agents.runtime.servers import list_source_tools

        saved = load_servers()
        if form.get("kind"):
            name, entry = self._source_entry(form)
            server = self._draft_server(name, entry)
        else:
            name = str(form.get("name", ""))
            if name not in saved:
                raise ValueError(f"no source {name!r}")
            server, entry = saved[name], None
        registry, pins, before = load_tools(), load_pins().get(name, {}), snapshot(name)
        out: dict[str, Any] = {"name": name, "label": server.label, "kind": server.kind, "where": server.shown, "saved": name in saved,
                               "built_in": self.built_in(server),
                               "missing": server.missing(), "entry": entry, "tools": [], "ok": False}
        if server.missing():
            out["detail"] = f"it needs {', '.join(server.missing())} set in the server's .env first (ask whoever runs the Studio)"
            return out
        try:
            listed = await asyncio.wait_for(list_source_tools(server, timeout=60), 120 if server.command else 60)
        except Exception as e:
            root = e
            while isinstance(root, BaseExceptionGroup) and root.exceptions:
                root = root.exceptions[0]
            out["detail"] = self.redact(f"could not list its tools: {type(root).__name__}: {root}")[:400]
            return out
        if entry is not None and name in saved:
            raise ValueError(f"a source named {name!r} exists: choose another name, or open it from the Tools page")
        if name in saved:
            from agents.runtime.servers import ServerCheck

            save_tool_list(ServerCheck(name, True, "", listed))
        approved = {t.remote: t for t in registry.tools.values() if t.server == name}
        taken = {n: t.server or "ours" for n, t in registry.tools.items() if t.server != name}
        agents = self.agents()
        for t in listed:
            fp, info = listed_fingerprint(t), approved.get(t["name"])
            changed = info is not None and t["name"] in pins and pins[t["name"]] != fp
            called = info.name if info else t["name"]
            out["tools"].append({**t, "approved": info is not None, "label": info.label if info else "", "group": info.group if info else "",
                                 "data": list(info.data) if info else [], "pinned": t["name"] in pins and not changed, "changed": changed,
                                 "before": before.get(t["name"]) if changed else None,
                                 "as": info.name if info and info.name != t["name"] else None,
                                 "clash": taken.get(t["name"]) if not info else None,
                                 "used_by": [a["name"] for a in agents if called in (a.get("raw") or {}).get("tools", [])]})
        gone = sorted(set(approved) - {t["name"] for t in listed})
        out.update(ok=True, gone=gone, detail=f"{len(listed)} tools listed" + (f"; approved but no longer offered: {gone}" if gone else ""))
        return out

    def save_source(self, form: dict[str, Any]) -> dict[str, Any]:
        from agents.runtime.registry_edit import upsert_source

        name, entry = self._source_entry(form)
        if name in load_servers() and not form.get("overwrite"):
            raise ValueError(f"a source named {name!r} exists")
        upsert_source(name, entry)
        return {"saved": name}

    async def approve_source(self, name: str, group: str, chosen: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Make ``chosen`` the source's approved tools, pinned as the source lists them now."""
        from agents.runtime.registry_edit import approve
        from agents.runtime.servers import list_source_tools

        server = self._changeable(name)
        if server is None:
            raise ValueError(f"save the source {name!r} first")
        if not isinstance(chosen, dict) or not all(isinstance(v, dict) for v in chosen.values()):
            raise ValueError("tools is {tool: {label, data, changes_ok}}")
        for tool, spec in chosen.items():
            if not str(spec.get("label") or "").strip():
                raise ValueError(f"{tool}: give it a label people see")
            if len(str(spec["label"]).strip()) > 80:
                raise ValueError(f"{tool}: keep its label to 80 characters")
        approved = {t.remote: n for n, t in load_tools().tools.items() if t.server == name}
        used = {n: [a["name"] for a in self.agents() if n in (a.get("raw") or {}).get("tools", [])] for r, n in approved.items() if r not in chosen}
        if used := {n: u for n, u in used.items() if u}:
            raise ValueError("still used, so they can't be withdrawn: " + "; ".join(f"{n} by {', '.join(u)}" for n, u in used.items()))
        try:
            listed = await asyncio.wait_for(list_source_tools(server, timeout=60), 60)
            reached = True
        except Exception:
            listed, reached = saved_tool_list(name)[0] or [], False
            if set(chosen) - set(approved) or not set(chosen) <= {t["name"] for t in listed}:
                raise ValueError(f"{name} can't be reached just now, so nothing new can be approved; withdrawing works")
        by_name = {t["name"]: t for t in listed}
        for tool, spec in chosen.items():
            if tool in by_name and by_name[tool].get("read_only") is not True and spec.get("changes_ok") is not True:
                raise ValueError(f"{tool} may change things: approving it needs changes_ok, the acknowledgement that it may")
        result = approve(name, group.strip() or server.label, chosen, listed)
        if reached:
            from agents.runtime.servers import ServerCheck

            save_tool_list(ServerCheck(name, True, "", listed))
        return result

    def remove_source(self, name: str) -> dict[str, Any]:
        from agents.runtime.registry_edit import remove_source

        self._changeable(name)
        if any(t.server == name for t in load_tools().tools.values()):
            raise ValueError("withdraw its approved tools first")
        remove_source(name)
        return {"removed": name}

    async def try_source_tool(self, name: str, tool: str, args: dict[str, Any]) -> Any:
        """Call one approved, pinned tool of a source once, as a run would (pins, size limit), with no model."""
        from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
        from pydantic_ai.models.function import FunctionModel

        from agents.outputs.answer import ANSWER
        from agents.runtime import AgentRequest, AgentSpec

        info = load_tools().tools.get(tool)
        if info is None or info.server != name:
            raise ValueError(f"{tool!r} is not an approved tool of {name!r}")
        server, got = load_servers()[name], {}

        def model(messages, call_info):
            returned = [p for m in messages for p in getattr(m, "parts", []) if isinstance(p, (ToolReturnPart,)) or type(p).__name__ == "RetryPromptPart"]
            if not returned:
                return ModelResponse(parts=[ToolCallPart(tool, args)])
            got["result"] = getattr(returned[-1], "content", None)
            return ModelResponse(parts=[ToolCallPart(call_info.output_tools[0].name, {"answer": "tried"})])

        spec = AgentSpec(name="try-tool", input_model=AgentRequest, output_model=ANSWER.model, tool_allowlist=frozenset({tool}),
                         system_prompt="Try the tool.", max_retries=1)
        toolset = server_toolset(server, [tool], load_pins().get(name, {}))
        await run_agent(spec, {"request": "try"}, model=FunctionModel(model), toolsets=[toolset])
        return got.get("result")

    async def try_tool(self, name: str, args: dict[str, Any], upload_ids: list[str]) -> Any:
        """Call one of our free tools directly, without a model. Tools that run an assistant are not offered."""
        groups, _ = self.tool_groups()
        free = {t["name"] for g in groups if not g["paid"] for t in g["tools"] if t["source"] == "ours" and t["available"]}
        if name not in free:
            raise ValueError(f"{name!r} can't be tried here; free local tools: {sorted(free)}")
        for toolset in self._local_toolsets(self._files(upload_ids)):
            if name in provided(toolset):
                result = provided(toolset)[name].function(**args)
                return await result if inspect.isawaitable(result) else result
        raise ValueError(f"no tool {name!r}")


def _title(request: str | None, files: dict[str, Path], agent: str) -> str:
    """A job's name until someone renames it: the request's first line, or the files."""
    first = (request or "").strip().splitlines()[0] if (request or "").strip() else ""
    return _cut(first) or _cut(", ".join(sorted(files))) or agent


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _addresses(host: str) -> set:
    """The addresses a host name resolves to now (an address: itself)."""
    return address_rules.resolve(host)


def _pinned(url: str, reachable) -> tuple[str, dict[str, str], dict[str, Any]]:
    """Where to post ``url`` so that the connection goes to an address just checked: the url with the host replaced by
    that address, the Host header, and for https the name the certificate must carry (so TLS still checks the name)."""
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url)
    host = parts.hostname or ""
    checked = reachable(url, strict=True)
    if _is_address(host) or not checked:
        return url, {}, {}
    ip = checked[0]
    netloc = (f"[{ip}]" if ip.version == 6 else str(ip)) + (f":{parts.port}" if parts.port else "")
    if "@" in parts.netloc:
        netloc = parts.netloc.rsplit("@", 1)[0] + "@" + netloc
    target = urlunsplit(parts._replace(netloc=netloc))
    return target, {"Host": parts.netloc.rsplit("@", 1)[-1]}, ({"sni_hostname": host} if parts.scheme == "https" else {})


TEXT_LIMITS = {"prompt": 50_000, "description": 2_000, "example": 4_000}

TEXT_TYPES = ("csv", "txt", "md", "json")
PROGRAMS = (b"\x7fELF", b"\xca\xfe\xba\xbe", b"\xfe\xed\xfa", b"\xcf\xfa\xed\xfe", b"#!/")


def _said(text: str) -> str:
    """A request without the spaces and invisible characters around it: only those is an empty request."""
    import unicodedata

    edge = lambda ch: ch.isspace() or unicodedata.category(ch) == "Cf"
    start, end = 0, len(text)
    while start < end and edge(text[start]):
        start += 1
    while end > start and edge(text[end - 1]):
        end -= 1
    return text[start:end]


def _windows_program(data: bytes) -> bool:
    """A Windows program: MZ, then at the offset its header names, PE. (A text starting "MZ," is a country code.)"""
    if not data.startswith(b"MZ") or len(data) < 0x40:
        return False
    at = int.from_bytes(data[0x3C:0x40], "little")
    return data[at:at + 4] == b"PE\x00\x00"


def _content_problem(name: str, data: bytes) -> str | None:
    """Why a file's content is not what its name says, or None: an .xlsx or .docx is a zip, a .pdf starts as one, and
    a text file is text, not a program renamed. The tools read files as data; this keeps a renamed program out."""
    kind = name.rsplit(".", 1)[-1].lower()
    if kind in ("xlsx", "docx") and not data.startswith(b"PK\x03\x04"):
        return f"{name} is not a .{kind} file (its content is not an Office document)"
    if kind == "pdf" and b"%PDF-" not in data[:1024]:
        return f"{name} is not a PDF"
    if kind in TEXT_TYPES:
        if data.startswith(PROGRAMS) or _windows_program(data):
            return f"{name} holds a program, not text"
        if b"\x00" in data[:8192] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            return f"{name} is not a text file"
    return None


def _same_origin(request: Request) -> bool:
    """A change sent by a browser comes from the Studio's own page: its Origin, when it sends one, is this address
    (as the browser reached it, so also behind a proxy that passes Host on). A machine sends none."""
    from urllib.parse import urlsplit

    origin = request.headers.get("origin")
    if not origin:
        return True
    host = urlsplit(origin).netloc.lower()
    return bool(host) and host in {h.strip().lower() for h in (request.headers.get("host"), request.headers.get("x-forwarded-host")) if h}


class Exists(ValueError):
    """What is being created exists already (answered 409, as for an assistant)."""


def _input_problem(e: ValidationError) -> str:
    """Why an input was refused, in a sentence per field rather than pydantic's report."""
    said = []
    for x in e.errors()[:5]:
        where = ".".join(str(p) for p in x["loc"]) or "the input"
        if where == "request" and x["type"] in ("string_too_short", "missing"):
            said.append("the request is empty: say what you need")
        else:
            said.append(f"{where}: {x['msg']}")
    return "; ".join(said)


def _is_address(host: str) -> bool:
    import ipaddress

    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def may_certify_pack(user: User, pack: str) -> bool:
    """Evaluating a pack's agent certifies it for everyone: its owners (whatever their role) or the pack superadmin."""
    return user.can("packs") or user.owns(pack)


def may_change_pack(user: User, pack: str) -> bool:
    """A pack's agents, skills and test cases are its shipped files: they change only through the pack's owners, or
    someone with the packs permission (the pack superadmin). The admin role alone doesn't overwrite a pack."""
    return user.can("builder") and (user.can("packs") or user.owns(pack))


def _cut(text: str, most: int = 80) -> str:
    """At most ``most`` characters, cut at a word, with an ellipsis when cut."""
    return text if len(text) <= most else text[:most - 1].rsplit(" ", 1)[0].rstrip(" ,.;:") + "…"


def _plain(e: BaseException) -> str:
    """Why a run failed, in words a person reads first; the technical detail follows."""
    kind = type(e).__name__
    lead = {"UsageLimitExceeded": "It hit one of its limits (model requests, tokens or cost) before finishing",
            "UnexpectedModelBehavior": "The model kept giving results that failed the agent's checks, so it stopped"}.get(kind)
    return f"{lead}. Detail: {kind}: {e}" if lead else f"{kind}: {e}"


def known_model(model: str) -> bool:
    """A model this Studio can run on: one it always offers, or one of a provider it knows."""
    return model in MODELS or model.split(":")[0] in {"openai", "anthropic", "ollama", *load_gateways()}


def _requests(events: list[dict[str, Any]]) -> int:
    return sum(int(e.get("requests") or 0) for e in events if e.get("type") in ("run_end", "run_failed"))


def _job_kind(job: dict[str, Any]) -> str:
    """A job's kind; one from before kinds were kept is an evaluation if its title says so."""
    return job.get("kind") or ("evaluation" if str(job.get("title", "")).startswith("Evaluation of ") else "work")


def _part_line(p: dict[str, Any]) -> dict[str, Any]:
    return {"name": p["name"], "key": p["key"], "status": p["status"], "cost": p["cost"], "error": p["error"]}


def _callback(raw: Any, reachable) -> dict[str, Any] | None:
    """A run's callback as given: ``{"url": "http(s)://...", "secret": "..."}`` (the secret optional), checked."""
    if raw in (None, "", {}):
        return None
    if not isinstance(raw, dict) or not isinstance(raw.get("url"), str):
        raise ValueError('callback is {"url": "https://...", "secret": "..."} (the secret optional)')
    url, secret = raw["url"].strip(), raw.get("secret")
    if not url.startswith(("http://", "https://")) or len(url) > 2000:
        raise ValueError("callback: the url is an http(s) address")
    if secret is not None and (not isinstance(secret, str) or not 1 <= len(secret) <= 200):
        raise ValueError("callback: the secret is up to 200 characters")
    if unknown := set(raw) - {"url", "secret"}:
        raise ValueError(f"callback: unknown fields {sorted(unknown)}")
    reachable(url)
    return {"url": url, "secret": secret or None}


class _Abandon(Exception):
    """Why a run a stopped Studio left is failed rather than started again."""


STOPPED_RUNNING = ("The Studio stopped while this run was going. It wasn't started again, because it may already have used its tools "
                   "or the model: start it again if it is still needed.")
STOPPED_WAITING = "The Studio stopped while this run was waiting, and it couldn't be started again: "
STOPPED_CONTINUING = "The Studio stopped while this run was going, and it couldn't be carried on: "


def _served(events: list[dict[str, Any]]) -> str | None:
    """Which model ids answered the run itself (not the runs inside its tools), from its run_end or run_failed."""
    served = next((e.get("served") for e in reversed(events) if e.get("type") in ("run_end", "run_failed") and e.get("depth") == 1), None)
    return ",".join(served) if served else None


def create_app(studio: Studio) -> Starlette:
    def guarded(handler, need: str = "user", log: str | None = None):
        """``need``: the role the call takes (agents/ui/users.py). ``log``: the action it is recorded as, when it worked."""
        async def wrapper(request: Request):
            bearer = request.headers.get("authorization", "")
            if bearer.lower().startswith("bearer "):
                user = studio.caller(bearer[7:])
                if user is None:
                    return JSONResponse({"error": "the token is unknown or revoked"}, status_code=401)
            else:
                user = studio.auth.user(request.cookies)
            if user is None:
                return JSONResponse({"error": "sign in first", "signin": "/auth/login"}, status_code=401)
            if not user.can(need):
                why = "the permission to manage tools" if need == "tools" else f"the {need} role"
                return JSONResponse({"error": f"this needs {why}; {user.name} is a {user.role}"}, status_code=403)
            studio.saw(user)
            request.state.user = user
            if request.method not in ("GET", "HEAD", "OPTIONS") and not _same_origin(request):
                return JSONResponse({"error": "a change sent from another site is refused"}, status_code=403)
            try:
                if request.method == "POST" and not request.headers.get("content-type", "").startswith("multipart/"):
                    if (await request.body()).strip():
                        try:
                            body = await request.json()
                        except ValueError:
                            body = None
                        if not isinstance(body, dict):
                            return JSONResponse({"error": "send a JSON object"}, status_code=400)
                response = await handler(request)
                if log and response.status_code < 300:
                    await studio.record(user, log, request)
                return response
            except PermissionError as e:
                return JSONResponse({"error": studio.redact(str(e))[:1500]}, status_code=403)
            except Exists as e:
                return JSONResponse({"error": studio.redact(str(e))[:1500]}, status_code=409)
            except (DefinitionError, ValueError, TypeError) as e:
                msg = studio.redact(f"{e}")[:1500]
                studio.log_error(f"{request.method} {request.url.path}", msg, refused=True)
                return JSONResponse({"error": msg}, status_code=400)
            except Exception as e:
                msg = studio.redact(f"{type(e).__name__}: {e}")[:1500]
                studio.log_error(f"{request.method} {request.url.path}", msg)
                return JSONResponse({"error": msg}, status_code=500)
        return wrapper

    async def asset(request: Request):
        """An image beside the page (the brand's logo and icons): by name, images only, nothing outside the folder."""
        name = request.path_params["name"]
        folder = Path(load_brand()["folder"]).resolve()
        path = (folder / name).resolve()
        if path.parent != folder or path.suffix.lower() not in {".png", ".svg", ".ico"} or not path.is_file():
            return JSONResponse({"error": "not found"}, status_code=404)
        return FileResponse(path, headers={"Cache-Control": "max-age=86400"})

    async def index(request: Request):
        if studio.auth.user(request.cookies) is None:
            return RedirectResponse("/auth/login", status_code=303)
        brand = load_brand()
        public = {k: brand[k] for k in ("short", "product", "organisation")}
        public["mark"] = f"/brand/{brand['mark']}" if brand["mark"] else ""
        title = " ".join(x for x in (brand["short"], brand["product"]) if x)
        page = (STATIC / "index.html").read_text(encoding="utf-8")
        page = page.replace("<title>Agent Studio</title>", f"<title>{html.escape(title)}</title>", 1)
        page = page.replace("/*BRAND*/{}", json.dumps(public).replace("<", "\\u003c"), 1)
        return HTMLResponse(page)

    def signin_failed(why: str, status: int = 401) -> HTMLResponse:
        brand = load_brand()
        logo = (f"<img src='/brand/{html.escape(brand['logo'])}' alt='{html.escape(brand['organisation'])}' width=128 "
                "style='background:#fff;border-radius:8px;padding:6px'>") if brand["logo"] else ""
        return HTMLResponse(
            "<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>Sign-in</title><link rel=icon href='/brand/favicon-32.png'>"
            "<body style='margin:0;min-height:100vh;display:grid;place-items:center;background:#0f172a;color:#e2e8f0;"
            "font-family:system-ui,-apple-system,sans-serif'><div style='width:min(420px,calc(100vw - 32px));background:#1e293b;"
            "padding:32px;border-radius:12px;text-align:center'>" + logo +
            f"<p style='font-size:12px;font-weight:600;letter-spacing:.12em;color:#94a3b8;margin:6px 0 22px'>{html.escape(brand['product'].upper())}</p>"
            f"<h1 style='font-size:18px'>Sign-in did not work</h1><p style='color:#94a3b8'>{html.escape(why)}</p>"
            "<a href='/auth/login' style='display:block;background:#7c3aed;color:#fff;padding:10px;border-radius:6px;"
            "text-decoration:none;margin-top:18px'>Try again</a></div>", status_code=status)

    async def signin(request: Request):
        auth = studio.auth
        if auth.mode != "oidc":
            return RedirectResponse("/", status_code=303)
        try:
            url, pending = await auth.oidc.begin()
        except SignInError as e:
            return signin_failed(str(e), 503)
        response = RedirectResponse(url, status_code=303)
        response.set_cookie(SIGNIN_COOKIE, auth.sessions.sign(pending, 600), max_age=600, path="/auth", httponly=True, samesite="lax",
                            secure=auth.secure)
        return response

    async def callback(request: Request):
        auth, q = studio.auth, request.query_params
        if auth.mode != "oidc":
            return RedirectResponse("/", status_code=303)
        if q.get("error"):
            return signin_failed(q.get("error_description") or q["error"])
        try:
            claims = await auth.oidc.finish(q.get("code", ""), q.get("state", ""), auth.sessions.read(request.cookies.get(SIGNIN_COOKIE)))
            user = from_claims(claims, auth.config, auth.oidc.client_id)
        except SignInError as e:
            return signin_failed(str(e))
        studio.saw(user, again=True)
        studio.store.log(user.id, user.name, "sign_in", None, {"role": user.role, "packs": list(user.packs)})
        response = RedirectResponse("/", status_code=303)
        response.delete_cookie(SIGNIN_COOKIE, path="/auth")
        response.set_cookie(**auth.cookie(user))
        return response

    async def me(request: Request):
        auth = studio.auth
        return JSONResponse({"user": request.state.user.public(), "mode": auth.mode,
                             "dev_users": [u.public() for u in auth.config.dev_users] if auth.mode == "dev" else []})

    async def dev_signin(request: Request):
        try:
            body = await request.json()
            user = studio.auth.dev_user(str((body if isinstance(body, dict) else {}).get("user") or ""))
        except PermissionError as e:
            return JSONResponse({"error": str(e)}, status_code=403)
        except ValueError as e:
            return JSONResponse({"error": str(e)}, status_code=400)
        studio.saw(user, again=True)
        studio.store.log(user.id, user.name, "sign_in", None, {"role": user.role, "dev": True})
        response = JSONResponse({"user": user.public()})
        response.set_cookie(**studio.auth.cookie(user))
        return response

    async def signout(request: Request):
        auth = studio.auth
        back = (auth.oidc.redirect_uri.rsplit("/auth/callback", 1)[0] + "/") if auth.oidc else "/"
        response = JSONResponse({"redirect": await auth.oidc.logout_url(back) if auth.oidc else None})
        response.delete_cookie(SESSION_COOKIE, path="/")
        return response

    def activity_rows(q, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        """The action log as people read it, filtered as the Activity page asks: who, what kind, which agent, when."""
        from agents.ui.activity import GROUPS, link, sentence

        what = q.get("what") or ""
        if what and what not in GROUPS:
            raise ValueError(f"what is one of: {', '.join(GROUPS)}")

        def at(name: str) -> datetime | None:
            try:
                return datetime.fromtimestamp(float(q[name]), timezone.utc) if q.get(name) else None
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"{name} is a time") from None

        rows, total = studio.store.activity(who=q.get("who") or None, kinds=GROUPS.get(what), about=q.get("agent") or None,
                                            since=at("from"), until=at("to"), limit=limit, offset=offset)
        names, agents = studio.store.names(), {p.stem for p in definition_files(studio.folder)}
        work = studio.store.work_of_runs(sorted({r["target"] for r in rows if "/" in (r.get("target") or "")}))
        return [{"created_at": r["created_at"], "who": names.get(r.get("user_id") or "", r.get("user_name") or ""), "did": sentence(r, work),
                 "action": r["action"], "target": r.get("target"), "link": link(r, work, agents)} for r in rows], total

    async def activity_log(request: Request):
        from agents.ui.activity import GROUPS

        q, per = request.query_params, 50
        try:
            page = max(1, int(q.get("page") or 1))
        except ValueError:
            raise ValueError("page is a number") from None
        rows, total = activity_rows(q, per, (page - 1) * per)
        people = [{"id": u["id"], "name": u["name"]} for u in studio.store.users()] + [{"id": "scheduler", "name": "The scheduler"}]
        return JSONResponse({"rows": rows, "total": total, "page": page, "per_page": per, "people": people, "groups": list(GROUPS),
                             "agents": sorted(p.stem for p in definition_files(studio.folder))})

    async def activity_csv(request: Request):
        from agents.ui.activity import as_csv

        rows, total = activity_rows(request.query_params, 20000, 0)
        name = f"studio-activity-{time.strftime('%Y%m%d-%H%M')}.csv"
        return Response("\ufeff" + as_csv(rows), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="{name}"', "X-Rows": str(len(rows)), "X-Total": str(total)})

    async def users(request: Request):
        config, oidc = studio.auth.config, studio.auth.oidc
        console = None
        if oidc is not None and "/realms/" in oidc.issuer:
            base, realm = oidc.issuer.split("/realms/", 1)
            console = f"{base}/admin/master/console/#/{realm.split('/')[0]}/users"
        return JSONResponse({"users": studio.store.users(), "actions": studio.store.actions(limit=200),
                             "directory": {"mode": config.mode, "console": console, "roles": {k: list(v) for k, v in config.roles.items()},
                                           "permissions": {k: list(v) for k, v in config.permissions.items()}}})

    async def policy_preview(request: Request):
        return JSONResponse(studio.policy_impact(await request.json()))

    async def policy_save(request: Request):
        return JSONResponse(studio.save_policy(await request.json(), request.state.user))

    async def parts(request: Request):
        await asyncio.to_thread(listed_models)
        return JSONResponse(studio.parts())

    SHOWN = ("name", "title", "description", "example", "model", "tools", "limits")

    async def agents(request: Request):
        out = studio.agents(request.state.user)
        if not request.state.user.can("builder"):
            out = [a for a in out if a.get("for_everyone")]
            for a in out:
                a["raw"] = {k: v for k, v in (a.get("raw") or {}).items() if k in SHOWN}
                for k in ("yaml", "file", "domain_text"):
                    a.pop(k, None)
        return JSONResponse(out)

    async def preview(request: Request):
        text, error = studio.to_yaml(await request.json())
        return JSONResponse({"yaml": text, "error": error})

    async def save(request: Request):
        form = await request.json()
        text, error = studio.to_yaml(form)
        if error:
            return JSONResponse({"yaml": text, "error": error}, status_code=400)
        path = studio.home(form["name"].strip())
        pack = pack_of(path)
        if pack is not None and not may_change_pack(request.state.user, pack.name):
            return JSONResponse({"yaml": text, "error": f"{form['name']} comes with the {pack.label} pack, which only its owners "
                                 "change; make a copy to change your own"}, status_code=403)
        if path.exists() and not form.get("overwrite"):
            return JSONResponse({"yaml": text, "error": f"an assistant named {form['name']!r} exists"}, status_code=409)
        path.write_text(text, encoding="utf-8")
        return JSONResponse({"yaml": text, "error": None, "saved": path.name})

    async def schedules(request: Request):
        return JSONResponse(json.loads(json.dumps(studio.schedules(request.path_params["name"], request.state.user), default=str)))

    async def save_schedule(request: Request):
        view = studio.save_schedule(request.path_params["name"], await request.json(), request.state.user)
        return JSONResponse(json.loads(json.dumps(view, default=str)))

    async def switch_schedule(request: Request):
        body = await request.json()
        return JSONResponse(json.loads(json.dumps(studio.switch_schedule(request.path_params["sid"], body.get("enabled"), request.state.user), default=str)))

    async def delete_schedule(request: Request):
        return JSONResponse(studio.delete_schedule(request.path_params["sid"], request.state.user))

    async def share(request: Request):
        body = await request.json()
        return JSONResponse(studio.share(request.path_params["name"], body.get("ready")))

    async def duplicate(request: Request):
        body = await request.json()
        return JSONResponse({"name": studio.duplicate(request.path_params["name"], str(body.get("name") or ""))})

    async def skills(request: Request):
        user = request.state.user
        return JSONResponse([k for k in studio.skill_list(user) if user.can("builder") or (k["pack"] and user.owns(k["pack"]))])

    async def save_skill(request: Request):
        return JSONResponse(studio.save_skill(await request.json(), request.state.user))

    async def delete_skill(request: Request):
        body = await request.json() if request.headers.get("content-length") not in (None, "0") else {}
        pack = str(body.get("pack") or "").strip() or None
        return JSONResponse(studio.delete_skill(request.path_params["name"], pack, request.state.user))

    async def cases(request: Request):
        return JSONResponse(studio.case_list(request.path_params["name"]))

    async def save_cases(request: Request):
        body = await request.json()
        return JSONResponse(studio.save_cases(request.path_params["name"], body.get("cases") or [], request.state.user))

    async def evals(request: Request):
        return JSONResponse(json.loads(json.dumps(studio.eval_state(request.path_params["name"], request.state.user), default=str)))

    async def run_evals(request: Request):
        body = await request.json()
        cap = float(body["max_cost"]) if body.get("max_cost") not in (None, "") else 1.0
        if not 0.01 <= cap <= 20:
            raise ValueError("stop at: between $0.01 and $20")
        if body.get("model") and not known_model(str(body["model"])):
            raise ValueError(f"model: {str(body['model'])[:80]!r} is not one this Studio knows ({', '.join(MODELS)} or a model of the platform)")
        state = studio.start_evals(request.path_params["name"], body.get("model") or None, cap, user=request.state.user)
        return JSONResponse(state)

    async def upload(request: Request):
        form = await request.form()
        f = form.get("file")
        if f is None or not hasattr(f, "filename"):
            raise ValueError("no file")
        name = Path(f.filename or "").name
        if not re.match(rf"^[\w .()-]{{1,120}}\.({'|'.join(UPLOAD_TYPES)})$", name, re.I):
            raise ValueError(f"upload a file of one of these types: {', '.join('.' + t for t in UPLOAD_TYPES)}")
        data = await f.read()
        if len(data) > MAX_UPLOAD:
            raise ValueError("file is larger than 20 MB")
        if problem := _content_problem(name, data):
            raise ValueError(problem)
        uid = pysecrets.token_hex(8)
        (UPLOADS / uid).mkdir(parents=True)
        (UPLOADS / uid / name).write_bytes(data)
        return JSONResponse({"id": uid, "name": name, "bytes": len(data)})

    async def start(request: Request):
        body = await request.json()
        run = studio.start(body.get("agent", ""), body.get("request"), body.get("uploads", []), body.get("model"), body.get("input"),
                           job=body.get("job") or None, parent=body.get("parent") or None, user=request.state.user,
                           callback=body.get("callback"))
        request.state.target = run.id
        return JSONResponse({"id": run.id, "job": run.job})

    async def run_status(request: Request):
        """Where a run stands; ``?wait=N`` waits up to N seconds (at most 60) for it to finish first."""
        rid = run_id(request)
        wait = min(max(int(request.query_params.get("wait") or 0), 0), 60)
        live = studio.runs.get(rid)
        if wait and live is not None and not live.done and getattr(live, "task", None) is not None:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(live.task), wait)
        return JSONResponse(studio.run_status(rid, request.state.user))

    async def tokens(request: Request):
        return JSONResponse(studio.tokens())

    async def create_token(request: Request):
        body = await request.json()
        return JSONResponse(studio.create_token(body.get("name"), str(body.get("role") or "user"), request.state.user))

    async def revoke_token(request: Request):
        tid = request.path_params["tid"]
        studio.store.revoke_token(tid)
        request.state.target = tid
        return JSONResponse({"revoked": tid})

    async def jobs(request: Request):
        return JSONResponse(studio.jobs(request.state.user))

    async def job(request: Request):
        return JSONResponse(studio.job(request.path_params["job"], request.state.user))

    async def accept_part(request: Request):
        body = await request.json()
        studio.job(request.path_params["job"], request.state.user, acting=True)
        studio.store.accept_part(request.path_params["job"], int(request.path_params["part"]), bool(body.get("accepted")),
                                 by=request.state.user.id)
        return JSONResponse({"ok": True})

    async def accept_run(request: Request):
        body = await request.json()
        studio.sign_off(run_id(request), bool(body.get("accepted")), request.state.user)
        return JSONResponse({"ok": True})

    async def decide(request: Request):
        body = await request.json()
        return JSONResponse(studio.decide(request.path_params["job"], str(body.get("run") or ""), str(body.get("key") or ""),
                                          str(body.get("decision") or ""), body.get("reason"), request.state.user))

    async def agent_metrics_view(request: Request):
        days = request.query_params.get("days") or str(Studio.METRIC_DAYS)
        if not days.isdigit():
            raise ValueError("days: a whole number of days, 1 to 365")
        return JSONResponse(studio.metrics(request.path_params["name"], int(days)))

    async def signals_view(request: Request):
        return JSONResponse({"signals": studio.signals(request.query_params.get("agent") or None)})

    async def activity(request: Request):
        """What was done to one assistant: saved, its test cases written, evaluated. An admin also sees what was done to
        its runs (signed off, decided); to anyone else those stay private, like the runs."""
        name, everyone = request.path_params["name"], request.state.user.can("admin")
        names = studio.store.names()
        return JSONResponse([{**a, "user_name": names.get(a["user_id"] or "", a["user_name"])}
                             for a in studio.store.actions(limit=100, **({"about": name} if everyone else {"target": name}))])

    async def history(request: Request):
        return JSONResponse(studio.history(request.state.user))

    async def load(request: Request):
        return JSONResponse(studio.load())

    def run_id(request: Request) -> str:
        """The run a call names; refused unless it is the caller's own (or they are an admin)."""
        rid = f"{request.path_params['agent']}/{request.path_params['folder']}"
        if not RUN_ID.match(rid):
            raise ValueError("bad run id")
        studio.own_run(rid, request.state.user)
        return rid

    async def events(request: Request):
        rid = run_id(request)
        live = studio.runs.get(rid)

        async def stream():
            if live is not None:
                async for line in live.follow():
                    yield {"data": line}
            else:
                path = RUNS / rid / "events.jsonl"
                if path.is_file():
                    for line in path.read_text(encoding="utf-8").splitlines():
                        yield {"data": line}
            yield {"event": "end", "data": "{}"}

        return EventSourceResponse(stream())

    async def status(request: Request):
        await asyncio.to_thread(listed_models)
        return JSONResponse(studio.status())

    async def run_input(request: Request):
        return JSONResponse(studio.run_input(run_id(request)))

    async def run_result(request: Request):
        return JSONResponse(studio.run_result(run_id(request)))

    async def run_files(request: Request):
        return JSONResponse(studio.run_files(run_id(request)))

    async def tool_calls(request: Request):
        return JSONResponse(studio.store.tool_calls(run_id(request)))

    async def run_evidence(request: Request):
        return JSONResponse(studio.run_evidence(run_id(request)))

    async def run_evidence_lines(request: Request):
        rid = run_id(request)
        records = [to_json_line(ChainRecord(seq=r["seq"], previous=r["previous"] or GENESIS,
                                            payload=r["payload"], hash=r["hash"]))
                   for r in studio.store.run_evidence(rid)]
        return Response("\n".join(records) + ("\n" if records else ""), media_type="application/x-ndjson")

    async def evidence_check(request: Request):
        user = request.state.user
        if not user.can("admin"):
            return JSONResponse({"error": f"this needs the admin role; {user.name} is a {user.role}"}, status_code=403)
        return JSONResponse(await asyncio.to_thread(studio.store.chain_check))

    async def export_run(request: Request):
        rid = run_id(request)
        body, name = await run_in_threadpool(studio.export_pack, rid, request.state.user)
        return Response(body, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{quote(name, safe="")}"'})

    async def export_check(request: Request):
        # how the holder of a bundle confirms it against the Studio that issued it: the export_run
        # ledger entry carries the manifest's sha256, which the holder cannot recompute onto other content
        manifest_sha256 = request.query_params.get("manifest_sha256", "").strip()
        found = studio.store.export_of_manifest(manifest_sha256) if manifest_sha256 else None
        if found is None:
            return JSONResponse({"found": False, "manifest_sha256": manifest_sha256 or None})
        return JSONResponse({"found": True, "manifest_sha256": manifest_sha256, "run": found.get("target"),
                             "exported_by": found.get("user_name"), "exported_at": found.get("created_at")})

    async def servers(request: Request):
        return JSONResponse(studio.servers())

    async def check(request: Request):
        return JSONResponse(await studio.check_servers())

    async def try_tool(request: Request):
        body = await request.json()
        started = time.perf_counter()
        result = await studio.try_tool(str(body.get("tool", "")), body.get("args") or {}, body.get("uploads") or [])
        text = studio.redact(json.dumps(result, indent=2, default=str))
        return JSONResponse({"result": text[:100_000], "ms": int((time.perf_counter() - started) * 1000)})

    async def look_source(request: Request):
        return JSONResponse(json.loads(studio.redact(json.dumps(await studio.look_source(await request.json()), default=str))))

    async def save_source(request: Request):
        return JSONResponse(studio.save_source(await request.json()))

    async def approve_source(request: Request):
        body = await request.json()
        return JSONResponse(await studio.approve_source(request.path_params["name"], str(body.get("group") or ""), body.get("tools") or {}))

    async def remove_source(request: Request):
        return JSONResponse(studio.remove_source(request.path_params["name"]))

    async def try_source_tool(request: Request):
        body = await request.json()
        started = time.perf_counter()
        result = await studio.try_source_tool(request.path_params["name"], str(body.get("tool", "")), body.get("args") or {})
        text = studio.redact(result if isinstance(result, str) else json.dumps(result, indent=2, default=str))
        return JSONResponse({"result": text[:100_000], "ms": int((time.perf_counter() - started) * 1000)})

    async def health(request: Request):
        """Liveness: the process is up. It says nothing about dependencies and carries no data, so it is left open -
        a probe must reach it without signing in, and there is nothing in it to protect."""
        return JSONResponse({"status": "ok"})

    async def ready(request: Request):
        """Readiness: the database - the one dependency every route shares - answers a trivial query. The answer says
        only whether it is ready, never why not, so this is left open like the liveness probe without a leak."""
        try:
            await asyncio.to_thread(studio.store.ready)
        except Exception as e:
            log.error("readiness: the database did not answer (%s)", type(e).__name__)
            return JSONResponse({"status": "unavailable", "database": "unreachable"}, status_code=503)
        return JSONResponse({"status": "ok", "database": "ok"})

    async def metrics_view(request: Request):
        """The Studio's figures in Prometheus text format (agents/ui/prometheus.py). Behind sign-in - a bearer token
        is how a scraper signs in - because they say how much work every assistant and every user has been doing
        together, which run history already only shows to a signed-in caller. The labels name no assistant, model
        or person, so the page carries no user content."""
        def gather(reserved: float) -> str:
            now = time.time()
            runs = studio.store.metric_runs(datetime.fromtimestamp(now - Studio.METRIC_DAYS * 86400, timezone.utc))
            return prometheus.render(runs, window_days=Studio.METRIC_DAYS, daily_budget=studio.daily_budget,
                                     spent_today=studio.spent_today(), reserved=reserved)
        # reserved() reads the run book the event loop keeps; it stays on the loop, the database does not.
        return Response(await asyncio.to_thread(gather, studio.reserved()),
                        media_type="text/plain; version=0.0.4; charset=utf-8")

    @contextlib.asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(studio.scheduler())
        if durable.mode() == "dbos":
            durable.launch(studio, durable.system_db(RUNS))
        keeper = asyncio.create_task(studio.keeper())
        try:
            yield
        finally:
            task.cancel()
            keeper.cancel()
            await studio.shutdown()

    g = guarded
    B, A, T = "builder", "admin", "tools"
    async def no_such(request: Request, exc: Exception):
        """Errors are JSON everywhere, an unknown address or method included."""
        code = getattr(exc, "status_code", 404)
        what = "no such address" if code == 404 else f"{request.method} is not how this address is used" if code == 405 else "refused"
        return JSONResponse({"error": f"{what}: {request.url.path}"}, status_code=code)

    return Starlette(lifespan=lifespan, exception_handlers={404: no_such, 405: no_such}, routes=[
        Route("/", index),
        Route("/healthz", health),
        Route("/readyz", ready),
        Route("/metrics", g(metrics_view, "user")),
        Route("/brand/{name}", asset),
        Route("/auth/login", signin),
        Route("/auth/callback", callback),
        Route("/api/me", g(me)),
        Route("/api/auth/dev", dev_signin, methods=["POST"]),
        Route("/api/auth/logout", signout, methods=["POST"]),
        Route("/api/users", g(users, A)),
        Route("/api/tokens", g(tokens, A)),
        Route("/api/tokens", g(create_token, A, log="create_token"), methods=["POST"]),
        Route("/api/tokens/{tid}/revoke", g(revoke_token, A, log="revoke_token"), methods=["POST"]),
        Route("/api/activity", g(activity_log, A)),
        Route("/api/activity.csv", g(activity_csv, A, log="export_activity")),
        Route("/api/policy/preview", g(policy_preview, A), methods=["POST"]),
        Route("/api/policy/save", g(policy_save, A), methods=["POST"]),
        Route("/api/parts", g(parts)),
        Route("/api/agents", g(agents)),
        Route("/api/agents/preview", g(preview, B), methods=["POST"]),
        Route("/api/agents/save", g(save, B, log="save_assistant"), methods=["POST"]),
        Route("/api/agents/{name}/duplicate", g(duplicate, B, log="duplicate_assistant"), methods=["POST"]),
        Route("/api/agents/{name}/share", g(share, A, log="share_agent"), methods=["POST"]),
        Route("/api/agents/{name}/schedules", g(schedules, B)),
        Route("/api/agents/{name}/schedules/save", g(save_schedule, B), methods=["POST"]),
        Route("/api/schedules/{sid}/switch", g(switch_schedule, B), methods=["POST"]),
        Route("/api/schedules/{sid}/delete", g(delete_schedule, B), methods=["POST"]),
        Route("/api/agents/{name}/cases", g(cases)),
        Route("/api/agents/{name}/cases", g(save_cases, B, log="save_test_cases"), methods=["POST"]),
        Route("/api/agents/{name}/evals", g(evals)),
        Route("/api/agents/{name}/evals", g(run_evals, B, log="run_evaluation"), methods=["POST"]),
        Route("/api/skills", g(skills)),
        Route("/api/skills/save", g(save_skill, B, log="save_skill"), methods=["POST"]),
        Route("/api/skills/{name}/delete", g(delete_skill, B, log="delete_skill"), methods=["POST"]),
        Route("/api/upload", g(upload), methods=["POST"]),
        Route("/api/runs", g(start, log="start_run"), methods=["POST"]),
        Route("/api/runs", g(history)),
        Route("/api/load", g(load)),
        Route("/api/runs/{agent}/{folder}", g(run_status)),
        Route("/api/runs/{agent}/{folder}/events", g(events)),
        Route("/api/runs/{agent}/{folder}/accept", g(accept_run, log="accept_run"), methods=["POST"]),
        Route("/api/runs/{agent}/{folder}/tool-calls", g(tool_calls)),
        Route("/api/runs/{agent}/{folder}/evidence", g(run_evidence)),
        Route("/api/runs/{agent}/{folder}/evidence.jsonl", g(run_evidence_lines)),
        Route("/api/runs/{agent}/{folder}/export", g(export_run)),
        Route("/api/exports/check", g(export_check)),
        Route("/api/evidence/check", g(evidence_check)),
        Route("/api/runs/{agent}/{folder}/input", g(run_input)),
        Route("/api/runs/{agent}/{folder}/result", g(run_result)),
        Route("/api/servers", g(servers, T)),
        Route("/api/servers/check", g(check, B), methods=["POST"]),
        Route("/api/sources/look", g(look_source, T), methods=["POST"]),
        Route("/api/sources/save", g(save_source, T, log="save_source"), methods=["POST"]),
        Route("/api/sources/{name}/approve", g(approve_source, T, log="approve_tools"), methods=["POST"]),
        Route("/api/sources/{name}/remove", g(remove_source, T, log="remove_source"), methods=["POST"]),
        Route("/api/sources/{name}/try", g(try_source_tool, T), methods=["POST"]),
        Route("/api/jobs", g(jobs)),
        Route("/api/jobs/{job}", g(job)),
        Route("/api/jobs/{job}/parts/{part:int}/accept", g(accept_part, log="accept_part"), methods=["POST"]),
        Route("/api/jobs/{job}/decide", g(decide, log="decide_finding"), methods=["POST"]),
        Route("/api/agents/{name}/activity", g(activity, B)),
        Route("/api/agents/{name}/metrics", g(agent_metrics_view, B)),
        Route("/api/signals", g(signals_view, A)),
        Route("/api/debug/status", g(status, A)),
        Route("/api/debug/runs/{agent}/{folder}", g(run_files, B)),
        Route("/api/debug/tool", g(try_tool, A), methods=["POST"]),
    ])

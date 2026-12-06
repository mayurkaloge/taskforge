from __future__ import annotations

import hashlib
import json
import re
import contextlib
import contextvars
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import (
    JSON, Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, MetaData, String, Table, Text, case, create_engine, func, inspect,
    select, text,
)
from sqlalchemy import event

from agents.runtime.evidence import GENESIS, ChainCheck, ChainRecord, check_chain

METADATA = MetaData()
JOBS = Table(
    "jobs", METADATA,
    Column("id", String(40), primary_key=True),
    Column("title", String(200), nullable=False),
    Column("agent", String(60), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
    Column("created_by", String(200)),
    Column("kind", String(20)),
)
RUNS = Table(
    "runs", METADATA,
    Column("id", String(200), primary_key=True),
    Column("job_id", String(40), ForeignKey("jobs.id"), index=True),
    Column("parent_id", String(200)),
    Column("agent", String(60), nullable=False),
    Column("model", String(80), nullable=False),
    Column("status", String(20), nullable=False),
    Column("request", Text),
    Column("input", JSON),
    Column("uploads", JSON),
    Column("cost", Float),
    Column("cost_estimated", Boolean, nullable=False, default=False),
    Column("requests", Integer),
    Column("declined", Text),
    Column("error", Text),
    Column("accepted", Boolean, nullable=False, default=False),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("finished_at", DateTime(timezone=True)),
    Column("started_by", String(200), index=True),
    Column("accepted_by", String(200)),
    Column("served", String(200)),
    Column("trace_id", String(40)),
    Column("version", String(40)),
    Column("callback", JSON),
    Column("calls_recorded", DateTime(timezone=True)),
    Column("owner", String(80)),
    Column("lease_until", DateTime(timezone=True)),
    Column("reserved", Float),
    Column("resumed", Integer),
    Column("durable", Boolean),
    Column("record_hash", String(64)),
    Column("record_previous", String(64)),
)
TOKENS = Table(
    "tokens", METADATA,
    Column("id", String(40), primary_key=True),
    Column("name", String(120), nullable=False),
    Column("hash", String(64), nullable=False, unique=True),
    Column("role", String(20), nullable=False),
    Column("created_by", String(200)),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("last_used", DateTime(timezone=True)),
    Column("revoked_at", DateTime(timezone=True)),
)
PARTS = Table(
    "parts", METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("job_id", String(40), ForeignKey("jobs.id"), index=True, nullable=False),
    Column("run_id", String(200), nullable=False),
    Column("tool", String(80), nullable=False),
    Column("name", String(40), nullable=False),
    Column("key", String(200), nullable=False),
    Column("status", String(20), nullable=False),
    Column("args", JSON),
    Column("output", JSON),
    Column("error", Text),
    Column("cost", Float),
    Column("accepted", Boolean, nullable=False, default=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("accepted_by", String(200)),
)
TOOL_CALLS = Table(
    "tool_calls", METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(200), nullable=False, index=True),
    Column("call", Integer, nullable=False),
    Column("in_call", Integer),
    Column("agent", String(60), nullable=False),
    Column("depth", Integer, nullable=False),
    Column("tool", String(120), nullable=False, index=True),
    Column("server", String(60), index=True),
    Column("pin", String(40)),
    Column("args", JSON),
    Column("args_hash", String(40), index=True),
    Column("ok", Boolean),
    Column("ms", Integer),
    Column("size", Integer),
    Column("error", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
)
CHECKS = Table(
    "checks", METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(200), nullable=False, index=True),
    Column("agent", String(60), nullable=False, index=True),
    Column("depth", Integer, nullable=False),
    Column("in_call", Integer),
    Column("passed", Boolean, nullable=False),
    Column("checks", JSON),
    Column("failed", JSON),
    Column("issues", JSON),
    Column("declined", Text),
    Column("created_at", DateTime(timezone=True), nullable=False),
)
ERRORS = Table(
    "errors", METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("where", String(200), nullable=False),
    Column("error", Text, nullable=False),
    Column("refused", Boolean, nullable=False, default=False),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
)
USERS = Table(
    "users", METADATA,
    Column("id", String(200), primary_key=True),
    Column("name", String(200), nullable=False),
    Column("email", String(200)),
    Column("role", String(20), nullable=False),
    Column("packs", JSON),
    Column("permissions", JSON),
    Column("first_seen", DateTime(timezone=True), nullable=False),
    Column("last_seen", DateTime(timezone=True), nullable=False),
)
ACTIONS = Table(
    "actions", METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", String(200), index=True),
    Column("user_name", String(200)),
    Column("action", String(40), nullable=False),
    Column("target", String(200), index=True),
    Column("detail", JSON),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("record_hash", String(64)),
    Column("record_previous", String(64)),
)
DECISIONS = Table(
    "decisions", METADATA,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("job_id", String(40), ForeignKey("jobs.id"), index=True, nullable=False),
    Column("run_id", String(200), nullable=False),
    Column("key", String(40), nullable=False),
    Column("version", String(40), nullable=False),
    Column("decision", String(20), nullable=False),
    Column("reason", Text),
    Column("decided_by", String(200)),
    Column("created_at", DateTime(timezone=True), nullable=False),
)
SCHEDULES = Table(
    "schedules", METADATA,
    Column("id", String(40), primary_key=True),
    Column("agent", String(60), nullable=False, index=True),
    Column("name", String(120), nullable=False),
    Column("request", Text),
    Column("uploads", JSON),
    Column("model", String(80), nullable=False),
    Column("every", String(20), nullable=False),
    Column("at", String(5), nullable=False),
    Column("day", Integer),
    Column("tz", String(60), nullable=False),
    Column("enabled", Boolean, nullable=False, default=True),
    Column("next_at", DateTime(timezone=True), index=True),
    Column("last_at", DateTime(timezone=True)),
    Column("last_job", String(40)),
    Column("last_status", String(20)),
    Column("last_note", Text),
    Column("failures", Integer, nullable=False, default=0),
    Column("created_by", String(200), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)
EVIDENCE = Table(
    "evidence", METADATA,
    Column("seq", Integer, primary_key=True, autoincrement=True),
    Column("kind", String(20), nullable=False, index=True),
    Column("ref", String(280), nullable=False, index=True),
    Column("previous", String(64)),
    Column("payload", JSON, nullable=False),
    Column("hash", String(64), nullable=False, index=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
)
Index("evidence_previous_unique", EVIDENCE.c.previous, unique=True)
EVIDENCE_HEAD = Table(
    "evidence_head", METADATA,
    Column("id", Integer, primary_key=True, autoincrement=False),
    Column("hash", String(64), nullable=False),
)
FINISHED = ("ok", "partial", "declined", "failed", "interrupted")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _epoch(value: datetime | None) -> float | None:
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).timestamp()


def _row(row) -> dict[str, Any]:
    return {k: _epoch(v) if isinstance(v, datetime) else v for k, v in row._mapping.items()}


def _sqlite_wal(dbapi_connection, _record) -> None:
    """A SQLite file in write-ahead mode: readers never wait for a writer, and a commit is one append (synced at
    checkpoints, not at every commit: a power cut can lose the last commits, never corrupt the file). A writer that
    meets another waits its turn (the evidence chain needs that: see ``_chain_lock``) instead of failing at once."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.execute("PRAGMA busy_timeout=5000")
    cursor.close()


class Store:
    def __init__(self, url: str):
        sqlite = url.startswith("sqlite")
        self.engine = create_engine(url, connect_args={"check_same_thread": False} if sqlite else {})
        if sqlite and ":memory:" not in url and url.rstrip("/") != "sqlite:":
            event.listen(self.engine, "connect", _sqlite_wal)
        self._open: contextvars.ContextVar[Any] = contextvars.ContextVar(f"store-batch-{id(self)}", default=None)
        METADATA.create_all(self.engine)
        self._add_new_columns()
        self._seed_head()

    @contextlib.contextmanager
    def _begin(self):
        """A transaction: the one ``batch`` holds open in this task or thread, else a new one, committed at its end."""
        held = self._open.get()
        if held is not None and not held[1]:
            yield held[0]
        else:
            with self.engine.begin() as c:
                yield c

    @contextlib.contextmanager
    def batch(self):
        """Every write inside, by this task or thread, in one transaction: committed once at the end, or none of them.
        Never across an ``await``: a write transaction held while the loop serves others would make them wait on it."""
        if self._open.get() is not None and not self._open.get()[1]:
            yield
            return
        with self.engine.begin() as c:
            held = [c, False]
            token = self._open.set(held)
            try:
                yield
            finally:
                held[1] = True
                self._open.reset(token)

    def ready(self) -> None:
        """Raise if the database cannot be reached; return quietly when it answers."""
        with self.engine.connect() as c:
            c.execute(text("SELECT 1"))

    def _seed_head(self) -> None:
        """The single chain-head row, made once: every chain writer updates it, which serialises them (see _chain_lock).
        On a database that already has ledger rows (from before the head table), it starts at their real head, so the
        chain continues instead of forking at the first new write."""
        with self._begin() as c:
            if c.execute(select(EVIDENCE_HEAD).limit(1)).first() is None:
                head = c.execute(select(EVIDENCE.c.hash).order_by(EVIDENCE.c.seq.desc()).limit(1)).scalar() or GENESIS
                c.execute(EVIDENCE_HEAD.insert().values(id=1, hash=head))

    def _chain_lock(self, c) -> str:
        """Take the chain write-lock and return the head hash. The single head row is updated first (a no-op write
        that still takes the row's write lock), so a second writer's update waits for this transaction to commit
        (SQLite's write lock; Postgres's row lock) and reads the new head after it — read-head-and-insert can no
        longer interleave. A fork that slips through anyway (a writer that read the head outside the lock) is
        refused by the unique index on ``evidence.previous``."""
        c.execute(EVIDENCE_HEAD.update().where(EVIDENCE_HEAD.c.id == 1).values(hash=EVIDENCE_HEAD.c.hash))
        return c.execute(select(EVIDENCE_HEAD.c.hash).where(EVIDENCE_HEAD.c.id == 1)).scalar() or GENESIS

    def _add_new_columns(self) -> None:
        """Columns added since a database was made (nullable ones only): added in place, the rows kept."""
        found = inspect(self.engine)
        with self._begin() as c:
            for table in METADATA.sorted_tables:
                have = {col["name"] for col in found.get_columns(table.name)}
                for col in table.columns:
                    if col.name not in have and col.nullable:
                        c.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{col.name}" {col.type.compile(dialect=self.engine.dialect)}'))
            self._ensure_indexes(c, found)

    def _ensure_indexes(self, c, found) -> None:
        """Indexes added since a database was made (create_all makes missing tables but not missing indexes on
        existing ones): created if absent, rows kept. Another Studio starting at the same moment may create one
        first — that race ends with the index there either way. Anything else is a start-up failure: the chain's
        unique backstop must exist before writes."""
        for table in METADATA.sorted_tables:
            for index in table.indexes:
                if index.name in {i["name"] for i in found.get_indexes(table.name)}:
                    continue
                try:
                    index.create(c)
                except Exception:
                    if index.name not in {i["name"] for i in inspect(self.engine).get_indexes(table.name)}:
                        raise

    def create_job(self, title: str, agent: str, by: str | None = None, kind: str = "work") -> str:
        job_id = f"j-{secrets.token_hex(4)}"
        now = _now()
        with self._begin() as c:
            c.execute(JOBS.insert().values(id=job_id, title=title.strip()[:200] or agent, agent=agent, created_at=now, updated_at=now,
                                           created_by=by, kind=kind))
        return job_id

    def _touch(self, c, job_id: str | None) -> None:
        if job_id:
            c.execute(JOBS.update().where(JOBS.c.id == job_id).values(updated_at=_now()))

    def job(self, job_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            row = c.execute(select(JOBS).where(JOBS.c.id == job_id)).first()
            if row is None:
                return None
            runs = [_row(r) for r in c.execute(select(RUNS).where(RUNS.c.job_id == job_id).order_by(RUNS.c.created_at))]
            parts = [_row(p) for p in c.execute(select(PARTS).where(PARTS.c.job_id == job_id).order_by(PARTS.c.id))]
        return {**_row(row), **summary(runs, parts), "runs": runs, "parts": parts}

    def jobs(self, limit: int = 100, by: str | None = None) -> list[dict[str, Any]]:
        """The latest jobs; ``by``: only those that person started."""
        query = select(JOBS) if by is None else select(JOBS).where(JOBS.c.created_by == by)
        with self.engine.connect() as c:
            jobs = [_row(r) for r in c.execute(query.order_by(JOBS.c.updated_at.desc()).limit(limit))]
            ids = [j["id"] for j in jobs]
            runs = [_row(r) for r in c.execute(select(RUNS).where(RUNS.c.job_id.in_(ids)).order_by(RUNS.c.created_at))] if ids else []
            parts = [_row(p) for p in c.execute(select(PARTS.c.job_id, PARTS.c.key, PARTS.c.name, PARTS.c.status, PARTS.c.accepted,
                                                       PARTS.c.cost, PARTS.c.id).where(PARTS.c.job_id.in_(ids)).order_by(PARTS.c.id))] if ids else []
        return [{**j, **summary([r for r in runs if r["job_id"] == j["id"]], [p for p in parts if p["job_id"] == j["id"]])} for j in jobs]

    def add_run(self, run_id: str, *, agent: str, model: str, job_id: str | None, parent_id: str | None = None,
                request: str | None = None, input: Any = None, uploads: list[str] | None = None, status: str = "queued",
                by: str | None = None) -> None:
        with self._begin() as c:
            previous = self._chain_lock(c)
            record = ChainRecord(seq=0, previous=previous or GENESIS, payload={"kind": "run", "run": run_id, "agent": agent,
                                                                               "model": model, "job": job_id, "parent": parent_id,
                                                                               "status": status})
            c.execute(EVIDENCE.insert().values(kind="run", ref=run_id, previous=record.previous, payload=record.payload,
                                               hash=record.hash, created_at=_now()))
            c.execute(EVIDENCE_HEAD.update().where(EVIDENCE_HEAD.c.id == 1).values(hash=record.hash))
            c.execute(RUNS.insert().values(id=run_id, job_id=job_id, parent_id=parent_id, agent=agent, model=model, status=status,
                                           request=request, input=input, uploads=uploads or [], cost_estimated=False,
                                           accepted=False, created_at=_now(), started_by=by,
                                           record_hash=record.hash, record_previous=record.previous))
            self._touch(c, job_id)

    def update_run(self, run_id: str, **fields: Any) -> None:
        if fields.get("status") in FINISHED:
            fields.setdefault("finished_at", _now())
        with self._begin() as c:
            c.execute(RUNS.update().where(RUNS.c.id == run_id).values(**fields))
            self._touch(c, c.execute(select(RUNS.c.job_id).where(RUNS.c.id == run_id)).scalar())

    def run(self, run_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            row = c.execute(select(RUNS).where(RUNS.c.id == run_id)).first()
        if row is None:
            return None
        r = _row(row)
        return {"hash": r["record_hash"], "previous": r["record_previous"] or GENESIS,
                **{k: v for k, v in r.items() if k not in ("record_hash", "record_previous")}}

    def runs(self, limit: int = 50, by: str | None = None) -> list[dict[str, Any]]:
        """The latest runs; ``by``: only those that person started."""
        query = select(RUNS) if by is None else select(RUNS).where(RUNS.c.started_by == by)
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(query.order_by(RUNS.c.created_at.desc()).limit(limit))]

    def accept_run(self, run_id: str, accepted: bool, by: str | None = None) -> None:
        run = self.run(run_id)
        if run is None or run["status"] not in ("ok", "partial"):
            raise ValueError("only a finished run with a result can be accepted")
        self.update_run(run_id, accepted=accepted, accepted_by=by if accepted else None)

    def spent_since(self, t: float) -> float:
        """What runs started since ``t`` (epoch seconds) cost, counting a cap where the real cost is unknown."""
        since = datetime.fromtimestamp(t, timezone.utc)
        with self.engine.connect() as c:
            total = c.execute(select(func.sum(RUNS.c.cost)).where(RUNS.c.created_at >= since, RUNS.c.status.in_(FINISHED))).scalar()
        return round(float(total or 0), 4)

    def mark_interrupted(self) -> int:
        """Every run left queued or running, whoever holds it. For a store no Studio uses; a Studio recovers the runs a
        stopped one left with ``claim_orphans`` instead (agents/ui/server.py: recover)."""
        with self._begin() as c:
            return c.execute(RUNS.update().where(RUNS.c.status.in_(("queued", "running")))
                             .values(status="interrupted", error="the server stopped during the run", finished_at=_now())).rowcount

    UNFINISHED = ("queued", "running")

    def renew_leases(self, owner: str, until: datetime) -> int:
        with self._begin() as c:
            return c.execute(RUNS.update().where(RUNS.c.owner == owner, RUNS.c.status.in_(self.UNFINISHED))
                             .values(lease_until=until)).rowcount

    def release_leases(self, owner: str) -> int:
        """A Studio stopping: its unfinished runs may be claimed at once, not when their leases would have passed."""
        with self._begin() as c:
            return c.execute(RUNS.update().where(RUNS.c.owner == owner, RUNS.c.status.in_(self.UNFINISHED))
                             .values(lease_until=_now())).rowcount

    def claim_orphans(self, owner: str, until: datetime, now: datetime | None = None) -> list[dict[str, Any]]:
        """Claim the unfinished runs nobody holds (no owner, from before leases, or a lease that has passed), oldest
        first: each is claimed by one Studio only, by a conditional update. Returns them as claimed, with the Studio that
        held them before (``previous_owner``)."""
        now = now or _now()
        r = RUNS.c
        orphan = (r.status.in_(self.UNFINISHED), (r.owner.is_(None)) | (r.lease_until.is_(None)) | (r.lease_until < now))
        claimed = []
        with self.engine.connect() as c:
            ids = [x for (x,) in c.execute(select(r.id).where(*orphan).order_by(r.created_at, r.id))]
        for run_id in ids:
            with self._begin() as c:
                before = c.execute(select(r.owner).where(r.id == run_id)).scalar()
                if c.execute(RUNS.update().where(r.id == run_id, *orphan).values(owner=owner, lease_until=until)).rowcount == 1:
                    claimed.append({**_row(c.execute(select(RUNS).where(r.id == run_id)).first()), "previous_owner": before})
        return claimed

    def held_by_others(self, owner: str, now: datetime | None = None) -> float:
        """The cost caps other Studios hold for their unfinished runs (live leases only): today's budget is shared."""
        r = RUNS.c
        with self.engine.connect() as c:
            total = c.execute(select(func.sum(r.reserved)).where(r.status.in_(self.UNFINISHED), r.owner.isnot(None), r.owner != owner,
                                                                 r.lease_until >= (now or _now()))).scalar()
        return round(float(total or 0), 4)

    def last_served(self, agent: str, model: str) -> str | None:
        """Which model answered the latest finished run of an assistant on ``model``: behind a gateway's ``default``,
        what that means today."""
        with self.engine.connect() as c:
            return c.execute(select(RUNS.c.served).where(RUNS.c.agent == agent, RUNS.c.model == model, RUNS.c.served.isnot(None),
                                                         RUNS.c.status.in_(FINISHED)).order_by(RUNS.c.created_at.desc()).limit(1)).scalar()

    def metric_runs(self, since: datetime, agent: str | None = None) -> list[dict[str, Any]]:
        """The runs started since ``since`` (one assistant's, or all), oldest first, as agents/metrics.py reads them:
        what each cost and took, which version ran and which model answered, whether its result was accepted, the kind
        of its job (work or evaluation), how its callback went, and two counts from its records: the checks that sent
        the model back (``check_retries``) and the tool calls that failed (``tool_errors``), runs inside tools included."""
        r = RUNS.c
        window = [r.created_at >= since] + ([r.agent == agent] if agent is not None else [])
        ids = select(r.id).where(*window).scalar_subquery()
        query = (select(r.id, r.agent, r.model, r.served, r.version, r.status, r.accepted, r.cost, r.cost_estimated, r.requests,
                        r.created_at, r.finished_at, r.callback, JOBS.c.kind)
                 .select_from(RUNS.outerjoin(JOBS, r.job_id == JOBS.c.id)).where(*window).order_by(r.created_at, r.id))
        with self.engine.connect() as c:
            rows = [_row(x) for x in c.execute(query)]
            retries = dict(c.execute(select(CHECKS.c.run_id, func.count()).where(CHECKS.c.passed.is_(False), CHECKS.c.run_id.in_(ids))
                                     .group_by(CHECKS.c.run_id)).all())
            errors = dict(c.execute(select(TOOL_CALLS.c.run_id, func.count()).where(TOOL_CALLS.c.ok.is_(False), TOOL_CALLS.c.run_id.in_(ids))
                                    .group_by(TOOL_CALLS.c.run_id)).all())
        for row in rows:
            row["check_retries"], row["tool_errors"] = int(retries.get(row["id"], 0)), int(errors.get(row["id"], 0))
        return rows

    def add_checks(self, run_id: str, events: list[dict[str, Any]]) -> int:
        """Record every check of a result in a run's events (the runs inside its tools included)."""
        rows = [{"run_id": run_id, "agent": e.get("agent") or "", "depth": e.get("depth", 0), "in_call": e.get("in_call"),
                 "passed": bool(e.get("passed")), "checks": e.get("checks") or [], "failed": e.get("failed") or [],
                 "issues": e.get("issues") or [], "declined": e.get("declined"),
                 "created_at": datetime.fromtimestamp(e.get("t") or time.time(), timezone.utc)}
                for e in events if e.get("type") == "checks"]
        if rows:
            with self._begin() as c:
                c.execute(CHECKS.insert(), rows)
        return len(rows)

    def checks(self, run_id: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(select(CHECKS).where(CHECKS.c.run_id == run_id).order_by(CHECKS.c.id))]

    def check_stats(self, agent: str | None = None, limit: int = 5000) -> list[dict[str, Any]]:
        """Per assistant and check, over the latest results checked: how many times it ran, how many times it sent the
        model back, and the last time it did. The checks that fail most are where the instructions or skills fall short."""
        query = select(CHECKS.c.agent, CHECKS.c.checks, CHECKS.c.failed, CHECKS.c.created_at).order_by(CHECKS.c.id.desc()).limit(limit)
        if agent is not None:
            query = query.where(CHECKS.c.agent == agent)
        stats: dict[tuple[str, str], dict[str, Any]] = {}
        with self.engine.connect() as c:
            for r in c.execute(query):
                failed = set(r.failed or [])
                for name in r.checks or []:
                    s = stats.setdefault((r.agent, name), {"agent": r.agent, "check": name, "runs": 0, "failed": 0, "last_failed": None})
                    s["runs"] += 1
                    if name in failed:
                        s["failed"] += 1
                        s["last_failed"] = max(s["last_failed"] or 0, _epoch(r.created_at) or 0)
        return [stats[k] for k in sorted(stats)]

    def backfill_checks(self, runs_dir: Path) -> int:
        """Record the checks of finished runs that have none recorded yet, from their events.jsonl. Safe to repeat."""
        with self.engine.connect() as c:
            done = set(c.execute(select(CHECKS.c.run_id).distinct()).scalars())
            finished = [r for r in c.execute(select(RUNS.c.id).where(RUNS.c.status.in_(FINISHED))).scalars() if r not in done]
        added = 0
        for run_id in finished:
            path = Path(runs_dir) / run_id / "events.jsonl"
            if path.is_file():
                added += self.add_checks(run_id, _events(path))
        return added

    KEEP_ERRORS = 1000

    def add_error(self, where: str, error: str, refused: bool = False) -> None:
        """Keep an error (already redacted); the oldest go once there are more than KEEP_ERRORS."""
        with self._begin() as c:
            c.execute(ERRORS.insert().values(where=where[:200], error=error[:1500], refused=refused, created_at=_now()))
            oldest = c.execute(select(ERRORS.c.id).order_by(ERRORS.c.id.desc()).offset(self.KEEP_ERRORS).limit(1)).scalar()
            if oldest is not None:
                c.execute(ERRORS.delete().where(ERRORS.c.id <= oldest))

    def errors(self, limit: int = 50) -> list[dict[str, Any]]:
        """The latest errors, newest first, each with ``t`` (epoch seconds), ``where``, ``error`` and ``refused``."""
        with self.engine.connect() as c:
            rows = c.execute(select(ERRORS).order_by(ERRORS.c.id.desc()).limit(limit))
            return [{"t": _epoch(r.created_at), "where": r.where, "error": r.error, "refused": bool(r.refused)} for r in rows]

    def add_part(self, *, job_id: str, run_id: str, tool: str, name: str, key: str, status: str, args: Any = None,
                 output: Any = None, error: str | None = None, cost: float | None = None) -> int:
        with self._begin() as c:
            part_id = c.execute(PARTS.insert().values(job_id=job_id, run_id=run_id, tool=tool, name=name, key=key, status=status,
                                                      args=args, output=output, error=error, cost=cost, accepted=False,
                                                      created_at=_now())).inserted_primary_key[0]
            self._touch(c, job_id)
        return int(part_id)

    def parts(self, *, run_id: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [_row(p) for p in c.execute(select(PARTS).where(PARTS.c.run_id == run_id).order_by(PARTS.c.id))]

    def accept_part(self, job_id: str, part_id: int, accepted: bool, by: str | None = None) -> None:
        """Accept one attempt at a part (and no other attempt at the same part), or take the acceptance back."""
        with self._begin() as c:
            part = c.execute(select(PARTS).where(PARTS.c.id == part_id, PARTS.c.job_id == job_id)).first()
            if part is None:
                raise ValueError("no such part in this job")
            if accepted and part.status != "ok":
                raise ValueError("only an attempt that finished with a result can be accepted")
            if accepted:
                c.execute(PARTS.update().where(PARTS.c.job_id == job_id, PARTS.c.key == part.key).values(accepted=False, accepted_by=None))
            c.execute(PARTS.update().where(PARTS.c.id == part_id).values(accepted=accepted, accepted_by=by if accepted else None))
            self._touch(c, job_id)

    def decide(self, job_id: str, run_id: str, key: str, version: str, decision: str, reason: str | None = None,
               by: str | None = None) -> None:
        """Record a person's decision on one item of a result. Every decision is kept; the latest per item counts."""
        if decision not in ("confirmed", "dismissed"):
            raise ValueError("a decision is confirmed or dismissed")
        if decision == "dismissed" and not (reason or "").strip():
            raise ValueError("say why it is dismissed")
        if len((reason or "").strip()) > 2000:
            raise ValueError("keep the reason to 2,000 characters")
        with self._begin() as c:
            c.execute(DECISIONS.insert().values(job_id=job_id, run_id=run_id, key=key, version=version, decision=decision,
                                                reason=(reason or "").strip() or None, decided_by=by, created_at=_now()))
            previous = self._chain_lock(c)
            record = ChainRecord(seq=0, previous=previous,
                                 payload={"kind": "decision", "run": run_id, "job": job_id, "key": key, "version": version,
                                          "decision": decision, "reason": (reason or "").strip() or None, "by": by})
            c.execute(EVIDENCE.insert().values(kind="decision", ref=run_id, previous=record.previous, payload=record.payload,
                                               hash=record.hash, created_at=_now()))
            c.execute(EVIDENCE_HEAD.update().where(EVIDENCE_HEAD.c.id == 1).values(hash=record.hash))
            self._touch(c, job_id)

    def decisions(self, job_id: str) -> list[dict[str, Any]]:
        """Every decision on the job's results, oldest first."""
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(select(DECISIONS).where(DECISIONS.c.job_id == job_id).order_by(DECISIONS.c.id))]

    def export_of_manifest(self, manifest_sha256: str) -> dict[str, Any] | None:
        """The export_run record made for a bundle with this manifest hash, latest first — how a
        recipient confirms a bundle against the Studio that issued it (GET /api/exports/check)."""
        with self.engine.connect() as c:
            for r in [_row(a) for a in c.execute(select(ACTIONS).where(ACTIONS.c.action == "export_run")
                                                .order_by(ACTIONS.c.id.desc()))]:
                detail = r.get("detail") or {}
                if isinstance(detail, dict) and detail.get("manifest_sha256") == manifest_sha256:
                    at = r.get("created_at")
                    return {**r, "created_at": at.isoformat() if hasattr(at, "isoformat") else at}
        return None

    def add_token(self, name: str, role: str, hash_: str, by: str | None = None) -> str:
        token_id = f"t-{secrets.token_hex(4)}"
        with self._begin() as c:
            c.execute(TOKENS.insert().values(id=token_id, name=name.strip()[:120], hash=hash_, role=role, created_by=by, created_at=_now()))
        return token_id

    def tokens(self) -> list[dict[str, Any]]:
        """Every token, newest first, without its hash."""
        with self.engine.connect() as c:
            return [{k: v for k, v in _row(r).items() if k != "hash"} for r in c.execute(select(TOKENS).order_by(TOKENS.c.created_at.desc()))]

    def token_by_hash(self, hash_: str) -> dict[str, Any] | None:
        """A live token with this hash, marked used now; None for an unknown or revoked one."""
        with self._begin() as c:
            row = c.execute(select(TOKENS).where(TOKENS.c.hash == hash_, TOKENS.c.revoked_at.is_(None))).first()
            if row is None:
                return None
            c.execute(TOKENS.update().where(TOKENS.c.id == row.id).values(last_used=_now()))
        return {k: v for k, v in _row(row).items() if k != "hash"}

    def revoke_token(self, token_id: str) -> None:
        with self._begin() as c:
            if c.execute(TOKENS.update().where(TOKENS.c.id == token_id, TOKENS.c.revoked_at.is_(None)).values(revoked_at=_now())).rowcount == 0:
                raise ValueError("no such token, or it is revoked already")

    def seen(self, user_id: str, name: str, role: str, email: str = "", packs: list[str] | None = None,
             permissions: list[str] | None = None) -> None:
        """Record a person when they sign in: added the first time, their name, role, packs and permissions kept current."""
        now = _now()
        values = {"name": name, "email": email or None, "role": role, "packs": list(packs or []), "permissions": list(permissions or []),
                  "last_seen": now}
        with self._begin() as c:
            if c.execute(USERS.update().where(USERS.c.id == user_id).values(**values)).rowcount == 0:
                c.execute(USERS.insert().values(id=user_id, first_seen=now, **values))

    def users(self) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(select(USERS).order_by(USERS.c.last_seen.desc()))]

    def names(self) -> dict[str, str]:
        with self.engine.connect() as c:
            return {r.id: r.name for r in c.execute(select(USERS.c.id, USERS.c.name))}

    def log(self, user_id: str | None, user_name: str | None, action: str, target: str | None = None, detail: Any = None) -> None:
        with self._begin() as c:
            previous = self._chain_lock(c)
            record = ChainRecord(seq=0, previous=previous or GENESIS, payload={"kind": "action", "user_id": user_id,
                                                                               "user_name": user_name, "action": action,
                                                                               "target": target, "detail": detail})
            c.execute(EVIDENCE.insert().values(kind="action", ref=target or "", previous=record.previous,
                                               payload=record.payload, hash=record.hash, created_at=_now()))
            c.execute(EVIDENCE_HEAD.update().where(EVIDENCE_HEAD.c.id == 1).values(hash=record.hash))
            c.execute(ACTIONS.insert().values(user_id=user_id, user_name=user_name, action=action, target=target, detail=detail,
                                              created_at=_now(), record_hash=record.hash, record_previous=record.previous))

    def actions(self, limit: int = 200, target: str | None = None, about: str | None = None,
                kinds: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        """The latest actions; ``target``: only those done to it; ``about``: to it or to one of its runs (``about/...``);
        ``kinds``: only these actions."""
        query = select(ACTIONS).order_by(ACTIONS.c.id.desc()).limit(limit)
        if kinds is not None:
            query = query.where(ACTIONS.c.action.in_(kinds))
        if target is not None:
            query = query.where(ACTIONS.c.target == target)
        if about is not None:
            query = query.where((ACTIONS.c.target == about) | ACTIONS.c.target.startswith(f"{about}/", autoescape=True))
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(query)]

    def activity(self, *, who: str | None = None, kinds: tuple[str, ...] | None = None, about: str | None = None,
                 since: datetime | None = None, until: datetime | None = None, limit: int = 50, offset: int = 0) -> tuple[list[dict[str, Any]], int]:
        """A page of the action log, newest first, and how many match: ``who`` a person's id (``scheduler``: what the
        scheduler did), ``kinds`` these actions, ``about`` an assistant or its runs, ``since``/``until`` a time span."""
        where = []
        if who == "scheduler":
            where.append(ACTIONS.c.user_id.is_(None) & ACTIONS.c.user_name.startswith("Scheduler", autoescape=True))
        elif who:
            where.append(ACTIONS.c.user_id == who)
        if kinds is not None:
            where.append(ACTIONS.c.action.in_(kinds))
        if about:
            where.append((ACTIONS.c.target == about) | ACTIONS.c.target.startswith(f"{about}/", autoescape=True))
        if since is not None:
            where.append(ACTIONS.c.created_at >= since)
        if until is not None:
            where.append(ACTIONS.c.created_at < until)
        with self.engine.connect() as c:
            total = c.execute(select(func.count()).select_from(ACTIONS).where(*where)).scalar() or 0
            rows = [_row(r) for r in c.execute(select(ACTIONS).where(*where).order_by(ACTIONS.c.id.desc()).limit(limit).offset(offset))]
        return [{"hash": r["record_hash"], "previous": r["record_previous"] or GENESIS, **{k: v for k, v in r.items()
                                                                                        if k not in ("record_hash", "record_previous")}}
                for r in rows], int(total)

    def record_evidence(self, run_id: str, payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Chain a finished run's evidence records onto the ledger, in order: the run's own capture first,
        then one per assistant run inside it as a tool, keyed on the same run identity (``<run>#1``,
        ``<run>#2``, ...). Each payload is hashed as given — redact before calling. Returns the records as
        written, with their chain position, link and hash."""
        written: list[dict[str, Any]] = []
        with self._begin() as c:
            previous = self._chain_lock(c)
            for i, payload in enumerate(payloads):
                record = ChainRecord(seq=0, previous=previous, payload=payload)
                ref = run_id if i == 0 else f"{run_id}#{i}"
                c.execute(EVIDENCE.insert().values(kind=str(payload.get("kind") or "evidence"), ref=ref, previous=record.previous,
                                                   payload=record.payload, hash=record.hash, created_at=_now()))
                previous = record.hash
                written.append({"ref": ref, "previous": record.previous, "payload": record.payload, "hash": record.hash})
            c.execute(EVIDENCE_HEAD.update().where(EVIDENCE_HEAD.c.id == 1).values(hash=previous))
        return written

    def run_evidence(self, run_id: str) -> list[dict[str, Any]]:
        """A run's evidence records, oldest first: its own capture (``ref`` the run id) and one per
        assistant run inside it as a tool (``ref`` ``<run>#n``)."""
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(select(EVIDENCE)
                                               .where((EVIDENCE.c.ref == run_id)
                                                      | EVIDENCE.c.ref.startswith(f"{run_id}#", autoescape=True))
                                               .order_by(EVIDENCE.c.seq))]

    def chain_check(self, *, page: int = 5_000) -> dict[str, Any]:
        """Walk the whole evidence ledger — actions, runs and captures — and check every record's hash and
        its link to the one before, then that the activity-log and run rows still match what was chained
        for them. Reads the ledger in pages of ``page`` records so a long ledger is never held in memory
        all at once. ``ok`` is False and ``broken_at`` the seq of the first record that does not fit: an
        edit of a past record lands on the record itself, a deletion on the one after it. ``head`` is the
        hash the walk ended on — the value to anchor outside the database (see the evidence module's notes
        on what the chain does not cover)."""
        checked = 0
        walk: ChainCheck | None = None
        after = -1
        with self.engine.connect() as c:
            actions = {r["record_hash"]: r for r in
                       [_row(a) for a in c.execute(select(ACTIONS).where(ACTIONS.c.record_hash.is_not(None)))]}
            runs = {r["record_hash"]: r for r in
                    [_row(a) for a in c.execute(select(RUNS).where(RUNS.c.record_hash.is_not(None)))]}
            while True:
                rows = [_row(r) for r in c.execute(select(EVIDENCE).where(EVIDENCE.c.seq > after).order_by(EVIDENCE.c.seq).limit(page))]
                if not rows:
                    break
                records = [ChainRecord(seq=int(r["seq"]), previous=r["previous"] or GENESIS, payload=r["payload"], hash=r["hash"])
                           for r in rows]
                walk = check_chain(records, before=walk)
                if not walk.ok:
                    return {"ok": False, "checked": walk.checked, "broken_at": walk.broken_at, "why": walk.why, "head": None}
                checked, after = walk.checked, int(rows[-1]["seq"])
                for r in records:
                    p = r.payload
                    if p.get("kind") == "action":
                        row = actions.get(r.hash)
                        if row is None:
                            return {"ok": False, "checked": r.seq, "broken_at": r.seq,
                                    "why": "the activity-log entry this record chained is gone", "head": None}
                        if (row["user_id"], row["user_name"], row["action"], row["target"], row["detail"]) != \
                                (p.get("user_id"), p.get("user_name"), p.get("action"), p.get("target"), p.get("detail")):
                            return {"ok": False, "checked": r.seq, "broken_at": r.seq,
                                    "why": "the activity-log entry no longer matches its chained record (edited)", "head": None}
                    elif p.get("kind") == "run":
                        if r.hash not in runs:
                            return {"ok": False, "checked": r.seq, "broken_at": r.seq,
                                    "why": "the run this record chained is gone", "head": None}
        return {"ok": True, "checked": checked, "broken_at": None, "why": None,
                "head": walk.last_hash if walk else GENESIS}

    def work_of_runs(self, run_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Each run's piece of work: its id and title, for saying what an action on a run was about."""
        if not run_ids:
            return {}
        with self.engine.connect() as c:
            rows = c.execute(select(RUNS.c.id, JOBS.c.id.label("job"), JOBS.c.title).join(JOBS, RUNS.c.job_id == JOBS.c.id)
                             .where(RUNS.c.id.in_(run_ids)))
            return {r.id: {"job": r.job, "title": r.title} for r in rows}

    def add_schedule(self, **values: Any) -> str:
        schedule_id = f"s-{secrets.token_hex(4)}"
        now = _now()
        with self._begin() as c:
            c.execute(SCHEDULES.insert().values(**{"failures": 0, **values, "id": schedule_id, "created_at": now, "updated_at": now}))
        return schedule_id

    def schedules(self, agent: str | None = None) -> list[dict[str, Any]]:
        query = select(SCHEDULES).order_by(SCHEDULES.c.created_at)
        if agent is not None:
            query = query.where(SCHEDULES.c.agent == agent)
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(query)]

    def schedule(self, schedule_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            row = c.execute(select(SCHEDULES).where(SCHEDULES.c.id == schedule_id)).first()
        return _row(row) if row else None

    def update_schedule(self, schedule_id: str, **values: Any) -> None:
        with self._begin() as c:
            c.execute(SCHEDULES.update().where(SCHEDULES.c.id == schedule_id).values(updated_at=_now(), **values))

    def delete_schedule(self, schedule_id: str) -> None:
        with self._begin() as c:
            c.execute(SCHEDULES.delete().where(SCHEDULES.c.id == schedule_id))

    def due_schedules(self, now: datetime) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(select(SCHEDULES).where(SCHEDULES.c.enabled.is_(True), SCHEDULES.c.next_at <= now))]

    def claim_schedule(self, schedule_id: str, now: datetime, next_at: datetime) -> bool:
        """Move a due schedule on to its next time; False when another Studio sharing this store got there first."""
        with self._begin() as c:
            return c.execute(SCHEDULES.update().where(SCHEDULES.c.id == schedule_id, SCHEDULES.c.enabled.is_(True),
                                                      SCHEDULES.c.next_at <= now).values(next_at=next_at)).rowcount == 1

    def started_schedules(self, job_id: str) -> list[dict[str, Any]]:
        """The schedules whose last run (``job_id``) was started and has not been said to have ended ("skipped": a due
        time came while it was still going)."""
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(select(SCHEDULES).where(SCHEDULES.c.last_job == job_id,
                                                                       SCHEDULES.c.last_status.in_(("started", "skipped"))))]

    def end_scheduled_run(self, schedule_id: str, job_id: str, status: str, **values: Any) -> bool:
        """Its run ended: once, whichever Studio finished it (False when it was said already, or the schedule moved on)."""
        with self._begin() as c:
            return c.execute(SCHEDULES.update().where(SCHEDULES.c.id == schedule_id, SCHEDULES.c.last_job == job_id,
                                                      SCHEDULES.c.last_status.in_(("started", "skipped")))
                             .values(last_status=status, updated_at=_now(), **values)).rowcount == 1

    def add_tool_calls(self, run_id: str, events: list[dict[str, Any]], origin: dict[str, tuple[str | None, str | None]]) -> int:
        """Record the tool calls in a run's events. ``origin`` maps a tool to (its server, its pin); our tools are absent."""
        rows = [{**call, "run_id": run_id, "server": origin.get(call["tool"], (None, None))[0],
                 "pin": origin.get(call["tool"], (None, None))[1]} for call in calls_from_events(events)]
        with self._begin() as c:
            if rows:
                c.execute(TOOL_CALLS.insert(), rows)
            c.execute(RUNS.update().where(RUNS.c.id == run_id).values(calls_recorded=_now()))
        return len(rows)

    def tool_calls(self, run_id: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [_row(r) for r in c.execute(select(TOOL_CALLS).where(TOOL_CALLS.c.run_id == run_id).order_by(TOOL_CALLS.c.id))]

    def tool_stats(self) -> list[dict[str, Any]]:
        """Per server and tool: calls, failures, average and slowest time, largest result."""
        t = TOOL_CALLS.c
        failed = func.sum(case((t.ok.is_(False), 1), else_=0))
        query = (select(t.server, t.tool, func.count().label("calls"), failed.label("failed"), func.avg(t.ms).label("avg_ms"),
                        func.max(t.ms).label("max_ms"), func.max(t.size).label("max_size"), func.max(t.created_at).label("last"))
                 .group_by(t.server, t.tool).order_by(t.server, t.tool))
        with self.engine.connect() as c:
            out = [_row(r) for r in c.execute(query)]
        for r in out:
            r["avg_ms"] = int(r["avg_ms"]) if r["avg_ms"] is not None else None
            r["failed"] = int(r["failed"] or 0)
        return out

    def backfill_tool_calls(self, runs_dir: Path, origin: dict[str, tuple[str | None, str | None]]) -> int:
        """Record the tool calls of finished runs that have none recorded yet, from their events.jsonl. Safe to repeat,
        and cheap: a run is read once, whether it made calls or not (``calls_recorded``)."""
        with self.engine.connect() as c:
            done = set(c.execute(select(TOOL_CALLS.c.run_id).distinct()).scalars())
            finished = [r for r in c.execute(select(RUNS.c.id).where(RUNS.c.status.in_(FINISHED), RUNS.c.calls_recorded.is_(None))).scalars()
                        if r not in done]
        added = 0
        for run_id in finished:
            path = Path(runs_dir) / run_id / "events.jsonl"
            added += self.add_tool_calls(run_id, _events(path) if path.is_file() else [], origin)
        return added

    def import_folders(self, runs_dir: Path, origin: dict[str, tuple[str | None, str | None]] | None = None) -> int:
        """Record UI runs that exist only as folders (runs/<agent>/ui-*), without a job. Safe to repeat."""
        with self.engine.connect() as c:
            known = set(c.execute(select(RUNS.c.id)).scalars())
        added = 0
        for folder in sorted(Path(runs_dir).glob("*/ui-*")):
            run_id = f"{folder.parent.name}/{folder.name}"
            if run_id in known or not (folder / "input.json").is_file():
                continue
            meta = _read(folder / "input.json")
            summary_file, cost_file = _read(folder / "run.json"), _read(folder / "cost.json")
            status = ("declined" if summary_file.get("declined") else "partial" if _inner_failure(folder) else "ok") if summary_file else \
                "failed" if (folder / "error.txt").is_file() else "interrupted"
            cost = (summary_file.get("total") or {}).get("cost") if summary_file else cost_file.get("cost")
            stamp = re.search(r"-(\d{8}-\d{6})-", folder.name)
            created = time.mktime(time.strptime(stamp.group(1), "%Y%m%d-%H%M%S")) if stamp else folder.stat().st_mtime
            when = datetime.fromtimestamp(created, timezone.utc)
            with self._begin() as c:
                c.execute(RUNS.insert().values(
                    id=run_id, job_id=None, agent=folder.parent.name, model=meta.get("model") or "", status=status,
                    request=(meta.get("input") or {}).get("request"), input=meta.get("input"), uploads=[], cost=cost,
                    cost_estimated=bool(not summary_file and cost_file), declined=summary_file.get("declined"),
                    error=(folder / "error.txt").read_text(encoding="utf-8")[:1500] if (folder / "error.txt").is_file() else None,
                    accepted=False, created_at=when, finished_at=when))
            if (folder / "events.jsonl").is_file():
                self.add_tool_calls(run_id, _events(folder / "events.jsonl"), origin or {})
            added += 1
        return added


def calls_from_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One record per tool_call event, completed by its tool_result (a call without one gets ok=None)."""
    calls: dict[int, dict[str, Any]] = {}
    for e in events:
        if e.get("type") == "tool_call" and e.get("id") is not None:
            args = e.get("args")
            calls[e["id"]] = {"call": e["id"], "in_call": e.get("in_call"), "agent": e.get("agent") or "", "depth": e.get("depth", 0),
                              "tool": e.get("tool") or "", "args": args, "args_hash": _hash(args), "ok": None, "ms": None,
                              "size": None, "error": None, "created_at": datetime.fromtimestamp(e.get("t") or time.time(), timezone.utc)}
        elif e.get("type") == "tool_result" and e.get("id") in calls:
            call = calls[e["id"]]
            call.update(ok=bool(e.get("ok")), ms=e.get("ms"), size=e.get("size"),
                        error=None if e.get("ok") else str(e.get("preview") or "")[:500])
    return list(calls.values())


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _events(path: Path) -> list[dict[str, Any]]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _inner_failure(folder: Path) -> bool:
    """Whether a run inside one of the run's tools failed: its result then covers only part of the work."""
    events = folder / "events.jsonl"
    for line in events.read_text(encoding="utf-8").splitlines() if events.is_file() else []:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("type") == "run_failed" and e.get("depth", 0) > 1:
            return True
    return False


def _read(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except ValueError:
        return {}


def summary(runs: list[dict[str, Any]], parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Where a job stands: per part the latest attempt and the accepted one; otherwise its latest run."""
    latest: dict[str, dict[str, Any]] = {}
    accepted: set[str] = set()
    for p in parts:
        latest[p["key"]] = p
        if p["accepted"]:
            accepted.add(p["key"])
    live = any(r["status"] in ("queued", "running") for r in runs)
    failed = sorted(k for k, p in latest.items() if p["status"] != "ok" and k not in accepted)
    costs = [r["cost"] for r in runs if r["cost"] is not None]
    if live:
        state = "running"
    elif latest:
        state = "needs work" if failed else "accepted" if accepted >= set(latest) else "to review"
    elif runs:
        last, result = runs[-1], next((r for r in reversed(runs) if r["status"] in ("ok", "partial")), None)
        state = "accepted" if result and result["accepted"] else \
            "to review" if last["status"] in ("ok", "partial") else "needs work" if last["status"] != "declined" else "declined"
    else:
        state = "empty"
    return {"state": state, "run_count": len(runs), "cost": round(sum(costs), 4) if costs else None,
            "part_count": len(latest), "parts_accepted": len(accepted & set(latest)), "parts_failed": failed,
            "part_name": next((p["name"] for p in parts), None)}

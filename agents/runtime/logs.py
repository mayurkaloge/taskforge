from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

RUN_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar("studio-run-id", default=None)
AGENT: contextvars.ContextVar[str | None] = contextvars.ContextVar("studio-agent", default=None)
STUDIO_LOGGER = "agents"
_MARK = "_studio_handler"


@contextlib.contextmanager
def run_context(run_id: str, agent: str | None = None):
    """Every log line written inside (by this task or thread, and those it starts) names this run."""
    tokens = RUN_ID.set(run_id), AGENT.set(agent)
    try:
        yield
    finally:
        RUN_ID.reset(tokens[0])
        AGENT.reset(tokens[1])


class RunContextFilter(logging.Filter):
    """Adds ``run_id`` and ``agent`` to a record from the run going in this context, unless the record has its own."""

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "run_id", None) is None:
            record.run_id = RUN_ID.get()
        if getattr(record, "agent", None) is None:
            record.agent = AGENT.get()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line: ``t`` (UTC, ISO 8601), ``level``, ``logger``, ``msg``, ``run_id`` and ``agent`` when
    known, the record's ``fields``, and ``exc`` for a traceback. Never raises: a field JSON can't hold is written as text."""

    def format(self, record: logging.LogRecord) -> str:
        out: dict[str, Any] = {"t": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
                               "level": record.levelname.lower(), "logger": record.name, "msg": record.getMessage()}
        for key in ("run_id", "agent"):
            if (value := getattr(record, key, None)) is not None:
                out[key] = value
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            out.update({k: v for k, v in fields.items() if k not in out})
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            out["exc"] = record.exc_text
        return json.dumps(out, default=str, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    """A plain line, with the run when there is one: ``<time> <level> <logger> [<run>] <message> <fields>``."""

    def format(self, record: logging.LogRecord) -> str:
        when = datetime.fromtimestamp(record.created, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        run = f" [{record.run_id}]" if getattr(record, "run_id", None) else ""
        fields = getattr(record, "fields", None)
        extra = f" {json.dumps(fields, default=str, ensure_ascii=False)}" if isinstance(fields, dict) and fields else ""
        line = f"{when} {record.levelname} {record.name}{run} {record.getMessage()}{extra}"
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        return f"{line}\n{record.exc_text}" if record.exc_text else line


def configure_logging(fmt: str | None = None, level: str | None = None, stream=None) -> logging.Handler:
    """One handler on the root logger, writing JSON or text lines to ``stream`` (stderr), with the run context filter.
    Safe to repeat: the handler this set up before is replaced, not doubled."""
    fmt = (fmt or os.environ.get("STUDIO_LOG_FORMAT") or "text").strip().lower()
    if fmt not in ("json", "text"):
        raise ValueError(f"STUDIO_LOG_FORMAT is json or text, not {fmt!r}")
    level_name = (level or os.environ.get("STUDIO_LOG_LEVEL") or "INFO").strip().upper()
    if not isinstance(logging.getLevelName(level_name), int):
        raise ValueError(f"STUDIO_LOG_LEVEL is DEBUG, INFO, WARNING or ERROR, not {level_name!r}")
    root = logging.getLogger()
    for old in [h for h in root.handlers if getattr(h, _MARK, False)]:
        root.removeHandler(old)
    handler = logging.StreamHandler(stream or sys.stderr)
    setattr(handler, _MARK, True)
    handler.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    handler.addFilter(RunContextFilter())
    root.addHandler(handler)
    if root.level > logging.WARNING or root.level == logging.NOTSET:
        root.setLevel(logging.WARNING)
    logging.getLogger(STUDIO_LOGGER).setLevel(level_name)
    return handler

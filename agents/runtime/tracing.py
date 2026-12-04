from __future__ import annotations

import os
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

SERVICE = "agent-studio"
_provider: Any = None


def configure(exporter: Any = None) -> bool:
    """Export spans: to ``exporter`` (tests), or over OTLP to OTEL_EXPORTER_OTLP_ENDPOINT when it is set. Safe to call
    again; returns whether spans are exported."""
    global _provider
    if exporter is None and not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip():
        return _provider is not None
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    if _provider is None:
        _provider = TracerProvider(resource=Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "").strip() or SERVICE}))
        trace.set_tracer_provider(_provider)
        if exporter is None:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            _provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    if exporter is not None:
        _provider.add_span_processor(SimpleSpanProcessor(exporter))
    return True


def exporting() -> bool:
    return _provider is not None


def flush() -> None:
    if _provider is not None:
        _provider.force_flush()


def _tracer():
    return trace.get_tracer("agents")


def start_run(run_id: str, agent: str, version: str, model: str, user: str = "", job: str | None = None) -> Any:
    """The run's root span, open until ``end_run``; the trace every request and step of the run belongs to."""
    attributes = {"studio.run.id": run_id, "agent.name": agent, "agent.version": version, "gen_ai.request.model": model,
                  **({"studio.user": user} if user else {}), **({"studio.job": job} if job else {})}
    return _tracer().start_span(f"run {agent}", kind=SpanKind.SERVER, attributes=attributes)


def ids(span: Any) -> tuple[str, str] | None:
    """The span's trace id and span id as hex, or None for a span nobody records (no exporter)."""
    ctx = span.get_span_context()
    return (format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")) if ctx.is_valid else None


def end_run(span: Any, outcome: dict[str, Any]) -> None:
    """Close the run's span with how it went: its status, what it cost, which model answered, why it failed."""
    status = str(outcome.get("status") or "interrupted")
    attrs = {"studio.run.status": status, **_clean({"studio.run.cost_usd": outcome.get("cost"), "gen_ai.response.model": outcome.get("served"),
                                                     "studio.run.requests": outcome.get("requests"), "studio.run.declined": bool(outcome.get("declined"))})}
    span.set_attributes(attrs)
    if status in ("failed", "interrupted"):
        span.set_status(Status(StatusCode.ERROR, str(outcome.get("error") or status)[:200]))
    else:
        span.set_status(Status(StatusCode.OK))
    span.end()


class Spans:
    """Turns a run's events into spans under its root span: one per run inside a tool, one per tool call, and a
    ``checks`` event on the assistant's span each time a result was checked."""

    def __init__(self, root: Any):
        self.root = root
        self.runs: dict[tuple[str, int, int | None], Any] = {}
        self.tools: dict[int, Any] = {}

    def see(self, e: dict[str, Any]) -> None:
        kind, key = e.get("type"), (e.get("agent") or "", e.get("depth", 0), e.get("in_call"))
        at = _ns(e.get("t"))
        if kind == "run_start":
            attrs = _clean({"agent.name": e.get("agent"), "gen_ai.request.model": e.get("model"), "agent.tools": len(e.get("tools") or []),
                            "agent.checks": ",".join(e.get("checks") or []), "agent.skills": ",".join(f"{s.get('name')}@{s.get('version')}" for s in e.get("skills") or [])})
            if e.get("depth", 0) <= 1:
                self.root.set_attributes(attrs)
                self.runs[key] = self.root
            else:
                parent = self.tools.get(e.get("in_call")) or self.root
                self.runs[key] = _tracer().start_span(f"run {e.get('agent')}", context=trace.set_span_in_context(parent), attributes=attrs,
                                                      start_time=at)
        elif kind == "tool_call":
            parent = self.runs.get(key) or self.root
            self.tools[e["id"]] = _tracer().start_span(f"tool {e.get('tool')}", context=trace.set_span_in_context(parent), kind=SpanKind.CLIENT,
                                                       attributes=_clean({"tool.name": e.get("tool"), "agent.name": e.get("agent")}), start_time=at)
        elif kind == "tool_result":
            span = self.tools.pop(e.get("id"), None)
            if span is not None:
                span.set_attributes(_clean({"tool.ok": bool(e.get("ok")), "tool.ms": e.get("ms"), "tool.result_chars": e.get("size")}))
                if not e.get("ok"):
                    span.set_status(Status(StatusCode.ERROR, str(e.get("preview") or "failed")[:200]))
                span.end(end_time=at)
        elif kind == "tool_blocked":
            self.root.add_event("tool_blocked", _clean({"tool.name": e.get("tool"), "tool.server": e.get("server")}), timestamp=at)
        elif kind == "checks":
            span = self.runs.get(key) or self.root
            span.add_event("checks", _clean({"checks.passed": bool(e.get("passed")), "checks.run": len(e.get("checks") or []),
                                             "checks.failed": ",".join(e.get("failed") or []), "checks.issues": len(e.get("issues") or []),
                                             "checks.declined": bool(e.get("declined"))}), timestamp=at)
        elif kind in ("run_end", "run_failed"):
            span = self.runs.pop(key, None)
            if span is None or span is self.root:
                return
            span.set_attributes(_clean({"studio.run.cost_usd": e.get("cost"), "studio.run.requests": e.get("requests"),
                                        "gen_ai.response.model": ",".join(e.get("served") or []) or None}))
            if kind == "run_failed":
                span.set_status(Status(StatusCode.ERROR, str(e.get("error") or "failed")[:200]))
            elif e.get("declined"):
                span.set_attribute("studio.run.declined", True)
            span.end(end_time=at)

    def close(self) -> None:
        """End whatever is still open: a run that stopped between a call and its result."""
        for span in [*self.tools.values(), *(s for s in self.runs.values() if s is not self.root)]:
            span.set_status(Status(StatusCode.ERROR, "left open"))
            span.end()
        self.tools.clear()
        self.runs.clear()


def _ns(t: Any) -> int | None:
    return int(float(t) * 1e9) if t else None


def _clean(attrs: dict[str, Any]) -> dict[str, Any]:
    """Attributes OpenTelemetry takes: no None, and nothing empty."""
    return {k: v for k, v in attrs.items() if v is not None and v != ""}

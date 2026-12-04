"""The Studio's figures in Prometheus text exposition format, for ``/metrics`` (agents/ui/server.py).

Every figure is derived from what the runs table already holds, over a rolling window the caller
(agents/ui/server.py) chooses. Labels carry platform values only - a run's status and its job's kind -
never an assistant's name, a model, a user or any configuration value: a label is the one place a
value cannot stay private, because every combination of labels is public to whoever can read the page.

The figures are counts over a window that moves with each scrape, so any of them can go down between
scrapes; they are therefore all gauges, even the ones whose names end in ``_sum`` or ``_count``.
"""
from __future__ import annotations

from typing import Any

# A run's status and its job's kind, as agents/state.py and agents/metrics.py spell them.
KINDS = ("work", "evaluation")
STATUSES = ("queued", "running", "ok", "partial", "declined", "failed", "interrupted")


def _escape(value: str) -> str:
    """A label value as the text format spells it (it is escaped, never dropped)."""
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _number(value: int | float | None) -> str:
    if value is None:
        return "0"
    if isinstance(value, int):
        return str(value)
    text = f"{value:.6f}".rstrip("0").rstrip(".")
    return text or "0"


def _seconds(run: dict[str, Any]) -> float | None:
    created, finished = run.get("created_at"), run.get("finished_at")
    return finished - created if created is not None and finished is not None else None


def render(runs: list[dict[str, Any]], *, window_days: int, daily_budget: float, spent_today: float,
           reserved: float) -> str:
    """The text exposition of ``runs`` (as ``Store.metric_runs`` returns them) and today's budget figures."""
    lines: list[str] = [
        "# HELP taskforge_scrape_window_days How many days of runs the run figures cover.",
        "# TYPE taskforge_scrape_window_days gauge",
        f"taskforge_scrape_window_days {window_days}",
    ]

    counts: dict[tuple[str, str], int] = {}
    durations: dict[str, list[float]] = {}
    costs: dict[str, float] = {}
    requests: dict[str, int] = {}
    retries = errors = 0
    for r in runs:
        kind = r["kind"] if r.get("kind") in KINDS else "work"
        counts[(kind, str(r.get("status") or "queued"))] = counts.get((kind, str(r.get("status") or "queued")), 0) + 1
        if (seconds := _seconds(r)) is not None:
            durations.setdefault(kind, []).append(seconds)
        if r.get("cost") is not None:
            costs[kind] = costs.get(kind, 0.0) + float(r["cost"])
        if r.get("requests") is not None:
            requests[kind] = requests.get(kind, 0) + int(r["requests"])
        retries += int(r.get("check_retries") or 0)
        errors += int(r.get("tool_errors") or 0)

    lines += [
        "# HELP taskforge_runs Runs in the window, by their job's kind and their status (an evaluation's "
        "outcome is the status of a run of kind 'evaluation').",
        "# TYPE taskforge_runs gauge",
    ]
    lines += [f'taskforge_runs{{kind="{_escape(k)}",status="{_escape(s)}"}} {n}' for (k, s), n in sorted(counts.items())]

    lines += [
        "# HELP taskforge_run_duration_seconds How long finished runs took: count, total and longest, in seconds.",
        "# TYPE taskforge_run_duration_seconds_count gauge",
        "# TYPE taskforge_run_duration_seconds_sum gauge",
        "# TYPE taskforge_run_duration_seconds_max gauge",
    ]
    for kind in sorted(durations):
        ds = durations[kind]
        label = f'{{kind="{_escape(kind)}"}}'
        lines += [f"taskforge_run_duration_seconds_count{label} {len(ds)}",
                  f"taskforge_run_duration_seconds_sum{label} {_number(round(sum(ds), 6))}",
                  f"taskforge_run_duration_seconds_max{label} {_number(round(max(ds), 6))}"]

    lines += ["# HELP taskforge_run_cost_usd_sum What finished runs cost, in US dollars (a cap held for a failed run "
              "whose cost is unknown counts as its cost).",
              "# TYPE taskforge_run_cost_usd_sum gauge",
              "# HELP taskforge_run_requests_sum How many model requests finished runs made.",
              "# TYPE taskforge_run_requests_sum gauge",
              "# HELP taskforge_check_retries How many checks sent the model back for another round, over all runs.",
              "# TYPE taskforge_check_retries gauge",
              "# HELP taskforge_tool_errors How many tool calls failed, over all runs.",
              "# TYPE taskforge_tool_errors gauge"]
    for kind in sorted(set(costs) | set(requests)):
        label = f'{{kind="{_escape(kind)}"}}'
        if costs.get(kind):
            lines.append(f"taskforge_run_cost_usd_sum{label} {_number(round(costs[kind], 6))}")
        if requests.get(kind):
            lines.append(f"taskforge_run_requests_sum{label} {requests[kind]}")
    lines += [f"taskforge_check_retries {retries}", f"taskforge_tool_errors {errors}"]

    lines += [
        "# HELP taskforge_budget_daily_cap_usd The daily budget every run of this deployment shares (0: no cap).",
        "# TYPE taskforge_budget_daily_cap_usd gauge",
        f"taskforge_budget_daily_cap_usd {_number(daily_budget)}",
        "# HELP taskforge_budget_spent_today_usd What runs that started today cost, cap-held failures included.",
        "# TYPE taskforge_budget_spent_today_usd gauge",
        f"taskforge_budget_spent_today_usd {_number(spent_today)}",
        "# HELP taskforge_budget_reserved_usd The cost caps held right now by runs that are still going.",
        "# TYPE taskforge_budget_reserved_usd gauge",
        f"taskforge_budget_reserved_usd {_number(reserved)}",
    ]
    return "\n".join(lines) + "\n"

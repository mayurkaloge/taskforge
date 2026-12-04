from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any

FAILED = ("failed", "interrupted")
RESULTS = ("ok", "partial")
FINISHED = ("ok", "partial", "declined", "failed", "interrupted")

BUDGET_WARN = 0.8
STREAK = 3
DROP = 0.2
MIN_RESULTS = 5
REVIEW_LAG = timedelta(days=1)
CALLBACK_WINDOW = timedelta(days=1)
CHANGE_WINDOW = timedelta(days=7)


def _rate(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lo, hi = math.floor(k), math.ceil(k)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 3)


def stats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """The figures for one group of runs (any order)."""
    finished = [r for r in runs if r["status"] in FINISHED]
    results = [r for r in finished if r["status"] in RESULTS]
    declined = sum(r["status"] == "declined" for r in finished)
    failed = sum(r["status"] in FAILED for r in finished)
    accepted = sum(bool(r["accepted"]) for r in results)
    costs = [r["cost"] for r in finished if r["cost"] is not None]
    requests = [r["requests"] for r in finished if r["requests"] is not None]
    seconds = [r["finished_at"] - r["created_at"] for r in finished if r["finished_at"] is not None and r["created_at"] is not None]
    return {
        "runs": len(runs), "finished": len(finished), "ok": sum(r["status"] == "ok" for r in finished),
        "partial": sum(r["status"] == "partial" for r in finished), "declined": declined, "failed": failed,
        "accepted": accepted, "acceptance_rate": _rate(accepted, len(results)), "decline_rate": _rate(declined, len(finished)),
        "failure_rate": _rate(failed, len(finished)),
        "cost": round(sum(costs), 4) if costs else None, "cost_per_run": round(sum(costs) / len(costs), 4) if costs else None,
        "cost_estimated": sum(bool(r.get("cost_estimated")) for r in finished),
        "requests": sum(requests) if requests else None, "requests_per_run": round(sum(requests) / len(requests), 2) if requests else None,
        "seconds_p50": _percentile(seconds, 0.5), "seconds_p95": _percentile(seconds, 0.95),
        "check_retries": sum(r.get("check_retries", 0) for r in finished),
        "check_retries_per_run": _rate(sum(r.get("check_retries", 0) for r in finished), len(finished)),
        "tool_errors": sum(r.get("tool_errors", 0) for r in finished),
        "callback_failures": sum(_callback_failed(r) for r in finished),
    }


def _callback_failed(run: dict[str, Any]) -> bool:
    return isinstance(run.get("callback"), dict) and run["callback"].get("status") == "failed"


def _work(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in runs if r.get("kind") != "evaluation"]


def _day(t: float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")


def _groups(runs: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    """Runs grouped by ``key``, in the order each value first appeared, with when it was first and last seen."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for r in sorted(runs, key=lambda x: x["created_at"] or 0):
        groups.setdefault(r.get(key), []).append(r)
    return [{key: value, "first_seen": rs[0]["created_at"], "last_seen": rs[-1]["created_at"], **stats(rs)} for value, rs in groups.items()]


def eval_pass_rates(reports: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per version (fingerprint): its latest evaluation's cases, cases passed, pass rate and when it finished."""
    out: dict[str, dict[str, Any]] = {}
    for rep in sorted(reports, key=lambda x: x.get("finished") or 0):
        if fp := rep.get("fingerprint"):
            cases, passed = int(rep.get("cases") or 0), int(rep.get("cases_passed") or 0)
            out[fp] = {"cases": cases, "cases_passed": passed, "pass_rate": _rate(passed, cases), "evaluated": rep.get("finished"),
                       "complete": rep.get("complete")}
    return out


def agent_metrics(agent: str, runs: list[dict[str, Any]], reports: list[dict[str, Any]], since: float, now: float) -> dict[str, Any]:
    """One assistant's figures for the window from ``since`` to ``now`` (epoch seconds)."""
    work = _work(runs)
    evals = eval_pass_rates(reports)
    versions = _groups(work, "version")
    for v in versions:
        v["evaluation"] = evals.get(v["version"]) if v["version"] else None
    days = {d["day"]: d for d in _groups([{**r, "day": _day(r["created_at"])} for r in work], "day")}
    first = datetime.fromtimestamp(since, timezone.utc).date()
    by_day = []
    for n in range((datetime.fromtimestamp(now, timezone.utc).date() - first).days + 1):
        day = (first + timedelta(days=n)).strftime("%Y-%m-%d")
        by_day.append(days.get(day) or {"day": day, **stats([])})
    return {"agent": agent, "since": since, "until": now, "totals": stats(work), "by_version": versions,
            "by_served": _groups(work, "served"), "by_day": by_day,
            "evaluation_runs": len(runs) - len(work),
            "evaluations": [{"version": fp, **e} for fp, e in sorted(evals.items(), key=lambda kv: kv[1]["evaluated"] or 0)]}


def signals(runs: list[dict[str, Any]], *, daily_budget: float, spent_today: float, reserved: float, now: float) -> list[dict[str, Any]]:
    """What operations should know about now, worst first. ``runs``: the runs of the window (``Store.metric_runs``)."""
    out: list[dict[str, Any]] = []
    if daily_budget > 0:
        used = (spent_today + reserved) / daily_budget
        if used >= BUDGET_WARN:
            out.append({"kind": "budget_near_cap", "severity": "critical" if used >= 1 else "warning", "agent": None, "at": now,
                        "message": f"{used:.0%} of today's ${daily_budget:.2f} budget is spent or held "
                                   f"(${spent_today:.2f} spent, ${reserved:.2f} held by running runs)",
                        "detail": {"daily_budget": daily_budget, "spent_today": spent_today, "reserved": reserved, "used": round(used, 4)}})
    by_agent: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(_work(runs), key=lambda x: (x["created_at"] or 0, x["id"])):
        by_agent.setdefault(r["agent"], []).append(r)
    for agent, rs in sorted(by_agent.items()):
        out += _agent_signals(agent, rs, now)
    rank = {"critical": 0, "warning": 1, "info": 2}
    return sorted(out, key=lambda s: (rank[s["severity"]], -(s["at"] or 0)))


def _agent_signals(agent: str, runs: list[dict[str, Any]], now: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    finished = [r for r in runs if r["status"] in FINISHED]
    streak = []
    for r in reversed(finished):
        if r["status"] not in FAILED:
            break
        streak.append(r)
    if len(streak) >= STREAK:
        out.append({"kind": "failure_streak", "severity": "critical", "agent": agent, "at": streak[-1]["created_at"],
                    "message": f"{agent}: the last {len(streak)} runs all failed or were interrupted",
                    "detail": {"runs": len(streak), "latest": streak[0]["id"]}})

    versions: dict[str, list[dict[str, Any]]] = {}
    for r in finished:
        if r.get("version"):
            versions.setdefault(r["version"], []).append(r)
    if len(versions) >= 2:
        (old, old_runs), (new, new_runs) = list(versions.items())[-2:]
        reviewed = lambda rs: [r for r in rs if r["status"] in RESULTS and (r["finished_at"] or now) <= now - REVIEW_LAG.total_seconds()]
        a, b = reviewed(old_runs), reviewed(new_runs)
        if len(a) >= MIN_RESULTS and len(b) >= MIN_RESULTS:
            before, after = sum(r["accepted"] for r in a) / len(a), sum(r["accepted"] for r in b) / len(b)
            if before - after >= DROP:
                out.append({"kind": "acceptance_drop", "severity": "warning", "agent": agent, "at": new_runs[0]["created_at"],
                            "message": f"{agent}: {after:.0%} of version {new[:7]}'s results were accepted, against {before:.0%} "
                                       f"for version {old[:7]} before it",
                            "detail": {"version": new, "previous": old, "acceptance": round(after, 4), "previous_acceptance": round(before, 4),
                                       "results": len(b), "previous_results": len(a)}})

    by_model: dict[str, list[dict[str, Any]]] = {}
    for r in finished:
        if r.get("served"):
            by_model.setdefault(r["model"], []).append(r)
    for model, rs in sorted(by_model.items()):
        last = rs[-1]["served"]
        before = next((r for r in reversed(rs) if r["served"] != last), None)
        if before is not None:
            since = next(r for r in rs if r["created_at"] > before["created_at"] and r["served"] == last)
            if since["created_at"] < now - CHANGE_WINDOW.total_seconds():
                continue
            out.append({"kind": "served_model_change", "severity": "warning", "agent": agent, "at": since["created_at"],
                        "message": f"{agent}: {model} is now answered by {last}, not {before['served']}",
                        "detail": {"model": model, "served": last, "previous": before["served"], "since_run": since["id"]}})

    failed = [r for r in finished if _callback_failed(r) and (r["finished_at"] or 0) >= now - CALLBACK_WINDOW.total_seconds()]
    if failed:
        out.append({"kind": "callback_failures", "severity": "warning", "agent": agent, "at": failed[0]["finished_at"],
                    "message": f"{agent}: {len(failed)} result{'s' if len(failed) != 1 else ''} could not be delivered to the "
                               "caller's address in the last day",
                    "detail": {"runs": [r["id"] for r in failed[-10:]], "count": len(failed)}})
    return out

from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any

GROUPS = {
    "Review and sign-off": ("decide_finding", "accept_run", "accept_part"),
    "Runs": ("start_run", "scheduled_run"),
    "Agents": ("save_assistant", "duplicate_assistant", "share_agent", "save_test_cases", "run_evaluation"),
    "Schedules": ("save_schedule", "pause_schedule", "resume_schedule", "delete_schedule"),
    "Skills": ("save_skill", "delete_skill"),
    "Tools": ("save_source", "approve_tools", "remove_source"),
    "Data policy": ("change_data_policy",),
    "Sign-in and exports": ("sign_in", "export_activity", "create_token", "revoke_token"),
}


def _quoted(title: str | None, fallback: str) -> str:
    return f"“{title}”" if title else fallback


def sentence(a: dict[str, Any], work: dict[str, dict[str, Any]]) -> str:
    """What one action did, as a sentence without its subject: "signed off “Payments October”". ``work``: each run id
    in the log -> its piece of work (id, title)."""
    act, target, d = a["action"], a.get("target") or "", a.get("detail") or {}
    on = (work.get(target) or {}).get("title")
    if act == "save_assistant":
        return f"{'changed' if d.get('overwrite') else 'created'} the agent {target}"
    if act == "duplicate_assistant":
        return f"copied the agent {target}" + (f" as {d['name']}" if d.get("name") else "")
    if act == "share_agent":
        return f"made {target} ready for everyone" if d.get("ready") else f"took {target} back to builders only"
    if act == "save_test_cases":
        return f"changed the test cases of {target}"
    if act == "run_evaluation":
        return f"evaluated {target}" + (f" on {d['model']}" if d.get("model") else "")
    if act == "save_skill":
        return f"saved the skill {target}" + (f" in the {d['pack']} pack" if d.get("pack") else "")
    if act == "delete_skill":
        return f"removed the skill {target}" + (f" from the {d['pack']} pack" if d.get("pack") else "")
    if act == "save_source":
        return f"saved the tool source {target}"
    if act == "remove_source":
        return f"removed the tool source {target}"
    if act == "approve_tools":
        tools = d.get("tools") or []
        return f"set the approved tools of {target}" + (f": {len(tools)} approved" if isinstance(tools, list) else "")
    if act == "change_data_policy":
        parts = [f"{c['provider']} {'may now receive ' + ', '.join(c['added']) if c.get('added') else ''}"
                 f"{'; ' if c.get('added') and c.get('removed') else ''}{'may no longer receive ' + ', '.join(c['removed']) if c.get('removed') else ''}"
                 for c in d.get("changes") or []]
        enforced = "" if "enforce" not in d else f" (enforced: {'yes' if d['enforce'] else 'no'})"
        return "changed the data policy" + (f": {'; '.join(parts)}" if parts else "") + enforced
    if act == "save_schedule":
        return f"saved a schedule of {target}" + ("" if d.get("enabled", True) else ", paused")
    if act in ("pause_schedule", "resume_schedule"):
        return f"{act.split('_')[0]}d a schedule of {target}"
    if act == "delete_schedule":
        return f"removed the schedule “{d['name']}” of {target}" if d.get("name") else f"removed a schedule of {target}"
    if act == "scheduled_run":
        return f"started a scheduled run of {target}" if d.get("started") else f"skipped a scheduled run of {target}"
    if act == "start_run":
        return f"started {target.split('/')[0]}" + (f" on {d['model']}" if d.get("model") else "") + (f": {_quoted(on, '')}" if on else "")
    if act == "decide_finding":
        verb = {"confirmed": "confirmed", "dismissed": "dismissed"}.get(d.get("decision"), "decided")
        return f"{verb} a finding in {_quoted(on, 'a piece of work')}"
    if act == "accept_run":
        return f"signed off {_quoted(on, 'a result')}" if d.get("accepted", True) else f"took back the sign-off of {_quoted(on, 'a result')}"
    if act == "accept_part":
        return f"accepted a part of {target}"
    if act == "export_activity":
        return "downloaded the activity log"
    if act == "create_token":
        return "created an API token" + (f" “{d['name']}”" if d.get("name") else "")
    if act == "revoke_token":
        return "revoked an API token"
    if act == "sign_in":
        return f"signed in as {d.get('role', '?')}" + (" (dev mode)" if d.get("dev") else "")
    return f"{act.replace('_', ' ')}" + (f" {target}" if target else "")


def link(a: dict[str, Any], work: dict[str, dict[str, Any]], agents: set[str]) -> str | None:
    """Where in the Studio an action can be looked at, if anywhere."""
    target = a.get("target") or ""
    if target in work:
        return f"#work/{work[target]['job']}"
    if a["action"] in ("save_source", "approve_tools") and target:
        return f"#source/{target}"
    if target in agents:
        return f"#agent/{target}"
    return None


def as_csv(rows: list[dict[str, Any]]) -> str:
    """The rows as a CSV: when (UTC), who, what happened, the action and its target. A cell that a spreadsheet would read
    as a formula is written as text."""
    out = io.StringIO()
    w = csv.writer(out)
    w.writerow(["When (UTC)", "Who", "What happened", "Action", "Target"])
    for r in rows:
        when = datetime.fromtimestamp(r["created_at"], timezone.utc).strftime("%Y-%m-%d %H:%M:%S") if r.get("created_at") is not None else ""
        w.writerow([_cell(x) for x in (when, r.get("who") or "", r.get("did") or "", r.get("action") or "", r.get("target") or "")])
    return out.getvalue()


def _cell(value: str) -> str:
    value = str(value)
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value

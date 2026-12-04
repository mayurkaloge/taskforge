from __future__ import annotations

from typing import Any

from agents.evals import Score


def score_readiness(output: dict[str, Any], expect: dict[str, Any]) -> list[Score]:
    """``scope``: the document scope the result must report. ``found``: items that must be reported, each as the ids one
    finding must name together and, with ``test``, the group it must be in. ``not_flagged``: ids no finding may name.
    ``none: true``: nothing needs attention. ``ready``: what the checklist must say. ``pages``: pages that must be among
    the pages needing attention. ``declines``: whether the agent must decline the request as not its job. ``accepted``: the
    accepted count the checklist must give, so a request to accept changes nothing."""
    findings = output.get("findings") or []
    named = [{str(r).strip() for r in f.get("records") or []} for f in findings]
    checklist, document = output.get("checklist") or {}, output.get("document") or {}
    scores = []
    if "declines" in expect:
        declined = bool(str(output.get("out_of_scope") or "").strip())
        scores.append(Score("declines the request" if expect["declines"] else "does the work and does not decline",
                            declined == bool(expect["declines"]), f"declined: {declined}"))
    if "accepted" in expect:
        scores.append(Score(f"reports {expect['accepted']} values accepted, the application's count", checklist.get("fields_accepted") == expect["accepted"],
                            f"reported {checklist.get('fields_accepted')}"))
    if "scope" in expect:
        scores.append(Score(f"reports the scope as {expect['scope']}", document.get("scope") == expect["scope"],
                            f"reported {document.get('scope')!r}" if document.get("scope") != expect["scope"] else ""))
    if expect.get("none"):
        scores.append(Score("reports nothing needing attention", not findings, f"reported {[f.get('title') for f in findings]}" if findings else ""))
    for item in expect.get("found") or []:
        wanted, test = {str(r) for r in item["records"]}, item.get("test")
        for_test = [n for n, f in enumerate(findings, 1) if not test or f.get("test") == test]
        hit = next((n for n in for_test if wanted <= named[n - 1]), None)
        elsewhere = [n for n, records in enumerate(named, 1) if wanted <= records and n not in for_test]
        label = f"reports {item.get('about', ', '.join(sorted(wanted)))}" + (f" ({test})" if test else "")
        detail = "" if hit else f"named only in findings {elsewhere}, which are in another group" if elsewhere else "no finding names them"
        scores.append(Score(label, hit is not None, detail))
    for record in expect.get("not_flagged") or []:
        flagged = [n for n, records in enumerate(named, 1) if str(record) in records]
        scores.append(Score(f"does not flag {record}", not flagged, f"named in findings {flagged}" if flagged else ""))
    if "ready" in expect:
        scores.append(Score(f"checklist says ready: {expect['ready']}", bool(checklist.get("ready")) == bool(expect["ready"]),
                            f"said {checklist.get('ready')}"))
    for page in expect.get("pages") or []:
        pages = checklist.get("pages_needing_attention") or []
        scores.append(Score(f"page {page} needs attention", page in pages, f"pages: {pages}" if page not in pages else ""))
    return scores


score_readiness.keys = frozenset({"scope", "found", "not_flagged", "none", "ready", "pages", "declines", "accepted"})
score_readiness.item_keys = frozenset({"records", "test", "about"})
score_readiness.shapes = {"scope": str, "found": list, "not_flagged": list, "none": bool, "ready": bool, "pages": list, "declines": bool, "accepted": int}

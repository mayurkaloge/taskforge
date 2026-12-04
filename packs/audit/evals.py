from __future__ import annotations

import re
from typing import Any

from agents.evals import Score


def _words(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def score_findings(output: dict[str, Any], expect: dict[str, Any]) -> list[Score]:
    """``found``: exceptions that must be reported, each as the records one finding must name together and, with
    ``test``, the test that finding must be for (a skill's name), so records named in a finding about something else
    don't count. ``not_flagged``: records no finding may name. ``none: true``: clean data, no finding at all. (A
    finding's total is held to its records by the output type's own check.)"""
    findings = output.get("findings") or []
    named = [{str(r).strip() for r in f.get("records") or []} for f in findings]
    scores = []
    if expect.get("none"):
        titles = [str(f.get("title") or f.get("records")) for f in findings]
        scores.append(Score("reports no exceptions on clean data", not findings, f"reported {titles}" if findings else ""))
    for item in expect.get("found") or []:
        wanted = {str(r) for r in item["records"]}
        about, test = item.get("about", ""), item.get("test")
        for_test = [n for n, f in enumerate(findings, 1) if not test or _words(test) in _words(str(f.get("test") or ""))]
        hit = next((n for n in for_test if wanted <= named[n - 1]), None)
        elsewhere = [n for n, records in enumerate(named, 1) if wanted <= records and n not in for_test]
        partly = [n for n, records in enumerate(named, 1) if wanted & records and n not in elsewhere]
        label = f"finds {about}: {', '.join(sorted(wanted))}" + (f" (test {test})" if test else "")
        detail = ("" if hit else f"named only in findings {elsewhere}, which are for another test" if elsewhere
                  else f"findings {partly} name only some of them" if partly else "no finding names them")
        scores.append(Score(label, hit is not None, detail))
    for record in expect.get("not_flagged") or []:
        flagged = [n for n, records in enumerate(named, 1) if str(record) in records]
        scores.append(Score(f"does not flag {record}", not flagged, f"named in findings {flagged}" if flagged else ""))
    return scores


score_findings.keys = frozenset({"found", "not_flagged", "none"})
score_findings.item_keys = frozenset({"records", "test", "about"})
score_findings.shapes = {"found": list, "not_flagged": list, "none": bool}

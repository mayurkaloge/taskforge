from __future__ import annotations

import hashlib
import json
from typing import Any


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:12]


def items(output: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    """The reviewable items of a result (its findings), or None when it has none to review one by one."""
    found = (output or {}).get("findings") if isinstance(output, dict) else None
    return [f for f in found if isinstance(f, dict)] if isinstance(found, list) else None


def keys(found: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(key, version) of each finding, in order; two findings with the same key get it numbered."""
    out, seen = [], {}
    for f in found:
        key = _hash([str(f.get("test") or ""), sorted(str(r) for r in f.get("records") or [])])
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > 1:
            key = f"{key}-{seen[key]}"
        quotes = sorted(str(c.get("quote") or "") for c in f.get("citations") or [] if isinstance(c, dict))
        out.append((key, _hash([f.get("amount"), f.get("risk"), quotes])))
    return out


def review(found: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Where each finding stands: its key and version, its decision if one holds for this version, and the earlier
    decision when the finding changed since."""
    latest: dict[str, dict[str, Any]] = {}
    for d in decisions:
        latest[d["key"]] = d
    out = []
    for key, version in keys(found):
        d = latest.get(key)
        holds = d is not None and d["version"] == version
        out.append({"key": key, "version": version,
                    "decision": d["decision"] if holds else None, "reason": d["reason"] if holds else None,
                    "by": d["decided_by"] if holds else None, "at": d["created_at"] if holds else None,
                    "earlier": {"decision": d["decision"], "reason": d["reason"], "by": d["decided_by"], "at": d["created_at"]}
                    if d is not None and not holds else None})
    return out


def undecided(found: list[dict[str, Any]], decisions: list[dict[str, Any]]) -> int:
    return sum(1 for r in review(found, decisions) if r["decision"] is None)

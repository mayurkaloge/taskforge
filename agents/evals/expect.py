from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import Score

KINDS = ("contains", "not_contains", "includes", "excludes", "count", "declines", "equals", "covers", "matches")
FIELDS = ("in", "min", "max", "about", "share")


def problems(expect: Any) -> list[str]:
    """What is wrong with a list of expectations, in words; empty when it is fine."""
    if not isinstance(expect, list) or not expect:
        return [f"expect is a list of expectations ({', '.join(KINDS)})"]
    found = []
    for n, item in enumerate(expect, 1):
        if not isinstance(item, dict):
            found.append(f"expectation {n} is not a mapping")
            continue
        kinds = [k for k in KINDS if k in item]
        if len(kinds) != 1:
            found.append(f"expectation {n} has {kinds or 'none'} of {list(KINDS)}; give exactly one")
            continue
        kind, value = kinds[0], item[kinds[0]]
        extra = set(item) - {kind, *FIELDS}
        if extra:
            found.append(f"expectation {n} ({kind}): unknown fields {sorted(extra)}")
        if kind in ("contains", "not_contains") and not str(value or "").strip():
            found.append(f"expectation {n} ({kind}): give the words")
        if kind in ("includes", "excludes"):
            if not isinstance(value, list) or not value or not item.get("in"):
                found.append(f"expectation {n} ({kind}): give a list of values and, in, the path of the list they are in")
        if kind == "count" and ("min" not in item and "max" not in item or not str(value or "").strip()):
            found.append(f"expectation {n} (count): give the path of the list and min, max or both")
        elif kind == "count":
            bounds = [item[k] for k in ("min", "max") if k in item]
            if not all(isinstance(b, int) and not isinstance(b, bool) and b >= 0 for b in bounds):
                found.append(f"expectation {n} (count): min and max are whole numbers, 0 or more")
            elif len(bounds) == 2 and bounds[0] > bounds[1]:
                found.append(f"expectation {n} (count): at least {bounds[0]} and at most {bounds[1]} can never both hold")
        if kind == "declines" and not isinstance(value, bool):
            found.append(f"expectation {n} (declines): true or false")
        if kind == "equals" and (not str(item.get("in") or "").strip() or not isinstance(value, (bool, int, float, str))):
            found.append(f"expectation {n} (equals): give the value (true, false, a number or words) and, in, the field it is in")
        if kind == "covers":
            if not isinstance(value, list) or not value:
                found.append(f"expectation {n} (covers): give the list of values the result should name")
            share = item.get("share", 1)
            if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1:
                found.append(f"expectation {n} (covers): share is the part of them that must be there, above 0 and at most 1")
        if kind == "matches":
            name = str(value or "").strip().replace("\\", "/")
            if not name or name.startswith("/") or ":" in name or ".." in name.split("/"):
                found.append(f"expectation {n} (matches): give a reference file next to the case file (a relative path, no ..)")
    return found


def describe(item: dict[str, Any]) -> str:
    """One expectation in words, as the Studio and reports show it."""
    if item.get("about"):
        return str(item["about"])
    if "contains" in item:
        return f'mentions "{item["contains"]}"'
    if "not_contains" in item:
        return f'never mentions "{item["not_contains"]}"'
    if "includes" in item:
        return f"one {_item_word(item['in'])} holds {', '.join(map(str, item['includes']))}"
    if "excludes" in item:
        return f"no {_item_word(item['in'])} holds {', '.join(map(str, item['excludes']))}"
    if "count" in item:
        bounds = " and ".join(p for p in (f"at least {item['min']}" if "min" in item else "",
                                          f"at most {item['max']}" if "max" in item else "") if p)
        return f"{bounds} {item['count']}"
    if "equals" in item:
        return f"{item['in']} is {json.dumps(item['equals']) if isinstance(item['equals'], bool) else item['equals']}"
    if "covers" in item:
        share = item.get("share", 1)
        how = "all" if share == 1 else f"at least {share:.0%}"
        return f"{how} of {', '.join(map(str, item['covers']))} are {'in ' + str(item['in']) if item.get('in') else 'mentioned'}"
    if "matches" in item:
        return f"{item['in'] if item.get('in') else 'the result'} matches {item['matches']}"
    return "declines the request as not its job" if item.get("declines") else "does the task (does not decline it)"


def _item_word(path: str) -> str:
    head = str(path).split(".")[0]
    return head[:-1] if head.endswith("s") else head


def items_at(result: Any, path: str) -> list[set[str]]:
    """The items of the first list along ``path``, each as the set of values below it on the rest of the path."""
    keys = [k for k in str(path).split(".") if k]

    def values(node: Any, rest: list[str]) -> set[str]:
        if not rest:
            if isinstance(node, list):
                return {str(v).strip() for v in node}
            return set() if node is None else {str(node).strip()}
        if isinstance(node, list):
            return set().union(*(values(v, rest) for v in node)) if node else set()
        return values(node.get(rest[0]), rest[1:]) if isinstance(node, dict) else set()

    node: Any = result
    for i, key in enumerate(keys):
        node = node.get(key) if isinstance(node, dict) else None
        if isinstance(node, list):
            return [values(item, keys[i + 1:]) for item in node]
        if node is None:
            return []
    return [values(node, [])]


def _said(node: Any) -> list[str]:
    """What a result says: its values, never its field names (a result always has a field named "findings")."""
    if isinstance(node, dict):
        return [s for v in node.values() for s in _said(v)]
    if isinstance(node, list):
        return [s for v in node for s in _said(v)]
    return [] if node is None else [str(node)]


def score(result: dict[str, Any], expect: list[dict[str, Any]], folder: Path | None = None) -> list[Score]:
    """``folder``: where the case file is, which a reference file (``matches``) is named relative to."""
    text = "\n".join(_said(result)).casefold()
    declined = bool(str(result.get("out_of_scope") or "").strip())
    scores = []
    for item in expect:
        what = describe(item)
        if "contains" in item:
            scores.append(Score(what, str(item["contains"]).casefold() in text, "" if str(item["contains"]).casefold() in text else "not in the result"))
        elif "not_contains" in item:
            hit = str(item["not_contains"]).casefold() in text
            scores.append(Score(what, not hit, "it is in the result" if hit else ""))
        elif "includes" in item:
            wanted = {str(v).strip() for v in item["includes"]}
            items = items_at(result, item["in"])
            full = any(wanted <= values for values in items)
            partly = [n for n, values in enumerate(items, 1) if wanted & values]
            scores.append(Score(what, full, "" if full else f"items {partly} hold only some of them" if partly else "no item holds them"))
        elif "excludes" in item:
            if _missing(result, item["in"]):
                scores.append(Score(what, False, f"the result has no {item['in']}"))
                continue
            unwanted = {str(v).strip() for v in item["excludes"]}
            hits = [n for n, values in enumerate(items_at(result, item["in"]), 1) if unwanted & values]
            scores.append(Score(what, not hits, f"items {hits} hold them" if hits else ""))
        elif "count" in item:
            if _missing(result, item["count"]):
                scores.append(Score(what, False, f"the result has no {item['count']}"))
                continue
            n = len(items_at(result, item["count"])) if isinstance(_walk(result, item["count"]), list) else 0
            ok = item.get("min", n) <= n <= item.get("max", n)
            scores.append(Score(what, ok, "" if ok else f"there are {n}"))
        elif "equals" in item:
            got, want = _walk(result, item["in"]), item["equals"]
            ok = got is want if isinstance(want, bool) else got == want if isinstance(want, (int, float)) and not isinstance(got, bool)                 else str(got if got is not None else "").strip().casefold() == str(want).strip().casefold()
            scores.append(Score(what, ok, "" if ok else f"it is {json.dumps(got, ensure_ascii=False, default=str)[:80]}"))
        elif "declines" in item:
            ok = declined == bool(item["declines"])
            scores.append(Score(what, ok, "" if ok else ("it declined" if declined else "it did not decline")))
        elif "covers" in item:
            wanted = [str(v).strip() for v in item["covers"]]
            if item.get("in"):
                present = set().union(*items_at(result, item["in"]))
                missing = [v for v in wanted if v not in present]
            else:
                missing = [v for v in wanted if v.casefold() not in text]
            have = len(wanted) - len(missing)
            ok = have >= item.get("share", 1) * len(wanted) - 1e-9
            scores.append(Score(what, ok, "" if ok else f"{have} of {len(wanted)}; missing {', '.join(missing[:10])}"))
        elif "matches" in item:
            try:
                reference = _reference((folder or Path(".")) / str(item["matches"]).strip())
            except (OSError, ValueError) as e:
                scores.append(Score(what, False, f"the reference can't be read: {type(e).__name__}: {e}"[:200]))
                continue
            got = _walk(result, item["in"]) if item.get("in") else result
            where = _differences(_norm(got), _norm(reference), str(item.get("in") or ""))
            scores.append(Score(what, not where, "" if not where else "differs at " + ", ".join(where[:5]) + (", ..." if len(where) > 5 else "")))
    return scores


def _reference(path: Path) -> Any:
    """A reference file's content: .json or .yaml as data, anything else as its text."""
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(raw)
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        return yaml.safe_load(raw)
    return raw


def _norm(node: Any) -> Any:
    """What is compared: dicts and lists as they are, words stripped and case-folded, text by its words."""
    if isinstance(node, dict):
        return {str(k): _norm(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_norm(v) for v in node]
    if isinstance(node, str):
        return " ".join(node.split()).casefold()
    return node


def _differences(got: Any, want: Any, at: str = "") -> list[str]:
    """Where two normalised values differ, as paths into the result; empty when they are the same."""
    if isinstance(want, dict) and isinstance(got, dict):
        return [d for k in sorted(set(want) | set(got)) for d in _differences(got.get(k), want.get(k), f"{at}.{k}" if at else k)]
    if isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            return [f"{at or 'the result'} has {len(got)} items, not {len(want)}"]
        return [d for n, (g, w) in enumerate(zip(got, want)) for d in _differences(g, w, f"{at}[{n}]")]
    same = got == want and (isinstance(got, bool) == isinstance(want, bool))
    return [] if same else [at or "the result"]


def _walk(result: Any, path: str) -> Any:
    node = result
    for key in (k for k in str(path).split(".") if k):
        if isinstance(node, list):
            return node
        node = node.get(key) if isinstance(node, dict) else None
    return node


def _missing(result: Any, path: str) -> bool:
    """The path names nothing in the result: a key along it is absent or its value is None. A list met along the
    way is left to the per-item checks (items_at), so only a wholly absent path counts as missing."""
    node = result
    for key in (k for k in str(path).split(".") if k):
        if isinstance(node, list):
            return False
        if not isinstance(node, dict) or key not in node or node[key] is None:
            return True
        node = node[key]
    return False

#!/usr/bin/env python3
"""Verify a Taskforge export pack, with no Studio running.

    python verify_pack.py <bundle.zip> [more.zip ...]

Exit 0 when every bundle verifies, 1 when a check fails, 2 when a bundle cannot be read at all.
The checks, in order: the manifest parses and says it is a Taskforge export; every file in the
bundle is listed in the manifest and every listed file is there; each file's sha256 matches what
was exported; the evidence records form an unbroken hash chain; the ledger provenance beside them
covers every record. Tampering is named precisely: which file, and for the chain, which record and
why the chain no longer holds.

Standard library only, so an audit institution can run it anywhere on Python 3.11 or later. The
chain checker is the Studio's own (agents/runtime/evidence.py, which itself needs only the standard
library), loaded straight from this checkout rather than reimplemented: one checker, not two.

The bundle is not a signature: it proves its contents were not changed since export, not who
exported them. manifest.json cannot hash itself; every other file is hashed and the chain is
checked on top of that.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

MANIFEST = "manifest.json"
EVIDENCE = "evidence.jsonl"
LEDGER = "evidence-ledger.json"
KIND = "taskforge-export"


def _chain():
    """The Studio's chain checker, loaded from this checkout's agents/runtime/evidence.py."""
    path = Path(__file__).resolve().parent / "agents" / "runtime" / "evidence.py"
    spec = importlib.util.spec_from_file_location("taskforge_evidence", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


def _chain_checks(z: zipfile.ZipFile, members: set[str]) -> list[str]:
    """The chain over the evidence records, and the ledger provenance beside them."""
    if EVIDENCE not in members:
        return [f"{EVIDENCE} is not in the bundle: there are no evidence records to check"]
    ev = _chain()
    records = []
    for n, line in enumerate(z.read(EVIDENCE).decode("utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        record = ev.from_json_line(line)
        if record is None:
            return [f"{EVIDENCE}: line {n} is not a chain record"]
        records.append(record)
    if not records:
        return [f"{EVIDENCE}: no evidence records"]
    check = ev.check_chain(records)
    if not check.ok:
        return [f"{EVIDENCE}: the chain breaks at record {check.broken_at} — {check.why}"]
    if LEDGER not in members:
        return [f"{LEDGER} is not in the bundle: the records' place in the ledger is unknown"]
    try:
        ledger = json.loads(z.read(LEDGER))
    except ValueError as e:
        return [f"{LEDGER} is not valid JSON: {e}"]
    if not isinstance(ledger, list) or len(ledger) != len(records):
        got = len(ledger) if isinstance(ledger, list) else "no list"
        return [f"{LEDGER}: covers {got} ledger records for {len(records)} in the chain"]
    problems = []
    for i, entry in enumerate(ledger, 1):
        if not isinstance(entry, dict) or not all(k in entry for k in ("ref", "seq", "hash", "previous")):
            problems.append(f"{LEDGER}: entry {i} is not a ledger record (ref, seq, hash, previous)")
    return problems


def verify(path: str) -> list[str]:
    """Everything wrong with one bundle, or an empty list when it verifies."""
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        return [f"cannot read the bundle: {type(e).__name__}: {e}"]
    with z:
        members = [n for n in z.namelist() if not n.endswith("/")]
        if MANIFEST not in members:
            return [f"{MANIFEST} is missing: nothing to check against"]
        try:
            manifest = json.loads(z.read(MANIFEST))
        except ValueError as e:
            return [f"{MANIFEST} is not valid JSON: {e}"]
        if not isinstance(manifest, dict) or manifest.get("kind") != KIND:
            return [f"{MANIFEST} is not a Taskforge export manifest (kind {KIND!r})"]
        listed = manifest.get("files")
        if not isinstance(listed, dict):
            return [f"{MANIFEST} lists no files"]
        problems: list[str] = []
        for name in sorted(set(listed) - set(members)):
            problems.append(f"{MANIFEST}: '{name}' is listed but not in the bundle")
        for name in members:
            if name == MANIFEST:
                continue
            if name not in listed:
                problems.append(f"'{name}' is in the bundle but {MANIFEST} does not cover it")
                continue
            got = hashlib.sha256(z.read(name)).hexdigest()
            if (listed[name] or {}).get("sha256") != got:
                problems.append(f"'{name}' no longer matches {MANIFEST}: changed since export")
        return problems + _chain_checks(z, set(members))


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__.strip())
        return 2
    clean = True
    for path in argv:
        problems = verify(path)
        if problems:
            clean = False
            print(f"{path}: {len(problems)} problem{'s' if len(problems) > 1 else ''}")
            for p in problems:
                print(f"  - {p}")
        else:
            print(f"{path}: verified")
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

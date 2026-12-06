#!/usr/bin/env python3
"""Verify a Taskforge export pack, with no Studio running.

    python verify_pack.py <bundle.zip> [more.zip ...]
    python verify_pack.py <bundle.zip> --studio https://studio.example.org --token <bearer-token>

Exit 0 when every bundle passes its checks, 1 when a check fails, 2 when a bundle cannot be read
at all. The checks, in order: the manifest parses and says it is a Taskforge export; every file in
the bundle is listed in the manifest and every listed file is there; each file's sha256 matches what
was exported; the evidence records form an unbroken hash chain; the ledger provenance beside them
covers every record and still carries each record's original hash — the hash the issuing Studio's
ledger holds, which covers the payloads, not just the bundle's own links. Tampering is named
precisely: which file, and for the chain, which record and why the chain no longer holds.

A clean pass is reported as ``internally consistent``, because that is all the bundle alone can
establish: everything checked so far is recomputable by whoever holds the bundle. What the holder
cannot recompute is the issuing Studio's ledger. Pass ``--studio`` (and ``--token`` when the Studio
is not open to anonymous reads) to confirm the bundle's manifest hash against the export_run ledger
entry the Studio made at export (GET /api/exports/check). A bundle confirmed that way is reported
as ``verified against the Studio at <url>``; one the Studio does not know is reported as a problem.

Standard library only, so an audit institution can run it anywhere on Python 3.11 or later. The
chain checking is carried here in full (it is forty lines) rather than loaded from a Taskforge
checkout: the suite asserts it agrees with the Studio's own checker (agents/runtime/evidence.py),
so there is one definition of a broken chain and two copies of it, tested against each other.

The bundle is not a signature. Offline it proves its contents were not changed since export, not
who exported them; authenticity comes from the ``--studio`` confirmation, or from signing, which a
deployment that needs it can add without changing the bundle.
"""
from __future__ import annotations

import hashlib
import json
import sys
import urllib.error
import urllib.request
import zipfile
from typing import Any

MANIFEST = "manifest.json"
EVIDENCE = "evidence.jsonl"
LEDGER = "evidence-ledger.json"
KIND = "taskforge-export"
GENESIS = ""  # the first record's ``previous``: there is nothing before it
MAX_MEMBER = 256 * 1024 * 1024  # refuse to unpack a member larger than this: a zip bomb is not evidence


def content_hash(previous: str, payload: Any) -> str:
    """The hash of one record's content — identical to the Studio's own (agents/runtime/evidence.py)."""
    return hashlib.sha256(json.dumps({"previous": previous, "payload": payload}, sort_keys=True,
                                     default=str, ensure_ascii=False).encode("utf-8")).hexdigest()


def read_record(line: str) -> dict[str, Any] | None:
    """The record one JSON line holds ({seq, previous, hash, payload}), or None if it is not one."""
    try:
        raw = json.loads(line)
    except ValueError:
        return None
    if not isinstance(raw, dict) or not all(k in raw for k in ("seq", "previous", "hash", "payload")):
        return None
    return raw


def walk_chain(records: list[dict[str, Any]]) -> tuple[bool, int | None, str | None]:
    """The Studio's check_chain over records as plain dicts: (ok, broken index, why). Kept line-for-line
    equivalent to it; tests/test_export_pack.py asserts the two agree on good and tampered chains."""
    for i, r in enumerate(records):
        if r["hash"] != content_hash(r["previous"], r["payload"]):
            return False, i, "record's content no longer matches its hash (edited in place)"
        expected_previous = records[i - 1]["hash"] if i else GENESIS
        if r["previous"] != expected_previous:
            return False, i, ("does not point at the record before it (deleted, inserted or reordered)" if i
                              else "the first record does not start the chain")
    return True, None, None


def _read(z: zipfile.ZipFile, name: str) -> bytes | None:
    """A member's bytes, or None when unpacking it would exceed the size limit."""
    info = z.getinfo(name)
    if info.file_size > MAX_MEMBER:
        return None
    return z.read(name)


def _chain_checks(z: zipfile.ZipFile, members: set[str]) -> list[str]:
    """The chain over the evidence records, and the ledger provenance beside them."""
    if EVIDENCE not in members:
        return [f"{EVIDENCE} is not in the bundle: there are no evidence records to check"]
    raw = _read(z, EVIDENCE)
    if raw is None:
        return [f"{EVIDENCE} is over {MAX_MEMBER} bytes unpacked — refused"]
    records = []
    for n, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        record = read_record(line)
        if record is None:
            return [f"{EVIDENCE}: line {n} is not a chain record"]
        records.append(record)
    if not records:
        return [f"{EVIDENCE}: no evidence records"]
    ok, broken_at, why = walk_chain(records)
    if not ok:
        return [f"{EVIDENCE}: the chain breaks at record {records[broken_at]['seq']} — {why}"]
    if LEDGER not in members:
        return [f"{LEDGER} is not in the bundle: the records' place in the ledger is unknown"]
    ledger_raw = _read(z, LEDGER)
    if ledger_raw is None:
        return [f"{LEDGER} is over {MAX_MEMBER} bytes unpacked — refused"]
    try:
        ledger = json.loads(ledger_raw)
    except ValueError as e:
        return [f"{LEDGER} is not valid JSON: {e}"]
    if not isinstance(ledger, list) or len(ledger) != len(records):
        got = len(ledger) if isinstance(ledger, list) else "no list"
        return [f"{LEDGER}: covers {got} ledger records for {len(records)} in the chain"]
    problems = []
    for i, (entry, record) in enumerate(zip(ledger, records), 1):
        if not isinstance(entry, dict) or not all(k in entry for k in ("ref", "seq", "hash", "previous")):
            problems.append(f"{LEDGER}: entry {i} is not a ledger record (ref, seq, hash, previous)")
            continue
        # the payload must still hash to the hash the issuing Studio's ledger holds for it: this is
        # what an edited-then-re-chained bundle fails, because the forged payload no longer does
        if content_hash(entry["previous"], record["payload"]) != entry["hash"]:
            problems.append(f"{LEDGER}: entry {i} ({entry['ref']}) does not hold this record's hash — "
                            "the payload is not the one the issuing Studio's ledger recorded")
    return problems


def _studio_check(manifest: dict[str, Any], manifest_sha256: str, studio: str, token: str | None) -> list[str]:
    """The lookup that gives the bundle what it cannot carry: the issuing Studio's own ledger entry."""
    url = f"{studio.rstrip('/')}/api/exports/check?manifest_sha256={manifest_sha256}"
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
            answer = json.loads(r.read())
    except (urllib.error.URLError, ValueError, OSError) as e:
        return [f"could not ask the Studio at {studio}: {type(e).__name__}: {e}"]
    if not (isinstance(answer, dict) and answer.get("found")):
        return [f"the Studio at {studio} has no export_run for this manifest — the bundle did not come from there"]
    if answer.get("run") and manifest.get("run") and answer["run"] != manifest["run"]:
        return [f"the Studio at {studio} exported this manifest for run {answer['run']}, not {manifest['run']}"]
    return []


def verify(path: str, studio: str | None = None, token: str | None = None) -> list[str]:
    """Everything wrong with one bundle, or an empty list when it passes every check."""
    try:
        z = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as e:
        return [f"cannot read the bundle: {type(e).__name__}: {e}"]
    with z:
        problems: list[str] = []
        infos = {i.filename: i for i in z.infolist() if not i.filename.endswith("/")}
        for name, info in infos.items():
            if info.file_size > MAX_MEMBER:
                problems.append(f"'{name}' is {info.file_size} bytes unpacked — refused (over {MAX_MEMBER})")
        members = set(infos)
        if MANIFEST not in members:
            return problems + [f"{MANIFEST} is missing: nothing to check against"]
        manifest_raw = _read(z, MANIFEST)
        if manifest_raw is None:
            return problems + [f"{MANIFEST} is over {MAX_MEMBER} bytes unpacked — refused"]
        try:
            manifest = json.loads(manifest_raw)
        except ValueError as e:
            return problems + [f"{MANIFEST} is not valid JSON: {e}"]
        if not isinstance(manifest, dict) or manifest.get("kind") != KIND:
            return problems + [f"{MANIFEST} is not a Taskforge export manifest (kind {KIND!r})"]
        listed = manifest.get("files")
        if not isinstance(listed, dict):
            return problems + [f"{MANIFEST} lists no files"]
        for name in sorted(set(listed) - members):
            problems.append(f"{MANIFEST}: '{name}' is listed but not in the bundle")
        for name in members:
            if name == MANIFEST:
                continue  # the manifest cannot cover itself; --studio checks it against the ledger
            if name not in listed:
                problems.append(f"'{name}' is in the bundle but {MANIFEST} does not cover it")
                continue
            raw = _read(z, name)
            if raw is None:
                continue  # already reported by the size guard above
            if (listed[name] or {}).get("sha256") != hashlib.sha256(raw).hexdigest():
                problems.append(f"'{name}' no longer matches {MANIFEST}: changed since export")
        return problems + _chain_checks(z, members) + (_studio_check(manifest, hashlib.sha256(manifest_raw).hexdigest(),
                                                                     studio, token) if studio else [])


def _flags(argv: list[str]) -> tuple[list[str], str | None, str | None]:
    paths, studio, token = [], None, None
    while argv:
        a = argv.pop(0)
        if a == "--studio":
            studio = argv.pop(0) if argv else None
        elif a == "--token":
            token = argv.pop(0) if argv else None
        else:
            paths.append(a)
    return paths, studio, token


def main(argv: list[str]) -> int:
    paths, studio, token = _flags(list(argv))
    if not paths or (argv.count("--studio") and not studio) or (argv.count("--token") and not token):
        print(__doc__.strip())
        return 2
    clean = True
    for path in paths:
        problems = verify(path, studio=studio, token=token)
        if problems:
            clean = False
            print(f"{path}: {len(problems)} problem{'s' if len(problems) > 1 else ''}")
            for p in problems:
                print(f"  - {p}")
        else:
            print(f"{path}: verified against the Studio at {studio}" if studio
                  else f"{path}: internally consistent (not proven authentic — confirm with --studio <url>)")
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""The export pack and its verifier (the evidence-record feature, parts 3 and 4).

Part 3: a signed-off result exports as one bundle — the report as a Word document, the findings as
an Excel sheet when the result has them, the run's whole evidence (its own capture and one per
assistant run inside it) re-chained so the bundle verifies on its own, with the records' place in
the ledger beside them, and a manifest of hashes over every file. Refused before sign-off.

Part 4: verify_pack.py checks a bundle with no Studio running — manifest hashes match, the chain
holds, and tampering is named precisely (which file, which record, why).
"""
import hashlib
import contextlib
import io
import json
import re
import urllib.error
import zipfile
import xml.etree.ElementTree as ET

import openpyxl

import verify_pack
from verify_pack import verify, walk_chain, read_record
from agents.runtime.evidence import from_json_line, check_chain, to_json_line
from agents.state import Store
from agents.ui import export
from tests.test_evidence import SECRET, start_run
from tests.test_review import auth
from tests.test_users import FORM, studio


def signed_off_run(c, request="Say something."):
    run = start_run(c, request=request)
    r = c.post(f"/api/runs/{run['id']}/accept", json={"accepted": True})
    assert r.status_code == 200
    return run


def bundle_of(response: bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(response))


def rebuilt(source: bytes, **changes: bytes) -> bytes:
    """The bundle with some members swapped and others added, the way tampering or a damaged download would leave it."""
    src = bundle_of(source)
    rest = dict(changes)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for n in src.namelist():
            z.writestr(n, rest.pop(n, src.read(n)))
        for n, data in rest.items():
            z.writestr(n, data)
    return out.getvalue()


def every_text(source: bytes) -> str:
    """Every readable text in a bundle, including inside the Word document."""
    texts = []
    for n in bundle_of(source).namelist():
        data = bundle_of(source).read(n)
        if n.endswith((".docx", ".xlsx")):
            with zipfile.ZipFile(io.BytesIO(data)) as inner:
                texts += [inner.read(m).decode("utf-8", errors="replace") for m in inner.namelist()]
        else:
            texts.append(data.decode("utf-8", errors="replace"))
    return "\n".join(texts)


def test_export_refuses_a_result_nobody_signed_off(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = start_run(c)

    r = c.get(f"/api/runs/{run['id']}/export")
    assert r.status_code == 400 and "sign off" in r.json()["error"]


def test_a_signed_off_result_exports_as_one_bundle(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)

    r = c.get(f"/api/runs/{run['id']}/export")
    assert r.status_code == 200 and r.headers["content-type"].startswith("application/zip")
    bundle = bundle_of(r.content)
    assert set(bundle.namelist()) == {"manifest.json", "report.docx", "evidence.jsonl", "evidence-ledger.json"}
    manifest = json.loads(bundle.read("manifest.json"))
    assert manifest["kind"] == "taskforge-export" and manifest["run"] == run["id"]
    records = [json.loads(line) for line in bundle.read("evidence.jsonl").decode().splitlines() if line.strip()]
    assert records and all(r["previous"] == before["hash"] for before, r in zip(records, records[1:]))

    actions, _ = c.studio.store.activity()
    assert any(a["action"] == "export_run" for a in actions), "the export itself is on the ledger"


def test_the_manifest_hashes_every_file_in_the_bundle(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    bundle = bundle_of(c.get(f"/api/runs/{run['id']}/export").content)
    manifest = json.loads(bundle.read("manifest.json"))

    assert set(manifest["files"]) == set(bundle.namelist()) - {"manifest.json"}
    for name, entry in manifest["files"].items():
        assert hashlib.sha256(bundle.read(name)).hexdigest() == entry["sha256"]


def test_the_report_is_a_word_document_with_the_sign_off_in_it(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    bundle = bundle_of(c.get(f"/api/runs/{run['id']}/export").content)

    docx = zipfile.ZipFile(io.BytesIO(bundle.read("report.docx")))
    assert {"[Content_Types].xml", "_rels/.rels", "word/document.xml"} <= set(docx.namelist())
    document = ET.fromstring(docx.read("word/document.xml")).itertext()
    text = " ".join(t.strip() for t in document if t.strip())
    assert run["id"] in text and "Admin" in text, "who signed it off, by name"


def test_findings_become_an_excel_sheet_with_their_decisions():
    found = [{"title": "Split purchases", "test": "split-purchases", "risk": "high", "amount": 1200.5,
              "records": ["P-1", "P-2"], "condition": "Three orders split.", "criteria": "The tender rule.",
              "cause": "", "effect": "Value concealed.", "recommendation": "Re-tender."}]
    lines = [{"key": "k", "version": "v", "decision": "agree", "reason": "checked with the buyer",
              "by": "Admin", "at": None, "earlier": None}]
    sheet = openpyxl.load_workbook(io.BytesIO(export.findings_xlsx(found, lines)))["Findings"]
    row = list(sheet.iter_rows(min_row=2, values_only=True))[0]

    assert row[0] == "Split purchases" and row[2] == "high" and row[4] == "P-1, P-2"
    assert row[10] == "agree" and row[11] == "Admin" and row[12] == "checked with the buyer"


def test_the_bundle_carries_the_evidence_of_nested_assistant_runs():
    s = Store("sqlite://")
    s.log("u1", "Person", "start_run", target="other/x-9")  # a ledger record that is not this run's
    s.record_evidence("note-taker/ui-1", [{"kind": "capture", "index": 0, "agent": "note-taker"},
                                          {"kind": "capture", "index": 1, "agent": "branch-sql"}])
    rows = s.run_evidence("note-taker/ui-1")
    files = export.bundle(job=None, run={"id": "note-taker/ui-1", "agent": "note-taker"}, output={},
                          evidence_rows=rows, lines=[], signed_off_by="Admin", exported_by="Admin")

    records = [from_json_line(line) for line in files["evidence.jsonl"].decode().splitlines() if line.strip()]
    assert [r.payload["index"] for r in records if r.payload.get("kind") == "capture"] == [0, 1], "nested run in the same bundle"
    assert check_chain(records).ok, "re-chained so the bundle verifies on its own"
    ledger = json.loads(files["evidence-ledger.json"])
    assert ledger[-1]["ref"] == "note-taker/ui-1#1"
    assert ledger[-2]["hash"] == rows[0]["hash"] and ledger[-2]["hash"] != records[0].hash, \
        "the ledger's own hash goes with it, but the bundle chain is its own"


def test_the_verifier_accepts_a_good_bundle(studio, tmp_path):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    path = tmp_path / "bundle.zip"
    path.write_bytes(c.get(f"/api/runs/{run['id']}/export").content)

    assert verify(str(path)) == []


def test_the_verifier_names_a_tampered_file(studio, tmp_path):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    source = c.get(f"/api/runs/{run['id']}/export").content
    path = tmp_path / "bundle.zip"
    path.write_bytes(rebuilt(source, **{"report.docx": bundle_of(source).read("report.docx") + b"x"}))

    problems = verify(str(path))
    assert any(p.startswith("'report.docx' no longer matches") for p in problems), problems


def test_the_verifier_names_a_file_the_manifest_does_not_cover(studio, tmp_path):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    source = c.get(f"/api/runs/{run['id']}/export").content
    path = tmp_path / "bundle.zip"
    path.write_bytes(rebuilt(source, **{"extra.txt": b"smuggled in"}))

    problems = verify(str(path))
    assert any("'extra.txt' is in the bundle but manifest.json does not cover it" in p for p in problems), problems


def test_the_verifier_names_where_the_chain_breaks(tmp_path):
    s = Store("sqlite://")
    s.record_evidence("note-taker/ui-1", [{"kind": "capture", "n": n} for n in range(3)])
    rows = s.run_evidence("note-taker/ui-1")
    files = export.bundle(job=None, run={"id": "note-taker/ui-1", "agent": "note-taker"}, output={},
                          evidence_rows=rows, lines=[], signed_off_by="Admin", exported_by="Admin")
    records = files["evidence.jsonl"].decode().splitlines()
    path = tmp_path / "bundle.zip"
    path.write_bytes(export.zip_bytes({**files, "evidence.jsonl": "\n".join([records[0]] + records[2:]).encode(),
                                       "manifest.json": files["manifest.json"]}))

    problems = verify(str(path))
    assert any("the chain breaks at record 3" in p and "does not point at the record before it" in p
               for p in problems), problems


def test_a_secret_in_the_run_does_not_reach_the_bundle(studio):
    c = studio(auth())
    c.studio.secrets = [SECRET]
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c, request=f"the key is {SECRET}")

    r = c.get(f"/api/runs/{run['id']}/export")
    assert r.status_code == 200
    assert SECRET not in every_text(r.content), "redacted before it is exported, like every record"
    assert "<REDACTED>" in every_text(r.content)


def test_a_forged_bundle_that_re_chains_its_evidence_is_caught(studio, tmp_path):
    """The reproduction that held this PR: edit a message, re-chain, update the manifest hash. The
    ledger hashes in the bundle are what give it away — the forged payload no longer hashes to the
    hash the issuing Studio's ledger recorded."""
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    src = bundle_of(c.get(f"/api/runs/{run['id']}/export").content)

    records = [json.loads(line) for line in src.read("evidence.jsonl").decode().splitlines() if line.strip()]
    records[0]["payload"]["messages"] = [{"kind": "user", "content": "history rewritten"}]
    rechained = export.rechain([r["payload"] for r in records])
    evidence = ("\n".join(to_json_line(r) for r in rechained) + "\n").encode()
    manifest = json.loads(src.read("manifest.json"))
    manifest["files"]["evidence.jsonl"] = {"sha256": hashlib.sha256(evidence).hexdigest(), "bytes": len(evidence)}
    forged = {n: src.read(n) for n in src.namelist()}
    forged["evidence.jsonl"], forged["manifest.json"] = evidence, json.dumps(manifest).encode()
    path = tmp_path / "forged.zip"
    path.write_bytes(export.zip_bytes(forged))

    problems = verify(str(path))
    assert not any("changed since export" in p for p in problems), "the forgery updates the manifest hash too"
    assert any("does not hold this record's hash" in p for p in problems), problems


def test_the_verifiers_chain_check_agrees_with_the_studios():
    payloads = [{"kind": "capture", "n": n} for n in range(3)]
    edited = export.rechain(payloads)
    edited[1].payload = {"kind": "capture", "n": 999}
    relinked = export.rechain(payloads)
    relinked[2].previous = "f" * 64
    for records in (export.rechain(payloads), edited, relinked):
        ok, broken_at, why = walk_chain([{"seq": r.seq, "previous": r.previous, "payload": r.payload, "hash": r.hash}
                                         for r in records])
        studio_check = check_chain(records)
        assert ok == studio_check.ok and why == studio_check.why
        assert studio_check.broken_at == (records[broken_at].seq if broken_at is not None else None)
    line = export.rechain(payloads)[0]
    assert (read_record(to_json_line(line)) or {}).get("payload") == line.payload, from_json_line(to_json_line(line)).hash == line.hash


def test_a_decision_is_chained_where_the_export_can_carry_it(tmp_path):
    s = Store("sqlite://")
    s.record_evidence("a/ui-1", [{"kind": "capture", "n": 0}])
    s.decide("job-1", "a/ui-1", "key-1", "v1", "dismissed", reason="not a finding", by="Admin")
    rows = s.run_evidence("a/ui-1")
    files = export.bundle(job=None, run={"id": "a/ui-1", "agent": "a"}, output={}, evidence_rows=rows,
                          lines=[], signed_off_by="Admin", exported_by="Admin")
    path = tmp_path / "bundle.zip"
    path.write_bytes(export.zip_bytes(files))

    records = [from_json_line(line) for line in files["evidence.jsonl"].decode().splitlines() if line.strip()]
    assert check_chain(records).ok
    decision = next(r.payload for r in records if r.payload.get("kind") == "decision")
    assert decision["decision"] == "dismissed" and decision["reason"] == "not a finding" and decision["by"] == "Admin"
    assert len(json.loads(files["evidence-ledger.json"])) == len(records), "every record has its ledger place"
    assert verify(str(path)) == []


def test_the_studio_can_confirm_a_bundle_by_its_manifest_hash(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    manifest_sha256 = hashlib.sha256(bundle_of(c.get(f"/api/runs/{run['id']}/export").content).read("manifest.json")).hexdigest()

    r = c.get("/api/exports/check", params={"manifest_sha256": manifest_sha256})
    assert r.status_code == 200 and r.json()["found"] is True and r.json()["run"] == run["id"]
    r = c.get("/api/exports/check", params={"manifest_sha256": "0" * 64})
    assert r.status_code == 200 and r.json()["found"] is False


class _Answer(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_the_verifier_confirms_a_bundle_against_the_studio_when_asked(studio, tmp_path, monkeypatch):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    path = tmp_path / "bundle.zip"
    path.write_bytes(c.get(f"/api/runs/{run['id']}/export").content)

    def answers(answer):
        def urlopen(request, timeout=None):
            return _Answer(json.dumps(answer).encode())
        return urlopen

    monkeypatch.setattr(verify_pack.urllib.request, "urlopen",
                        answers({"found": True, "run": run["id"]}))
    assert verify(str(path), studio="https://studio.example", token="t") == []
    monkeypatch.setattr(verify_pack.urllib.request, "urlopen",
                        answers({"found": True, "run": "other/x-1"}))
    assert any("exported this manifest for run other/x-1" in p
               for p in verify(str(path), studio="https://studio.example", token="t"))
    monkeypatch.setattr(verify_pack.urllib.request, "urlopen",
                        answers({"found": False}))
    assert any("did not come from there" in p
               for p in verify(str(path), studio="https://studio.example", token="t"))
    monkeypatch.setattr(verify_pack.urllib.request, "urlopen",
                        answers({}))
    assert any("did not come from there" in p
               for p in verify(str(path), studio="https://studio.example", token="t"))

    def unreachable(request, timeout=None):
        raise urllib.error.URLError("no route")
    monkeypatch.setattr(verify_pack.urllib.request, "urlopen", unreachable)
    assert any("could not ask the Studio" in p
               for p in verify(str(path), studio="https://studio.example", token="t"))


def test_an_offline_pass_says_what_it_established(studio, tmp_path):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)
    path = tmp_path / "bundle.zip"
    path.write_bytes(c.get(f"/api/runs/{run['id']}/export").content)

    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert verify_pack.main([str(path)]) == 0
    assert "internally consistent" in out.getvalue() and "verified against" not in out.getvalue()


def test_a_member_too_large_to_unpack_is_refused(tmp_path, monkeypatch):
    s = Store("sqlite://")
    s.record_evidence("a/ui-1", [{"kind": "capture", "n": n} for n in range(3)])
    files = export.bundle(job=None, run={"id": "a/ui-1", "agent": "a"}, output={}, evidence_rows=s.run_evidence("a/ui-1"),
                          lines=[], signed_off_by="Admin", exported_by="Admin")
    path = tmp_path / "bundle.zip"
    path.write_bytes(export.zip_bytes(files))

    monkeypatch.setattr(verify_pack, "MAX_MEMBER", 10)
    assert any("refused" in p for p in verify(str(path))), verify(str(path))
    monkeypatch.setattr(verify_pack, "MAX_MEMBER", 256 * 1024 * 1024)
    assert verify(str(path)) == []


def test_a_report_covers_the_whole_result_not_just_the_audit_shape():
    docx = zipfile.ZipFile(io.BytesIO(export.report_docx(
        title="T", meta=[], output={"summary": "The summary.", "answer": "A full answer."}, lines=[])))
    text = " ".join(ET.fromstring(docx.read("word/document.xml")).itertext())

    assert "The summary." in text and "A full answer." in text


def test_control_characters_cannot_reach_the_documents():
    nasty = "bad\x00title\x07"
    docx = zipfile.ZipFile(io.BytesIO(export.report_docx(
        title="T", meta=[], output={"findings": [{"title": nasty}]}, lines=[{}])))
    document = docx.read("word/document.xml")

    ET.fromstring(document)  # a raw control character makes Word refuse the file outright
    assert b"\x00" not in document and b"\x07" not in document
    sheet = openpyxl.load_workbook(io.BytesIO(export.findings_xlsx([{"title": nasty}], [{}])))["Findings"]
    assert list(sheet.iter_rows(min_row=2, values_only=True))[0][0] == "badtitle"


def test_the_export_filename_cannot_escape_its_quotes(studio):
    c = studio(auth())
    c.post("/api/agents/save", json=FORM)
    run = signed_off_run(c)

    r = c.get(f"/api/runs/{run['id']}/export")
    assert re.fullmatch(r'attachment; filename="[A-Za-z0-9._-]+\.zip"', r.headers["content-disposition"]), \
        r.headers["content-disposition"]

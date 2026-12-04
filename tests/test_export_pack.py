"""The export pack and its verifier (the evidence-record feature, parts 3 and 4).

Part 3: a signed-off result exports as one bundle — the report as a Word document, the findings as
an Excel sheet when the result has them, the run's whole evidence (its own capture and one per
assistant run inside it) re-chained so the bundle verifies on its own, with the records' place in
the ledger beside them, and a manifest of hashes over every file. Refused before sign-off.

Part 4: verify_pack.py checks a bundle with no Studio running — manifest hashes match, the chain
holds, and tampering is named precisely (which file, which record, why).
"""
import hashlib
import io
import json
import zipfile
import xml.etree.ElementTree as ET

import openpyxl

from verify_pack import verify
from agents.runtime.evidence import from_json_line, check_chain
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

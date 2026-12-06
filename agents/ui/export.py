"""The export pack: a signed-off result as one verifiable bundle someone can take away.

Part 3 of the evidence-record feature. The bundle holds the report as a Word document, the findings
as an Excel sheet, the run's full evidence — its own capture and one per assistant run inside it as
a tool — and a manifest of hashes over every file. The evidence records are re-chained here into a
chain of their own, so the bundle verifies without the ledger it came from; where each record sits
in the ledger (its reference, position and original hash) is exported beside them as provenance a
recipient can later cross-check against the live Studio (GET /api/evidence/check).

The documents are built with what is already here: a .docx is a zip of XML, which the standard
library writes, and the Excel sheet uses openpyxl, already a dependency of the packs — no format
adds a new supply-chain surface. An unsigned bundle says so on its face: it proves the contents
were not changed since export, not who exported them.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
import xml.sax.saxutils as xml
from datetime import datetime, timezone
from typing import Any

import openpyxl

from agents.runtime.evidence import GENESIS, ChainRecord, to_json_line

MANIFEST = "manifest.json"
EXPORT_KIND = "taskforge-export"
VERIFY_NOTE = ("Every file in this bundle is hashed in manifest.json, and the evidence records form a hash chain of "
               "their own, tied to the hashes the issuing Studio's ledger holds. To check the bundle has not changed "
               "since export, run the verifier that ships with Taskforge, with no Studio running:\n\n    python "
               "verify_pack.py export-<run>.zip\n\nIt checks each file against the manifest and walks the chain over "
               "the evidence records, naming the first place where the bundle no longer holds together. A clean pass "
               "says the bundle is internally consistent; to confirm it is the bundle the Studio issued, ask the "
               "Studio that exported it:\n\n    python verify_pack.py export-<run>.zip --studio <studio-url> "
               "[--token <bearer-token>]\n")

DOCX_CONTENT_TYPES = ("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                      "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">"
                      "<Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/>"
                      "<Default Extension=\"xml\" ContentType=\"application/xml\"/>"
                      "<Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument."
                      "wordprocessingml.document.main+xml\"/></Types>")

DOCX_RELS = ("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
             "<Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\">"
             "<Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
             "officeDocument\" Target=\"word/document.xml\"/></Relationships>")


NOT_XML_1_0 = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _clean(value: Any) -> Any:
    """Strings without the characters XML 1.0 forbids (Excel raises on them outright); other values pass through."""
    return NOT_XML_1_0.sub("", value) if isinstance(value, str) else value


def _esc(text: Any) -> str:
    # a control character is invisible on screen but makes Word refuse to open the document
    return xml.escape(NOT_XML_1_0.sub("", str(text)))


def _run(text: str, *, bold: bool = False, italic: bool = False, size: int | None = None) -> str:
    props = "<w:b/>" if bold else ""
    props += "<w:i/>" if italic else ""
    if size:
        props += f"<w:sz w:val=\"{size}\"/><w:szCs w:val=\"{size}\"/>"
    rpr = f"<w:rPr>{props}</w:rPr>" if props else ""
    return f"<w:r>{rpr}<w:t xml:space=\"preserve\">{_esc(text)}</w:t></w:r>"


def _para(text: str, *, bold: bool = False, italic: bool = False, size: int | None = None,
          before: int | None = None) -> str:
    ppr = f"<w:pPr><w:spacing w:before=\"{before}\"/></w:pPr>" if before else ""
    return f"<w:p>{ppr}{_run(text, bold=bold, italic=italic, size=size)}</w:p>"


def _labelled(label: str, value: str) -> str:
    return f"<w:p>{_run(f'{label}: ', bold=True)}{_run(value)}</w:p>"


def _when(epoch: Any) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="seconds") if epoch else "unknown"


def report_docx(*, title: str, meta: list[tuple[str, str]], output: dict[str, Any],
                lines: list[dict[str, Any]], note: str = VERIFY_NOTE) -> bytes:
    """The report as a Word document: what was run and who signed it off, the result's summary and
    findings (each with its decision), and how to verify the bundle. Outputs of other shapes are
    reported as the result they produced."""
    body = [_para(title, bold=True, size=48), _para("Export pack", italic=True, size=20, before=60),
            _para("About this result", bold=True, size=28, before=360)]
    body += [_labelled(label, value) for label, value in meta]
    if summary := output.get("summary"):
        body.append(_para("Summary", bold=True, size=28, before=360))
        body += [_para(line) for line in str(summary).splitlines()]
    found = output.get("findings")
    if isinstance(found, list) and found:
        body.append(_para(f"Findings ({len(found)})", bold=True, size=28, before=360))
        for n, (f, line) in enumerate(zip(found, lines), 1):
            body.append(_para(f"{n}. {f.get('title') or 'Untitled'}", bold=True, before=240))
            for label, key in (("Risk", "risk"), ("Amount", "amount"), ("Records", "records")):
                if f.get(key) not in (None, "", []):
                    body.append(_labelled(label, ", ".join(str(v) for v in f[key]) if isinstance(f[key], list) else str(f[key])))
            for label, key in (("What was found", "condition"), ("The rule it breaks", "criteria"),
                               ("Why it arose", "cause"), ("Consequence", "effect"), ("Recommendation", "recommendation")):
                if f.get(key):
                    body.append(_labelled(label, str(f[key])))
            for c in f.get("citations") or []:
                if isinstance(c, dict) and c.get("quote"):
                    where = f" — {c.get('document', '')}" + (f", p. {c['page']}" if c.get("page") else "")
                    body.append(_para(f"\"{c['quote']}\"{where}", italic=True))
            if line.get("decision"):
                decided = _run("Decision: ", bold=True) + _run(str(line["decision"]))
                decided += _run(f" — {line['reason']}", italic=True) if line.get("reason") else ""
                decided += _run(f" ({line['by']})", italic=True) if line.get("by") else ""
                body.append(f"<w:p>{decided}</w:p>")
    for label, key in (("Tests performed", "tests_performed"), ("Open questions", "open_questions")):
        items = output.get(key)
        if isinstance(items, list) and items:
            body.append(_para(label, bold=True, size=28, before=360))
            body += [_para(f"• {item}") for item in items]
    rest = {k: v for k, v in output.items()
            if k not in ("summary", "findings", "tests_performed", "open_questions") and v not in (None, "", [], {})}
    if rest:
        body.append(_para("Result", bold=True, size=28, before=360))
        body += [_para(line) for line in json.dumps(rest, indent=2, default=str, ensure_ascii=False).splitlines()]
    body.append(_para("Verifying this bundle", bold=True, size=28, before=360))
    body += [_para(line) for line in note.splitlines()]
    document = ("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                "<w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\">"
                f"<w:body>{''.join(body)}<w:sectPr/></w:body></w:document>")
    with zipfile.ZipFile(buf := io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", DOCX_CONTENT_TYPES)
        docx.writestr("_rels/.rels", DOCX_RELS)
        docx.writestr("word/document.xml", document)
    return buf.getvalue()


def findings_xlsx(found: list[dict[str, Any]], lines: list[dict[str, Any]]) -> bytes:
    """The findings of a result as an Excel sheet, one row each with where its decision stands. ``lines``
    is the review's line for each finding, in the same order (see agents/ui/review.py)."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Findings"
    columns = (("title", "Finding"), ("test", "Test"), ("risk", "Risk"), ("amount", "Amount"), ("records", "Records"),
               ("condition", "Condition"), ("criteria", "Criteria"), ("cause", "Cause"), ("effect", "Effect"),
               ("recommendation", "Recommendation"), ("decision", "Decision"), ("decided_by", "Decided by"),
               ("reason", "Reason"))
    ws.append([label for _, label in columns])
    for cell in ws[1]:
        cell.font = openpyxl.styles.Font(bold=True)
    for f, line in zip(found, lines):
        row = [_clean(", ".join(str(v) for v in f.get(name) or []) if isinstance(f.get(name), list) else f.get(name))
               for name, _ in columns]
        row[len(columns) - 3:] = [_clean(line.get("decision")), _clean(line.get("by")), _clean(line.get("reason"))]
        ws.append(row)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def rechain(payloads: list[dict[str, Any]]) -> list[ChainRecord]:
    """One run's evidence payloads as a chain of their own: each record carries the hash of the one
    before it in the bundle, starting fresh. The payloads are written exactly as the ledger holds
    them; where each sits in the ledger goes beside them (see ``provenance``)."""
    records, previous = [], GENESIS
    for i, payload in enumerate(payloads, 1):
        record = ChainRecord(seq=i, previous=previous, payload=payload)
        records.append(record)
        previous = record.hash
    return records


def provenance(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Where each exported record sits in the ledger: its reference, position, hash and link, and when
    it was written — what lets a bundle be cross-checked against the live Studio later."""
    return [{"ref": r["ref"], "seq": r["seq"], "hash": r["hash"], "previous": r["previous"] or GENESIS,
             "written_at": _when(r.get("created_at"))} for r in rows]


def bundle(*, job: dict[str, Any] | None, run: dict[str, Any], output: dict[str, Any],
           evidence_rows: list[dict[str, Any]], lines: list[dict[str, Any]],
           signed_off_by: str, exported_by: str) -> dict[str, bytes]:
    """The files of one export pack: the report, the findings when the result has any, the run's whole
    evidence re-chained with its ledger provenance, and a manifest hashing every one of them."""
    records = rechain([r["payload"] for r in evidence_rows])
    files: dict[str, bytes] = {
        "report.docx": report_docx(title=str((job or {}).get("title") or run["id"]),
                                   meta=[("Piece of work", str((job or {}).get("title") or run["id"])),
                                         ("Assistant", str(run.get("agent") or "unknown")),
                                         ("Run", str(run["id"])),
                                         ("Model", str(run.get("model") or "unknown")),
                                         ("Status", str(run.get("status") or "unknown")),
                                         ("Started", _when(run.get("created_at"))),
                                         ("Finished", _when(run.get("finished_at"))),
                                         ("Cost (USD)", str(run.get("cost")) if run.get("cost") is not None else "not recorded"),
                                         ("Signed off by", signed_off_by or "unknown"),
                                         ("Exported by", exported_by or "unknown"),
                                         ("Exported at", datetime.now(timezone.utc).isoformat(timespec="seconds"))],
                                   output=output, lines=lines),
        "evidence.jsonl": ("\n".join(to_json_line(r) for r in records) + ("\n" if records else "")).encode("utf-8"),
        "evidence-ledger.json": json.dumps(provenance(evidence_rows), indent=2, default=str, ensure_ascii=False).encode("utf-8"),
    }
    found = output.get("findings")
    if isinstance(found, list) and found:
        files["findings.xlsx"] = findings_xlsx(found, lines)
    files[MANIFEST] = json.dumps({"kind": EXPORT_KIND, "version": 1, "agent": run.get("agent"), "run": run["id"],
                                  "job": (job or {}).get("id"), "title": (job or {}).get("title"),
                                  "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "exported_by": exported_by,
                                  "files": {name: {"sha256": _sha(data), "bytes": len(data)}
                                            for name, data in sorted(files.items())}},
                                 indent=2, default=str, ensure_ascii=False).encode("utf-8")
    return files


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def zip_bytes(files: dict[str, bytes]) -> bytes:
    """The bundle as one zip, manifest last."""
    with zipfile.ZipFile(buf := io.BytesIO(), "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in sorted(files.items(), key=lambda kv: kv[0] == MANIFEST):
            z.writestr(name, data)
    return buf.getvalue()

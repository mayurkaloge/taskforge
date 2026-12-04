from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from agents.runtime import Check, OutputType, ValidationContext, ValidationIssue, decline_field


class Citation(BaseModel):
    passage_id: str = Field(description="The id of a passage a tool returned, exactly as returned")
    document: str = Field(description="The document that passage comes from, as the tool named it")
    page: int | None = Field(default=None, description="Its page, if the tool gave one")
    quote: str = Field(description="The words in the passage that support the claim, copied exactly (one or two "
                                   "sentences, no ellipsis)")


class AnswerResult(BaseModel):
    answer: str = Field(description="The answer, in plain words, based only on what the tools returned. When it draws "
                                    "on passages a tool returned (objects with an id and a text), put a marker [1], "
                                    "[2] ... after each claim, numbering the citations below in order")
    citations: list[Citation] = Field(default=[], description="The passages the markers point at: [1] is the first. "
                                      "Empty when the answer draws on no passages")
    answered: bool = Field(default=True, description="False when what the tools returned doesn't answer the question "
                                                    "(or only partly): then say so in the answer and list what is "
                                                    "missing in open_questions")
    open_questions: list[str] = Field(default=[], description="What the sources don't say, or the user still has to "
                                      "confirm or decide")
    out_of_scope: str | None = decline_field()


MARKER = re.compile(r"\[(\d+)\]")


def retrieved_passages(ctx: ValidationContext[Any]) -> dict[str, dict[str, Any]]:
    """Every passage the run's tools returned, by id: any object with an ``id`` and a ``text`` in a result."""
    found: dict[str, dict[str, Any]] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if isinstance(node.get("id"), (str, int)) and isinstance(node.get("text"), str):
                found.setdefault(str(node["id"]), node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for call in ctx.tool_calls:
        if not call.failed and call.result:
            try:
                walk(json.loads(call.result))
            except ValueError:
                continue
    return found


def _plain(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-").replace("­", "")
    return " ".join(re.sub(r"-\s*\n\s*", "", text).split()).casefold()


def not_empty(output: AnswerResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """The answer is not empty."""
    return [] if output.answer.strip() else [ValidationIssue("empty_answer", "the answer is empty; when the sources "
                                                             "don't answer it, say so")]


def retrieved_issues(citations: list[Citation], ctx: ValidationContext[Any], where: str = "") -> list[ValidationIssue]:
    """Each citation names a passage a tool returned in this run, from the document it says. ``where`` prefixes the
    messages (e.g. "finding 2: "), for results holding citations in several places."""
    if not citations:
        return []
    passages, issues = retrieved_passages(ctx), []
    for n, c in enumerate(citations, 1):
        passage = passages.get(c.passage_id)
        if passage is None:
            issues.append(ValidationIssue("unknown_passage", f"{where}[{n}] cites {c.passage_id!r}, which no tool in this "
                                          "run returned. Cite only passages you retrieved, by their id"))
        elif passage.get("document") and _plain(str(passage["document"])) != _plain(c.document):
            issues.append(ValidationIssue("wrong_document", f"{where}[{n}] says {c.document!r} but passage "
                                          f"{c.passage_id!r} is from {passage['document']!r}"))
        elif not passage.get("document") and _plain(c.document) not in ("", "unknown"):
            issues.append(ValidationIssue("unknown_document", f"{where}[{n}] says {c.document!r}, but passage {c.passage_id!r} "
                                          "doesn't say which document it is from; write the document as \"unknown\""))
    return issues


def verbatim_issues(citations: list[Citation], ctx: ValidationContext[Any], where: str = "") -> list[ValidationIssue]:
    """Each quote appears word for word in the passage it cites (a passage nobody retrieved is reported by
    retrieved_issues)."""
    if not citations:
        return []
    passages, issues = retrieved_passages(ctx), []
    for n, c in enumerate(citations, 1):
        passage = passages.get(c.passage_id)
        if passage is None:
            continue
        if not c.quote.strip():
            issues.append(ValidationIssue("no_quote", f"{where}[{n}] quotes nothing; copy the words that support the claim"))
        elif not _whole(_plain(c.quote), _plain(passage["text"])):
            issues.append(ValidationIssue("quote_not_in_passage", f"{where}[{n}]: the quote is not in passage "
                                          f"{c.passage_id!r} word for word. Copy one or two sentences exactly as the "
                                          "passage has them"))
    return issues


def _whole(quote: str, text: str) -> bool:
    """``quote`` is in ``text`` and doesn't cut a word: "two off" is not in "two officers"; "(b) applies." is in
    "Section 4(b) applies." (a quote starting or ending with punctuation has no word to cut there)."""
    before = r"(?<!\w)" if quote[:1].isalnum() or quote[:1] == "_" else ""
    after = r"(?!\w)" if quote[-1:].isalnum() or quote[-1:] == "_" else ""
    return bool(quote) and re.search(before + re.escape(quote) + after, text) is not None


def marker_issues(text: str, citations: list[Citation], where: str = "the answer") -> list[ValidationIssue]:
    """Each [n] in ``text`` points at a citation, and each citation is pointed at. Without citations, [n] is just text."""
    used = {int(m) for m in MARKER.findall(text)} if citations else set()
    issues = []
    if bad := sorted(n for n in used if not 1 <= n <= len(citations)):
        issues.append(ValidationIssue("dangling_marker", f"{where} has markers {bad} but there are {len(citations)} citations"))
    if unused := [n for n in range(1, len(citations) + 1) if n not in used]:
        issues.append(ValidationIssue("unused_citation", f"citations {unused} are never marked in {where}: mark the "
                                      "claim each supports, or drop it"))
    return issues


def citations_were_retrieved(output: AnswerResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every citation names a passage a tool returned in this run, from the document it says."""
    return retrieved_issues(output.citations, ctx)


def quotes_are_verbatim(output: AnswerResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Every quote appears word for word in the passage it cites."""
    return verbatim_issues(output.citations, ctx)


def markers_match_citations(output: AnswerResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """Each [n] in the answer points at a citation, and each citation is pointed at."""
    return marker_issues(output.answer, output.citations)


def cited(output: AnswerResult, ctx: ValidationContext[Any]) -> list[ValidationIssue]:
    """An answer that says it answers cites a passage in every paragraph."""
    if not output.answered:
        return []
    if not output.citations:
        return [ValidationIssue("uncited_answer", "the answer cites no passage. Search and cite what you use, or set "
                                "answered to false and say what is missing")]
    bare = [p.strip()[:60] for p in re.split(r"\n\s*\n", output.answer) if p.strip() and not MARKER.search(p)]
    return [ValidationIssue("uncited_paragraph", f"these paragraphs cite nothing: {bare}. Mark each claim with the "
                            "passage it comes from, or drop what no passage supports")] if bare else []


def _markdown(out: AnswerResult) -> str:
    sources = "\n".join(f"[{n}] {c.document}" + (f", page {c.page}" if c.page is not None else "") + f': "{c.quote}"'
                        for n, c in enumerate(out.citations, 1))
    questions = "\n".join(f"- {q}" for q in out.open_questions)
    return out.answer + (f"\n\n## Sources\n\n{sources}" if sources else "") + (f"\n\n## Open questions\n\n{questions}" if questions else "")


ANSWER = OutputType(
    name="answer",
    description="A written answer, optionally citing the passages behind its claims, plus open questions",
    model=AnswerResult,
    builtin=(not_empty, citations_were_retrieved, quotes_are_verbatim, markers_match_citations),
    optional=(
        Check("cited", "Citations required: every paragraph cites a retrieved passage, quoted word for word", cited,
              default_on=False),
    ),
    files=lambda out: {"answer.md": _markdown(out)},
)

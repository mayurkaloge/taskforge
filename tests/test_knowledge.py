import base64
import hashlib
import hmac
import json

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from agents.knowledge.server import KnowledgeApi, build_server, mint_token
from agents.outputs.answer import ANSWER, AnswerResult, Citation, cited
from agents.runtime import DefinitionError, ToolCallRecord, ValidationContext, check_server, load_agent, load_data_policy, load_pins, load_servers, run_agent, server_toolset
from agents.runtime.data_policy import DataPolicy

SECRET = "test-secret"
PASSAGE = ("Every payment above the delegated limit must be approved by two officers before release. "
           "The second approval is recorded in the payment register.")


def fake_api(seen: list):
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path == "/v1/retrieve":
            body = json.loads(request.content)
            return httpx.Response(200, json={
                "question": body["question"], "collection": body["collection"],
                "results": [{"rank": 1, "chunk_id": "c-17", "text": PASSAGE, "score": 0.91234, "distance": 0.2,
                             "citation": {"document": "manuals/payments.pdf", "title": "payments.pdf", "chunk_index": 3, "page": 12},
                             "metadata": {"doc_type": "manual"}}],
                "retrieval": {"strategy": "fast", "sufficient": True, "gaps": "", "searched_for": [body["question"]], "iterations": 1},
                "collection_size": 40, "took_ms": 12})
        if request.url.path == "/v1/collections":
            return httpx.Response(200, json={"collections": [{"name": "audit_kb", "documents": 3, "passages": 40}]})
        if request.url.path == "/v1/documents":
            return httpx.Response(404, json={"error": "not_found", "message": "unknown collection 'nope'", "problems": ["known: audit_kb"]})
        return httpx.Response(500)

    return KnowledgeApi("http://kb.test", secret=SECRET, tenant="u_1", collection="audit_kb", transport=httpx.MockTransport(handle))


def claims_of(token: str) -> dict:
    version, payload, signature = token.split(".")
    expected = base64.urlsafe_b64encode(hmac.new(SECRET.encode(), f"{version}.{payload}".encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
    assert version == "v1" and hmac.compare_digest(signature, expected)
    return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))


def test_a_token_is_signed_the_way_the_api_verifies_it_and_expires():
    claims = claims_of(mint_token(SECRET, "u_1", ["finance"], ttl=300, now=1000))
    assert claims == {"tenant": "u_1", "groups": ["finance"], "sub": "agents", "exp": 1300}


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_search_returns_passages_to_cite_and_the_token_never_shows(anyio_backend):
    seen = []
    srv = build_server(fake_api(seen))
    check = await check_server(load_servers()["knowledge"], ["search_documents", "list_collections", "list_documents"],
                               load_pins()["knowledge"], client=srv)
    assert check.ok, check.detail
    async with __import__("fastmcp").Client(srv) as client:
        found = json.loads((await client.call_tool("search_documents", {"question": "who approves payments?"})).content[0].text)
        failed = await client.call_tool("list_documents", {"collection": "nope"}, raise_on_error=False)
    assert found["sufficient"] and found["collection"] == "audit_kb"
    assert found["passages"] == [{"id": "c-17", "document": "manuals/payments.pdf", "page": 12, "score": 0.912, "text": PASSAGE}]
    token = seen[0].headers["authorization"].removeprefix("Bearer ")
    assert claims_of(token)["tenant"] == "u_1" and token not in str(seen[0].url)
    assert failed.is_error and "unknown collection 'nope'" in failed.content[0].text and "known: audit_kb" in failed.content[0].text
    assert token not in json.dumps(found) and token not in failed.content[0].text


def test_an_unconfigured_server_says_what_to_set():
    api = KnowledgeApi("", collection="x")
    assert api.missing() == ["KNOWLEDGE_API_URL", "RAG_IDENTITY_SECRET", "KNOWLEDGE_TENANT"]
    assert KnowledgeApi("http://kb", token="ready-made").missing() == []


def ctx_with(*results: str) -> ValidationContext:
    return ValidationContext(input=None, tool_calls=tuple(ToolCallRecord("search_documents", {}, r, False) for r in results))


SEARCH = json.dumps({"passages": [{"id": "c-17", "document": "manuals/payments.pdf", "page": 12, "text": PASSAGE}]})


def answer(quote="must be approved by two officers before release", pid="c-17", text="Two officers approve [1].", **kw):
    return AnswerResult(answer=text, citations=[Citation(passage_id=pid, document="manuals/payments.pdf", page=12, quote=quote)], **kw)


def issues(out, ctx):
    return [i.code for check in ANSWER.builtin for i in check(out, ctx)]


def test_a_citation_must_be_a_retrieved_passage_quoted_word_for_word():
    ctx = ctx_with(SEARCH)
    assert issues(answer(), ctx) == []
    assert issues(answer(quote="Must be approved by  two\nofficers before release."), ctx) == []
    assert issues(answer(quote="must be approved by one officer"), ctx) == ["quote_not_in_passage"]
    assert issues(answer(pid="c-99"), ctx) == ["unknown_passage"]
    assert issues(answer(), ctx_with()) == ["unknown_passage"]
    assert issues(answer(text="Two officers approve."), ctx) == ["unused_citation"]
    assert issues(answer(text="Two officers approve [2]."), ctx) == ["dangling_marker", "unused_citation"]
    assert issues(AnswerResult(answer="The policy says so [1]."), ctx) == []


def test_citations_are_optional_unless_required():
    plain = AnswerResult(answer="The policy says so.")
    assert issues(plain, ctx_with()) == []
    assert ANSWER.check("cited").default_on is False and load_agent("document-qa").checks[0].name == "cited"
    assert [i.code for i in cited(plain, ctx_with())] == ["uncited_answer"]
    assert cited(AnswerResult(answer="The documents don't say.", answered=False, open_questions=["who approves"]), ctx_with()) == []
    assert cited(answer(text="Two officers approve [1].\n\nIt is logged."), ctx_with(SEARCH))[0].code == "uncited_paragraph"
    assert cited(answer(text="Two officers approve [1].\n\nIt is logged [1]."), ctx_with(SEARCH)) == []


def test_the_answer_file_lists_its_sources():
    md = ANSWER.files(answer(open_questions=["the limit amount"]))["answer.md"]
    assert '[1] manuals/payments.pdf, page 12: "must be approved' in md and "- the limit amount" in md


def test_the_document_assistant_reads_its_own_domain_preamble():
    d = load_agent("document-qa")
    assert d.spec.system_prompt.startswith("You are an assistant that answers from an organisation's own documents")
    assert "data-engineering" not in d.spec.system_prompt and d.data == {"documents"}
    assert "data-engineering" in load_agent("sql-to-pyspark").spec.system_prompt


def test_an_unknown_domain_does_not_load(tmp_path):
    path = tmp_path / "x.yaml"
    path.write_text("name: x\nmodel: test\noutput: agents.outputs.answer:ANSWER\ndomain: nowhere\nprompt: Do it.\n", encoding="utf-8")
    from agents.runtime import load_definition

    with pytest.raises(DefinitionError, match="domain: no 'nowhere'"):
        load_definition(path)


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_a_misquote_is_sent_back_and_the_corrected_answer_passes(anyio_backend):
    d = load_agent("document-qa")
    toolset = server_toolset(load_servers()["knowledge"], d.spec.tool_allowlist, load_pins()["knowledge"], client=build_server(fake_api([])))
    replies = []

    def model(messages, info):
        returned = [p for m in messages for p in getattr(m, "parts", []) if isinstance(p, ToolReturnPart)]
        if not returned:
            return ModelResponse(parts=[ToolCallPart("search_documents", {"question": "who approves payments?"})])
        quote = "approved by one officer" if not replies else "must be approved by two officers before release"
        replies.append(quote)
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, answer(quote=quote).model_dump())])

    result = await run_agent(d.spec, {"request": "Who approves payments?"}, model=FunctionModel(model), toolsets=[toolset])
    assert replies == ["approved by one officer", "must be approved by two officers before release"]
    assert result.output.citations[0].passage_id == "c-17"


def test_the_data_policy_reports_but_refuses_nothing_until_enforced(monkeypatch):
    policy = DataPolicy({"documents": "d"}, {"openai": frozenset()}, enforce=False)
    assert policy.problem("openai:x", ["documents"]) and policy.refusal("openai:x", ["documents"]) is None
    monkeypatch.setenv("DATA_POLICY_ENFORCE", "false")
    assert not load_data_policy().enforce
    d = load_agent("asset-summary")
    assert d.data_problem("openai:gpt-4.1") is None and "rows" in d.data_warning("openai:gpt-4.1")
    monkeypatch.setenv("DATA_POLICY_ENFORCE", "true")
    assert load_data_policy().enforce and "rows" in load_agent("asset-summary").data_problem("openai:gpt-4.1")

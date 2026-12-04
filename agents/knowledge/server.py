from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from pathlib import Path
from typing import Any, Literal

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

ROOT = Path(__file__).resolve().parents[2]
TOKEN_TTL = 300


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def mint_token(secret: str, tenant: str, groups: list[str] | None = None, ttl: int = TOKEN_TTL, now: float | None = None,
               sub: str = "agents") -> str:
    """A token the Knowledge API accepts: ``v1.<claims>.<HMAC-SHA256 of "v1.<claims>">``, base64url without padding."""
    def b64(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    claims = {"tenant": tenant, "groups": list(groups or []), "sub": sub or "agents",
              "exp": int((time.time() if now is None else now) + ttl)}
    signed = "v1." + b64(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    return f"{signed}.{b64(hmac.new(secret.encode('utf-8'), signed.encode('ascii'), hashlib.sha256).digest())}"


class KnowledgeApi:
    """The calls this server makes. ``transport`` replaces the network (tests)."""

    def __init__(self, base_url: str, *, token: str = "", secret: str = "", tenant: str = "", groups: list[str] | None = None,
                 collection: str = "", timeout: float = 45, transport: httpx.BaseTransport | None = None, user: str = ""):
        self.base_url, self.collection = base_url.rstrip("/"), collection
        self._token, self._secret, self._tenant, self._groups = token, secret, tenant, list(groups or [])
        self._user = user
        self._client = httpx.Client(timeout=timeout, transport=transport)

    @classmethod
    def from_env(cls) -> KnowledgeApi:
        """Settings from .env. Started for a person's run (servers.yaml: user: true), the Studio adds AGENT_USER_ID and,
        when their groups are known, AGENT_USER_GROUPS: the minted token then names that person and their groups, so the
        API shows them what they may see, not what the platform's own identity may. A ready-made token is sent as it is."""
        def split(value: str) -> list[str]:
            return [g.strip() for g in value.split(",") if g.strip()]

        groups = split(os.environ["AGENT_USER_GROUPS"]) if "AGENT_USER_GROUPS" in os.environ else split(_env("KNOWLEDGE_GROUPS"))
        return cls(_env("KNOWLEDGE_API_URL"), token=_env("KNOWLEDGE_API_TOKEN"), secret=_env("RAG_IDENTITY_SECRET"),
                   tenant=_env("KNOWLEDGE_TENANT"), groups=groups, collection=_env("KNOWLEDGE_COLLECTION"), user=_env("AGENT_USER_ID"))

    def missing(self) -> list[str]:
        """The .env variables still needed."""
        needed = ["KNOWLEDGE_API_URL"] if not self.base_url else []
        if not self._token:
            needed += [n for n, v in (("RAG_IDENTITY_SECRET", self._secret), ("KNOWLEDGE_TENANT", self._tenant)) if not v]
        return needed

    def _headers(self) -> dict[str, str]:
        token = self._token or mint_token(self._secret, self._tenant, self._groups, sub=self._user or "agents")
        return {"Authorization": f"Bearer {token}"}

    def call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if missing := self.missing():
            raise ToolError(f"the knowledge service is not configured: set {missing} in .env")
        try:
            r = self._client.request(method, f"{self.base_url}{path}", headers=self._headers(), **kwargs)
        except httpx.HTTPError as e:
            raise ToolError(f"the knowledge service is unreachable ({type(e).__name__})") from None
        body = r.json() if "json" in r.headers.get("content-type", "") else {}
        if r.status_code >= 400:
            problems = "; ".join(body.get("problems") or [])
            raise ToolError(f"the knowledge service refused ({r.status_code} {body.get('error', '')}): "
                            f"{body.get('message', r.text[:200])}{' - ' + problems if problems else ''}")
        return body

    def collection_or_default(self, collection: str) -> str:
        if not (collection or self.collection):
            raise ToolError("name a collection: list the collections to see which there are")
        return collection or self.collection


def passages(response: dict[str, Any]) -> dict[str, Any]:
    """A retrieval response as the model sees it: each passage with the id to cite it by, where it is from and its
    text, and whether the passages answer the question."""
    report = response.get("retrieval") or {}
    out: dict[str, Any] = {
        "question": response.get("question"),
        "collection": response.get("collection"),
        "sufficient": report.get("sufficient"),
        "passages": [
            {"id": p.get("chunk_id"),
             "document": (p.get("citation") or {}).get("document"),
             "page": (p.get("citation") or {}).get("page"),
             **({"relevance": p["relevance"]} if "relevance" in p else {}),
             **({"score": round(p["score"], 3)} if isinstance(p.get("score"), (int, float)) else {}),
             "text": p.get("text", "")}
            for p in response.get("results") or []
        ],
    }
    for key in ("gaps", "searched_for", "notes"):
        if report.get(key):
            out[key] = report[key]
    return out


def build_server(api: KnowledgeApi) -> MCPServer:
    srv = MCPServer("knowledge", instructions="Search the organisation's indexed documents; every passage comes with "
                    "the id, document and page to cite it by.")

    @srv.tool(structured_output=False)
    def search_documents(question: str, collection: str = "", filters: dict[str, list[str] | str] | None = None,
                         strategy: Literal["fast", "corrective"] | None = None, top_k: int | None = None) -> str:
        """Search the indexed documents for passages that answer a question. Returns the passages ranked best first,
        each with an id, the document and page it comes from and its text, plus whether they are judged sufficient to
        answer it and, if not, what is missing. Ask one specific question per search; to cover a broad request,
        search several times with narrower questions. Cite passages by their id."""
        retrieval = {k: v for k, v in (("strategy", strategy), ("top_k", top_k)) if v is not None}
        body = {"question": question, "collection": api.collection_or_default(collection), "filters": filters or {},
                **({"retrieval": retrieval} if retrieval else {})}
        return json.dumps(passages(api.call("POST", "/v1/retrieve", json=body)), ensure_ascii=False)

    @srv.tool(structured_output=False)
    def list_collections() -> str:
        """The document collections that can be searched, with how many documents and passages each holds."""
        return json.dumps(api.call("GET", "/v1/collections"), ensure_ascii=False)

    @srv.tool(structured_output=False)
    def list_documents(collection: str = "", offset: int = 0, limit: int = 100) -> str:
        """The documents indexed in a collection: name, status and number of passages."""
        params = {"collection": api.collection_or_default(collection), "status": "indexed", "offset": offset, "limit": limit}
        return json.dumps(api.call("GET", "/v1/documents", params=params), ensure_ascii=False)

    return srv


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    build_server(KnowledgeApi.from_env()).run("stdio")


if __name__ == "__main__":
    main()

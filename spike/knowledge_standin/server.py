from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

import uvicorn
import yaml
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parents[1] / ".env")
DATA = yaml.safe_load((HERE / "passages.yaml").read_text(encoding="utf-8"))
STOP = set("a an the of to in on for and or is are was were be by with what which who whom how when where why does do "
           "did must should can may any all this that these those it its as at from about there their our your say says "
           "said tell me us under than more most".split())


def words(text: str) -> list[str]:
    return [w[:-1] if w.endswith("s") and len(w) > 4 else w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


PASSAGES = [{"chunk_id": f"{Path(d['name']).stem}-p{p['page']}", "document": d["name"], "page": p["page"], "chunk_index": i,
             "text": " ".join(p["text"].split())}
            for d in DATA["documents"] for i, p in enumerate(d["passages"])]
TERMS = [Counter(words(p["text"])) for p in PASSAGES]
DF = Counter(w for t in TERMS for w in t)


def tenant_of(request: Request) -> str | None:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    parts = token.strip().split(".")
    secret = os.environ.get("RAG_IDENTITY_SECRET", "")
    if scheme.lower() != "bearer" or len(parts) != 3 or parts[0] != "v1" or not secret:
        return None
    signed = f"{parts[0]}.{parts[1]}"
    expected = base64.urlsafe_b64encode(hmac.new(secret.encode(), signed.encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
    if not hmac.compare_digest(expected, parts[2]):
        return None
    claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
    return claims.get("tenant") if claims.get("exp", 0) > time.time() else None


def unauthorized() -> JSONResponse:
    return JSONResponse({"error": "unauthorized", "message": "send a valid, unexpired identity token"}, status_code=401)


def search(question: str, top_k: int) -> tuple[list[tuple[float, dict]], list[str]]:
    q = list(dict.fromkeys(words(question)))
    scored = []
    for passage, terms in zip(PASSAGES, TERMS):
        score = sum((1 + math.log(terms[w])) * math.log(1 + len(PASSAGES) / DF[w]) for w in q if terms[w])
        if score > 0:
            scored.append((score, passage))
    scored.sort(key=lambda s: -s[0])
    top = scored[:top_k]
    covered = {w for _, p in top[:3] for w in words(p["text"])}
    said = {words(w)[0]: w for w in re.findall(r"[a-z0-9]+", question.lower()) if words(w)}
    return top, [said.get(w, w) for w in q if w not in covered]


async def retrieve(request: Request) -> JSONResponse:
    tenant = tenant_of(request)
    if tenant is None:
        return unauthorized()
    body = await request.json()
    if body.get("collection") != DATA["collection"]:
        return JSONResponse({"error": "not_found", "message": f"unknown collection {body.get('collection')!r}",
                             "problems": [f"known: {DATA['collection']}"]}, status_code=404)
    started = time.monotonic()
    top_k = int((body.get("retrieval") or {}).get("top_k") or 5)
    top, missing = search(body.get("question", ""), top_k) if tenant == DATA["tenant"] else ([], [])
    best = top[0][0] if top else 0
    results = [{"rank": n, "chunk_id": p["chunk_id"], "text": p["text"], "score": round(s / best, 3), "distance": None,
                "citation": {"document": p["document"], "title": Path(p["document"]).name, "chunk_index": p["chunk_index"],
                             "page": p["page"], "segment": None}, "metadata": {}}
               for n, (s, p) in enumerate(top, 1)]
    q = list(dict.fromkeys(words(body.get("question", ""))))
    sufficient = bool(results) and len(missing) <= len(q) // 5
    return JSONResponse({
        "question": body.get("question"), "collection": body["collection"], "results": results,
        "retrieval": {"strategy": "fast", "standalone_question": body.get("question"), "used_history": False,
                      "searched_for": [body.get("question")], "iterations": 1, "sufficient": sufficient,
                      "gaps": "" if sufficient else ("no passage mentions: " + ", ".join(missing) if missing else "no passage matches"),
                      "candidates_considered": len(PASSAGES),
                      "notes": ["stand-in service: keyword search over sample passages"]},
        "collection_size": len(PASSAGES), "took_ms": int((time.monotonic() - started) * 1000)})


async def collections(request: Request) -> JSONResponse:
    if tenant_of(request) is None:
        return unauthorized()
    return JSONResponse({"collections": [{"name": DATA["collection"], "documents": len(DATA["documents"]), "passages": len(PASSAGES)}]})


async def documents(request: Request) -> JSONResponse:
    if tenant_of(request) is None:
        return unauthorized()
    return JSONResponse({"documents": [{"name": d["name"], "status": "indexed", "passages": len(d["passages"]), "indexed_at": None}
                                       for d in DATA["documents"]], "total": len(DATA["documents"])})


async def health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "service": "stand-in", "identity": "ok" if os.environ.get("RAG_IDENTITY_SECRET") else "unavailable"})


app = Starlette(routes=[Route("/v1/retrieve", retrieve, methods=["POST"]), Route("/v1/collections", collections),
                        Route("/v1/documents", documents), Route("/v1/health", health)])

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("KNOWLEDGE_STANDIN_PORT", "8100")), log_level="warning")

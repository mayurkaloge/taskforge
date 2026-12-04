from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

import httpx
from mcp import ClientSession
from mcp.client.sse import sse_client

from agents.preflight import Report, _env

DEFAULT_MODELS = {"openai": "gpt-4.1-mini", "ollama": "gemma4"}
KEY_VARS = {"openai": "OPENAI_API_KEY", "ollama": "OLLAMA_BASE_URL"}
OPENAI_API = "https://api.openai.com/v1"


def check_secrets(report: Report, provider: str) -> None:
    required = ["MERIDIAN_MCP_API_KEY", "MERIDIAN_BASE_URL", KEY_VARS[provider]]
    missing = [name for name in required if not _env(name)]
    report.line(not missing, "secrets", f"missing in .env: {missing}" if missing else f"{', '.join(required)} set")


async def check_meridian(report: Report, datasource: str, tools_needed: list[str]) -> None:
    url = _env("MERIDIAN_BASE_URL").rstrip("/") + "/api/v2/mcp/sse"
    key = _env("MERIDIAN_MCP_API_KEY")
    try:
        async with sse_client(url, headers={"Authorization": f"Bearer {key}"}, timeout=15) as (r, w):
            async with ClientSession(r, w, read_timeout_seconds=60) as session:
                started = time.perf_counter()
                await session.initialize()
                tools = {t.name for t in (await session.list_tools()).tools}
                missing = [t for t in tools_needed if t not in tools]
                report.line(
                    not missing,
                    "MERIDIAN MCP",
                    f"connected in {time.perf_counter() - started:.1f}s, {len(tools)} tools"
                    + (f", MISSING allowlisted tools: {missing}" if missing else ", all allowlisted tools present"),
                )
                pong = _text(await session.call_tool("ping", {}))
                report.line("pong" in pong.lower(), "MERIDIAN ping", pong[:60])

                started = time.perf_counter()
                assets = json.loads(_text(await session.call_tool("list_data_assets", {"datasource_name": datasource})))
                fqns = [a["fqn"] for a in assets if isinstance(a, dict) and "fqn" in a]
                report.line(bool(fqns), "MERIDIAN assets", f"{datasource}: {len(fqns)} tables [{time.perf_counter() - started:.1f}s]")
                if not fqns or "preview_data_asset" not in tools_needed:
                    return
                started = time.perf_counter()
                preview = await asyncio.wait_for(session.call_tool("preview_data_asset", {"fqn": fqns[0]}), 45)
                text = _text(preview)
                failed = text.startswith("Preview failed") or bool(getattr(preview, "is_error", False))
                report.line(
                    not failed,
                    "MERIDIAN preview",
                    (text[:140] if failed else f"{fqns[0]} OK, {len(text)} chars (values not shown)")
                    + f" [{time.perf_counter() - started:.1f}s]",
                )
    except (asyncio.TimeoutError, TimeoutError):
        report.line(False, "MERIDIAN", "timed out (server slow or unreachable)")
    except Exception as e:
        report.line(False, "MERIDIAN", f"{type(_root(e)).__name__}: {_root(e)}"[:200])


def check_llm(report: Report, provider: str, model: str) -> None:
    try:
        if provider == "openai":
            r = httpx.get(f"{OPENAI_API}/models/{model}", headers={"Authorization": f"Bearer {_env('OPENAI_API_KEY')}"}, timeout=15)
            if r.status_code == 200:
                report.line(True, "OpenAI", f"key valid, model {model} available (no tokens used)")
            else:
                err = r.json().get("error", {}) if "json" in r.headers.get("content-type", "") else {}
                report.line(False, "OpenAI", f"HTTP {r.status_code} {err.get('code', '')}: {err.get('message', r.text[:120])}")
        else:
            base = _env("OLLAMA_BASE_URL").rstrip("/")
            names = [m["name"] for m in httpx.get(f"{base}/api/tags", timeout=10).json().get("models", [])]
            present = any(n == model or n.split(":")[0] == model for n in names)
            report.line(present, "Ollama", f"reachable, model {model} {'present' if present else 'NOT installed'}")
    except httpx.HTTPError as e:
        report.line(False, provider.capitalize(), f"unreachable: {type(e).__name__}")


async def run_preflight(provider: str, model: str, datasource: str, tools_needed: list[str]) -> bool:
    print(f"Preflight ({provider}, {model}, datasource {datasource}) - no LLM tokens used:")
    report = Report()
    check_secrets(report, provider)
    if not report.ok:
        return False
    check_llm(report, provider, model)
    await check_meridian(report, datasource, tools_needed)
    print("Preflight " + ("PASSED" if report.ok else "FAILED - not calling the LLM") + "\n")
    return report.ok


def _text(result) -> str:
    return " ".join(getattr(c, "text", "") for c in result.content)


def _root(e: BaseException) -> BaseException:
    while isinstance(e, BaseExceptionGroup) and e.exceptions:
        e = e.exceptions[0]
    return e


if __name__ == "__main__":
    import agents.__main__

    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=list(DEFAULT_MODELS), default="openai")
    parser.add_argument("--model")
    parser.add_argument("--datasource", default="TELECOM")
    a = parser.parse_args()
    tools = ["ping", "list_data_sources", "list_data_assets", "get_data_asset_details", "preview_data_asset"]
    sys.exit(0 if asyncio.run(run_preflight(a.provider, a.model or DEFAULT_MODELS[a.provider], a.datasource, tools)) else 1)

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from decimal import Decimal
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from pydantic_ai.messages import ModelResponse
from pydantic_ai.usage import UsageLimits

from agents.runtime import install_redaction, load_agent, redact, run_agent
from packs.data_engineering.meridian import meridian_toolset
from agents.preflight import secrets
from packs.data_engineering.preflight import DEFAULT_MODELS, run_preflight

ASSET_SUMMARY = load_agent("asset-summary").spec

LIMITS = {
    "openai": UsageLimits(request_limit=8, total_tokens_limit=30_000, cost_limit=Decimal("0.05")),
    "ollama": UsageLimits(request_limit=15),
}


def build_model(provider: str, model_name: str):
    from pydantic_ai.models.openai import OpenAIChatModel

    if provider == "openai":
        from pydantic_ai.providers.openai import OpenAIProvider

        return OpenAIChatModel(model_name, provider=OpenAIProvider(api_key=os.environ["OPENAI_API_KEY"].strip()))
    from pydantic_ai.providers.ollama import OllamaProvider

    return OpenAIChatModel(model_name, provider=OllamaProvider(base_url=os.environ["OLLAMA_BASE_URL"].rstrip("/") + "/v1"))


def run_cost(messages) -> str:
    try:
        return f"${sum(m.cost().total_price for m in messages if isinstance(m, ModelResponse)):.4f}"
    except Exception:
        return "n/a"


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("fqn", nargs="?", default="TELECOM.poc2.public.customer_usage_summary")
    parser.add_argument("--provider", choices=list(DEFAULT_MODELS), default="openai")
    parser.add_argument("--model")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()
    model_name = args.model or DEFAULT_MODELS[args.provider]
    datasource = args.fqn.split(".", 1)[0]

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    install_redaction(secrets())
    if not args.skip_preflight and not await run_preflight(args.provider, model_name, datasource, sorted(ASSET_SUMMARY.tool_allowlist)):
        return 2

    toolset = meridian_toolset(
        os.environ["MERIDIAN_BASE_URL"].rstrip("/") + "/api/v2/mcp/sse",
        bearer_token=os.environ["MERIDIAN_MCP_API_KEY"].strip(),
        allowed_tools=ASSET_SUMMARY.tool_allowlist,
    )
    print(f"Spec: {ASSET_SUMMARY.name} | model: {model_name} @ {args.provider} | allowlist: {sorted(ASSET_SUMMARY.tool_allowlist)}")
    try:
        result = await run_agent(
            ASSET_SUMMARY, {"fqn": args.fqn}, model=build_model(args.provider, model_name), toolsets=[toolset], usage_limits=LIMITS[args.provider]
        )
    except Exception as e:
        print(f"\nRun FAILED: {redact(f'{type(e).__name__}: {e}', secrets())[:600]}")
        return 1

    print("\nTool calls (names + argument names + result size only):")
    for c in result.tool_calls:
        outcome = "FAILED" if c.failed else f"{len(c.result or '')} chars"
        print(f"  - {c.name}({', '.join(c.arg_names)}) -> {outcome}")
    print("\nTyped output (AssetSummary):")
    print(redact(result.output.model_dump_json(indent=2), secrets()))
    u = result.usage
    print(f"\nTokens: in={u.input_tokens} out={u.output_tokens} | requests={u.requests} | cost={run_cost(result.messages)} | {result.elapsed_s:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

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

from pydantic_ai.usage import UsageLimits

from agents.runtime import install_redaction, redact, run_agent
from packs.data_engineering.specs.ssm_to_sql import SSM_TO_SQL, load_case
from packs.data_engineering.meridian import meridian_toolset
from agents.preflight import secrets
from packs.data_engineering.preflight import DEFAULT_MODELS, run_preflight
from run_asset_summary import build_model, run_cost

LIMITS = {
    "openai": UsageLimits(request_limit=10, total_tokens_limit=60_000, cost_limit=Decimal("0.05")),
    "ollama": UsageLimits(request_limit=15),
}


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="?", default=str(ROOT / "packs" / "data_engineering" / "ssm" / "cases" / "03_hard_customer_summary.yaml"))
    parser.add_argument("--provider", choices=list(DEFAULT_MODELS), default="openai")
    parser.add_argument("--model")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()
    model_name = args.model or DEFAULT_MODELS[args.provider]
    ssm, expectations = load_case(args.case)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    install_redaction(secrets())
    if not args.skip_preflight and not await run_preflight(args.provider, model_name, ssm.datasource, sorted(SSM_TO_SQL.tool_allowlist)):
        return 2

    toolset = meridian_toolset(
        os.environ["MERIDIAN_BASE_URL"].rstrip("/") + "/api/v2/mcp/sse",
        bearer_token=os.environ["MERIDIAN_MCP_API_KEY"].strip(),
        allowed_tools=SSM_TO_SQL.tool_allowlist,
    )
    print(f"Spec: {SSM_TO_SQL.name} | case: {ssm.id} | model: {model_name} @ {args.provider} | allowlist: {sorted(SSM_TO_SQL.tool_allowlist)}")
    try:
        result = await run_agent(SSM_TO_SQL, ssm, model=build_model(args.provider, model_name), toolsets=[toolset], usage_limits=LIMITS[args.provider])
    except Exception as e:
        print(f"\nRun FAILED: {redact(f'{type(e).__name__}: {e}', secrets())[:600]}")
        return 1

    print("\nTool calls:")
    for c in result.tool_calls:
        outcome = "FAILED" if c.failed else f"{len(c.result or '')} chars"
        print(f"  - {c.name}({c.args.get('fqn', ', '.join(c.arg_names))}) -> {outcome}")
    out = result.output
    print("\nGenerated SQL (passed all validators):\n" + redact(out.sql, secrets()))
    print("\nColumn coverage:")
    for c in out.columns:
        print(f"  {c.status:<9} {c.target_column}" + (f"  - {c.note}" if c.note else ""))
    print("\nOpen questions:" + "".join(f"\n  - {q}" for q in out.open_questions) if out.open_questions else "\nOpen questions: none")
    if expectations.get("reference_sql"):
        print("\nReference SQL (hand-written, for comparison):\n" + expectations["reference_sql"])
    u = result.usage
    print(f"\nTokens: in={u.input_tokens} out={u.output_tokens} | requests={u.requests} | cost={run_cost(result.messages)} | {result.elapsed_s:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

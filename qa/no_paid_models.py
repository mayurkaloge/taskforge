from __future__ import annotations

import os
from pathlib import Path

MODEL_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "PLATFORM_LLM_KEY", "LLM_GATEWAY_KEY", "SELFHOSTED_LLM_KEY")
FAKE = "qa-not-a-real-key"


def no_paid_models(env_file: Path) -> list[str]:
    from dotenv import dotenv_values

    given = {k for k, v in dotenv_values(env_file).items() if v} if env_file.is_file() else set()
    replaced = [k for k in MODEL_KEYS if k in given or os.environ.get(k)]
    for k in replaced:
        os.environ[k] = FAKE
    return replaced

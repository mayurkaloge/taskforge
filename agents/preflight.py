from __future__ import annotations

import os

from agents.runtime import redact


def _env(name: str) -> str:
    return os.environ.get(name, "").strip()


def secrets() -> list[str]:
    """Values never to print: the model key, every tool source's and model gateway's key (from agents/config and the
    packs that are on), the knowledge service's, and the Studio's database URL with its password (STUDIO_DB_URL)."""
    from urllib.parse import urlsplit

    from agents.models import gateway_keys
    from agents.runtime import load_servers

    db = _env("STUDIO_DB_URL")
    password = urlsplit(db).password if db else None
    server_keys = [_env(s.key_env) for s in load_servers().values() if s.key_env]
    knowledge = [_env("RAG_IDENTITY_SECRET"), _env("KNOWLEDGE_API_TOKEN")]
    return list(dict.fromkeys(v for v in (_env("OPENAI_API_KEY"), _env("ANTHROPIC_API_KEY"), *server_keys, *gateway_keys(), *knowledge, db, password) if v))


class Report:
    """Where checks write their lines: passed or not, and why, with every secret taken out."""

    def __init__(self) -> None:
        self.ok = True

    def line(self, passed: bool, check: str, detail: str) -> None:
        self.ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {check:<14} {redact(detail, secrets())}")

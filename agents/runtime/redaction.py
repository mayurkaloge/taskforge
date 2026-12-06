from __future__ import annotations

import json
import logging
from collections.abc import Iterable

MASK = "<REDACTED>"


def redact(text: str, secrets: Iterable[str]) -> str:
    # A secret embedded in a JSON document (tool results, run output, traces) appears in its
    # JSON-escaped form, which a plain replace of the raw secret never matches. Mask the
    # escaped form first, then the raw form; for secrets without escapable characters the
    # two forms are identical and the second pass is a no-op.
    for secret in secrets:
        if secret:
            escaped = json.dumps(secret)[1:-1]
            if escaped != secret:
                text = text.replace(escaped, MASK)
            text = text.replace(secret, MASK)
    return text


class RedactingFilter(logging.Filter):
    """Logging filter that masks secrets in the fully formatted message."""

    def __init__(self, secrets: Iterable[str]):
        super().__init__()
        self._secrets = tuple(s for s in secrets if s)

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage(), self._secrets)
        record.args = None
        if record.exc_info and record.exc_info[1] is not None:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = redact(record.exc_text, self._secrets)
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict) and self._secrets:
            record.fields = json.loads(redact(json.dumps(fields, default=str), (json.dumps(s)[1:-1] for s in self._secrets)))
        return True


def install_redaction(secrets: Iterable[str], logger: logging.Logger | None = None) -> None:
    """Attach a RedactingFilter to every handler on ``logger`` (root by default)."""
    target = logger or logging.getLogger()
    filt = RedactingFilter(secrets)
    for handler in target.handlers:
        handler.addFilter(filt)

from __future__ import annotations

import logging
from typing import Any

from mcp.client import session as _client_session

log = logging.getLogger(__name__)
_methods = _client_session._methods
_original = _methods.validate_server_result
malformed: dict[str, str] = {}


def drop_output_schemas(raw: Any) -> list[str]:
    """Remove every listed tool's output schema, in place. Returns the tools that had one."""
    dropped = []
    for tool in (raw.get("tools") if isinstance(raw, dict) else None) or []:
        if not isinstance(tool, dict) or "outputSchema" not in tool:
            continue
        schema = tool.pop("outputSchema")
        name = str(tool.get("name"))
        dropped.append(name)
        if schema is not None and not (isinstance(schema, dict) and schema.get("type") == "object"):
            what = schema.get("type") if isinstance(schema, dict) else type(schema).__name__
            if name not in malformed:
                log.info("tool %s describes its result as %r, not an object as MCP requires", name, what)
            malformed[name] = f"its result is described as {what!r}, not an object"
    return dropped


def _validate_server_result(method: str, version: str, data: Any, *args: Any, **kwargs: Any) -> None:
    if method == "tools/list":
        drop_output_schemas(data)
    return _original(method, version, data, *args, **kwargs)


def install() -> None:
    _methods.validate_server_result = _validate_server_result


def installed() -> bool:
    return _client_session._methods.validate_server_result is _validate_server_result

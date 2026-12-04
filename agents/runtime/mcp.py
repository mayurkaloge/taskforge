from __future__ import annotations

from collections.abc import Iterable

from pydantic_ai.mcp import MCPToolset

from .tool_policy import AllowlistToolset, allowlisted


def mcp_toolset(
    url: str,
    *,
    bearer_token: str,
    allowed_tools: Iterable[str],
    toolset_id: str,
    init_timeout: float = 20,
    read_timeout: float = 60,
) -> AllowlistToolset:
    """Connect to an MCP server (transport inferred from the URL; `/sse` -> SSE).

    The token goes in the Authorization header, never in the URL.
    ``toolset_id`` is required so the toolset can later run under durable
    execution (Temporal), which identifies toolsets by id.
    """
    server = MCPToolset(
        url,
        id=toolset_id,
        headers={"Authorization": f"Bearer {bearer_token}"},
        init_timeout=init_timeout,
        read_timeout=read_timeout,
        tool_error_behavior="failed",
    )
    return allowlisted(server, allowed_tools)

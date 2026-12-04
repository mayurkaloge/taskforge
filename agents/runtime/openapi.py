from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, urljoin

import httpx
import yaml
from pydantic_ai import RunContext
from pydantic_ai.mcp import TOOL_SCHEMA_VALIDATOR
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset
from pydantic_ai.toolsets.abstract import ToolsetTool

METHODS = ("get", "post", "put", "patch", "delete", "head")
READ_ONLY = ("get", "head")
MAX_REF_DEPTH = 8


@dataclass(frozen=True)
class Operation:
    name: str
    method: str
    path: str
    description: str
    input_schema: dict[str, Any]
    params: tuple[tuple[str, str], ...]
    body: bool

    @property
    def read_only(self) -> bool:
        return self.method in READ_ONLY

    def listed(self) -> dict[str, Any]:
        """As a tool list shows it: name, description, input schema, and whether it only reads."""
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema,
                "read_only": self.read_only, "endpoint": f"{self.method.upper()} {self.path}"}


def load_spec(source: str, *, base: Path | None = None, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    """An OpenAPI description from a URL or a file (JSON or YAML)."""
    if source.startswith(("http://", "https://")):
        with httpx.Client(timeout=20, transport=transport, follow_redirects=True) as client:
            r = client.get(source)
            r.raise_for_status()
            text = r.text
    else:
        path = Path(source) if Path(source).is_absolute() or base is None else base / source
        text = path.read_text(encoding="utf-8")
    spec = yaml.safe_load(text)
    if not isinstance(spec, dict) or not isinstance(spec.get("paths"), dict):
        raise ValueError("not an OpenAPI description: no paths")
    return spec


def base_address(spec: dict[str, Any], spec_source: str) -> str | None:
    """The address the description itself names (its first server), resolved against where it was read from."""
    servers = spec.get("servers") or []
    url = servers[0].get("url") if servers and isinstance(servers[0], dict) else None
    if not url:
        return None
    if spec_source.startswith(("http://", "https://")):
        url = urljoin(spec_source, url)
    return url.rstrip("/") if url.startswith(("http://", "https://")) else None


def _resolve(node: Any, spec: dict[str, Any], depth: int = 0) -> Any:
    """Inline local $refs (#/components/...), to a fixed depth so recursive schemas stay finite."""
    if isinstance(node, list):
        return [_resolve(n, spec, depth) for n in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        ref = node["$ref"]
        if depth >= MAX_REF_DEPTH or not isinstance(ref, str) or not ref.startswith("#/"):
            return {"description": f"(see {ref})"} if isinstance(ref, str) else {}
        target: Any = spec
        for part in ref[2:].split("/"):
            target = target.get(part.replace("~1", "/").replace("~0", "~"), {}) if isinstance(target, dict) else {}
        return _resolve(target, spec, depth + 1)
    return {k: _resolve(v, spec, depth) for k, v in node.items() if k not in ("xml", "example", "examples")}


def _tool_name(op: dict[str, Any], method: str, path: str) -> str:
    raw = op.get("operationId") or f"{method}_{path}"
    return re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]", "_", raw)).strip("_")[:64]


def operations(spec: dict[str, Any]) -> list[Operation]:
    out: dict[str, Operation] = {}
    for path, item in (spec.get("paths") or {}).items():
        if not isinstance(item, dict):
            continue
        shared = item.get("parameters") or []
        for method in METHODS:
            op = item.get(method)
            if not isinstance(op, dict):
                continue
            name = _tool_name(op, method, path)
            properties: dict[str, Any] = {}
            required: list[str] = []
            params = []
            for p in [*shared, *(op.get("parameters") or [])]:
                p = _resolve(p, spec)
                where = p.get("in")
                if where not in ("path", "query", "header") or not p.get("name"):
                    continue
                schema = dict(p.get("schema") or {"type": "string"})
                if p.get("description"):
                    schema["description"] = p["description"]
                properties[p["name"]] = schema
                params.append((p["name"], where))
                if p.get("required") or where == "path":
                    required.append(p["name"])
            body = False
            content = (_resolve(op.get("requestBody") or {}, spec).get("content") or {})
            json_body = next((v for k, v in content.items() if "json" in k), None)
            if json_body is not None:
                body = True
                properties["body"] = json_body.get("schema") or {"type": "object"}
                if (op.get("requestBody") or {}).get("required"):
                    required.append("body")
            schema: dict[str, Any] = {"type": "object", "properties": properties}
            if required:
                schema["required"] = sorted(set(required))
            description = "\n\n".join(t.strip() for t in (op.get("summary"), op.get("description")) if isinstance(t, str) and t.strip())
            out.setdefault(name, Operation(name, method, path, description or f"{method.upper()} {path}", schema, tuple(params), body))
    return list(out.values())


@dataclass
class OpenApiToolset(AbstractToolset[Any]):
    """The operations of one API, as tools. ``transport`` replaces the network (tests)."""

    spec: dict[str, Any]
    base_url: str
    headers: dict[str, str] = field(default_factory=dict)
    name: str = "openapi"
    timeout: float = 60
    transport: httpx.AsyncBaseTransport | None = None

    def __post_init__(self) -> None:
        self._ops = {op.name: op for op in operations(self.spec)}

    @property
    def id(self) -> str | None:
        return self.name

    def listed(self) -> list[dict[str, Any]]:
        return [op.listed() for op in self._ops.values()]

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        return {name: ToolsetTool(toolset=self, tool_def=ToolDefinition(name=name, description=op.description,
                                                                        parameters_json_schema=op.input_schema,
                                                                        metadata={"read_only": op.read_only}),
                                  max_retries=ctx.max_retries, args_validator=TOOL_SCHEMA_VALIDATOR)
                for name, op in self._ops.items()}

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: RunContext[Any], tool: ToolsetTool[Any]) -> Any:
        return await self.call(name, tool_args)

    async def call(self, name: str, args: dict[str, Any]) -> Any:
        op = self._ops[name]
        path, query, headers = op.path, {}, dict(self.headers)
        for pname, where in op.params:
            if pname not in args or args[pname] is None:
                continue
            value = args[pname]
            if where == "path":
                path = path.replace("{" + pname + "}", quote(str(value), safe=""))
            elif where == "query":
                query[pname] = value
            elif pname.lower() not in ("authorization", "cookie"):
                headers[pname] = str(value)
        if missing := re.findall(r"\{([^}]+)\}", path):
            return {"error": f"missing path arguments {missing}"}
        try:
            async with httpx.AsyncClient(timeout=self.timeout, transport=self.transport) as client:
                r = await client.request(op.method.upper(), self.base_url.rstrip("/") + path, params=query, headers=headers,
                                         json=args.get("body") if op.body else None)
        except httpx.HTTPError as e:
            return {"error": f"the API is unreachable ({type(e).__name__})"}
        try:
            payload: Any = r.json()
        except ValueError:
            payload = r.text
        if r.status_code >= 400:
            return {"error": f"the API answered {r.status_code}", "status": r.status_code,
                    "detail": payload if not isinstance(payload, str) else payload[:1000]}
        return payload if isinstance(payload, (dict, list)) else {"text": str(payload)}


def describe(spec: dict[str, Any]) -> str:
    info = spec.get("info") or {}
    return f"{info.get('title', 'API')} {info.get('version', '')}".strip()

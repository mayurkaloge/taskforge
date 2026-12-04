from __future__ import annotations

import functools
import os
import re
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml
from pydantic_ai.providers.openai import OpenAIProvider

DEFAULT_GATEWAYS = Path(__file__).resolve().parent / "config" / "models.yaml"
OPENAI_API = "https://api.openai.com/v1"
FIELDS = {"label", "url_env", "key_env", "model_env", "price_by_model_name", "temperature", "lists_models"}
DEFAULT = "default"
DEFAULT_MODEL = "openai:gpt-4.1"
ANTHROPIC_KEY = "ANTHROPIC_API_KEY"
CLAUDE_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
LIST_SECONDS = 60


def _env(name: str | None) -> str:
    return os.environ.get(name, "").strip() if name else ""


def resolve_model(model: str) -> str:
    """The ``provider:name`` a model means: ``default`` is ``DEFAULT_MODEL``, anything else is itself."""
    return DEFAULT_MODEL if model == DEFAULT else model


def model_folder(model: str) -> str:
    """A model as part of a folder name. A platform's model names can hold a slash (``Qwen/Qwen2.5``), which would
    otherwise make the folder two folders."""
    return re.sub(r"[^A-Za-z0-9._-]", "-", model)


@dataclass(frozen=True)
class Gateway:
    name: str
    label: str
    url_env: str
    key_env: str | None = None
    model_env: str | None = None
    price_by_model_name: bool = False
    temperature: float | None = 0
    lists_models: bool = False

    @property
    def env(self) -> tuple[str, ...]:
        return tuple(v for v in (self.url_env, self.key_env) if v)

    def base(self) -> str:
        return _env(self.url_env).rstrip("/")

    def model_name(self, name: str) -> str:
        return _env(self.model_env) if name in ("", "default") else name


def load_gateways(path: str | Path = DEFAULT_GATEWAYS) -> dict[str, Gateway]:
    path = Path(path)
    return _load(str(path.resolve()), path.stat().st_mtime_ns) if path.is_file() else {}


@functools.lru_cache(maxsize=4)
def _load(path: str, _mtime: int) -> dict[str, Gateway]:
    from agents.runtime import DefinitionError

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    gateways = {}
    for name, entry in (raw.get("gateways") or {}).items():
        entry = dict(entry or {})
        if unknown := set(entry) - FIELDS:
            raise DefinitionError(f"models.yaml: {name}: unknown fields {sorted(unknown)}")
        if not entry.get("url_env"):
            raise DefinitionError(f"models.yaml: {name}: url_env is required")
        if name in ("openai", "anthropic", "ollama", "test"):
            raise DefinitionError(f"models.yaml: {name} is a built-in provider")
        gateways[name] = Gateway(name, entry.get("label") or name, entry["url_env"], entry.get("key_env"), entry.get("model_env"),
                                 bool(entry.get("price_by_model_name")), entry.get("temperature", 0), bool(entry.get("lists_models")))
    return gateways


_listed: dict[tuple[str, str], tuple[float, list[str], str]] = {}


def _list_models(gateway: Gateway) -> tuple[list[str], str]:
    """The names this gateway's key may call and what went wrong asking, if anything. Asked at most once a minute; when
    asking fails the last names it gave stay on offer, since the free check before a run still asks again."""
    key, now = _env(gateway.key_env), time.monotonic()
    cached = _listed.get((gateway.base(), key))
    if cached and now - cached[0] < LIST_SECONDS:
        return cached[1], cached[2]
    names, problem = cached[1] if cached else [], ""
    try:
        r = httpx.get(f"{gateway.base()}/models", headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=5)
        if r.status_code == 200:
            body = r.json()
            data = body.get("data") if isinstance(body, dict) else None
            names = sorted({m["id"] for m in data or [] if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]})
        else:
            problem = f"HTTP {r.status_code} listing its models"
    except (httpx.HTTPError, ValueError) as e:
        problem = f"unreachable: {type(e).__name__}"
    _listed[(gateway.base(), key)] = (now, names, problem)
    return names, problem


def listed_models() -> tuple[list[str], dict[str, str]]:
    """The models the platform offers, as ``<gateway>:<name>``, and per gateway what went wrong asking. A gateway whose
    .env variables are not set is not asked."""
    models, problems = [], {}
    if _env(ANTHROPIC_KEY):
        models += [f"anthropic:{name}" for name in CLAUDE_MODELS]
    for gateway in load_gateways().values():
        if gateway.lists_models and not any(not _env(v) for v in gateway.env):
            names, problem = _list_models(gateway)
            models += [f"{gateway.name}:{n}" for n in names]
            if problem:
                problems[gateway.name] = problem
    return models, problems


def missing_env(model: str) -> list[str]:
    """The .env variables a model needs that are not set."""
    provider, _, name = resolve_model(model).partition(":")
    if provider == "test":
        return []
    if provider == "openai":
        needed = ["OPENAI_API_KEY"]
    elif provider == "anthropic":
        needed = [ANTHROPIC_KEY]
    elif provider == "ollama":
        needed = ["OLLAMA_BASE_URL"]
    elif gateway := load_gateways().get(provider):
        needed = [*gateway.env, *([gateway.model_env] if name in ("", "default") and gateway.model_env else [])]
    else:
        return [f"(no provider {provider!r}: openai, anthropic, ollama, test or a gateway in models.yaml)"]
    return [v for v in needed if not _env(v)]


HEADERS = ("X-Run-Id", "X-Agent", "X-Agent-Version", "X-User", "traceparent")


def correlation_headers(run_id: str, agent: str, version: str = "", user: str = "", trace_id: str = "", span_id: str = "") -> dict[str, str]:
    """The headers every request of a run carries, for the gateway to tell the run's requests apart from the rest.
    ``trace_id``: 32 hex digits (the run's trace, for traceparent) and ``span_id``: 16, the run's own span, which the
    gateway's spans then hang under; made here when not given. Values are ids and names only: never a request, a
    file or a key."""
    trace, span = (trace_id or secrets.token_hex(16)).lower(), (span_id or secrets.token_hex(8)).lower()
    if not re.fullmatch(r"[0-9a-f]{32}", trace) or trace == "0" * 32:
        raise ValueError("a trace id is 32 hex digits")
    if not re.fullmatch(r"[0-9a-f]{16}", span) or span == "0" * 16:
        raise ValueError("a span id is 16 hex digits")
    clean = lambda v: re.sub(r"[^\x20-\x7e]", "?", str(v))[:200]
    headers = {"X-Run-Id": clean(run_id), "X-Agent": clean(agent), "X-Agent-Version": clean(version), "X-User": clean(user),
               "traceparent": f"00-{trace}-{span}-01"}
    return {k: v for k, v in headers.items() if v}


def build_model(model: str, headers: dict[str, str] | None = None):
    """The pydantic-ai model for ``provider:name`` (keys from .env). ``headers``: sent with every request of the run
    (``correlation_headers``); OpenAI-compatible endpoints only, which is every provider but the offline test one."""
    model = resolve_model(model)
    provider, _, name = model.partition(":")
    if provider == "ollama":
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.ollama import OllamaProvider

        base = _env("OLLAMA_BASE_URL").rstrip("/") + "/v1"
        return OpenAIChatModel(name, provider=OllamaProvider(base_url=base) if not headers
                               else OllamaProvider(openai_client=_client(base, "ollama", headers)))
    if gateway := load_gateways().get(provider):
        from pydantic_ai.models.openai import OpenAIChatModel

        model_name = gateway.model_name(name)
        priced_as = price_provider(model_name) if gateway.price_by_model_name else None
        key = _env(gateway.key_env) or "none"
        provider_ = (_GatewayProvider(base_url=gateway.base(), api_key=key, priced_as=priced_as) if not headers
                     else _GatewayProvider(openai_client=_client(gateway.base(), key, headers), priced_as=priced_as))
        return OpenAIChatModel(model_name, provider=provider_)
    if provider == "anthropic":
        from anthropic import AsyncAnthropic
        from pydantic_ai.models.anthropic import AnthropicModel
        from pydantic_ai.providers.anthropic import AnthropicProvider

        client = AsyncAnthropic(api_key=_env(ANTHROPIC_KEY) or None, default_headers=dict(headers or {}))
        return AnthropicModel(name, provider=AnthropicProvider(anthropic_client=client))
    if provider == "openai" and headers and _env("OPENAI_API_KEY"):
        from pydantic_ai.models.openai import OpenAIChatModel

        return OpenAIChatModel(name, provider=OpenAIProvider(openai_client=_client(OPENAI_API, _env("OPENAI_API_KEY"), headers)))
    return model


def _client(base_url: str, api_key: str, headers: dict[str, str]):
    """An OpenAI client for an OpenAI-compatible endpoint that sends ``headers`` with every request."""
    from openai import AsyncOpenAI

    return AsyncOpenAI(base_url=base_url, api_key=api_key, default_headers=dict(headers))


class _GatewayProvider(OpenAIProvider):
    """An OpenAI-compatible endpoint whose responses are priced as ``priced_as`` (a provider in the price list)."""

    def __init__(self, *, priced_as: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self._priced_as = priced_as

    @property
    def name(self) -> str:
        return self._priced_as or "openai"


def price_provider(model_name: str) -> str | None:
    """The provider in the price list that sells a model of this name, or None if none does."""
    try:
        from genai_prices import Usage, calc_price

        return calc_price(Usage(input_tokens=1, output_tokens=1), model_name).provider.id
    except Exception:
        return None


def price_per_million(model: str) -> tuple[float, float] | None:
    """Dollars per million input and per million output tokens, as runs on this model are priced; None if unknown."""
    provider, _, name = resolve_model(model).partition(":")
    gateway = load_gateways().get(provider)
    try:
        from genai_prices import Usage, calc_price

        if gateway:
            if not gateway.price_by_model_name:
                return None
            name, provider = gateway.model_name(name), price_provider(gateway.model_name(name))
            if provider is None:
                return None
        one = lambda i, o: float(calc_price(Usage(input_tokens=i, output_tokens=o), name, provider_id=provider).total_price)
        return one(1_000_000, 0), one(0, 1_000_000)
    except Exception:
        return None


def model_settings(model: str) -> dict:
    """Settings every run on this model gets: temperature 0 (the same answer for the same input), unless the model
    refuses the setting."""
    provider = resolve_model(model).partition(":")[0]
    if provider == "anthropic":
        return {}
    gateway = load_gateways().get(provider)
    temperature = gateway.temperature if gateway else 0
    return {} if temperature is None else {"temperature": temperature}


def gateway_keys() -> list[str]:
    """Every gateway's key, for redaction."""
    return [v for v in (_env(g.key_env) for g in load_gateways().values()) if v]


def check_model(report, model: str) -> None:
    """The free check: the key works and the model is there. Lists models; calls none."""
    provider, _, name = resolve_model(model).partition(":")
    gateway = load_gateways().get(provider)
    label = gateway.label if gateway else provider.capitalize()
    if provider == "test":
        report.line(True, label, "the offline model: made-up answers, nothing to check")
        return
    try:
        if provider == "openai":
            r = httpx.get(f"{OPENAI_API}/models/{name}", headers={"Authorization": f"Bearer {_env('OPENAI_API_KEY')}"}, timeout=15)
            if r.status_code == 200:
                report.line(True, label, f"key valid, model {name} available (no tokens used)")
            else:
                err = r.json().get("error", {}) if "json" in r.headers.get("content-type", "") else {}
                report.line(False, label, f"HTTP {r.status_code} {err.get('code', '')}: {err.get('message', r.text[:120])}")
        elif provider == "anthropic":
            import anthropic

            try:
                found = anthropic.Anthropic(api_key=_env(ANTHROPIC_KEY) or None, max_retries=0, timeout=15).models.retrieve(name)
                report.line(True, label, f"key valid, model {found.id} available (no tokens used)")
            except anthropic.APIStatusError as e:
                report.line(False, label, f"HTTP {e.status_code}: {e.message[:160]}")
            except anthropic.AnthropicError as e:
                report.line(False, label, f"unreachable or no key: {type(e).__name__}")
        elif provider == "ollama":
            base = _env("OLLAMA_BASE_URL").rstrip("/")
            names = [m["name"] for m in httpx.get(f"{base}/api/tags", timeout=10).json().get("models", [])]
            present = any(n == name or n.split(":")[0] == name for n in names)
            report.line(present, label, f"reachable, model {name} {'present' if present else 'NOT installed'}")
        elif gateway:
            key = _env(gateway.key_env)
            r = httpx.get(f"{gateway.base()}/models", headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=15)
            if r.status_code != 200:
                report.line(False, label, f"HTTP {r.status_code} listing its models")
                return
            ids = [m.get("id") for m in r.json().get("data", []) if isinstance(m, dict)]
            wanted = gateway.model_name(name)
            price = price_per_million(model)
            priced = (f"priced at ${price[0]:g} / ${price[1]:g} per million input / output tokens" if price
                      else "no price known: its cost cap can't be enforced")
            report.line(wanted in ids, label, f"key valid, {len(ids)} models listed, "
                        + (f"the {'default ' if name in ('', 'default') else ''}model is there, {priced} (no tokens used)" if wanted in ids
                           else f"the {'default ' if name in ('', 'default') else ''}model is NOT listed"))
        else:
            report.line(False, label, f"no provider {provider!r}")
    except (httpx.HTTPError, ValueError) as e:
        report.line(False, label, f"unreachable: {type(e).__name__}")

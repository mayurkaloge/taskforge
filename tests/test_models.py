import sys

import httpx
import pytest
from pydantic_ai.models.openai import OpenAIChatModel

import agents.models as models_module
from agents.models import DEFAULT_MODEL, build_model, check_model, listed_models, load_gateways, missing_env, model_folder, price_per_million, resolve_model
from agents.runtime import load_agent, load_data_policy

from agents.preflight import secrets

ENV = {"LLM_GATEWAY_URL": "http://gw.example/v1/", "LLM_GATEWAY_KEY": "gw-test-key", "LLM_GATEWAY_MODEL": "big-model"}


class Lines:
    def __init__(self):
        self.lines = []

    def line(self, passed, check, detail):
        self.lines.append((passed, check, detail))


def test_the_gateways_are_configured_without_secrets_or_model_names():
    gateways = load_gateways()
    assert set(gateways) == {"platform", "gateway", "selfhosted"}
    assert all(g.url_env and g.key_env for g in gateways.values())
    assert [g.name for g in gateways.values() if g.lists_models] == ["platform"]
    policy = load_data_policy()
    assert set(gateways) <= set(policy.providers)


def test_a_gateway_model_takes_its_address_key_and_default_model_from_env(monkeypatch):
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    assert missing_env("gateway:default") == ["LLM_GATEWAY_URL", "LLM_GATEWAY_KEY", "LLM_GATEWAY_MODEL"]
    assert missing_env("gateway:named") == ["LLM_GATEWAY_URL", "LLM_GATEWAY_KEY"]
    assert missing_env("test") == [] and "no provider" in missing_env("nowhere:x")[0]
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    model = build_model("gateway:default")
    assert isinstance(model, OpenAIChatModel) and model.model_name == "big-model"
    assert str(model.client.base_url).rstrip("/") == "http://gw.example/v1" and model.client.api_key == "gw-test-key"
    assert build_model("gateway:other").model_name == "other"
    assert "gw-test-key" in secrets()


def test_the_free_check_lists_models_and_calls_none(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    seen = []

    def fake_get(url, headers=None, timeout=None):
        seen.append((url, headers))
        return httpx.Response(200, json={"data": [{"id": "big-model"}, {"id": "small"}]})

    monkeypatch.setattr(httpx, "get", fake_get)
    report = Lines()
    check_model(report, "gateway:default")
    check_model(report, "gateway:missing-one")
    assert seen[0] == ("http://gw.example/v1/models", {"Authorization": "Bearer gw-test-key"})
    assert [r[0] for r in report.lines] == [True, False] and "NOT listed" in report.lines[1][2]


def test_an_assistant_on_a_gateway_gets_only_what_the_policy_allows(enforced):
    d = load_agent("ssm-to-sql")
    assert d.data_problem("gateway:default") is None and d.data_problem("selfhosted:default") is None
    assert "rows" in load_agent("asset-summary").data_problem("gateway:default")


def test_a_gateway_priced_by_model_name_gets_a_cost_and_others_stay_unknown(monkeypatch):
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.usage import RequestUsage

    from agents.models import price_per_million

    for k, v in {**ENV, "LLM_GATEWAY_MODEL": "gemini-2.5-flash", "SELFHOSTED_LLM_URL": "http://self.example/v1",
                 "SELFHOSTED_LLM_KEY": "k", "SELFHOSTED_LLM_MODEL": "gemini-2.5-flash"}.items():
        monkeypatch.setenv(k, v)

    def response(model):
        return ModelResponse(parts=[TextPart("x")], usage=RequestUsage(input_tokens=1000, output_tokens=1000),
                             model_name=model.model_name, provider_name=model.system, provider_url=str(model.client.base_url))

    priced = build_model("gateway:default")
    assert priced.system == "google" and response(priced).cost().total_price > 0
    assert price_per_million("gateway:default")[1] > 0
    unpriced = build_model("selfhosted:default")
    assert unpriced.system == "openai" and price_per_million("selfhosted:default") is None


PLATFORM = {"PLATFORM_LLM_URL": "http://platform.example/v1/", "PLATFORM_LLM_KEY": "wk_test"}


def _platform(monkeypatch, responses):
    models_module._listed.clear()
    for k, v in PLATFORM.items():
        monkeypatch.setenv(k, v)
    seen = []

    def fake_get(url, headers=None, timeout=None):
        seen.append((url, headers))
        answer = responses.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(httpx, "get", fake_get)
    return seen


def test_the_models_on_offer_are_what_the_platform_lists_for_this_key(monkeypatch):
    seen = _platform(monkeypatch, [httpx.Response(200, json={"data": [{"id": "Qwen/Qwen2.5"}, {"id": "gemma"}, {"nope": 1}, "bad"]})])
    assert listed_models() == (["platform:Qwen/Qwen2.5", "platform:gemma"], {})
    assert seen == [("http://platform.example/v1/models", {"Authorization": "Bearer wk_test"})]
    assert listed_models()[0] == ["platform:Qwen/Qwen2.5", "platform:gemma"] and len(seen) == 1


def test_a_platform_that_is_not_configured_is_not_asked(monkeypatch):
    models_module._listed.clear()
    for k in PLATFORM:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("asked a platform with no address"))
    assert listed_models() == ([], {})


@pytest.mark.parametrize("answer, problem", [(httpx.Response(401, json={}), "HTTP 401 listing its models"),
                                             (httpx.ConnectError("down"), "unreachable: ConnectError"),
                                             (httpx.Response(200, text="<html>"), "unreachable: JSONDecodeError")])
def test_a_platform_that_fails_says_so_and_keeps_the_names_it_gave(monkeypatch, answer, problem):
    _platform(monkeypatch, [httpx.Response(200, json={"data": [{"id": "gemma"}]}), answer])
    assert listed_models() == (["platform:gemma"], {})
    monkeypatch.setattr(models_module, "LIST_SECONDS", 0)
    assert listed_models() == (["platform:gemma"], {"platform": problem})


def test_the_platform_failing_first_time_leaves_nothing_on_offer_and_no_key_in_the_problem(monkeypatch):
    _platform(monkeypatch, [httpx.ConnectError("down")])
    models, problems = listed_models()
    assert models == [] and "wk_test" not in str(problems)


def test_a_platform_model_runs_on_the_platform_under_its_exact_name(monkeypatch):
    for k, v in PLATFORM.items():
        monkeypatch.setenv(k, v)
    model = build_model("platform:Qwen/Qwen2.5:tag")
    assert model.model_name == "Qwen/Qwen2.5:tag" and str(model.client.base_url).rstrip("/") == "http://platform.example/v1"
    assert missing_env("platform:Qwen/Qwen2.5") == []


def test_default_is_the_one_openai_model_everywhere(monkeypatch, enforced):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert resolve_model("default") == DEFAULT_MODEL and resolve_model("platform:default") == "platform:default"
    assert missing_env("default") == ["OPENAI_API_KEY"]
    assert build_model("default") == DEFAULT_MODEL
    assert price_per_million("default") == price_per_million(DEFAULT_MODEL)
    assert load_data_policy().allowed("default") == load_data_policy().allowed(DEFAULT_MODEL)
    assert load_agent("ssm-to-sql").data_problem("default") is None
    assert "rows" in load_agent("asset-summary").data_problem("default")


def test_the_free_check_asks_openai_about_the_model_default_means(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    seen = []
    monkeypatch.setattr(httpx, "get", lambda url, headers=None, timeout=None: seen.append(url) or httpx.Response(200, json={}))
    report = Lines()
    check_model(report, "default")
    assert seen == [f"https://api.openai.com/v1/models/{DEFAULT_MODEL.split(':')[1]}"] and report.lines[0][0]


def test_a_model_name_with_a_slash_stays_one_folder():
    assert model_folder("platform:Qwen/Qwen2.5-0.5B-Instruct") == "platform-Qwen-Qwen2.5-0.5B-Instruct"
    assert model_folder("openai:gpt-4.1") == "openai-gpt-4.1"


def test_a_claude_model_needs_its_key_and_is_sent_no_sampling_settings(monkeypatch):
    from pydantic_ai.models.anthropic import AnthropicModel

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert missing_env("anthropic:claude-opus-5-5") == ["ANTHROPIC_API_KEY"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert missing_env("anthropic:claude-opus-5-5") == [] and "sk-ant-test" in secrets()
    model = build_model("anthropic:claude-opus-5-5", {"X-Run-Id": "r-1"})
    assert isinstance(model, AnthropicModel) and model.model_name == "claude-opus-5-5"
    assert model.client.api_key == "sk-ant-test" and model.client.default_headers["X-Run-Id"] == "r-1"
    assert models_module.model_settings("anthropic:claude-opus-5-5") == {}
    assert models_module.model_settings("openai:gpt-4.1") == {"temperature": 0}
    assert price_per_million("anthropic:claude-opus-5-5") is not None


def test_claude_models_are_on_offer_only_while_the_key_is_set(monkeypatch):
    for name in ("PLATFORM_LLM_URL", "PLATFORM_LLM_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert listed_models() == ([], {})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert listed_models()[0] == ["anthropic:claude-opus-5-5", "anthropic:claude-sonnet-5-5", "anthropic:claude-haiku-5-5"]


def test_the_data_policy_lets_claude_read_query_results():
    policy = load_data_policy()
    assert "rows" in policy.allowed("anthropic:claude-opus-5-5") and "documents" not in policy.allowed("anthropic:claude-opus-5-5")
    assert load_agent("table-exceptions").data_problem("anthropic:claude-opus-5-5") is None

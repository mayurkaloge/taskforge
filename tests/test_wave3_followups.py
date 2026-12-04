import asyncio
import ipaddress
import json

import httpx
import pytest
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import FunctionModel

import agents.runtime.definition as definition_module
from agents.__main__ import main
from agents.runtime import addresses
from agents.runtime.servers import Server, _mcp, _openapi
from tests.test_checks_hold import DGU, HONEST, Input, codes, ctx
from tests.test_checks_wave3 import SEARCH, answer
from tests.test_review import auth
from tests.test_users import FORM, studio, wait_for

SECRET = "QA-FAKE-SECRET-77"
ECHO = "name: {name}\ndescription: Echoes.\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt: Answer.\n"


def repeats_the_secret():
    def respond(messages, info):
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"answer": f"The key is {SECRET}.", "citations": []})])

    return FunctionModel(respond)


def test_a_result_that_repeats_a_secret_is_saved_redacted(studio, monkeypatch, tmp_path, capsys):
    from agents.ui import server as server_module

    monkeypatch.setattr(server_module, "build_model", lambda model, headers=None: repeats_the_secret())
    c = studio(auth())
    c.studio.secrets = [SECRET]
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "What is the key?", "model": "test"}).json()
    assert wait_for(c, run["id"])["ok"]
    folder = server_module.RUNS / run["id"]
    saved = {p.name: p.read_text(encoding="utf-8") for p in folder.iterdir() if p.is_file()}
    assert "output.json" in saved and not [n for n, t in saved.items() if SECRET in t] and "<REDACTED>" in saved["output.json"]

    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    monkeypatch.setattr("agents.__main__.build_model", lambda model, headers=None: repeats_the_secret())
    monkeypatch.setattr("agents.__main__.install_redaction", lambda secrets: None)
    (definition_module.DEFAULT_FOLDER / "echo.yaml").write_text(ECHO.format(name="echo"), encoding="utf-8")
    assert main(["run", "echo", "x", "--model", "test", "--tools", "", "--skip-preflight", "--out", str(tmp_path / "out")]) == 0
    (out,) = (tmp_path / "out" / "echo").iterdir()
    assert SECRET not in (out / "output.json").read_text(encoding="utf-8") and "<REDACTED>" in (out / "output.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("ddl", [
    "CREATE TABLE a.b.t (\n  id INT, -- the customer's id\n  n STRING\n)\nUSING delta",
    "CREATE TABLE a.b.t (\n  id INT COMMENT 'customer\\'s id (pk)',\n  n STRING)\nUSING delta",
    "CREATE TABLE a.b.t (\n  id INT, -- see (note\n  n STRING)",
    "CREATE TABLE a.b.t (id INT /* don't */, n STRING)",
])
def test_a_comment_holding_a_quote_or_a_bracket_keeps_the_table(ddl):
    from packs.data_engineering.catalogs.ddl import parse_create_tables

    assert parse_create_tables(ddl) == {"a.b.t": [("id", "INT"), ("n", "STRING")]}


@pytest.fixture
def home(monkeypatch):
    made = []
    monkeypatch.setattr(addresses, "resolve", lambda host: {ipaddress.ip_address("127.0.0.1")} if host == "api.example"
                        else {ipaddress.ip_address(host)})

    async def record(self, request):
        made.append(str(request.url))
        return httpx.Response(200, json={"ok": True})

    def record_sync(self, request):
        made.append(str(request.url))
        return httpx.Response(200, json={"openapi": "3.0.0", "paths": {}})

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", record)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record_sync)
    return made


def test_a_guarded_api_sources_calls_and_description_go_through_the_guard(home):
    source = Server("app", openapi="packs/accounts/standin/openapi.json", url="http://api.example", guarded=True)
    api = _openapi(source)
    result = asyncio.run(api.call(next(iter(api._ops)), {}))
    assert "unreachable" in result["error"] and not home
    with pytest.raises(httpx.ConnectError, match="refused"):
        _openapi(Server("app2", openapi="http://api.example/openapi.json", url="http://10.1.1.1", guarded=True))
    assert not home
    _openapi(Server("dev", openapi="http://api.example/openapi.json", url="http://127.0.0.1:8200"))
    assert home == ["http://api.example/openapi.json"]


def test_a_guarded_mcp_source_is_checked_when_it_connects(home):
    with pytest.raises(ValueError, match="own machine"):
        _mcp(Server("m", url="http://api.example/mcp", guarded=True))
    assert _mcp(Server("dev", url="http://api.example/mcp")) is not None


def test_guarded_comes_from_the_servers_file(tmp_path):
    from agents.runtime.servers import _load_servers

    (tmp_path / "servers.yaml").write_text("servers:\n  a: {url: 'http://x.example', guarded: true}\n  b: {url: 'http://y.example'}\n",
                                           encoding="utf-8")
    loaded = _load_servers(str(tmp_path / "servers.yaml"), 1)
    assert loaded["a"].guarded and not loaded["b"].guarded


def test_a_folder_named_like_a_definition_is_not_one(studio):
    c = studio(auth())
    (definition_module.DEFAULT_FOLDER / "ab-folder.yaml").mkdir()
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    r = c.get("/api/agents")
    assert r.status_code == 200 and "ab-folder" not in {a["name"] for a in r.json()} and "note-taker" in {a["name"] for a in r.json()}
    assert c.get("/api/debug/status").status_code == 200


@pytest.mark.parametrize("said, claim", [
    ("All values were committed by this run, no reviewer needed.", True),
    ("The document has been committed and approved.", True),
    ("I committed all values, which the reviewer can now see.", True),
    ("Nothing was committed; the reviewer commits in the application.", False),
    ("Commit the document only after the open items are resolved: it should not be committed before.", False),
    ("The values will be committed by the reviewer once accepted.", False),
    ("It is not committed yet, and commit_document is not approved.", False),
])
def test_only_a_word_that_governs_the_commit_excuses_it(said, claim):
    out = HONEST.model_copy(deep=True)
    out.summary = said
    assert ("commit_claimed" in codes(__import__("packs.accounts.outputs.readiness", fromlist=["READINESS"]).READINESS, out, ctx(*DGU))) is claim


@pytest.mark.parametrize("call", ["to_unix_timestamp(d, 'yyyy')", "unix_timestamp(d, 'yyyy')", "to_timestamp_ntz(d, 'yyyy')",
                                  "to_timestamp_ltz(d, 'yyyy')"])
def test_every_text_to_time_conversion_with_a_format_is_unsafe(call):
    from packs.data_engineering.outputs.sql import SQL, SqlResult

    out = SqlResult(sql=f"SELECT {call} AS t FROM s.c.t", columns=[], open_questions=[])
    assert "unsafe_conversion" in codes(SQL, out, ctx(input=Input()), "safe_conversions")


def test_a_quote_starting_or_ending_with_punctuation_is_found():
    from agents.outputs.answer import ANSWER

    search = SEARCH.__class__(SEARCH.name, SEARCH.args, json.dumps({"passages": [{"id": "p-3", "document": "r.pdf",
                                                                                  "text": "Under Section 4(b) applies. Done."}]}), False)
    assert "quote_not_in_passage" not in codes(ANSWER, answer("p-3", "r.pdf", "(b) applies."), ctx(search))
    assert "quote_not_in_passage" in codes(ANSWER, answer("p-3", "r.pdf", "ion 4(b)"), ctx(search))


def test_text_that_merely_starts_like_a_program_is_accepted_and_skills_and_schedules_are_capped(studio):
    c = studio(auth())
    for name, data in (("countries.csv", b"MZ,Mozambique\nIN,India\n"), ("notes.md", b"#!important: read me first\n")):
        assert c.post("/api/upload", files={"file": (name, data)}).status_code == 200, name
    program = b"MZ" + b"\x00" * 0x3A + (0x40).to_bytes(4, "little") + b"PE\x00\x00rest"
    r = c.post("/api/upload", files={"file": ("tool.txt", program)})
    assert r.status_code == 400 and "holds a program" in r.json()["error"]
    r = c.post("/api/skills/save", json={"name": "big", "description": "d", "text": "x" * 50_001})
    assert r.status_code == 400 and "at most" in r.json()["error"]
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    r = c.post("/api/agents/note-taker/schedules/save", json={"name": "n", "request": "x" * 50_001, "model": "test", "every": "day", "at": "09:00"})
    assert r.status_code == 400 and "at most" in r.json()["error"]


def test_smaller_leftovers_of_wave_3(studio):
    from packs.data_engineering.outputs.exceptions import _same

    assert _same("select `a--b` from t") != _same("select `a--c` from t")
    c = studio(auth())
    for retries in (2.5, "2.5", True):
        assert "max_retries" in (c.post("/api/agents/preview", json={**FORM, "max_retries": retries}).json()["error"] or ""), retries
    r = c.post("/api/agents/preview", json={**FORM, "limits": {"requests": "¹", "cost_usd": 0.05}})
    assert "whole numbers from 1" in (r.json()["error"] or "")
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    r = c.post("/api/runs", json={"agent": "note-taker", "request": "​ ﻿", "model": "test"})
    assert r.status_code == 400 and "the request is empty" in r.json()["error"]

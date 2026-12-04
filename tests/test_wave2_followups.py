import asyncio
import ipaddress
import json
import sys

import httpx
import pytest

import agents.runtime.definition as definition_module
from agents.__main__ import main
from agents.runtime import addresses
from agents.runtime.servers import Server, check_server
from tests.test_review import auth
from tests.test_users import FORM, studio

ECHO = "name: {name}\ndescription: Echoes.\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt: Answer.\n"


def resolver(table):
    return lambda host: {ipaddress.ip_address(a) for a in table[host]}


@pytest.mark.parametrize("address", ["::ffff:127.0.0.1", "::ffff:169.254.169.254", "::ffff:0.0.0.0", "2002:7f00:1::1",
                                     "64:ff9b::7f00:1"])
def test_an_ipv6_form_of_a_forbidden_address_is_forbidden(address):
    with pytest.raises(ValueError, match="own machine"):
        addresses.check("http://hooks.example/x", resolver=resolver({"hooks.example": [address]}))
    with pytest.raises(ValueError, match="own machine"):
        addresses.check(f"http://[{address}]/x")
    assert addresses.check("http://hooks.example/", resolver=resolver({"hooks.example": ["::ffff:10.1.2.3"]}))


def test_a_guarded_source_is_checked_at_every_request_and_redirect():
    seen = []

    def app(request):
        seen.append((str(request.url), request.headers.get("host")))
        if request.url.path == "/spec":
            return httpx.Response(302, headers={"Location": "http://inner.example/secret"})
        return httpx.Response(200, json={"ok": True})

    names = {"api.example": ["203.0.113.9"], "inner.example": ["127.0.0.1"]}
    guard = addresses.GuardedSyncTransport(httpx.MockTransport(app), resolver=resolver(names))
    with httpx.Client(transport=guard, follow_redirects=True) as client:
        assert client.get("http://api.example/data").json() == {"ok": True}
        with pytest.raises(httpx.ConnectError, match="refused"):
            client.get("http://api.example/spec")
    assert seen == [("http://203.0.113.9/data", "api.example"), ("http://203.0.113.9/spec", "api.example")]

    names["api.example"] = ["127.0.0.1"]
    asynced = addresses.GuardedTransport(httpx.MockTransport(app), resolver=resolver(names))

    async def call():
        async with httpx.AsyncClient(transport=asynced) as client:
            await client.get("http://api.example/data")

    with pytest.raises(httpx.ConnectError, match="refused"):
        asyncio.run(call())


def test_a_source_added_on_the_tools_page_is_guarded(studio):
    c = studio(auth())
    r = c.post("/api/sources/look", json={"kind": "mcp-url", "name": "odd", "label": "Odd", "address": "http://10.9.8.7:1/mcp"})
    assert r.status_code == 200 and r.json()["entry"]["guarded"] is True


@pytest.fixture
def own(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    folder.mkdir()
    monkeypatch.setattr(definition_module, "DEFAULT_FOLDER", folder)
    monkeypatch.setattr("agents.__main__.install_redaction", lambda secrets: None)
    return folder


def test_a_fault_is_printed_redacted(own, monkeypatch, capsys):
    secret = "QA-FAKE-SECRET-12345"
    monkeypatch.setenv("OPENAI_API_KEY", secret)

    def boom():
        raise RuntimeError(f"failed at /data/{secret}/x")

    monkeypatch.setattr("agents.__main__.list_cases", boom)
    assert main(["eval"]) == 1
    err = capsys.readouterr().err
    assert "Traceback" in err and "<REDACTED>" in err and secret not in err


def test_results_that_cannot_be_written_are_refused_in_a_line(own, tmp_path, capsys):
    (own / "echo.yaml").write_text(ECHO.format(name="echo"), encoding="utf-8")
    (tmp_path / "afile").write_text("x", encoding="utf-8")
    base = ["--model", "test", "--tools", "", "--skip-preflight"]
    assert main(["run", "echo", "x", *base, "--out", str(tmp_path / "afile" / "out")]) == 2
    assert "Cannot write the results" in capsys.readouterr().out
    for _ in range(2):
        assert main(["run", "echo", "x", *base, "--out", str(tmp_path / "out")]) == 0
    assert len(list((tmp_path / "out" / "echo").iterdir())) == 2


def test_a_file_that_is_not_utf8_or_a_name_defined_twice_leaves_the_others_listed(studio, monkeypatch, capsys):
    monkeypatch.setattr("agents.__main__.install_redaction", lambda secrets: None)
    c = studio(auth())
    own = definition_module.DEFAULT_FOLDER
    (own / "aa-binary.yaml").write_bytes(b"\xff\xfe\x00bad")
    (own / "document-qa.yaml").write_text(ECHO.format(name="document-qa"), encoding="utf-8")
    (own / "zz-good.yaml").write_text(ECHO.format(name="zz-good"), encoding="utf-8")
    assert main(["list"]) == 1
    out = capsys.readouterr().out
    assert "not a UTF-8 text file" in out and "defined twice" in out and "zz-good" in out and "Traceback" not in out
    assert main(["run", "aa-binary", "x", "--skip-preflight"]) == 2 and "not a UTF-8" in capsys.readouterr().out
    by = {a["name"]: a for a in c.get("/api/agents").json()}
    assert "not a UTF-8" in by["aa-binary"]["error"] and "defined twice" in by["document-qa"]["error"] and by["zz-good"]["error"] is None


def test_two_files_whose_names_differ_only_in_case_are_refused(own, tmp_path, capsys):
    (own / "echo.yaml").write_text(ECHO.format(name="echo"), encoding="utf-8")
    for sub, name in (("a", "x.csv"), ("b", "X.csv")):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / name).write_text("a\n", encoding="utf-8")
    assert main(["run", "echo", "x", "--file", str(tmp_path / "a" / "x.csv"), "--file", str(tmp_path / "b" / "X.csv"),
                 "--model", "test", "--tools", "", "--skip-preflight", "--out", str(tmp_path / "out")]) == 2
    assert "Two files are named X.csv" in capsys.readouterr().out


def test_the_catalog_reads_each_table_to_its_balancing_bracket():
    from packs.data_engineering.catalogs.ddl import parse_create_tables

    assert parse_create_tables("CREATE TABLE a.b.t1 (X INT) COMMENT 'tbl one';\nCREATE TABLE a.b.t2 (Y INT);") == \
        {"a.b.t1": [("X", "INT")], "a.b.t2": [("Y", "INT")]}
    assert parse_create_tables("CREATE TABLE a.b.t1 (X INT) CREATE TABLE a.b.t2 (Y INT)") == {"a.b.t1": [("X", "INT")], "a.b.t2": [("Y", "INT")]}
    assert parse_create_tables("CREATE EXTERNAL TABLE a.b.e (Z STRING COMMENT 'a (b), c', W INT)") == {"a.b.e": [("Z", "STRING"), ("W", "INT")]}
    assert parse_create_tables("CREATE TABLE a.b.open (X INT") == {}


def test_the_check_of_an_api_source_asks_its_health_address():
    from agents.runtime.openapi import OpenApiToolset, load_spec

    spec = load_spec("packs/accounts/standin/openapi.json")
    server = Server("app", openapi="packs/accounts/standin/openapi.json", url="http://app", health="/healthz")

    def api(health_status):
        return OpenApiToolset(spec, "http://app", {}, transport=httpx.MockTransport(
            lambda r: httpx.Response(health_status if r.url.path == "/healthz" else 200)))

    down = asyncio.run(check_server(server, [], {}, client=api(503)))
    assert not down.ok and "HTTP 503 at /healthz" in down.detail
    assert asyncio.run(check_server(server, [], {}, client=api(200))).ok


def test_smaller_leftovers(studio, tmp_path):
    from agents.evals import parse_cases
    from agents.runtime.definition import DefinitionError
    from packs.data_engineering.outputs.exceptions import _same

    assert _same('select "a--b" from t') != _same('select "a--c" from t')
    with pytest.raises(DefinitionError, match="'none' is a bool"):
        parse_cases({"assistant": "a", "scorer": "packs.audit.evals:score_findings",
                     "cases": [{"name": "c", "request": "r", "expect": {"none": "yes"}}]}, tmp_path / "a.yaml")
    c = studio(auth())
    for value in (0, 2.7, True, "1e3", -1):
        r = c.post("/api/agents/preview", json={**FORM, "limits": {"requests": value, "cost_usd": 0.05}})
        assert "whole numbers from 1" in (r.json()["error"] or ""), value
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    r = c.post("/api/runs", json={"agent": "note-taker", "request": "   ", "model": "test"})
    assert r.status_code == 400 and "the request is empty" in r.json()["error"]
    assert json.loads(c.get("/api/agents").text)
    assert sys.version_info >= (3, 11)

import json
import shutil

import pytest

from agents.runtime.registry_edit import RegistryEditError, _approved_lines, approve, remove_source, snapshot, upsert_source
from agents.runtime.servers import DEFAULT_SERVERS, listed_fingerprint, load_pins

LISTED = [{"name": "getPayment", "description": "One payment.", "input_schema": {"type": "object"}, "read_only": True},
          {"name": "deletePayment", "description": "Delete a payment.", "input_schema": {"type": "object"}, "read_only": False}]


AUDIT = DEFAULT_SERVERS.parents[2] / "packs" / "audit"


@pytest.fixture
def config(tmp_path):
    for name in ("tool_pins.json", "data_policy.yaml"):
        shutil.copy(DEFAULT_SERVERS.parent / name, tmp_path / name)
    shutil.copy(AUDIT / "servers.yaml", tmp_path / "servers.yaml")
    tools = (AUDIT / "tools.yaml").read_text(encoding="utf-8")
    (tmp_path / "tools.yaml").write_text(tools + "\nsuggested:\n  answer: [read_text_file]\n", encoding="utf-8")
    return tmp_path


def paths(d):
    return dict(path=d / "tools.yaml", servers=d / "servers.yaml", pins=d / "tool_pins.json", snapshots=d / "snapshots")


def test_adding_approving_and_removing_a_source_leaves_only_its_own_lines(config):
    servers_before, tools_before = (config / "servers.yaml").read_bytes(), (config / "tools.yaml").read_bytes()
    servers_text = (config / "servers.yaml").read_text(encoding="utf-8")
    upsert_source("ledger", {"label": "Ledger API", "openapi": "https://ledger.example/openapi.json", "key_env": "LEDGER_KEY"},
                  path=config / "servers.yaml", tools=config / "tools.yaml")
    text = (config / "servers.yaml").read_text(encoding="utf-8")
    assert text.startswith(servers_text.rstrip("\n")) and "  ledger:\n    label: Ledger API\n" in text
    result = approve("ledger", "Ledger", {"getPayment": {"label": "One payment", "data": "rows"}}, LISTED, **paths(config))
    assert result == {"added": ["getPayment"], "updated": [], "removed": []}
    tools = (config / "tools.yaml").read_text(encoding="utf-8")
    assert "  - title: Ledger\n    server: ledger\n    tools:\n      getPayment: {label: One payment, data: [rows]}\n" in tools
    assert tools.index("title: Ledger") < tools.index("suggested:")
    assert load_pins(config / "tool_pins.json")["ledger"] == {"getPayment": listed_fingerprint(LISTED[0])}
    assert snapshot("ledger", config / "snapshots") == {"getPayment": {"description": "One payment.", "input_schema": {"type": "object"}, "read_only": True}}
    with pytest.raises(RegistryEditError, match="no server 'ledger'"):
        remove_source("ledger", path=config / "servers.yaml", tools=config / "tools.yaml", pins=config / "tool_pins.json")
    assert approve("ledger", "Ledger", {}, LISTED, **paths(config))["removed"] == ["getPayment"]
    remove_source("ledger", path=config / "servers.yaml", tools=config / "tools.yaml", pins=config / "tool_pins.json")
    assert (config / "servers.yaml").read_bytes() == servers_before and (config / "tools.yaml").read_bytes() == tools_before
    assert "ledger" not in load_pins(config / "tool_pins.json")


def test_re_approving_keeps_unchanged_lines_and_rewrites_only_what_changed(config):
    listed = json.loads(json.dumps([{"name": n, "description": n, "input_schema": {}} for n in
                                    ("list_allowed_directories", "list_directory", "directory_tree", "search_files", "get_file_info", "read_text_file")]))
    keep = {"list_directory": {"label": "List a folder", "data": "documents"}, "read_text_file": {"label": "Read it", "data": "documents"}}
    result = approve("files", "Files in a folder", keep, listed, **paths(config))
    assert result == {"added": [], "updated": ["read_text_file"], "removed": ["directory_tree", "get_file_info", "list_allowed_directories", "search_files"]}
    lines = (config / "tools.yaml").read_text(encoding="utf-8").splitlines(keepends=True)
    assert "      list_directory: List a folder\n" in lines
    assert "      read_text_file: {label: Read it, data: [documents]}\n" in lines
    assert sorted(_approved_lines(lines, "files")) == ["list_directory", "read_text_file"]


def test_a_tool_named_like_another_sources_is_approved_under_a_name_of_its_own(config):
    from agents.runtime.definition import _load_tools

    upsert_source("ledger", {"label": "Ledger API", "openapi": "https://ledger.example/openapi.json"},
                  path=config / "servers.yaml", tools=config / "tools.yaml")
    listed = [*LISTED, {"name": "read_text_file", "description": "Read a ledger note.", "input_schema": {"type": "object"}, "read_only": True}]
    chosen = {"getPayment": {"label": "One payment", "data": "rows"}, "read_text_file": {"label": "Ledger note", "data": "rows"}}
    assert approve("ledger", "Ledger", chosen, listed, **paths(config))["added"] == ["getPayment", "ledger_read_text_file"]
    tools = _load_tools(str(config / "tools.yaml"), (config / "tools.yaml").stat().st_mtime_ns).tools
    mine = tools["ledger_read_text_file"]
    assert (mine.server, mine.remote, mine.label) == ("ledger", "read_text_file", "Ledger note")
    assert tools["read_text_file"].server == "files"
    assert set(load_pins(config / "tool_pins.json")["ledger"]) == {"getPayment", "read_text_file"}
    before = (config / "tools.yaml").read_bytes()
    assert approve("ledger", "Ledger", chosen, listed, **paths(config)) == {"added": [], "updated": [], "removed": []}
    assert (config / "tools.yaml").read_bytes() == before
    assert approve("ledger", "Ledger", {"getPayment": chosen["getPayment"]}, listed, **paths(config))["removed"] == ["ledger_read_text_file"]


def test_what_would_not_load_is_refused_before_anything_is_written(config):
    before = {n: (config / n).read_bytes() for n in ("servers.yaml", "tools.yaml", "tool_pins.json")}
    with pytest.raises(RegistryEditError, match="NAME of a .env variable"):
        upsert_source("x", {"openapi": "s.json", "key_env": "sk-live-123"}, path=config / "servers.yaml", tools=config / "tools.yaml")
    with pytest.raises(RegistryEditError, match="exactly one of url, url_env, script, command"):
        upsert_source("x", {"url": "http://a", "command": "npx"}, path=config / "servers.yaml", tools=config / "tools.yaml")
    with pytest.raises(RegistryEditError, match="does not offer"):
        approve("files", "Files", {"format_disk": {"label": "F", "data": "public"}}, [], **paths(config))
    with pytest.raises(RegistryEditError, match="say what kind of data"):
        approve("files", "Files", {"read_text_file": {"label": "R"}}, [{"name": "read_text_file", "description": "", "input_schema": {}}], **paths(config))
    with pytest.raises(RegistryEditError, match="not kinds of data"):
        approve("files", "Files", {"read_text_file": {"label": "R", "data": "secrets"}}, [{"name": "read_text_file", "description": "", "input_schema": {}}], **paths(config))
    with pytest.raises(RegistryEditError, match="is not ledger's"):
        upsert_source("ledger", {"openapi": "s.json"}, path=config / "servers.yaml", tools=config / "tools.yaml")
        approve("ledger", "Files in a folder", {"getPayment": {"label": "P", "data": "rows"}}, LISTED, **paths(config))
    assert (config / "tools.yaml").read_bytes() == before["tools.yaml"] and (config / "tool_pins.json").read_bytes() == before["tool_pins.json"]


def test_the_tools_page_looks_at_a_new_api_and_refuses_secrets_in_its_form(tmp_path, monkeypatch):
    from starlette.testclient import TestClient

    from agents.ui import server as server_module
    from agents.ui.server import Studio, create_app
    from tests.test_sources import SPEC

    monkeypatch.setattr(Studio, "API_SPECS", tmp_path)
    monkeypatch.setattr(server_module, "RUNS", tmp_path / "runs")
    (tmp_path.parent / "elsewhere.json").write_text(json.dumps(SPEC), encoding="utf-8")
    spec = tmp_path / "ledger.json"
    spec.write_text(json.dumps(SPEC), encoding="utf-8")
    form = {"kind": "openapi", "name": "ledger", "label": "Ledger", "openapi": str(spec), "address": "http://ledger.test/api/v1"}
    with TestClient(create_app(Studio("ddl:", skip_preflight=True, db=f"sqlite:///{(tmp_path / 'studio.db').as_posix()}"))) as c:
        look = c.post("/api/sources/look", json=form).json()
        assert look["ok"] and not look["saved"] and look["kind"] == "openapi"
        by_name = {t["name"]: t for t in look["tools"]}
        assert by_name["getPayment"]["read_only"] and not by_name["deletePayment"]["read_only"]
        assert not any(t["approved"] for t in look["tools"])
        bad = c.post("/api/sources/look", json={**form, "address": "http://ledger.test/api?token=abc"})
        assert bad.status_code == 400 and "no query string" in bad.json()["error"]
        bad = c.post("/api/sources/save", json={**form, "key_env": "sk-live-abc"})
        assert bad.status_code == 400 and "NAME of a .env variable" in bad.json()["error"]
        bad = c.post("/api/sources/save", json={**form, "key_env": "OPENAI_API_KEY"})
        assert bad.status_code == 400 and "SOURCE_" in bad.json()["error"]
        bad = c.post("/api/sources/look", json={**form, "openapi": str(tmp_path.parent / "elsewhere.json")})
        assert bad.status_code == 400 and "elsewhere" not in bad.json()["error"]
        bad = c.post("/api/sources/look", json={"kind": "mcp-command", "name": "xy", "command": "npx", "args": "-y some-server@1.0.0"})
        assert bad.status_code == 403 and "built in" in bad.json()["error"]
        assert c.post("/api/sources/look", json={**form, "key_env": "SOURCE_LEDGER_KEY"}).status_code == 200
        for here in ("http://169.254.169.254/latest", "http://127.0.0.1:8765/api", "http://localhost/x"):
            bad = c.post("/api/sources/look", json={**form, "address": here})
            assert bad.status_code == 400 and "own machine" in bad.json()["error"], here
        from agents.runtime.servers import Server
        monkeypatch.setattr("agents.ui.server.load_servers", lambda: {"ledger": Server("ledger", label="Ledger", url="http://ledger.test/api/v1", openapi=str(spec))})
        approve = lambda tools: c.post("/api/sources/ledger/approve", json={"group": "Ledger", "tools": tools})
        bad = approve({"deletePayment": {"label": "Delete a payment", "data": "public"}})
        assert bad.status_code == 400 and "may change things" in bad.json()["error"]
        bad = approve({"getPayment": {"label": " ", "data": "public"}})
        assert bad.status_code == 400 and "label" in bad.json()["error"]

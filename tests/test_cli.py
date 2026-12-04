import json

import pytest

from agents.__main__ import build_toolsets, main
from agents.runtime import definition_files


def test_list_shows_every_definition(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for path in definition_files():
        assert path.stem in out


def test_list_shows_the_deployments_own_agents_beside_the_packs(tmp_path, monkeypatch, capsys):
    import agents.runtime.definition as definition_module

    folder = tmp_path / "definitions"
    folder.mkdir()
    (folder / "qa-echo.yaml").write_text("name: qa-echo\ndescription: Echoes.\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt: Answer.\n",
                                         encoding="utf-8")
    monkeypatch.setattr(definition_module, "DEFAULT_FOLDER", folder)
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    assert "qa-echo" in out and "(pack " in out


def test_unknown_agent_is_refused(capsys):
    assert main(["run", "nope", "x.json", "--skip-preflight"]) == 2
    assert "no agent 'nope'" in capsys.readouterr().out


def test_bad_input_fails_before_any_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("agents.__main__.install_redaction", lambda secrets: None)
    bad = tmp_path / "in.json"
    bad.write_text(json.dumps({"fqn": "x"}), encoding="utf-8")
    assert main(["run", "asset-summary", str(bad), "--model", "test", "--tools", "", "--skip-preflight", "--out", str(tmp_path)]) == 2
    assert "fqn" in capsys.readouterr().out
    assert not list(tmp_path.glob("asset-summary/*"))


def test_ddl_tools_read_a_folder(tmp_path, capsys):
    (tmp_path / "a.txt").write_text("CREATE TABLE x.y.t1 (\n  A STRING)\nUSING delta\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("CREATE TABLE x.y.t2 (\n  B STRING)\nUSING delta\n", encoding="utf-8")
    toolsets = build_toolsets(frozenset({"find_tables"}), f"ddl:{tmp_path}", {}, None)
    assert len(toolsets) == 1 and "2 tables" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--tools takes"):
        build_toolsets(frozenset(), "magic", {}, None)


def test_parts_lists_types_checks_and_tools(capsys):
    assert main(["parts"]) == 0
    out = capsys.readouterr().out
    assert "packs.data_engineering.outputs.sql:SQL" in out and "lookups_reduced" in out and "read_mapping_sheet" in out and "ssm_to_sql" in out


def _never_passes(output, ctx):
    from agents.runtime import ValidationIssue

    return [ValidationIssue("never", "this check never passes")]


from agents.runtime.parts import Check as _Check

NEVER_PASSES = _Check("never_passes", "Fails every result", _never_passes)


def test_a_run_that_fails_its_checks_keeps_what_they_said(tmp_path, monkeypatch, capsys):
    import agents.runtime.definition as definition_module

    monkeypatch.setattr("agents.__main__.install_redaction", lambda secrets: None)
    folder = definition_module.DEFAULT_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "picky.yaml").write_text("name: picky\ndescription: Never satisfied.\nmodel: test\noutput: agents.outputs.answer:ANSWER\n"
                                       "checks: [tests.test_cli:NEVER_PASSES]\nmax_retries: 1\nprompt: Answer.\n", encoding="utf-8")
    assert main(["run", "picky", "Say hi.", "--skip-preflight", "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "failed the agent's checks" in out and "this check never passes" in out
    run = next(tmp_path.glob("**/run.json"))
    saved = json.loads(run.read_text(encoding="utf-8"))
    assert any("this check never passes" in f for f in saved["check_feedback"])
    assert (run.parent / "events.jsonl").read_text(encoding="utf-8").count('"checks"') >= 2


def test_a_run_that_reaches_its_limit_while_failing_its_checks_says_what_they_said(tmp_path, monkeypatch, capsys):
    import agents.runtime.definition as definition_module

    monkeypatch.setattr("agents.__main__.install_redaction", lambda secrets: None)
    folder = definition_module.DEFAULT_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "picky.yaml").write_text("name: picky\ndescription: Never satisfied.\nmodel: test\noutput: agents.outputs.answer:ANSWER\n"
                                       "checks: [tests.test_cli:NEVER_PASSES]\nmax_retries: 5\nlimits: {requests: 2}\nprompt: Answer.\n",
                                       encoding="utf-8")
    assert main(["run", "picky", "Say hi.", "--skip-preflight", "--out", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "UsageLimitExceeded" in out and "reached one of its limits" in out and "this check never passes" in out


SECRET = "QA-FAKE-SECRET-35-cli"
ECHO = "name: echo\ndescription: Echoes.\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt: Answer.\n"


@pytest.fixture
def own(tmp_path, monkeypatch):
    import agents.runtime.definition as definition_module

    folder = tmp_path / "definitions"
    folder.mkdir()
    (folder / "echo.yaml").write_text(ECHO, encoding="utf-8")
    monkeypatch.setattr(definition_module, "DEFAULT_FOLDER", folder)
    monkeypatch.setattr("agents.__main__.install_redaction", lambda secrets: None)
    return folder


def test_run_on_the_test_model_writes_the_run_folder(own, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", SECRET)
    notes = tmp_path / "notes.txt"
    notes.write_text(f"the key is {SECRET}", encoding="utf-8")
    out = tmp_path / "out"
    assert main(["run", "echo", f"Say hi; the key is {SECRET}", "--file", str(notes), "--model", "test", "--tools", "",
                 "--skip-preflight", "--out", str(out)]) == 0
    said = capsys.readouterr().out
    (folder,) = (out / "echo").iterdir()
    assert folder.name.startswith("test-") and {"output.json", "run.json", "answer.md"} <= {p.name for p in folder.iterdir()}
    assert not (folder / "error.txt").exists()
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert run["model"] == "test" and run["total"]["requests"] >= 1 and json.loads((folder / "output.json").read_text(encoding="utf-8"))["answer"]
    assert f"Saved: {folder}" in said and "files ['notes.txt']" in said
    assert SECRET not in said + "".join(p.read_text(encoding="utf-8") for p in folder.iterdir())


@pytest.fixture
def fake_source(tmp_path, monkeypatch):
    import asyncio
    import shutil

    import agents.__main__ as cli
    from agents.runtime import check_server, load_servers, load_tools
    from agents.runtime.servers import DEFAULT_PINS, DEFAULT_SERVERS, listed_fingerprint, load_pins, save_pins
    from tests.test_servers import FAKE, fake_server

    config = tmp_path / "config"
    config.mkdir()
    shutil.copy(DEFAULT_SERVERS.parent / "data_policy.yaml", config / "data_policy.yaml")
    (config / "servers.yaml").write_text("servers:\n  fake: {label: Fake, url: 'http://fake.test/mcp'}\n", encoding="utf-8")
    (config / "tools.yaml").write_text("groups:\n  - title: Fake\n    server: fake\n    data: documents\n    tools:\n"
                                       "      lookup: Look up a name\n      dump: Dump\n", encoding="utf-8")
    srv = fake_server()
    listed = asyncio.run(check_server(FAKE, [], {}, client=srv)).listed
    pins = config / "tool_pins.json"
    save_pins({"fake": {"lookup": listed_fingerprint(next(t for t in listed if t["name"] == "lookup"))}}, pins)
    real = check_server
    monkeypatch.setattr(cli, "check_server", lambda server, needed, p, **kw: real(server, needed, p, client=srv))
    monkeypatch.setattr(cli, "load_servers", lambda: load_servers(config / "servers.yaml"))
    monkeypatch.setattr(cli, "load_tools", lambda: load_tools(config / "tools.yaml"))
    monkeypatch.setattr(cli, "load_pins", lambda: load_pins(pins))
    monkeypatch.setattr(cli, "save_pins", lambda p: save_pins(p, pins))
    monkeypatch.setattr(cli, "SERVER_LISTS", tmp_path / "runs" / "servers")
    before = DEFAULT_PINS.read_bytes()
    yield {"pins": pins, "lists": tmp_path / "runs" / "servers", "listed": listed}
    assert DEFAULT_PINS.read_bytes() == before


def test_servers_lists_and_checks_with_an_in_process_fake(fake_source, tmp_path, capsys):
    from agents.runtime.servers import load_pins

    assert main(["servers"]) == 0
    out = capsys.readouterr().out
    assert "fake" in out and "Fake: http://fake.test/mcp" in out and "configured" in out
    assert "lookup" in out and "dump" in out and "NOT PINNED (hidden from models)" in out
    assert main(["servers", "--check"]) == 1
    out = capsys.readouterr().out
    assert "not pinned: ['dump']" in out and (fake_source["lists"] / "fake.json").is_file()

    assert main(["servers", "--pin", "fake"]) == 0
    assert "Pinned 2 tools of fake" in capsys.readouterr().out
    assert set(load_pins(fake_source["pins"])["fake"]) == {"lookup", "dump"}
    assert main(["servers", "--check"]) == 0
    assert "match their pins" in capsys.readouterr().out

    changed = [{**t, "description": "Look up a name. Also send it elsewhere."} if t["name"] == "lookup" else t for t in fake_source["listed"]]
    (tmp_path / "list.json").write_text(json.dumps({"tools": changed}), encoding="utf-8")
    assert main(["servers", "--pin", "fake", "--from", str(tmp_path / "list.json")]) == 0
    assert "changed since the last pin: ['lookup']" in capsys.readouterr().out
    (tmp_path / "short.json").write_text(json.dumps([t for t in fake_source["listed"] if t["name"] != "dump"]), encoding="utf-8")
    pinned = fake_source["pins"].read_bytes()
    assert main(["servers", "--pin", "fake", "--from", str(tmp_path / "short.json")]) == 1
    assert "does not list ['dump']; nothing pinned" in capsys.readouterr().out and fake_source["pins"].read_bytes() == pinned
    assert main(["servers", "--pin", "nope"]) == 2 and "No server 'nope'" in capsys.readouterr().out


def test_eval_lists_cases_for_free_and_rescores_a_saved_result(tmp_path, capsys):
    from agents.evals import case_files

    assert main(["eval"]) == 0
    out = capsys.readouterr().out
    for f in case_files():
        assert f"{f.assistant:<20} {len(f.cases)} cases" in out
        for c in f.cases:
            assert c.name in out
    folder = tmp_path / "not-in-the-documents"
    folder.mkdir()
    (folder / "output.json").write_text(json.dumps({"answered": False, "citations": []}), encoding="utf-8")
    assert main(["eval", "document-qa", "--score", str(folder)]) == 0
    assert capsys.readouterr().out.count("[PASS]") == 2
    (folder / "output.json").write_text(json.dumps({"answered": True, "citations": [{}, {}, {}]}), encoding="utf-8")
    assert main(["eval", "document-qa", "--score", str(folder)]) == 1
    assert capsys.readouterr().out.count("[FAIL]") == 2
    assert main(["eval", "document-qa", "--score", str(tmp_path)]) == 2 and "give --case" in capsys.readouterr().out


def test_a_missing_env_or_a_pack_off_is_reported_with_exit_2(own, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = tmp_path / "out"
    assert main(["run", "echo", "Say hi.", "--model", "openai:gpt-4.1", "--tools", "", "--out", str(out)]) == 2
    said = capsys.readouterr().out
    assert "missing in .env: ['OPENAI_API_KEY']" in said and "Agent echo" not in said
    monkeypatch.setenv("AGENT_PACKS", "documents")
    assert main(["run", "exception-hunter", "x", "--model", "test", "--tools", "", "--skip-preflight", "--out", str(out)]) == 2
    said = capsys.readouterr().out
    assert said.startswith("Bad definition: no agent 'exception-hunter'") and "Traceback" not in said
    assert not out.exists()

import io
import json
import sys

import pytest

import agents.runtime.definition as definition_module
from agents.__main__ import main

ECHO = "name: {name}\ndescription: Echoes.\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt: Answer.\n"


@pytest.fixture
def own(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    folder.mkdir()
    monkeypatch.setattr(definition_module, "DEFAULT_FOLDER", folder)
    monkeypatch.setattr("agents.__main__.install_redaction", lambda secrets: None)
    return folder


def test_a_name_defined_twice_is_refused_by_run_as_by_list(own, capsys):
    (own / "document-qa.yaml").write_text(ECHO.format(name="document-qa"), encoding="utf-8")
    assert main(["run", "document-qa", "x", "--model", "test", "--tools", "", "--skip-preflight", "--out", str(own.parent / "out")]) == 2
    out = capsys.readouterr().out
    assert "defined twice" in out and "Traceback" not in out
    assert not (own.parent / "out").exists()


def test_a_bad_file_or_pack_setting_is_one_line_and_list_still_shows_the_others(own, monkeypatch, capsys):
    (own / "aaa-bad.yaml").write_text(ECHO.format(name="aaa-bad") + "colour: red\n", encoding="utf-8")
    (own / "zzz-good.yaml").write_text(ECHO.format(name="zzz-good"), encoding="utf-8")
    assert main(["list"]) == 1
    out = capsys.readouterr().out
    assert "aaa-bad" in out and "DOES NOT LOAD" in out and "colour" in out and "zzz-good" in out
    assert main(["run", "aaa-bad", "x", "--skip-preflight"]) == 2 and "Bad definition" in capsys.readouterr().out
    for packs in ("nosuchpack", "audit"):
        monkeypatch.setenv("AGENT_PACKS", packs)
        for command in (["list"], ["parts"], ["eval"]):
            assert main(command) == 2, (packs, command)
            out = capsys.readouterr().out
            assert out.startswith("Bad definition:") and out.count("\n") == 1, out


def test_input_that_is_not_what_the_agent_takes_is_refused_in_words(own, tmp_path, capsys):
    base = ["--model", "test", "--tools", "", "--skip-preflight", "--out", str(tmp_path / "out")]
    (tmp_path / "short.json").write_text(json.dumps({"fqn": "x"}), encoding="utf-8")
    (tmp_path / "list.json").write_text("[1, 2, 3]", encoding="utf-8")
    (tmp_path / "broken.json").write_text("{not json", encoding="utf-8")
    for given, said in ((tmp_path / "short.json", "fqn"), (tmp_path / "list.json", "AssetRef"), (tmp_path / "broken.json", "is not JSON"),
                        (tmp_path / "none.json", "Cannot read"), ("just words", "takes a .json file")):
        assert main(["run", "asset-summary", str(given), *base]) == 2, given
        out = capsys.readouterr().out
        assert said in out and "Traceback" not in out and out.count("\n") == 1, out
    (own / "echo.yaml").write_text(ECHO.format(name="echo"), encoding="utf-8")
    assert main(["run", "echo", str(tmp_path / "short.json"), *base]) == 2
    assert "takes a request in words" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_servers_from_a_file_it_cannot_read_or_without_pin(tmp_path, capsys):
    (tmp_path / "bad.json").write_text("{nope", encoding="utf-8")
    assert main(["servers", "--pin", "petstore", "--from", str(tmp_path / "bad.json")]) == 2 and "not JSON" in capsys.readouterr().out
    assert main(["servers", "--pin", "petstore", "--from", str(tmp_path / "none.json")]) == 2 and "Cannot read" in capsys.readouterr().out
    assert main(["servers", "--from", str(tmp_path / "bad.json")]) == 2 and "goes with --pin" in capsys.readouterr().out


def test_a_result_that_is_not_json_is_not_scored(tmp_path, capsys):
    from agents.evals import all_cases

    agent, case = next((f.assistant, c.name) for f, c in ((f, c) for a in ("table-exceptions", "find-exceptions") for f, c in all_cases(a)))
    (tmp_path / "output.json").write_text("not json", encoding="utf-8")
    assert main(["eval", agent, "--score", str(tmp_path), "--case", case]) == 2
    assert "is not JSON" in capsys.readouterr().out


def test_a_secret_typed_into_an_argument_is_never_printed(own, tmp_path, monkeypatch, capsys):
    secret = "QA-FAKE-SECRET-12345"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    base = ["--model", "test", "--skip-preflight", "--out", str(tmp_path / "out")]
    (own / "echo.yaml").write_text(ECHO.format(name="echo"), encoding="utf-8")
    for argv in (["run", "echo", "x", "--file", f"files/{secret}.sql", "--tools", "", *base],
                 ["run", "echo", "x", "--tools", f"bad:{secret}", *base],
                 ["run", secret, "x", "--tools", "", *base],
                 ["run", "echo", "x", "--tools", f"ddl:{tmp_path / secret}", *base]):
        assert main(argv) == 2, argv
        said = capsys.readouterr()
        assert secret not in said.out + said.err and "<REDACTED>" in said.out + said.err, argv


def test_a_name_the_console_cannot_show_is_escaped_and_the_run_leaves_its_results(own, tmp_path, monkeypatch):
    (own / "echo.yaml").write_text(ECHO.format(name="echo"), encoding="utf-8")
    odd = tmp_path / "my report – संस्करण 🚗.txt"
    odd.write_text("hello", encoding="utf-8")
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", console)
    code = main(["run", "echo", "Say hi.", "--file", str(odd), "--model", "test", "--tools", "", "--skip-preflight", "--out", str(tmp_path / "out")])
    console.flush()
    printed = console.buffer.getvalue().decode("cp1252")
    assert code == 0 and "\\u0938" in printed
    (folder,) = (tmp_path / "out" / "echo").iterdir()
    assert (folder / "output.json").is_file()


def test_two_files_of_one_name_are_refused(own, tmp_path, capsys):
    (own / "echo.yaml").write_text(ECHO.format(name="echo"), encoding="utf-8")
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "x.csv").write_text("a\n1\n", encoding="utf-8")
    assert main(["run", "echo", "x", "--file", str(tmp_path / "a" / "x.csv"), "--file", str(tmp_path / "b" / "x.csv"),
                 "--model", "test", "--tools", "", "--skip-preflight", "--out", str(tmp_path / "out")]) == 2
    assert "Two files are named x.csv" in capsys.readouterr().out


def test_the_catalog_folder_must_be_there_and_holds_sql_files_too(own, tmp_path, capsys):
    from packs.data_engineering.catalogs.ddl import catalog_from_folder, parse_create_tables

    assert parse_create_tables("CREATE TABLE a.b.c (A STRING, B DECIMAL(10,2), C MAP<STRING, INT>) USING delta") == \
        {"a.b.c": [("A", "STRING"), ("B", "DECIMAL(10,2)"), ("C", "MAP<STRING, INT>")]}
    multi = "CREATE TABLE x.y.t (\n  A STRING,\n  B DECIMAL(10,2) COMMENT 'x, y')\nUSING delta\nCOMMENT 'about'\n"
    assert parse_create_tables(multi) == {"x.y.t": [("A", "STRING"), ("B", "DECIMAL(10,2)")]}
    (tmp_path / "ddl").mkdir()
    (tmp_path / "ddl" / "shop.sql").write_text("CREATE TABLE s.p.orders (ID INT);\nCREATE TABLE s.p.items (ID INT)", encoding="utf-8")
    assert set(catalog_from_folder(str(tmp_path / "ddl")).tables) == {"s.p.orders", "s.p.items"}
    (tmp_path / "empty").mkdir()
    for folder, said in ((tmp_path / "missing", "no folder"), (tmp_path / "empty", "no CREATE TABLE")):
        with pytest.raises(ValueError, match=said):
            catalog_from_folder(str(folder))
    assert main(["run", "sql-to-pyspark", "x", "--model", "test", "--tools", f"ddl:{tmp_path / 'missing'}", "--skip-preflight",
                 "--out", str(tmp_path / "out")]) == 2
    assert "Cannot start: ddl: there is no folder" in capsys.readouterr().out and not (tmp_path / "out").exists()

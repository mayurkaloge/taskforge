import pytest

from agents.runtime.definition import DefinitionError, load_definition, resolve
from tests.test_review import auth
from tests.test_users import FORM, studio, wait_for


def test_a_file_that_is_not_yaml_marks_that_agent_as_not_loading_and_the_rest_still_show(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    (c.studio.folder / "broken.yaml").write_text("name: [unclosed\n", encoding="utf-8")
    (c.studio.folder / "list.yaml").write_text("- not\n- a mapping\n", encoding="utf-8")
    r = c.get("/api/agents")
    assert r.status_code == 200
    by = {a["name"]: a for a in r.json()}
    assert by["note-taker"]["error"] is None
    assert by["broken"]["error"] and by["list"]["error"]
    assert c.get("/").status_code == 200


def test_a_body_that_is_not_a_json_object_is_refused_whatever_its_content_type(studio):
    c = studio(auth())
    for body, ctype in (('["x"]', "text/plain"), ('"x"', "application/octet-stream"), ("[1]", "application/json"), ("nonsense", "text/plain")):
        r = c.post("/api/runs", content=body, headers={"content-type": ctype})
        assert r.status_code == 400 and "JSON object" in r.json()["error"], (body, ctype)
    r = c.post("/api/auth/dev", json=["admin"])
    assert r.status_code == 400
    assert c.post("/api/auth/logout").status_code == 200


def test_a_form_with_the_wrong_shape_of_limits_is_refused_in_words(studio):
    c = studio(auth())
    for field, value, word in (("limits", "cheap", "limits"), ("limits", [1], "limits"), ("max_retries", "many", "max_retries")):
        r = c.post("/api/agents/preview", json={**FORM, field: value})
        assert r.status_code == 200 and word in (r.json()["error"] or ""), (field, value)


def test_the_lists_redact_a_secret_someone_pasted(studio):
    c = studio(auth())
    secret = "QA-FAKE-SECRET-7f3a9"
    c.studio.secrets = [secret]
    assert c.post("/api/agents/save", json={**FORM, "description": f"uses {secret}", "prompt": f"The key is {secret}."}).status_code == 200
    run = c.post("/api/runs", json={"agent": "note-taker", "request": f"Use {secret} please.", "model": "test"}).json()
    wait_for(c, run["id"])
    saved = c.post("/api/agents/note-taker/schedules/save", json={"name": f"{secret} daily", "request": f"with {secret}", "model": "test", "every": "day", "at": "09:00"})
    pages = {"runs": c.get("/api/runs").text, "jobs": c.get("/api/jobs").text, "agents": c.get("/api/agents").text,
             "job": c.get(f"/api/jobs/{run['job']}").text}
    if saved.status_code == 200:
        pages["schedules"] = c.get("/api/agents/note-taker/schedules").text
    assert not [name for name, text in pages.items() if secret in text]


def test_an_address_written_as_a_number_is_refused(studio):
    c = studio(auth())
    form = {"kind": "mcp-url", "name": "odd", "label": "Odd"}
    for host in ("2130706433", "0x7f000001", "127.1", "0177.0.0.1"):
        r = c.post("/api/sources/look", json={**form, "address": f"http://{host}/mcp"})
        assert r.status_code == 400 and "unusual form" in r.json()["error"], host


def test_a_definition_names_only_the_platforms_or_a_packs_code():
    for ref in ("subprocess:run", "json:loads", "os.path:join", "agents_x.outputs:X"):
        with pytest.raises(DefinitionError, match="platform"):
            resolve(ref, field="output")
    assert resolve("agents.outputs.answer:ANSWER", field="output") is not None


def test_a_prompt_file_outside_the_definitions_folder_is_refused(tmp_path):
    (tmp_path / "secret.txt").write_text("the server's secrets", encoding="utf-8")
    folder = tmp_path / "defs"
    folder.mkdir()
    (folder / "a.yaml").write_text("name: a\ndescription: d\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt_file: ../secret.txt\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="own folder"):
        load_definition(folder / "a.yaml")
    (folder / "prompt.md").write_text("Answer.", encoding="utf-8")
    (folder / "b.yaml").write_text("name: b\ndescription: d\nmodel: test\noutput: agents.outputs.answer:ANSWER\nprompt_file: prompt.md\n", encoding="utf-8")
    assert load_definition(folder / "b.yaml").spec.name == "b"


def test_the_brand_comes_from_configuration(studio, tmp_path, monkeypatch):
    from agents.ui import server as server_module

    (tmp_path / "brand").mkdir()
    (tmp_path / "brand" / "m.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "brand.yaml").write_text("short: ACME\nproduct: Agent Studio\norganisation: Acme </script> Ltd\nmark: m.png\n", encoding="utf-8")
    monkeypatch.setattr(server_module, "BRAND_FILE", tmp_path / "brand.yaml")
    c = studio(auth())
    page = c.get("/").text
    brand_js = page.split("const BRAND = ")[1].split(";")[0]
    assert "<title>ACME Agent Studio</title>" in page and "Acme" in brand_js and "<" not in brand_js
    assert c.get("/brand/m.png").status_code == 200 and c.get("/brand/..%2Fbrand.yaml").status_code == 404
    for broken in ("- a list", "short: [unclosed", "just words"):
        (tmp_path / "broken.yaml").write_text(broken, encoding="utf-8")
        monkeypatch.setattr(server_module, "BRAND_FILE", tmp_path / "broken.yaml")
        assert c.get("/").status_code == 200
    (tmp_path / "odd.yaml").write_text("organisation: '<!--<script>'", encoding="utf-8")
    monkeypatch.setattr(server_module, "BRAND_FILE", tmp_path / "odd.yaml")
    assert "<!--<script>" not in c.get("/").text.split("const BRAND = ")[1][:200]
    monkeypatch.setattr(server_module, "BRAND_FILE", tmp_path / "none.yaml")
    page = c.get("/").text
    assert "<title>Agent Studio</title>" in page and '"organisation": ""' in page


def test_cost_controls_and_lost_input_are_refused(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    no_model = {k: v for k, v in FORM.items() if k != "model"}
    r = c.post("/api/agents/preview", json=no_model)
    assert "model: choose one" in (r.json()["error"] or "")
    r = c.post("/api/runs", json={"agent": "note-taker", "request": "x", "model": "nonsense:model"})
    assert r.status_code == 400 and "not one this Studio knows" in r.json()["error"]
    assert c.get("/api/load").json()["spent_today"] == 0
    r = c.post("/api/agents/note-taker/evals", json={"model": "nonsense:model", "max_cost": 1})
    assert r.status_code == 400 and "not one this Studio knows" in r.json()["error"]
    r = c.post("/api/agents/note-taker/evals", json={"model": "test", "max_cost": 0.001})
    assert r.status_code == 400 and "$0.01" in r.json()["error"]
    r = c.post("/api/agents/note-taker/cases", json={"cases": [{"name": "x", "request": "y", "files": ["nope.csv"], "expect": [{"declines": False}]}]})
    assert r.status_code == 400 and "take none" in r.json()["error"]
    ids = [c.post("/api/upload", files={"file": ("same.csv", b"a,b\n1,2\n", "text/csv")}).json()["id"] for _ in range(2)]
    r = c.post("/api/runs", json={"agent": "note-taker", "request": "x", "model": "test", "uploads": ids})
    assert r.status_code == 400 and "two files are named same.csv" in r.json()["error"]


def test_errors_are_json_everywhere_and_in_words(studio):
    c = studio(auth())
    for method, path, code in (("GET", "/api/nothing", 404), ("PUT", "/api/runs", 405), ("GET", "/api/runs/a/b/nothing", 404)):
        r = c.request(method, path)
        assert r.status_code == code and r.headers["content-type"].startswith("application/json") and r.json()["error"], path
    skill = {"name": "qa-skill", "description": "d", "text": "Do it."}
    assert c.post("/api/skills/save", json=skill).status_code == 200
    r = c.post("/api/skills/save", json=skill)
    assert r.status_code == 409 and "exists" in r.json()["error"]
    for limits in ({"requests": "three", "cost_usd": 0.05}, {"total_tokens": "lots", "cost_usd": 0.05}):
        r = c.post("/api/agents/preview", json={**FORM, "limits": limits})
        assert r.status_code == 200 and "whole numbers" in r.json()["error"], limits
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    for request, said in (("", "the request is empty"), (12345, "request: ")):
        r = c.post("/api/runs", json={"agent": "note-taker", "request": request, "model": "test"})
        assert r.status_code == 400 and said in r.json()["error"] and "pydantic" not in r.json()["error"], request


def test_a_case_field_the_file_would_not_keep_is_refused(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    case = {"name": "x", "request": "y", "expect": [{"declines": False}]}
    r = c.post("/api/agents/note-taker/cases", json={"cases": [{**case, "uploads": ["a"]}]})
    assert r.status_code == 400 and "unknown fields ['uploads']" in r.json()["error"]
    assert c.post("/api/agents/note-taker/cases", json={"cases": [case]}).status_code == 200


def test_a_pack_case_of_the_wrong_kind_fails_when_it_loads(tmp_path):
    from agents.evals import parse_cases

    def load(case):
        return parse_cases({"assistant": "a", "scorer": "packs.accounts.evals:score_readiness", "cases": [{"name": "c", "request": "r", **case}]},
                           tmp_path / "a.yaml")

    for expect, said in (({"found": "RQ-1"}, "'found' is a list"), ({"found": [{"records": "RQ-1"}]}, "a list of ids"),
                         ({"pages": 102}, "'pages' is a list"), ({"ready": "yes"}, "'ready' is a bool"), ({"accepted": True}, "'accepted' is a int")):
        with pytest.raises(DefinitionError, match=said):
            load({"expect": expect})
    assert load({"expect": {"found": [{"records": ["RQ-1"]}], "ready": False, "accepted": 0}}).cases
    for sub in ("a", "b"):
        (tmp_path / sub).mkdir()
        (tmp_path / sub / "x.csv").write_text("a\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="two files are named x.csv"):
        load({"expect": {"none": True}, "files": ["a/x.csv", "b/x.csv"]})


def test_a_paid_run_that_never_reached_the_model_costs_nothing(studio, monkeypatch):
    from agents.runtime.events import emit
    from agents.ui import server as server_module

    async def fails(*args, emits=False, **kw):
        if emits:
            emit("run_failed", cost=None)
        raise RuntimeError("down")

    monkeypatch.setattr(server_module, "build_model", lambda model, headers=None: None)
    c = studio(auth())
    assert c.post("/api/agents/save", json={**FORM, "model": "openai:gpt-4.1-mini"}).status_code == 200
    for emits, spent in ((False, 0), (True, 0.05)):
        monkeypatch.setattr(server_module, "run_agent", lambda *a, emits=emits, **kw: fails(*a, emits=emits, **kw))
        run = c.post("/api/runs", json={"agent": "note-taker", "request": "x"}).json()
        assert wait_for(c, run["id"])["status"] == "failed"
        assert c.get("/api/load").json()["spent_today"] == pytest.approx(spent), emits


def test_the_check_of_an_api_asks_the_application_not_only_its_description():
    import asyncio

    import httpx

    from agents.runtime.openapi import OpenApiToolset, load_spec
    from agents.runtime.servers import reach_api

    spec = load_spec("packs/accounts/standin/openapi.json")

    def api(answer):
        return OpenApiToolset(spec, "http://app", {"Authorization": "Bearer k"}, transport=httpx.MockTransport(answer))

    def down(request):
        raise httpx.ConnectError("refused")

    assert asyncio.run(reach_api(api(lambda r: httpx.Response(200)), "/healthz")) is None
    assert asyncio.run(reach_api(api(lambda r: httpx.Response(404)))) is None
    assert "does not answer" in asyncio.run(reach_api(api(down), "/healthz"))
    assert "refused the key" in asyncio.run(reach_api(api(lambda r: httpx.Response(401)), "/healthz"))
    assert "HTTP 404 at /healthz" in asyncio.run(reach_api(api(lambda r: httpx.Response(404)), "/healthz"))

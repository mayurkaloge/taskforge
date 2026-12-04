import hashlib
import hmac
import json
import time

import httpx
import pytest
from starlette.testclient import TestClient

from agents.runtime import definition as definition_module
from agents.runtime import skills as skills_module
from agents.state import Store
from agents.ui import server
from agents.ui.server import Studio, create_app
from agents.ui.users import TOKEN_PREFIX, Auth, UsersConfig, User, token_user

FORM = {"name": "note-taker", "description": "Answers in a sentence.", "model": "test", "output": "agents.outputs.answer:ANSWER",
        "tools": [], "checks": [], "prompt": "Answer in one sentence.", "limits": {"requests": 3, "cost_usd": 0.05}}
DEV = (User("dev:admin", "Admin", "admin"), User("dev:auditor", "Auditor", "user"))


@pytest.fixture
def studio(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    folder.mkdir()
    monkeypatch.setattr(definition_module, "DEFAULT_FOLDER", folder)
    monkeypatch.setattr(skills_module, "DEFAULT_SKILLS", tmp_path / "skills")
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    s = Studio("ddl:", folder=folder, skip_preflight=True, auth=Auth(UsersConfig("dev", dev_users=DEV)),
               db=f"sqlite:///{(tmp_path / 'studio.db').as_posix()}")
    s.cases_dir, s.reports_dir, s.skills_dir = tmp_path / "cases", tmp_path / "reports", tmp_path / "skills"
    with TestClient(create_app(s)) as c:
        c.studio, c.folder, c.db = s, folder, tmp_path / "studio.db"
        yield c


class Machine:

    def __init__(self, client: TestClient, token: str):
        self.client, self.headers = client, {"Authorization": f"Bearer {token}"}

    def get(self, url: str):
        return self.client.get(url, headers=self.headers)

    def post(self, url: str, json=None):
        return self.client.post(url, json=json, headers=self.headers)


def machine(client: TestClient, token: str) -> Machine:
    return Machine(client, token)


def test_an_admin_makes_a_token_whose_value_is_shown_once_and_the_log_says_so(studio):
    assert studio.post("/api/tokens", json={"name": " ", "role": "user"}).status_code == 400
    assert "one of" in studio.post("/api/tokens", json={"name": "ops", "role": "admin"}).json()["error"]
    made = studio.post("/api/tokens", json={"name": "nightly pipeline", "role": "user"}).json()
    assert made["token"].startswith(TOKEN_PREFIX) and made["role"] == "user" and made["id"].startswith("t-")
    listed = studio.get("/api/tokens").json()
    assert [t["name"] for t in listed] == ["nightly pipeline"] and "token" not in listed[0] and "hash" not in listed[0]
    assert listed[0]["created_by"] == "Admin" and listed[0]["last_used"] is None and not listed[0]["revoked"]
    log = studio.get("/api/users").json()["actions"][0]
    assert (log["action"], log["target"], log["detail"]) == ("create_token", "nightly pipeline", {"role": "user"})
    assert made["token"] not in json.dumps(studio.get("/api/users").json())
    assert Store(f"sqlite:///{studio.db.as_posix()}").tokens()[0].get("hash") is None


def test_a_token_calls_as_its_own_user_with_its_role_and_a_revoked_one_is_refused(studio):
    studio.post("/api/agents/save", json=FORM)
    studio.post("/api/agents/note-taker/share", json={"ready": True})
    made = studio.post("/api/tokens", json={"name": "nightly pipeline", "role": "user"}).json()
    m = machine(studio, made["token"])
    me = m.get("/api/me").json()["user"]
    assert me["id"] == f"token:{made['id']}" and me["name"] == "nightly pipeline" and me["role"] == "user" and me["packs"] == []
    assert m.post("/api/agents/save", json={**FORM, "overwrite": True}).status_code == 403
    assert m.get("/api/tokens").status_code == 403
    assert machine(studio, "stk_not-a-token").get("/api/me").status_code == 401
    assert machine(studio, "").get("/api/me").status_code == 401
    assert studio.get("/api/tokens").json()[0]["last_used"] is not None

    run = m.post("/api/runs", json={"agent": "note-taker", "request": "Say hi."}).json()
    status = m.get(f"/api/runs/{run['id']}?wait=30").json()
    assert status["done"] and status["ok"] and status["status"] == "ok" and status["output"]["answer"]
    assert status["served"] == "test" and len(status["trace"]) == 32 and "answer.md" in status["files"] and status["callback"] is None
    assert [r["by"] for r in m.get("/api/runs").json()] == ["nightly pipeline"]
    assert m.get("/api/jobs").json()[0]["by"] == "nightly pipeline"
    actions = studio.get("/api/users").json()["actions"]
    assert ("start_run", "nightly pipeline") in [(a["action"], a["user_name"]) for a in actions]

    builder = machine(studio, studio.post("/api/tokens", json={"name": "ci", "role": "builder"}).json()["token"])
    assert builder.post("/api/agents/save", json={**FORM, "overwrite": True}).status_code == 200
    assert builder.get(f"/api/runs/{run['id']}").status_code == 400

    assert studio.post(f"/api/tokens/{made['id']}/revoke", json={}).json() == {"revoked": made["id"]}
    assert studio.post(f"/api/tokens/{made['id']}/revoke", json={}).status_code == 400
    assert m.get("/api/me").status_code == 401 and studio.get("/api/tokens").json()[-1]["revoked"]
    assert studio.get("/api/users").json()["actions"][0]["action"] == "revoke_token"
    assert token_user({"id": "t-1", "name": "x", "role": "admin"}).role == "user"


def _hooks_resolve(monkeypatch, *found: str) -> None:
    import ipaddress

    real, seen = server._addresses, list(found)
    monkeypatch.setattr(server, "_addresses", lambda host: {ipaddress.ip_address(seen.pop(0) if len(seen) > 1 else seen[0])}
                        if host == "hooks.example" else real(host))


def test_the_callback_is_posted_signed_and_recorded(studio, monkeypatch):
    studio.post("/api/agents/save", json=FORM)
    _hooks_resolve(monkeypatch, "203.0.113.7")
    received = []

    def receiver(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return httpx.Response(500 if len(received) == 1 else 204)

    studio.studio.webhook_transport = httpx.MockTransport(receiver)
    bad = studio.post("/api/runs", json={"agent": "note-taker", "request": "hi", "model": "test", "callback": {"url": "ftp://x"}})
    assert bad.status_code == 400 and "http(s)" in bad.json()["error"]
    assert studio.post("/api/runs", json={"agent": "note-taker", "request": "hi", "model": "test",
                                          "callback": {"url": "http://127.0.0.1:9/x"}}).status_code == 400
    assert studio.post("/api/runs", json={"agent": "note-taker", "request": "hi", "model": "test",
                                          "callback": {"url": "http://hooks.example/x", "extra": 1}}).status_code == 400
    run = studio.post("/api/runs", json={"agent": "note-taker", "request": "hi", "model": "test",
                                         "callback": {"url": "http://hooks.example/studio", "secret": "shh"}}).json()
    assert studio.get(f"/api/runs/{run['id']}").json()["callback"] == {"url": "http://hooks.example/studio", "status": "pending", "signed": True}
    for _ in range(200):
        status = studio.get(f"/api/runs/{run['id']}?wait=5").json()
        if (status["callback"] or {}).get("status") == "delivered":
            break
        time.sleep(0.05)
    assert status["callback"]["status"] == "delivered" and status["callback"]["attempts"] == 2 and status["callback"]["http"] == 204
    assert "secret" not in status["callback"] and "shh" not in json.dumps(status)
    assert len(received) == 2 and str(received[1].url) == "http://203.0.113.7/studio"
    assert received[1].headers["Host"] == "hooks.example"
    body = received[1].content
    assert received[1].headers["X-Studio-Signature"] == "sha256=" + hmac.new(b"shh", body, hashlib.sha256).hexdigest()
    assert received[1].headers["X-Run-Id"] == run["id"] and received[1].headers["X-Studio-Event"] == "run.finished"
    posted = json.loads(body)
    assert posted["event"] == "run.finished" and posted["id"] == run["id"] and posted["ok"] and posted["output"]["answer"]
    assert posted["served"] == "test" and posted["trace"] == status["trace"]


def test_a_callback_that_never_answers_is_recorded_as_failed(studio, monkeypatch):
    studio.post("/api/agents/save", json=FORM)
    _hooks_resolve(monkeypatch, "203.0.113.7")
    studio.studio.webhook_transport = httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")))
    monkeypatch.setattr(server.asyncio, "sleep", _no_wait)
    run = studio.post("/api/runs", json={"agent": "note-taker", "request": "hi", "model": "test",
                                         "callback": {"url": "http://hooks.example/studio"}}).json()
    for _ in range(200):
        status = studio.get(f"/api/runs/{run['id']}?wait=5").json()
        if (status["callback"] or {}).get("status") == "failed":
            break
        time.sleep(0.05)
    assert status["callback"]["attempts"] == 3 and "ConnectError" in status["callback"]["error"] and status["ok"]
    errors = studio.get("/api/debug/status").json()["errors"]
    assert errors[0]["where"] == f"callback for {run['id']}" and "after 3 tries" in errors[0]["error"]


async def _no_wait(_seconds):
    return None


def test_a_callback_name_that_points_home_by_the_time_of_delivery_is_not_posted(studio, monkeypatch):
    studio.post("/api/agents/save", json=FORM)
    received = []
    studio.studio.webhook_transport = httpx.MockTransport(lambda r: received.append(r) or httpx.Response(204))
    _hooks_resolve(monkeypatch, "203.0.113.7", "127.0.0.1")
    run = studio.post("/api/runs", json={"agent": "note-taker", "request": "hi", "model": "test",
                                         "callback": {"url": "http://hooks.example/studio"}}).json()
    for _ in range(200):
        status = studio.get(f"/api/runs/{run['id']}?wait=5").json()
        if (status["callback"] or {}).get("status") == "failed":
            break
        time.sleep(0.05)
    assert status["callback"]["status"] == "failed" and "refused" in status["callback"]["error"] and not received
    _hooks_resolve(monkeypatch, "203.0.113.7")
    from agents.ui.server import Studio, _pinned

    target, host, extensions = _pinned("https://u@hooks.example:8443/x?y=1", Studio._reachable)
    assert target == "https://u@203.0.113.7:8443/x?y=1" and host == {"Host": "hooks.example:8443"} and extensions == {"sni_hostname": "hooks.example"}
    with pytest.raises(ValueError, match="does not resolve"):
        _pinned("http://nowhere.invalid/x", Studio._reachable)

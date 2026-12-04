import asyncio
import base64
import hashlib
import json
import time
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from sqlalchemy import create_engine, text
from starlette.testclient import TestClient

from agents.knowledge.server import KnowledgeApi
from agents.runtime import DefinitionError
from agents.runtime import definition as definition_module
from agents.runtime import skills as skills_module
from agents.runtime.servers import _load_servers, identity_env
from agents.state import Store
from agents.ui import server
from agents.ui.server import Studio, create_app
from tests.conftest import db_url
from agents.ui.users import Auth, Oidc, Sessions, SignInError, User, UsersConfig, from_claims, load_config

ISSUER = "https://sso.example.org/realms/examplecorp"
CLIENT = "assistant-studio"
ROLES = {"user": ("viewer",), "builder": ("member",), "admin": ("admin", "owner")}
FORM = {"name": "note-taker", "description": "Answers in a sentence.", "model": "test", "output": "agents.outputs.answer:ANSWER",
        "tools": [], "checks": [], "prompt": "Answer in one sentence.", "limits": {"requests": 3, "cost_usd": 0.05}}


class Provider:

    def __init__(self, **claims):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.claims, self.nonce, self.challenge, self.overrides = claims, None, None, {}
        self.transport = httpx.MockTransport(self.handle)

    def jwk(self, key=None):
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk((key or self.key).public_key()))
        return {**jwk, "kid": "k1", "use": "sig"}

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/.well-known/openid-configuration"):
            base = f"{ISSUER}/protocol/openid-connect"
            return httpx.Response(200, json={"issuer": ISSUER, "authorization_endpoint": f"{base}/auth", "token_endpoint": f"{base}/token",
                                             "jwks_uri": f"{base}/certs", "end_session_endpoint": f"{base}/logout"})
        if url.endswith("/certs"):
            return httpx.Response(200, json={"keys": [self.jwk()]})
        form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
        challenge = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).decode().rstrip("=")
        if form["code"] != "good-code" or challenge != self.challenge:
            return httpx.Response(400, json={"error": "invalid_grant", "error_description": "Code not valid"})
        now, extra = int(time.time()), dict(self.overrides)
        signer = extra.pop("_key", self.key)
        claims = {"iss": ISSUER, "aud": CLIENT, "sub": "u-123", "iat": now, "exp": now + 300, "nonce": self.nonce, **self.claims, **extra}
        return httpx.Response(200, json={"id_token": jwt.encode(claims, signer, algorithm="RS256", headers={"kid": "k1"})})

    def saw_authorize(self, location: str) -> dict[str, str]:
        q = {k: v[0] for k, v in parse_qs(urlparse(location).query).items()}
        self.nonce, self.challenge = q["nonce"], q["code_challenge"]
        return q


def oidc(provider: Provider) -> Oidc:
    return Oidc(ISSUER, CLIENT, "client-secret", "http://testserver/auth/callback", transport=provider.transport)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    folder = tmp_path / "definitions"
    folder.mkdir()
    monkeypatch.setattr(definition_module, "DEFAULT_FOLDER", folder)
    monkeypatch.setattr(skills_module, "DEFAULT_SKILLS", tmp_path / "skills")
    monkeypatch.setattr(server, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(server, "UPLOADS", tmp_path / "runs" / "ui_uploads")
    clients = []

    def make(auth: Auth) -> TestClient:
        s = Studio("ddl:", folder=folder, skip_preflight=True, auth=auth, db=f"sqlite:///{(tmp_path / 'studio.db').as_posix()}")
        s.cases_dir, s.reports_dir, s.skills_dir = tmp_path / "cases", tmp_path / "reports", tmp_path / "skills"
        c = TestClient(create_app(s), follow_redirects=False)
        c.__enter__()
        c.studio = s
        clients.append(c)
        return c

    yield make
    for c in clients:
        c.__exit__(None, None, None)


def test_a_role_and_packs_come_from_the_providers_roles_and_groups():
    config = UsersConfig("oidc", ROLES)
    u = from_claims({"sub": "u-1", "name": "Asha", "realm_access": {"roles": ["viewer", "member"]}, "groups": ["/pack:audit", "/finance"]},
                    config, CLIENT)
    assert (u.id, u.role, u.packs, u.groups) == ("oidc:u-1", "builder", ("audit",), ("pack:audit", "finance"))
    assert u.can("user") and u.can("builder") and not u.can("admin") and u.owns("audit")
    admin = from_claims({"sub": "u-2", "resource_access": {CLIENT: {"roles": ["admin"]}}}, config, CLIENT)
    assert admin.role == "admin"
    assert from_claims({"sub": "u-3", "groups": ["pack:documents"]}, config, CLIENT).role == "user"
    with pytest.raises(SignInError, match="none of the roles"):
        from_claims({"sub": "u-4", "realm_access": {"roles": ["offline_access"]}}, config, CLIENT)


def test_the_config_is_checked_and_dev_mode_needs_no_setup(tmp_path, monkeypatch):
    monkeypatch.delenv("STUDIO_AUTH", raising=False)
    path = tmp_path / "users.yaml"
    path.write_text("mode: dev\n", encoding="utf-8")
    assert load_config(path).dev_users == (User("dev:local", "Local", "admin"),)
    path.write_text("mode: sso\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="one of"):
        load_config(path)
    monkeypatch.setenv("STUDIO_AUTH", "oidc")
    assert load_config(path).mode == "oidc"
    path.write_text("roles: {superuser: [x]}\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="superuser"):
        load_config(path)


def test_a_session_cookie_cannot_be_altered_or_outlive_its_time():
    sessions = Sessions("key")
    value = sessions.sign({"uid": "dev:auditor", "role": "user"})
    assert sessions.read(value)["uid"] == "dev:auditor"
    body, sig = value.split(".")
    forged = base64.urlsafe_b64encode(json.dumps({"uid": "dev:auditor", "role": "admin", "exp": 2e9}).encode()).decode().rstrip("=")
    assert sessions.read(f"{forged}.{sig}") is None and Sessions("other").read(value) is None
    assert sessions.read(sessions.sign({"uid": "x", "role": "user"}, seconds=-1)) is None


def test_signing_in_with_the_provider_makes_a_session_and_records_the_person(studio):
    provider = Provider(name="Asha Rao", email="asha@example.org", realm_access={"roles": ["member"]}, groups=["/pack:audit"])
    c = studio(Auth(UsersConfig("oidc", ROLES), oidc(provider), Sessions("k")))
    assert c.get("/").headers["location"] == "/auth/login"
    assert c.get("/api/agents").status_code == 401
    assert c.post("/api/auth/dev", json={"user": "admin"}).status_code == 403
    go = c.get("/auth/login")
    q = provider.saw_authorize(go.headers["location"])
    assert go.headers["location"].startswith(f"{ISSUER}/protocol/openid-connect/auth?")
    assert q["code_challenge_method"] == "S256" and q["client_id"] == CLIENT and q["redirect_uri"] == "http://testserver/auth/callback"
    back = c.get(f"/auth/callback?code=good-code&state={q['state']}")
    assert back.status_code == 303 and back.headers["location"] == "/"
    me = c.get("/api/me").json()
    assert me["user"] == {"id": "oidc:u-123", "name": "Asha Rao", "role": "builder", "packs": ["audit"], "email": "asha@example.org", "permissions": []}
    assert c.get("/").status_code == 200
    assert c.get("/api/users").status_code == 403
    assert c.post("/api/sources/remove-me/remove", json={}).status_code == 403
    out = c.post("/api/auth/logout").json()
    assert out["redirect"].startswith(f"{ISSUER}/protocol/openid-connect/logout?") and c.get("/api/me").status_code == 401


@pytest.mark.parametrize("change, why", [
    ({"aud": "another-app"}, "did not check out"),
    ({"iss": "https://elsewhere.example.org"}, "did not check out"),
    ({"exp": int(time.time()) - 600}, "did not check out"),
    ({"nonce": "replayed"}, "not issued for this sign-in"),
    ({"_key": "other"}, "did not check out"),
])
def test_a_token_that_is_not_for_this_sign_in_is_refused(change, why):
    provider = Provider(realm_access={"roles": ["member"]})
    client = oidc(provider)
    url, pending = asyncio.run(client.begin())
    provider.saw_authorize(url)
    if change.get("_key") == "other":
        change = {"_key": rsa.generate_private_key(public_exponent=65537, key_size=2048)}
    provider.overrides = dict(change)
    with pytest.raises(SignInError, match=why):
        asyncio.run(client.finish("good-code", pending["state"], pending))


def test_a_callback_this_studio_did_not_start_is_refused(studio):
    provider = Provider(realm_access={"roles": ["member"]})
    c = studio(Auth(UsersConfig("oidc", ROLES), oidc(provider), Sessions("k")))
    provider.saw_authorize(c.get("/auth/login").headers["location"])
    page = c.get("/auth/callback?code=good-code&state=someone-elses")
    assert page.status_code == 401 and "was not started here" in page.text
    assert c.get("/api/me").status_code == 401
    assert "Code not valid" in c.get(f"/auth/callback?code=bad&state=x&error=access_denied&error_description=Code+not+valid").text


def test_a_provider_that_names_another_issuer_is_not_trusted():
    provider = Provider()
    client = Oidc("https://sso.example.org/realms/other", CLIENT, "", "http://testserver/auth/callback", transport=provider.transport)
    with pytest.raises(SignInError, match="calls itself"):
        asyncio.run(client.begin())
    assert Oidc("", "", "").missing() == ["OIDC_ISSUER", "OIDC_CLIENT_ID", "STUDIO_PUBLIC_URL"]


def dev_auth() -> Auth:
    return Auth(UsersConfig("dev", ROLES, (User("dev:admin", "Admin", "admin", ("documents", "audit")),
                                           User("dev:builder", "Builder", "builder"), User("dev:auditor", "Auditor", "user"))),
                sessions=Sessions("k"))


def wait_for(c: TestClient, run_id: str) -> dict:
    for _ in range(200):
        line = next(r for r in c.get("/api/runs").json() if r["id"] == run_id)
        if not line["running"]:
            return line
        time.sleep(0.05)
    raise AssertionError("the run did not finish")


def test_each_role_does_what_it_may_and_runs_carry_who_started_and_accepted_them(studio):
    c = studio(dev_auth())
    assert c.get("/api/me").json()["user"]["id"] == "dev:admin"
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    assert c.post("/api/agents/note-taker/share", json={"ready": True}).status_code == 200
    assert c.post("/api/auth/dev", json={"user": "auditor"}).json()["user"]["role"] == "user"
    refused = c.post("/api/agents/save", json={**FORM, "overwrite": True})
    assert refused.status_code == 403 and "needs the builder role; Auditor is a user" in refused.json()["error"]
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "Say hi.", "model": "test"}).json()
    line = wait_for(c, run["id"])
    assert line["by"] == "Auditor" and c.get("/api/jobs").json()[0]["by"] == "Auditor"
    assert c.post(f"/api/runs/{run['id']}/accept", json={"accepted": True}).status_code == 200
    assert next(r for r in c.get("/api/runs").json() if r["id"] == run["id"])["accepted_by"] == "Auditor"
    assert c.get("/api/users").status_code == 403
    c.post("/api/auth/dev", json={"user": "builder"})
    assert c.post("/api/skills/save", json={"name": "greetings", "description": "Greeting people", "text": "1. Say hi."}).status_code == 200
    assert c.get("/api/users").status_code == 403
    c.post("/api/auth/dev", json={"user": "admin"})
    log = c.get("/api/users").json()["actions"]
    assert [(a["action"], a["user_name"], a["target"]) for a in log[:4]] == [("sign_in", "Admin", None),
        ("save_skill", "Builder", "greetings"), ("sign_in", "Builder", None), ("accept_run", "Auditor", run["id"])]
    assert ("save_assistant", "Admin", "note-taker") in [(a["action"], a["user_name"], a["target"]) for a in log]
    assert c.post("/api/auth/dev", json={"user": "nobody"}).status_code == 400


def test_only_a_packs_owners_or_an_admin_certify_its_assistants(studio):
    c = studio(dev_auth())
    c.post("/api/auth/dev", json={"user": "builder"})
    refused = c.post("/api/agents/exception-hunter/evals", json={"model": "test", "max_cost": 1})
    assert refused.status_code == 403 and "only its owners (pack:audit) or the pack superadmin" in refused.json()["error"]
    c.post("/api/auth/dev", json={"user": "admin"})
    assert c.post("/api/agents/exception-hunter/evals", json={"model": "test", "max_cost": 1}).status_code == 200
    for _ in range(200):
        state = c.get("/api/agents/exception-hunter/evals").json()
        if state["running"]["done"]:
            break
        time.sleep(0.05)
    assert state["reports"][0]["run_by"] == {"id": "dev:admin", "name": "Admin"}


def test_only_a_packs_owners_change_its_assistants(studio, monkeypatch):
    c = studio(Auth(UsersConfig("dev", ROLES, (User("dev:builder", "Builder", "builder"), User("dev:owner", "Owner", "builder", ("audit",)))),
                    sessions=Sessions("k")))
    import yaml

    from agents.runtime.definition import find_definition

    real = find_definition("exception-hunter")
    form = {**yaml.safe_load(real.read_text(encoding="utf-8")), "overwrite": True}
    form["description"] = "Changed by its owner."
    written = {}
    original = server.Path.write_text
    monkeypatch.setattr(server.Path, "write_text", lambda self, text, **kw: written.__setitem__(self, text) if self == real else original(self, text, **kw))

    c.post("/api/auth/dev", json={"user": "builder"})
    assert next(a for a in c.get("/api/agents").json() if a["name"] == "exception-hunter")["editable"] is False
    refused = c.post("/api/agents/save", json=form)
    assert refused.status_code == 403 and "only its owners" in refused.json()["error"] and not written
    c.post("/api/auth/dev", json={"user": "owner"})
    assert next(a for a in c.get("/api/agents").json() if a["name"] == "exception-hunter")["editable"] is True
    assert c.post("/api/agents/save", json=form).status_code == 200
    assert "Changed by its owner." in written[real]


def test_a_packs_owners_write_its_skills_and_its_scripts_stay_as_they_are(studio, tmp_path, monkeypatch):
    import shutil

    from agents.runtime import packs as packs_module

    copy = tmp_path / "packs"
    shutil.copytree(packs_module.PACKS_DIR, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(packs_module, "PACKS_DIR", copy)
    assert all(p.folder.is_relative_to(copy) for p in packs_module.enabled_packs())
    c = studio(dev_auth())
    new = {"name": "sample-checks", "description": "Choosing a sample when the plan asks for one", "text": "1. Read the plan.", "pack": "audit"}
    c.post("/api/auth/dev", json={"user": "builder"})
    assert c.post("/api/skills/save", json=new).status_code == 403
    assert not next(k for k in c.get("/api/skills").json() if k["name"] == "approval-limits")["editable"]
    c.post("/api/auth/dev", json={"user": "admin"})
    assert c.post("/api/skills/save", json=new).json() == {"saved": "sample-checks"}
    assert (copy / "audit" / "skills" / "sample-checks" / "SKILL.md").is_file()
    skills = {k["name"]: k for k in c.get("/api/skills").json()}
    assert skills["sample-checks"]["pack"] == "audit" and skills["sample-checks"]["editable"] and skills["approval-limits"]["editable"]
    clash = c.post("/api/skills/save", json={**new, "pack": None})
    assert clash.status_code == 400 and "another skill is named" in clash.json()["error"]
    limits = skills["approval-limits"]
    changed = {"name": "approval-limits", "description": limits["description"], "text": limits["text"] + "\n5. Note the officer.", "pack": "audit", "overwrite": True}
    assert c.post("/api/skills/save", json=changed).status_code == 200
    after = next(k for k in c.get("/api/skills").json() if k["name"] == "approval-limits")
    assert after["version"] != limits["version"] and [s["name"] for s in after["scripts"]] == [s["name"] for s in limits["scripts"]]
    assert "brings scripts" in c.post("/api/skills/approval-limits/delete", json={"pack": "audit"}).json()["error"] or after["used_by"]
    assert c.post("/api/skills/sample-checks/delete", json={"pack": "audit"}).json() == {"deleted": "sample-checks"}
    assert not (copy / "audit" / "skills" / "sample-checks").exists()


def test_the_knowledge_server_searches_as_the_person_the_run_is_for(monkeypatch):
    env = identity_env(User("oidc:u-123", "Asha", "user", groups=("finance", "audit-team")).identity())
    assert env == {"AGENT_USER_ID": "oidc:u-123", "AGENT_USER_NAME": "Asha", "AGENT_USER_GROUPS": "finance,audit-team"}
    assert "AGENT_USER_GROUPS" not in identity_env(User("dev:admin", "Admin", "admin").identity())
    for name, value in {"KNOWLEDGE_API_URL": "http://kb", "RAG_IDENTITY_SECRET": "s", "KNOWLEDGE_TENANT": "t",
                        "KNOWLEDGE_GROUPS": "platform", **env}.items():
        monkeypatch.setenv(name, value)
    token = KnowledgeApi.from_env()._headers()["Authorization"].split(" ")[1]
    payload = token.split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    assert (claims["sub"], claims["groups"], claims["tenant"]) == ("oidc:u-123", ["finance", "audit-team"], "t")
    monkeypatch.delenv("AGENT_USER_ID")
    monkeypatch.delenv("AGENT_USER_GROUPS")
    payload = KnowledgeApi.from_env()._headers()["Authorization"].split(" ")[1].split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    assert (claims["sub"], claims["groups"]) == ("agents", ["platform"])


def test_only_a_server_started_here_can_be_told_who_the_run_is_for(tmp_path):
    path = tmp_path / "servers.yaml"
    path.write_text("servers:\n  kb:\n    url: https://kb.example.org/mcp\n    user: true\n", encoding="utf-8")
    with pytest.raises(DefinitionError, match="started here"):
        _load_servers(str(path), 1)
    path.write_text("servers:\n  kb:\n    script: kb/server.py\n    user: true\n", encoding="utf-8")
    assert _load_servers(str(path), 2)["kb"].user


def test_a_database_made_before_users_gains_the_new_columns_and_keeps_its_rows(tmp_path):
    url = f"sqlite:///{(tmp_path / 'old.db').as_posix()}"
    with create_engine(db_url(url)).begin() as c:
        c.execute(text("CREATE TABLE jobs (id VARCHAR(40) PRIMARY KEY, title VARCHAR(200) NOT NULL, agent VARCHAR(60) NOT NULL, "
                       "created_at TIMESTAMP NOT NULL, updated_at TIMESTAMP NOT NULL)"))
        c.execute(text("INSERT INTO jobs VALUES ('j-00000001', 'Old job', 'document-qa', '2026-10-01 10:00:00', '2026-10-01 10:00:00')"))
    store = Store(url)
    assert store.job("j-00000001")["created_by"] is None
    job = store.create_job("New job", "document-qa", by="dev:admin")
    assert store.job(job)["created_by"] == "dev:admin"


def test_people_see_their_own_runs_and_jobs_and_an_admin_sees_everyones(studio):
    c = studio(dev_auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    assert c.post("/api/agents/note-taker/share", json={"ready": True}).status_code == 200
    c.post("/api/auth/dev", json={"user": "auditor"})
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "Say hi.", "model": "test"}).json()
    wait_for(c, run["id"])
    rid, job = run["id"], run["job"]
    c.post("/api/auth/dev", json={"user": "builder"})
    assert rid not in [r["id"] for r in c.get("/api/runs").json()] and job not in [j["id"] for j in c.get("/api/jobs").json()]
    assert c.get(f"/api/jobs/{job}").status_code == 400
    assert c.get(f"/api/runs/{rid}/tool-calls").status_code == 400
    assert c.post(f"/api/runs/{rid}/accept", json={"accepted": True}).status_code == 400
    follow = c.post("/api/runs", json={"agent": "note-taker", "request": "More.", "model": "test", "parent": rid})
    assert follow.status_code == 400 and "unknown run" in follow.json()["error"]
    assert c.post("/api/runs", json={"agent": "note-taker", "request": "More.", "model": "test", "job": job}).status_code == 400
    assert c.get(f"/api/debug/runs/{rid}").status_code == 400
    c.post("/api/auth/dev", json={"user": "auditor"})
    assert c.get("/api/debug/status").status_code == 403
    assert c.get(f"/api/jobs/{job}").status_code == 200 and c.get(f"/api/runs/{rid}/tool-calls").status_code == 200
    c.post("/api/auth/dev", json={"user": "admin"})
    assert rid in [r["id"] for r in c.get("/api/runs").json()] and c.get(f"/api/jobs/{job}").status_code == 200


def test_a_pack_changes_only_through_its_owners_or_the_pack_superadmin(studio):
    from agents.ui.server import may_change_pack
    from agents.ui.users import Auth, Sessions, User, UsersConfig
    from agents.ui.users import ROLES as _roles

    admin = User("dev:admin", "Admin", "admin")
    owner = User("dev:owner", "Owner", "builder", packs=("accounts",))
    superadmin = User("dev:super", "Super", "builder", permissions=("packs",))
    assert not may_change_pack(admin, "accounts")
    assert may_change_pack(owner, "accounts") and not may_change_pack(owner, "audit")
    assert may_change_pack(superadmin, "accounts") and may_change_pack(superadmin, "audit")
    assert not may_change_pack(User("dev:u", "U", "user", permissions=("packs",)), "audit")
    assert admin.can("tools") and not admin.can("packs")
    c = studio(Auth(UsersConfig("dev", {r: () for r in _roles}, (admin,)), sessions=Sessions("k")))
    form = {"name": "accounts-preparer", "description": "x", "model": "test", "output": "agents.outputs.answer:ANSWER",
            "tools": [], "checks": [], "prompt": "x", "overwrite": True}
    r = c.post("/api/agents/save", json=form)
    assert r.status_code == 403 and "owners" in r.json()["error"]
    case = {"cases": [{"name": "x", "request": "y", "expect": [{"declines": False}]}]}
    assert c.post("/api/agents/accounts-preparer/cases", json=case).status_code == 403
    assert c.post("/api/agents/accounts-preparer/evals", json={"model": "test", "max_cost": 1}).status_code == 403
    from agents.ui.server import may_certify_pack
    assert may_certify_pack(superadmin, "accounts") and may_certify_pack(User("dev:o", "O", "user", packs=("accounts",)), "accounts")
    assert not may_certify_pack(admin, "accounts")

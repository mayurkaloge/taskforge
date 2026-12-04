import json

from agents.ui import review, server
from agents.ui.users import Auth, Sessions, User, UsersConfig
from tests.test_users import FORM, ROLES, studio, wait_for

FINDINGS = [
    {"title": "Payments above the limit missing a second approval", "test": "Approval limits", "records": ["P-1008", "P-1005"],
     "amount": 3470000, "risk": "high", "condition": "Two payments carry one approval.",
     "citations": [{"document": "rules.pdf", "page": 3, "quote": "approved by two officers"}]},
    {"title": "Two suppliers share one bank account", "test": "Supplier overlaps", "records": ["S-02", "S-04"],
     "amount": None, "risk": "high", "condition": "Both were paid.", "citations": [{"document": "rules.pdf", "page": 9, "quote": "referred"}]},
]


def auth() -> Auth:
    return Auth(UsersConfig("dev", ROLES, (User("dev:admin", "Admin", "admin"), User("dev:builder", "Builder", "builder"),
                                           User("dev:auditor", "Auditor", "user"),
                                           User("dev:engineer", "Engineer", "builder", permissions=("tools",)))), sessions=Sessions("k"))


def test_a_finding_keeps_its_key_across_wording_and_changes_version_when_what_it_asserts_changes():
    (k1, v1), (k2, _) = review.keys(FINDINGS)
    reworded = [{**FINDINGS[0], "title": "Second approvals missing", "condition": "Other words.", "records": ["P-1005", "P-1008"]}]
    assert review.keys(reworded)[0] == (k1, v1)
    assert review.keys([{**FINDINGS[0], "amount": 3500000}])[0][0] == k1 != k2
    assert review.keys([{**FINDINGS[0], "amount": 3500000}])[0][1] != v1
    twice = review.keys([FINDINGS[0], FINDINGS[0]])
    assert twice[0][0] != twice[1][0]


def test_an_unchanged_finding_keeps_its_decision_and_a_changed_one_is_asked_again():
    (k1, v1), (k2, v2) = review.keys(FINDINGS)
    decisions = [{"key": k1, "version": v1, "decision": "confirmed", "reason": None, "decided_by": "a", "created_at": 1},
                 {"key": k2, "version": "old", "decision": "dismissed", "reason": "on file", "decided_by": "a", "created_at": 2}]
    one, two = review.review(FINDINGS, decisions)
    assert one["decision"] == "confirmed" and one["earlier"] is None
    assert two["decision"] is None and two["earlier"]["decision"] == "dismissed" and two["earlier"]["reason"] == "on file"
    assert review.undecided(FINDINGS, decisions) == 1
    assert review.items({"answer": "x"}) is None and review.items({"findings": []}) == []
    assert review.items({"findings": ["x", FINDINGS[0]]}) == [FINDINGS[0]]


def test_a_long_request_names_its_work_cut_at_a_word():
    from agents.ui.server import _title

    name = _title("Check the October payments for duplicates and payments over the approver's limit, and missing approvals", {}, "x")
    assert len(name) <= 80 and name.endswith("…") and name[:-1] == name[:-1].rstrip() and "approver's" in name


def plant(run_id: str, findings: list) -> None:
    (server.RUNS / run_id / "output.json").write_text(json.dumps({"summary": "s", "findings": findings, "tests_performed": []}), encoding="utf-8")


def test_findings_are_decided_one_by_one_and_signed_off_only_when_all_are(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    c.post("/api/auth/dev", json={"user": "auditor"})
    assert "note-taker" not in {a["name"] for a in c.get("/api/agents").json()}
    hidden = c.post("/api/runs", json={"agent": "note-taker", "request": "Test the payments.", "model": "test"})
    assert hidden.status_code == 400 and "no agent named" in hidden.json()["error"]
    c.post("/api/auth/dev", json={"user": "builder"})
    assert c.post("/api/agents/note-taker/share", json={"ready": True}).status_code == 403
    assert c.post("/api/agents/exception-hunter/duplicate", json={"name": "my-hunter"}).status_code == 200
    c.post("/api/auth/dev", json={"user": "admin"})
    assert c.post("/api/agents/note-taker/share", json={"ready": True}).json() == {"name": "note-taker", "ready": True}
    assert c.post("/api/agents/exception-hunter/share", json={"ready": True}).status_code == 400
    listed = {a["name"]: a for a in c.get("/api/agents").json()}
    assert (listed["my-hunter"]["made_by"], listed["my-hunter"]["copy_of"], listed["my-hunter"]["for_everyone"]) == ("Builder", "exception-hunter", False)
    assert (listed["note-taker"]["made_by"], listed["note-taker"]["ready"], listed["note-taker"]["for_everyone"]) == ("Admin", True, True)
    c.post("/api/auth/dev", json={"user": "auditor"})
    assert {"note-taker", "exception-hunter"} <= {a["name"] for a in c.get("/api/agents").json()} and "my-hunter" not in {a["name"] for a in c.get("/api/agents").json()}
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "Test the payments.", "model": "test"}).json()
    wait_for(c, run["id"])
    rid, job = run["id"], run["job"]
    plant(rid, FINDINGS)
    under = c.get(f"/api/jobs/{job}").json()["review"]
    assert under["run"] == rid and [i["decision"] for i in under["items"]] == [None, None]
    k1, k2 = (i["key"] for i in under["items"])

    refused = c.post(f"/api/runs/{rid}/accept", json={"accepted": True})
    assert refused.status_code == 400 and "decide every finding" in refused.json()["error"]
    no_reason = c.post(f"/api/jobs/{job}/decide", json={"run": rid, "key": k2, "decision": "dismissed"})
    assert no_reason.status_code == 400 and "why" in no_reason.json()["error"]
    assert c.post(f"/api/jobs/{job}/decide", json={"run": rid, "key": "nope", "decision": "confirmed"}).status_code == 400
    assert c.post(f"/api/jobs/{job}/decide", json={"run": rid, "key": k1, "decision": "maybe"}).status_code == 400
    assert c.post(f"/api/jobs/{job}/decide", json={"run": rid, "key": k1, "decision": "confirmed"}).status_code == 200
    items = c.post(f"/api/jobs/{job}/decide", json={"run": rid, "key": k2, "decision": "dismissed", "reason": "Approval on file."}).json()["items"]
    assert [(i["decision"], i["reason"], i["by"]) for i in items] == [("confirmed", None, "Auditor"), ("dismissed", "Approval on file.", "Auditor")]

    c.post("/api/auth/dev", json={"user": "builder"})
    assert c.post(f"/api/jobs/{job}/decide", json={"run": rid, "key": k1, "decision": "dismissed", "reason": "x"}).status_code == 400
    c.post("/api/auth/dev", json={"user": "auditor"})
    assert c.post(f"/api/runs/{rid}/accept", json={"accepted": True}).status_code == 200
    locked = c.post(f"/api/jobs/{job}/decide", json={"run": rid, "key": k1, "decision": "dismissed", "reason": "x"})
    assert locked.status_code == 400 and "signed off" in locked.json()["error"]

    follow = c.post("/api/runs", json={"agent": "note-taker", "request": "Use a 30-day window.", "model": "test", "parent": rid}).json()
    wait_for(c, follow["id"])
    plant(follow["id"], [FINDINGS[0], {**FINDINGS[1], "records": ["S-02", "S-04"], "amount": 120000}])
    under = c.get(f"/api/jobs/{job}").json()["review"]
    assert under["run"] == follow["id"]
    one, two = under["items"]
    assert one["decision"] == "confirmed" and two["decision"] is None and two["earlier"]["decision"] == "dismissed"
    assert next(x for x in c.get("/api/jobs").json() if x["id"] == job)["state"] == "to review"
    assert c.post(f"/api/runs/{follow['id']}/accept", json={"accepted": True}).status_code == 400
    assert c.post(f"/api/jobs/{job}/decide", json={"run": rid, "key": k1, "decision": "confirmed"}).status_code == 400

    old = c.post(f"/api/runs/{rid}/accept", json={"accepted": True})
    assert old.status_code == 400 and "latest" in old.json()["error"]
    assert c.post(f"/api/jobs/{job}/decide", json=[1]).status_code == 400

    c.post("/api/auth/dev", json={"user": "admin"})
    assert c.get(f"/api/jobs/{job}").json()["mine"] is False
    assert c.post(f"/api/jobs/{job}/decide", json={"run": follow["id"], "key": k2, "decision": "confirmed"}).status_code == 403
    assert c.post(f"/api/runs/{rid}/accept", json={"accepted": False}).status_code == 403
    assert c.post("/api/runs", json={"agent": "note-taker", "request": "More.", "parent": follow["id"]}).status_code == 403

    c.post("/api/auth/dev", json={"user": "builder"})
    assert [a["action"] for a in c.get("/api/agents/note-taker/activity").json()] == ["share_agent", "save_assistant"]
    c.post("/api/auth/dev", json={"user": "admin"})
    acts = [a["action"] for a in c.get("/api/agents/note-taker/activity").json()]
    assert {"save_assistant", "accept_run", "decide_finding"} <= set(acts)
    c.post("/api/auth/dev", json={"user": "auditor"})
    assert c.get("/api/agents/note-taker/activity").status_code == 403


def test_managing_tools_is_a_permission_a_builder_can_be_given(studio):
    c = studio(auth())
    for who, status in (("builder", 403), ("engineer", 400), ("admin", 400)):
        c.post("/api/auth/dev", json={"user": who})
        assert c.post("/api/sources/look", json={}).status_code == status, who
    c.post("/api/auth/dev", json={"user": "engineer"})
    assert c.get("/api/me").json()["user"]["permissions"] == ["tools"]
    assert c.get("/api/users").status_code == 403
    c.post("/api/auth/dev", json={"user": "admin"})
    listing = c.get("/api/users").json()
    assert listing["directory"]["mode"] == "dev" and listing["directory"]["console"] is None
    people = {u["id"]: u for u in listing["users"]}
    assert people["dev:engineer"]["permissions"] == ["tools"] and people["dev:builder"]["permissions"] == []

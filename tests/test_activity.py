import csv
import io
import time

from agents.ui.activity import as_csv, link, sentence
from tests.test_review import auth
from tests.test_users import FORM, studio, wait_for


def test_each_action_reads_as_a_sentence_and_links_to_what_it_was_about():
    work = {"note-taker/ui-1": {"job": "j-1", "title": "Payments October"}}
    said = lambda action, target=None, **detail: sentence({"action": action, "target": target, "detail": detail}, work)
    assert said("accept_run", "note-taker/ui-1", accepted=True) == "signed off “Payments October”"
    assert said("decide_finding", "note-taker/ui-1", decision="dismissed") == "dismissed a finding in “Payments October”"
    assert said("save_assistant", "note-taker", overwrite=True) == "changed the agent note-taker"
    assert said("duplicate_assistant", "exception-hunter", name="my-hunter") == "copied the agent exception-hunter as my-hunter"
    assert said("change_data_policy", "data_policy", enforce=True, changes=[{"provider": "openai", "added": ["rows"], "removed": []}]) == \
        "changed the data policy: openai may now receive rows (enforced: yes)"
    assert said("scheduled_run", "note-taker", started=False) == "skipped a scheduled run of note-taker"
    assert said("sign_in", role="admin", dev=True) == "signed in as admin (dev mode)"
    assert link({"action": "accept_run", "target": "note-taker/ui-1"}, work, {"note-taker"}) == "#work/j-1"
    assert link({"action": "save_assistant", "target": "note-taker"}, work, {"note-taker"}) == "#agent/note-taker"


def test_a_cell_a_spreadsheet_would_run_is_written_as_text():
    rows = csv.reader(io.StringIO(as_csv([{"created_at": 0, "who": "=HYPERLINK(\"x\")", "did": "+1", "action": "a", "target": "@b"}])))
    assert list(rows)[1] == ["1970-01-01 00:00:00", "'=HYPERLINK(\"x\")", "'+1", "a", "'@b"]


def test_an_admin_reads_filters_pages_and_downloads_the_log(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    assert c.post("/api/agents/note-taker/share", json={"ready": True}).status_code == 200
    c.post("/api/auth/dev", json={"user": "auditor"})
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "Say hi.", "model": "test"}).json()
    wait_for(c, run["id"])
    assert c.post(f"/api/runs/{run['id']}/accept", json={"accepted": True}).status_code == 200
    assert c.get("/api/activity").status_code == 403

    c.post("/api/auth/dev", json={"user": "admin"})
    log = c.get("/api/activity").json()
    said = [(r["who"], r["did"]) for r in log["rows"]]
    assert ("Auditor", "signed off “Say hi.”") in said and ("Auditor", "started note-taker on test: “Say hi.”") in said
    assert ("Admin", "made note-taker ready for everyone") in said and ("Admin", "created the agent note-taker") in said
    assert log["page"] == 1 and log["total"] == len(log["rows"]) and "Review and sign-off" in log["groups"] and "note-taker" in log["agents"]
    signed = next(r for r in log["rows"] if r["did"].startswith("signed off"))
    assert signed["link"] == f"#work/{run['job']}"

    mine = c.get("/api/activity", params={"who": "dev:auditor"}).json()["rows"]
    assert mine and all(r["who"] == "Auditor" for r in mine)
    assert [r["action"] for r in c.get("/api/activity", params={"what": "Runs"}).json()["rows"]] == ["start_run"]
    assert c.get("/api/activity", params={"what": "Gossip"}).status_code == 400
    later = time.time() + 3600
    assert c.get("/api/activity", params={"from": str(later)}).json()["total"] == 0
    assert c.get("/api/activity", params={"page": 2}).json()["rows"] == []

    got = c.get("/api/activity.csv", params={"what": "Review and sign-off"})
    assert got.status_code == 200 and got.headers["content-type"].startswith("text/csv") and "attachment" in got.headers["content-disposition"]
    rows = list(csv.reader(io.StringIO(got.content.decode("utf-8-sig"))))
    assert rows[0] == ["When (UTC)", "Who", "What happened", "Action", "Target"] and [r[2] for r in rows[1:]] == ["signed off “Say hi.”"]
    assert c.get("/api/activity").json()["rows"][0]["did"] == "downloaded the activity log"

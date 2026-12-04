import asyncio
import threading

import pytest
from sqlalchemy import event, select

from agents.state import JOBS, RUNS, Store
from tests.test_review import auth
from tests.test_users import FORM, studio, wait_for


def commits(store: Store) -> list:
    seen: list = []
    event.listen(store.engine, "commit", lambda conn: seen.append(1))
    return seen


@pytest.fixture
def store(tmp_path):
    return Store(f"sqlite:///{(tmp_path / 's.db').as_posix()}")


def test_a_batch_is_one_transaction_all_or_nothing(store):
    seen = commits(store)
    with store.batch():
        job = store.create_job("t", "a")
        store.add_run("a/ui-1", agent="a", model="test", job_id=job)
        with store.batch():
            store.update_run("a/ui-1", status="running")
    assert len(seen) == 1
    with pytest.raises(RuntimeError), store.batch():
        store.create_job("lost", "a")
        raise RuntimeError("half way")
    with store.engine.connect() as c:
        assert [r.title for r in c.execute(select(JOBS))] == ["t"]
    store.create_job("after", "a")
    assert len(seen) == 2


def test_a_task_or_thread_started_inside_a_batch_never_writes_through_it(store):
    leaked: list = []

    async def main():
        with store.batch():
            task = asyncio.get_running_loop().create_task(asyncio.sleep(0))
            other = threading.Thread(target=lambda: leaked.append(store._open.get()))
            other.start()
            other.join()
        await task
        late = asyncio.create_task(asyncio.to_thread(store.create_job, "late", "a"))
        return await late

    copied = {}

    async def in_task():
        copied["held"] = store._open.get()
        store.create_job("from a task", "a")

    async def run():
        with store.batch():
            t = asyncio.get_running_loop().create_task(in_task())
        await t

    asyncio.run(run())
    asyncio.run(main())
    assert copied["held"] is not None and copied["held"][1] is True
    assert leaked == [None]
    with store.engine.connect() as c:
        assert {r.title for r in c.execute(select(JOBS))} == {"from a task", "late"}


def test_a_sqlite_file_is_in_write_ahead_mode(store):
    with store.engine.connect() as c:
        assert c.exec_driver_sql("PRAGMA journal_mode").scalar().lower() == "wal"
        assert c.exec_driver_sql("PRAGMA synchronous").scalar() == 1


def test_a_start_is_one_transaction_and_its_end_one_more(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    store = c.studio.store
    seen = commits(store)
    real = store.log
    logged: list = []
    store.log = lambda *a, **k: logged.append(len(seen)) or real(*a, **k)
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "Say hi.", "model": "test"}).json()
    assert logged == [1]
    wait_for(c, run["id"])
    assert len(seen) == 4, len(seen)
    with store.engine.connect() as c2:
        row = c2.execute(select(RUNS).where(RUNS.c.id == run["id"])).first()
    assert row.status == "ok" and row.calls_recorded is not None


def test_a_start_that_fails_half_way_leaves_nothing_behind(studio, monkeypatch):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    store = c.studio.store

    def broken(*a, **k):
        raise ValueError("the disk is full")

    monkeypatch.setattr(store, "update_run", broken)
    r = c.post("/api/runs", json={"agent": "note-taker", "request": "Say hi.", "model": "test"})
    assert r.status_code == 400
    with store.engine.connect() as c2:
        assert c2.execute(select(JOBS)).first() is None and c2.execute(select(RUNS)).first() is None
    assert not c.studio.runs and not c.studio._held


def test_a_runs_outcome_is_saved_even_when_its_records_are_not(studio, monkeypatch):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    store = c.studio.store

    def broken(*a, **k):
        raise RuntimeError("no checks today")

    monkeypatch.setattr(store, "add_checks", broken)
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "Say hi.", "model": "test"}).json()
    assert wait_for(c, run["id"])["status"] == "ok"
    assert any("weren't saved" in e["error"] for e in store.errors())


def test_a_studio_run_of_an_assistant_without_tools_builds_none(studio, monkeypatch):
    import agents.runtime.local as local

    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200

    def built(ctx):
        raise AssertionError("built every tool for a run that may call none")

    monkeypatch.setattr(local, "build_local_toolsets", built)
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "Say hi.", "model": "test"}).json()
    assert wait_for(c, run["id"])["status"] == "ok"


def test_an_assistant_naming_no_skills_reads_none(monkeypatch):
    from agents.runtime import skills

    monkeypatch.setattr(skills, "available_skills", lambda pack: (_ for _ in ()).throw(AssertionError("read every skill")))
    assert skills.resolve_skills([], None) == ()


def test_every_store_write_goes_through_the_open_batch():
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path("agents/state.py").read_text(encoding="utf-8"))
    (store_class,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Store"]
    wrong = []
    for method in (n for n in store_class.body if isinstance(n, ast.FunctionDef)):
        for node in ast.walk(method):
            if isinstance(node, ast.With):
                opened = [i.context_expr.func.attr for i in node.items if isinstance(i.context_expr, ast.Call)
                          and isinstance(i.context_expr.func, ast.Attribute)
                          and ast.unparse(i.context_expr.func.value) == "self.engine"]
                if "begin" in opened and method.name not in ("batch", "_begin"):
                    wrong.append(f"{method.name}:{node.lineno} opens its own transaction; use self._begin()")
                if "connect" in opened:
                    for inner in ast.walk(node):
                        if (isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
                                and (inner.func.attr == "commit" or inner.func.attr in ("insert", "update", "delete")
                                     and isinstance(inner.func.value, ast.Name) and inner.func.value.id.isupper())):
                            wrong.append(f"{method.name}:{inner.lineno} writes on a read connection; use self._begin()")
    assert not wrong, wrong
    others = [f"{p}:{i}" for folder in ("agents", "packs", "deploy")
              for p in pathlib.Path(folder).rglob("*.py") if p.as_posix() != "agents/state.py"
              for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if ".engine.begin(" in line]
    assert not others, others


def test_inside_a_batch_no_write_runs_on_another_connection(studio):
    c = studio(auth())
    assert c.post("/api/agents/save", json=FORM).status_code == 200
    store = c.studio.store
    stray: list = []

    def check(conn, clauseelement, *rest):
        held = store._open.get()
        if held is not None and not held[1] and conn is not held[0] and getattr(clauseelement, "is_dml", False):
            stray.append(str(clauseelement)[:80])

    event.listen(store.engine, "before_execute", check)
    run = c.post("/api/runs", json={"agent": "note-taker", "request": "Say hi.", "model": "test"}).json()
    assert wait_for(c, run["id"])["status"] == "ok"
    follow = c.post("/api/runs", json={"agent": "note-taker", "request": "Again.", "model": "test", "job": run["job"]}).json()
    wait_for(c, follow["id"])
    assert not stray, stray

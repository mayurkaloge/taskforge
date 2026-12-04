"""Concurrent configuration edits: two read-modify-write cycles must not lose each other's update.

The claim under verification (brief 2b): config read-modify-write without a lock can lose updates under
concurrency. The writers' reachable call paths are synchronous end to end: the route awaits the request body
first (``policy_save`` at agents/ui/server.py:2427-2428, ``save_source`` at :2671-2674, ``remove_source`` at
:2678-2679), then the whole read -> transform -> write cycle runs with no await, no thread handoff and no other
yield point (``write_policy`` agents/runtime/data_policy.py:47-85, ``upsert_source``
agents/runtime/registry_edit.py:79-99, ``approve`` :117-175, ``remove_source`` :102-114), and every caller runs
on the Studio's one event loop (uvicorn single process, agents/ui/__main__.py:56; background work joins the same
loop, agents/ui/server.py:814, 1060, 2690; DBOS workflows run "on that loop, beside the Studio's own",
agents/ui/durable.py:34-35). A synchronous cycle on one event loop cannot be preempted mid-way, so an
interleave "between the read and the write" is not reachable. These tests pin that invariant: each drives two
edit cycles concurrently through the same seam the real routes use -- one await before the cycle starts, none
inside it -- and asserts both updates survive. If a writer ever gains an await (or a thread) between its read
and its write, they fail and a lock becomes necessary.
"""

import asyncio
import shutil

import pytest

from agents.runtime.data_policy import DEFAULT_POLICY, load_data_policy, write_policy
from agents.runtime.registry_edit import upsert_source
from agents.runtime.servers import DEFAULT_SERVERS, load_servers

AUDIT = DEFAULT_SERVERS.parents[2] / "packs" / "audit"


@pytest.fixture
def policy_path(tmp_path, monkeypatch):
    monkeypatch.delenv("DATA_POLICY_ENFORCE", raising=False)
    path = tmp_path / "data_policy.yaml"
    shutil.copy(DEFAULT_POLICY, path)
    return path


@pytest.fixture
def registry(tmp_path):
    for name in ("tool_pins.json", "data_policy.yaml"):
        shutil.copy(DEFAULT_SERVERS.parent / name, tmp_path / name)
    shutil.copy(AUDIT / "servers.yaml", tmp_path / "servers.yaml")
    tools = (AUDIT / "tools.yaml").read_text(encoding="utf-8")
    (tmp_path / "tools.yaml").write_text(tools + "\nsuggested:\n  answer: [read_text_file]\n", encoding="utf-8")
    return tmp_path


def test_interleaved_policy_edits_of_two_providers_both_survive(policy_path):
    """Two write_policy cycles on different providers, started concurrently: both providers' lists land."""

    async def both() -> None:
        async def edit(provider: str, kinds: list[str], note: str) -> None:
            await asyncio.sleep(0)  # the seam where the route awaits the request body
            write_policy({provider: kinds}, {provider: note}, True, policy_path)

        await asyncio.gather(edit("openai", ["rules", "public"], "Metadata withdrawn by the CISO, 2026-12-04."),
                             edit("anthropic", ["metadata", "rules", "public"], "Rows withdrawn by the DPO, 2026-12-04."))

    before = load_data_policy(policy_path)
    assert before.providers["openai"] == {"metadata", "rules", "public"}
    assert before.providers["anthropic"] == {"metadata", "rules", "rows", "public"}
    asyncio.run(both())
    policy = load_data_policy(policy_path)
    assert policy.providers["openai"] == {"rules", "public"}
    assert policy.providers["anthropic"] == {"metadata", "rules", "public"}
    assert policy.notes["openai"] == "Metadata withdrawn by the CISO, 2026-12-04."
    assert policy.notes["anthropic"] == "Rows withdrawn by the DPO, 2026-12-04."


def test_interleaved_source_additions_both_survive(registry):
    """Two upsert_source cycles adding different sources, started concurrently: both sources land and load."""

    async def both() -> None:
        async def add(name: str, label: str) -> None:
            await asyncio.sleep(0)  # the seam where the route awaits the request body
            upsert_source(name, {"label": label, "openapi": f"https://{name}.example/openapi.json"},
                          path=registry / "servers.yaml", tools=registry / "tools.yaml")

        await asyncio.gather(add("ledger", "Ledger API"), add("stock", "Stock API"))

    asyncio.run(both())
    servers = load_servers(registry / "servers.yaml")
    assert set(servers) >= {"ledger", "stock"}
    assert servers["ledger"].label == "Ledger API" and servers["stock"].label == "Stock API"

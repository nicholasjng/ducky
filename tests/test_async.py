"""Async execute / sql coverage (pytest-asyncio, auto mode)."""

from __future__ import annotations

import asyncio
import time

import pytest

import ducky
from ducky._core import PendingState


async def test_aexecute_basic(con):
    res = await con.aexecute("SELECT count(*) FROM range(1000)")
    assert res.fetchitem() == 1000


async def test_aexecute_with_params(con):
    res = await con.aexecute("SELECT ? + ?", [40, 2])
    assert res.fetchitem() == 42


async def test_asql_streaming_spans_chunks(con):
    res = await con.asql("SELECT * FROM range(50_000) t(i)", streaming=True)
    seen = chunks = 0
    while (chunk := res.fetch_chunk()) is not None:
        chunks += 1
        seen += len(chunk.column("i"))
    assert seen == 50_000
    assert chunks > 1, "expected the streaming result to span multiple chunks"


async def test_asql_streaming_raises_runtime_errors_when_fetched(con):
    res = await con.asql(
        "SELECT CASE WHEN i < 300000 THEN i ELSE error('boom') END AS x FROM range(500000) t(i)",
        streaming=True,
    )
    with pytest.raises(ducky.Error, match="boom"):
        res.fetchall()


async def test_aexecute_error_propagates(con):
    with pytest.raises(ducky.Error, match="no_such_table"):
        await con.aexecute("SELECT * FROM no_such_table")


async def test_aexecute_loop_stays_responsive():
    # A long query must not park the event loop.
    # A concurrent heartbeat keeps ticking at about its own cadence while the query runs off-thread.
    con = ducky.connect(threads=2)
    ticks = 0
    interval = 0.01

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(interval)
            ticks += 1

    hb = asyncio.create_task(heartbeat())
    start = time.monotonic()
    await con.aexecute("SELECT count(*) FROM range(40_000_000) t(i) WHERE i % 7 = 0")
    elapsed = time.monotonic() - start
    hb.cancel()
    # Normalized by the query's measured duration rather than a machine-speed guess.
    # A blocked loop ticks once or twice however long the query takes, which "ticks > 0" would miss.
    # 50% tolerance absorbs scheduling jitter.
    expected_min = max(1, int(elapsed / interval * 0.5))
    assert ticks >= expected_min, (
        f"event loop was blocked during the async query: {ticks} ticks over {elapsed:.3f}s "
        f"(expected >= {expected_min})"
    )


async def test_aexecute_cancellation_interrupts_and_survives():
    con = ducky.connect(threads=2)
    task = asyncio.create_task(
        con.aexecute("SELECT count(*) FROM range(10_000_000_000) t(i) WHERE i % 7 = 0")
    )
    await asyncio.sleep(0.1)  # let the query actually start
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The connection survives an interrupted query.
    res = await con.aexecute("SELECT 1")
    assert res.fetchitem() == 1


def test_execute_tasks_runs_to_completion(con):
    pending = con.make_pending("SELECT count(*) FROM range(5_000_000)")
    hops = 0
    while (state := pending.execute_tasks(0.01)) not in (
        PendingState.READY,
        PendingState.ERROR,
    ):
        hops += 1
    assert state == PendingState.READY
    assert pending.materialize().fetchitem() == 5_000_000


async def test_cancellation_keeps_event_loop_responsive():
    con = ducky.connect(threads=2)
    task = asyncio.create_task(
        con.aexecute("SELECT count(*) FROM range(10_000_000_000) t(i) WHERE i % 7 = 0")
    )
    await asyncio.sleep(0.1)
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            ticks += 1
            await asyncio.sleep(0)

    heartbeat = asyncio.create_task(ticker())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    heartbeat.cancel()
    assert ticks > 0
    assert (await con.aexecute("SELECT 1")).fetchitem() == 1


async def test_aexecute_shares_the_statement_cache_and_the_profile_sink(con):
    seen = []
    con.set_profile_sink(lambda query, tree: seen.append(query))
    for k in range(3):
        assert (await con.aexecute("SELECT ? + 1", [k])).fetchall() == [(k + 1,)]
    assert seen == ["SELECT ? + 1"] * 3
    con.set_profile_sink(None)
    # A plan that execute() cached serves aexecute(), and is replanned after a schema change.
    con.execute("CREATE TABLE t (a INTEGER)")
    con.execute("INSERT INTO t VALUES (1)")
    assert con.sql("SELECT * FROM t").fetchall() == [(1,)]
    assert (await con.asql("SELECT * FROM t")).fetchall() == [(1,)]
    con.execute("ALTER TABLE t ADD COLUMN b VARCHAR DEFAULT 'x'")
    assert (await con.asql("SELECT * FROM t")).fetchall() == [(1, "x")]
    assert con.sql("SELECT * FROM t").fetchall() == [(1, "x")]


async def test_aexecute_binds_parameters_as_execute_does(con):
    con.execute("CREATE TABLE t (a TINYINT, b FLOAT, c VARCHAR)")
    await con.aexecute("INSERT INTO t VALUES (?, ?, ?)", [1, 1.5, None])
    with pytest.raises(ducky.Error, match="unknown named parameter"):
        await con.aexecute("SELECT $a", {"b": 1})
    assert (await con.aexecute("SELECT * FROM t WHERE a = $a", {"a": 1})).fetchall() == [
        (1, 1.5, None)
    ]


@pytest.mark.parametrize("materialize", [True, False])
def test_stale_drain_leaves_next_query_alone(con, materialize):
    old = con.make_pending("SELECT 1")
    if materialize:
        assert old.materialize().fetchitem() == 1
    else:
        old.drain()
    new = con.make_pending("SELECT sum(i) FROM range(10000000) t(i)")
    old.drain()
    assert new.materialize().fetchitem() == 49_999_995_000_000


async def test_drain_during_materialize(con):
    pending = con.make_pending("SELECT sum(i % 7) FROM range(10000000000) t(i)")
    task = asyncio.create_task(asyncio.to_thread(pending.materialize))
    await asyncio.sleep(0.03)
    await asyncio.to_thread(pending.drain)
    with pytest.raises(ducky.Error, match=r"interrupted|consumed"):
        await task
    assert con.sql("SELECT 1").fetchitem() == 1

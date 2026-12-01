"""Connection pools: bounded concurrency over one database, for threads and coroutines."""

import asyncio
import threading
import time

import pytest

import ducky


@pytest.fixture
def con() -> ducky.Connection:
    con = ducky.connect()
    con.execute("CREATE TABLE t AS SELECT i FROM range(1000) r(i)")
    return con


def test_execute_runs_on_the_database(con):
    with con.pool(2) as pool:
        assert pool.execute("SELECT count(*) FROM t").fetchall() == [(1000,)]
        assert pool.execute("SELECT ? + 1", [41]).fetchall() == [(42,)]
        pool.execute("INSERT INTO t VALUES (-1)")
    assert con.sql("SELECT min(i) FROM t").fetchall() == [(-1,)]


def test_connections_are_opened_on_demand_and_reused(con):
    opened = []
    pool = con.pool(3, init=opened.append)
    assert opened == []
    with pool.connection() as a, pool.connection() as b:
        assert a is not b
    with pool.connection() as c:
        assert c is b or c is a
    assert len(opened) == 2
    pool.close()


def test_init_sets_up_each_connection(con):
    with con.pool(2, init=lambda c: c.execute("SET threads = 1")) as pool:
        assert pool.execute("SELECT current_setting('threads')").fetchall() == [(1,)]


def test_pool_outlives_the_connection_it_was_made_from(con):
    pool = con.pool(1)
    con.close()
    assert pool.execute("SELECT count(*) FROM t").fetchall() == [(1000,)]
    pool.close()


def test_size_bounds_the_borrowed_connections(con):
    pool = con.pool(2)
    a, b = pool.acquire(), pool.acquire()
    with pytest.raises(TimeoutError):
        pool.acquire(timeout=0.05)
    pool.release(a)
    assert pool.acquire(timeout=1) is a
    pool.release(a)
    pool.release(b)
    pool.close()


def test_threads_wait_their_turn(con):
    pool = con.pool(2)
    active, peak, lock = [0], [0], threading.Lock()

    def work():
        for _ in range(20):
            with pool.connection() as c:
                with lock:
                    active[0] += 1
                    peak[0] = max(peak[0], active[0])
                assert c.sql("SELECT count(*) FROM t").fetchall() == [(1000,)]
                with lock:
                    active[0] -= 1

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not any(t.is_alive() for t in threads)
    assert 1 <= peak[0] <= 2
    pool.close()


def test_a_borrower_can_hold_a_transaction(con):
    with con.pool(2) as pool:
        with pool.connection() as c:
            c.execute("BEGIN")
            c.execute("DELETE FROM t")
            assert pool.execute("SELECT count(*) FROM t").fetchall() == [(1000,)]
            c.execute("ROLLBACK")
        assert pool.execute("SELECT count(*) FROM t").fetchall() == [(1000,)]


def test_failed_init_frees_the_slot(con):
    calls = []

    def init(c):
        calls.append(c)
        if len(calls) == 1:
            raise ValueError("no")

    pool = con.pool(1, init=init)
    with pytest.raises(ValueError, match="no"):
        pool.acquire()
    assert pool.execute("SELECT 1").fetchall() == [(1,)]
    pool.close()


def test_close_refuses_borrowers_and_closes_returned_connections(con):
    pool = con.pool(1)
    held = pool.acquire()
    errors = []

    def wait():
        try:
            pool.acquire()
        except ducky.Error as e:
            errors.append(str(e))

    t = threading.Thread(target=wait)
    t.start()
    time.sleep(0.05)
    pool.close()
    t.join(5)
    assert errors
    assert "closed" in errors[0]
    assert held.sql("SELECT 1").fetchall() == [(1,)]
    pool.release(held)
    with pytest.raises(ducky.Error, match="closed"):
        held.sql("SELECT 1")
    with pytest.raises(ducky.Error, match="closed"):
        pool.execute("SELECT 1")
    pool.close()


def test_size_must_be_positive(con):
    with pytest.raises(ValueError, match="size must be"):
        con.pool(0)


async def test_aexecute_runs_queries_concurrently(con):
    # Each call waits until four are in flight, which only overlapping queries reach.
    # Queries taking turns would time out the barrier, so no duration is measured.
    together = threading.Barrier(4, timeout=30)

    def meet(a):
        together.wait()
        return a

    con.create_function("meet", meet, ["BIGINT"], "BIGINT")
    with con.pool(4) as pool:
        results = await asyncio.gather(
            *(pool.aexecute("SELECT meet(?::BIGINT)", [k]) for k in range(8))
        )
    assert [r.fetchall() for r in results] == [[(k,)] for k in range(8)]


async def test_async_borrowers_queue_without_blocking_the_loop(con):
    pool = con.pool(1)
    order = []

    async def work(k):
        async with pool.connection() as c:
            order.append(k)
            await asyncio.sleep(0.01)
            assert (await c.aexecute("SELECT ?", [k])).fetchall() == [(k,)]

    await asyncio.gather(*(work(k) for k in range(5)))
    assert order == [0, 1, 2, 3, 4]
    pool.close()


async def test_async_timeout_and_cancellation_lose_no_connection(con):
    pool = con.pool(1)
    held = await pool.aacquire()
    with pytest.raises(TimeoutError):
        await pool.aacquire(timeout=0.02)
    waiting = asyncio.ensure_future(pool.aacquire())
    await asyncio.sleep(0.01)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    pool.release(held)
    assert await pool.aacquire(timeout=1) is held
    pool.release(held)
    pool.close()


async def test_threads_and_coroutines_share_one_pool(con):
    with con.pool(2) as pool:
        counts = await asyncio.gather(
            *(asyncio.to_thread(pool.execute, "SELECT count(*) FROM t") for _ in range(4)),
            *(pool.aexecute("SELECT count(*) FROM t") for _ in range(4)),
        )
    assert [r.fetchall() for r in counts] == [[(1000,)]] * 8


def test_a_connection_its_borrower_closed_is_replaced(con):
    opened = []
    with con.pool(1, init=opened.append) as pool:
        with pool.connection() as borrowed:
            borrowed.close()
        # `with con:` closes a connection too.
        with pool.connection() as borrowed, borrowed:
            assert borrowed.sql("SELECT 1").fetchall() == [(1,)]
        assert pool.execute("SELECT count(*) FROM t").fetchall() == [(1000,)]
        assert len(opened) == 3


def test_a_waiter_opens_the_replacement_of_a_closed_connection(con):
    pool = con.pool(1)
    borrowed = pool.acquire()
    got = []
    waiter = threading.Thread(target=lambda: got.append(pool.execute("SELECT 7").fetchall()))
    waiter.start()
    while not pool._waiters:
        time.sleep(0.001)
    borrowed.close()
    pool.release(borrowed)
    waiter.join(10)
    assert got == [[(7,)]]
    pool.close()

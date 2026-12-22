"""Small Ducky queries that make result ownership costs visible across revisions."""

import mew

import ducky

QUERY = "SELECT 42::BIGINT"


@mew.benchmark(tags="lifetime", use_real_time=True, min_time=0.2)
def bench_result(state: mew.State):
    """Create, fetch and drop a result on a warm connection."""
    with ducky.connect(threads=1) as con:
        assert con.sql(QUERY).fetchitem() == 42
        for _ in state:
            con.sql(QUERY).fetchitem()


@mew.benchmark(tags="lifetime", use_real_time=True, min_time=0.2)
def bench_prepared_result(state: mew.State):
    """Reuse a plan so preparation does not mask changes to result setup."""
    with ducky.connect(threads=1) as con, con.prepare(QUERY) as stmt:
        assert stmt.execute().fetchitem() == 42
        for _ in state:
            stmt.execute().fetchitem()


@mew.benchmark(tags="lifetime", use_real_time=True, min_time=0.2)
def bench_pending_result(state: mew.State):
    """Include pending handle creation and retirement without an event loop."""
    with ducky.connect(threads=1) as con:
        assert con.make_pending(QUERY).materialize().fetchitem() == 42
        for _ in state:
            con.make_pending(QUERY).materialize().fetchitem()


@mew.benchmark(tags="lifetime", use_real_time=True, min_time=0.2)
def bench_chunk_view(state: mew.State):
    """Transfer a chunk to its NumPy owner and release the view."""
    with ducky.connect(threads=1) as con:
        query = "SELECT i FROM range(2048) t(i)"
        chunk = con.sql(query).fetch_numpy_chunk()
        assert chunk is not None
        assert chunk["i"][-1] == 2047
        del chunk
        for _ in state:
            con.sql(query).fetch_numpy_chunk()

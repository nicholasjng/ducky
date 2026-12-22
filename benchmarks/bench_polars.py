"""Measure Ducky's result and direct Arrow paths to the same Polars frame."""

import mew
import polars as pl
from _bench_fixtures import SIZES, arrow_table

import ducky

_CASES = [{"n": n, "path": path} for n in SIZES for path in ("result", "direct")]


@mew.parametrize(
    _CASES,
    ids=[f"{case['path']}-{case['n']}" for case in _CASES],
    tags="polars",
    min_time=0.25,
    use_real_time=True,
)
def bench_polars_path(state: mew.State, n: int, path: str):
    with ducky.connect() as con:
        con.execute("CREATE TABLE t (a INT, b BIGINT, c DOUBLE)")
        with con.appender("t") as app:
            app.append_arrow(arrow_table(n))
        query = "SELECT * FROM t"

        def result():
            return con.execute(query).pl()

        def direct():
            return pl.from_arrow(con.arrow(query))

        a, b = result(), direct()
        assert a.schema == b.schema
        assert a.shape == (n, 3)
        assert a.equals(b)
        del a, b
        load = result if path == "result" else direct
        for _ in state:
            load()

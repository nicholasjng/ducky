"""Chronological taxi projection and transfer. Opt in with run_vs_duckdb.py --taxi."""

import os
import sys
from pathlib import Path

import mew


@mew.benchmark(tags="taxi", use_real_time=True, min_time=0.3)
def bench_taxi_load(state: mew.State):
    if not os.environ.get("DUCKY_BENCH_TAXI"):
        state.skip_with_message("use run_vs_duckdb.py --taxi to enable the taxi download")
        return

    import jax

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    try:
        if os.environ.get("DUCKY_BENCH_ENGINE") == "duckdb":
            import taxi_duckdb as example
            from duckdb import connect
        else:
            import taxi_ducky as example

            from ducky import connect
    finally:
        sys.path.pop(0)
    with connect() as con:
        for stmt in example.prep_sql(example.TABLE, example.DEFAULT_MONTHS):
            con.execute(stmt)
        for _ in state:
            arrays = jax.block_until_ready(example.load(con))
        state.set_items_processed(state.iterations * (len(arrays[0]) + len(arrays[2])))

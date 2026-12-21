# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "duckdb>=1.5",
#     "jax>=0.10.1",
#     "numpy>=2.4.6",
# ]
# ///
"""NYC Yellow Taxi loader using duckdb-python and JAX."""

import sys
import time

import duckdb
import jax
import numpy as np
from _taxi_common import (
    DEFAULT_MONTHS,
    EPOCHS,
    FEATURE_EXPRS,
    feature_sql,
    init_params,
    prep_sql,
    report,
    train,
)

TABLE = "trips"


def load(con):
    raw = con.execute(feature_sql(TABLE)).fetchnumpy()
    # The chronological split is contiguous. Slice views avoid boolean-index copies.
    n = np.searchsorted(raw["fold"], 1)
    X = np.stack([raw[c] for c in FEATURE_EXPRS], axis=1)
    y = raw["y"]
    return jax.device_put((X[:n], y[:n], X[n:], y[n:]))


def main() -> None:
    months = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_MONTHS

    con = duckdb.connect()
    for stmt in prep_sql(TABLE, months):
        con.execute(stmt)
    n = con.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0]

    t0 = time.perf_counter()
    Xtr, ytr, Xval, yval = load(con)
    jax.block_until_ready((Xtr, ytr, Xval, yval))
    load_s = time.perf_counter() - t0

    params = init_params(jax.random.PRNGKey(0), len(FEATURE_EXPRS))

    t0 = time.perf_counter()
    params, val_mse, val_mae = train(params, Xtr, ytr, Xval, yval, epochs=EPOCHS)
    train_s = time.perf_counter() - t0

    report("duckdb-python", n, load_s, train_s, val_mse, val_mae)


if __name__ == "__main__":
    main()

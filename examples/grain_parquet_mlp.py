# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "ducky",
#     "grain>=0.2.19",
#     "jax>=0.10.1",
# ]
#
# [tool.uv.sources]
# ducky = { path = "../", editable = true }
# ///
"""Sketch: train a JAX MLP on Parquet shards, with DuckDB reading and Grain scheduling.

``tabular_mlp.py`` holds the whole dataset on the device, which is the fastest loop while it fits.
This is the step after it: the data stays on disk, in Parquet files.

The two libraries split the work where each is strong:

- DuckDB reads *blocks*. One query per shard projects the columns, computes the features,
  standardizes them, filters the fold, and returns one ``(rows, features)`` array. It runs
  with the GIL released, so Grain's reader threads scale.
- Grain schedules *elements*, and here an element is a shard, not a row. It shuffles the shard
  order per epoch, reads shards ahead on threads, cuts batches, moves them to the device, and
  can checkpoint the position.

A row-level Grain source (one ``__getitem__`` per row) would be the wrong shape for DuckDB:
a point query costs tens of microseconds before it reads anything.

Run with ``uv run examples/grain_parquet_mlp.py``, and ``--rows``/``--shards`` to scale.
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import grain
import numpy as np

import ducky

HIDDEN = (256, 128, 64)
BATCH_SIZE = 4096
LEARNING_RATE = 2e-3
N_READINGS = 16
READERS = 4  # shards read at once

# The same synthetic events as tabular_mlp.py: a label that depends on the readings non-linearly.
EVENTS_SQL = """
WITH raw AS (
    SELECT
        i,
        {readings},
        ['ios', 'android', 'web', 'tv', 'watch'][1 + (hash(i, 100) % 5)::INTEGER] AS device,
        (hash(i, 101) % 24)::INTEGER AS hour
    FROM range({lo}, {hi}) AS t(i)
)
SELECT
    *,
    (
        sin(3 * s0) * s1 + s2 * s3 - 0.5 * s4 ^ 2
        + CASE device WHEN 'ios' THEN 0.4 WHEN 'tv' THEN -0.4 ELSE 0 END
        + 0.3 * cos(2 * pi() * hour / 24)
        + 0.25 * ((hash(i, 102) % 2000) / 1000.0 - 1)
    ) > 0 AS converted
FROM raw
"""

# Feature name -> (SQL expression, standardize with train-fold statistics).
FEATURES: dict[str, tuple[str, bool]] = {
    **{f"s{k}": (f"s{k}", True) for k in range(N_READINGS)},
    "s0_x_s1": ("s0 * s1", True),
    "s2_x_s3": ("s2 * s3", True),
    "hour_sin": ("sin(2 * pi() * hour / 24)", False),
    "hour_cos": ("cos(2 * pi() * hour / 24)", False),
    **{f"is_{d}": (f"(device = '{d}')::FLOAT", False) for d in ("ios", "android", "web", "tv")},
}
TARGET = "converted::FLOAT"
# Each row's fold comes from its key, so every shard and every epoch agrees on it.
FOLDS = {"train": "hash(i, 0) % 10 < 8", "val": "hash(i, 0) % 10 = 8"}


def write_shards(directory: Path, rows: int, shards: int) -> list[str]:
    """Stand-in for the dataset you already have: ``shards`` Parquet files of events."""
    con = ducky.connect()
    readings = ", ".join(f"(hash(i, {k}) % 20000) / 10000.0 - 1 AS s{k}" for k in range(N_READINGS))
    files = []
    for s in range(shards):
        lo, hi = rows * s // shards, rows * (s + 1) // shards
        path = directory / f"events-{s:04d}.parquet"
        select = EVENTS_SQL.format(readings=readings, lo=lo, hi=hi)
        con.execute(f"COPY ({select}) TO '{path}' (FORMAT parquet)")
        files.append(str(path))
    con.close()
    return files


def train_statistics(files: list[str]) -> tuple[int, dict[str, tuple[float, float]]]:
    """Count the train fold and take each feature's mean and std, in one parallel aggregate."""
    wanted = {name: expr for name, (expr, standardize) in FEATURES.items() if standardize}
    aggregates = ", ".join(f"avg({e}), stddev_pop({e})" for e in wanted.values())
    con = ducky.connect()
    row = con.execute(
        f"SELECT count(*), {aggregates} FROM read_parquet(?) WHERE {FOLDS['train']}", [files]
    ).fetchone()
    con.close()
    assert row is not None
    stats = {name: (row[1 + 2 * k], row[2 + 2 * k] or 1.0) for k, name in enumerate(wanted)}
    return row[0], stats


def shard_query(stats: dict[str, tuple[float, float]], fold: str) -> str:
    """The query that turns one shard into one block: a FLOAT[d] feature array and a label."""
    items = []
    for name, (expr, _) in FEATURES.items():
        if name in stats:
            mean, std = stats[name]
            expr = f"(({expr}) - {mean!r}) / {std!r}"
        items.append(f"({expr})::FLOAT")
    # A fixed-size ARRAY column reaches NumPy as one (rows, d) array, with no per-column stacking.
    features = f"[{', '.join(items)}]::FLOAT[{len(items)}]"
    return f"SELECT {features} AS X, {TARGET} AS y FROM read_parquet(?) WHERE {FOLDS[fold]}"


class ShardSource:
    """A Grain random-access source whose record ``i`` is all of shard ``i``'s rows.

    It holds only strings, so it pickles, as ``mp_prefetch`` needs.
    Reader threads borrow connections from one pool, opened on first use in each process.
    A ducky connection runs one query at a time, so each reader needs its own, and on one
    database they all share DuckDB's worker threads instead of each bringing more.
    """

    def __init__(self, files: list[str], query: str, readers: int = READERS) -> None:
        self.files = files
        self.query = query
        self.readers = readers
        self._pool: ducky.Pool | None = None
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, np.ndarray]:
        with self._lock:
            if self._pool is None:
                self._pool = ducky.connect().pool(self.readers)
        # The query and the copy to NumPy both run with the GIL released.
        return self._pool.execute(self.query, [self.files[int(index)]]).to_numpy()

    def close(self) -> None:
        with self._lock:
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.close()

    def __repr__(self) -> str:  # Grain's checkpoints identify the source by its repr
        identity = hashlib.sha256(self.query.encode()).hexdigest()
        return f"ShardSource(files={len(self.files)}, query={identity})"

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k not in ("_pool", "_lock")}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._pool = None
        self._lock = threading.Lock()


def shuffle_rows(block: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Shuffle a block's rows with the generator Grain derives from the seed and the position."""
    order = rng.permutation(len(block["y"]))
    return {name: values[order] for name, values in block.items()}


def pipeline(
    source: ShardSource, *, seed: int, epochs: int | None, train: bool, device: Any
) -> grain.IterDataset:
    ds = grain.MapDataset.source(source)
    if train:
        # Seeded per epoch by repeat(): a new shard order and new row orders every epoch.
        ds = ds.seed(seed).shuffle().random_map(shuffle_rows)
    ds = ds.repeat(epochs)
    # Shards are read ahead on threads, in order. DuckDB releases the GIL while it reads.
    blocks = ds.to_iter_dataset(
        grain.ReadOptions(num_threads=READERS, prefetch_buffer_size=READERS)
    )
    # Blocks have whatever rows their shard had in the fold. Re-cut them into fixed batches,
    # so the jitted step compiles once.
    batches = grain.experimental.RebatchIterDataset(blocks, BATCH_SIZE, drop_remainder=train)
    # Two stages of prefetch: host batches, then batches already on the device.
    return grain.experimental.device_put(batches, device, cpu_buffer_size=4, device_buffer_size=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=2_000_000)
    parser.add_argument("--shards", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp

    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        files = write_shards(Path(tmp), args.rows, args.shards)
        written = time.perf_counter()
        train_rows, stats = train_statistics(files)
        if train_rows < BATCH_SIZE:
            parser.error("increase --rows to produce a full training batch")
        print(
            f"wrote {args.rows:,} rows to {len(files)} shards in {written - start:.2f} s; "
            f"train statistics in {time.perf_counter() - written:.2f} s"
        )

        device = jax.devices()[0]
        train_source = ShardSource(files, shard_query(stats, "train"))
        val_source = ShardSource(files, shard_query(stats, "val"))

        sizes = (len(FEATURES), *HIDDEN, 1)
        keys = jax.random.split(jax.random.PRNGKey(0), len(sizes) - 1)
        params = [
            (jax.random.normal(k, (m, n)) * jnp.sqrt(2.0 / m), jnp.zeros(n))
            for k, m, n in zip(keys, sizes[:-1], sizes[1:], strict=True)
        ]

        def logits(params: Any, X: jax.Array) -> jax.Array:
            for w, b in params[:-1]:
                X = jax.nn.relu(X @ w + b)
            w, b = params[-1]
            return (X @ w + b)[:, 0]

        def loss(params: Any, X: jax.Array, y: jax.Array) -> jax.Array:
            z = logits(params, X)
            return jnp.mean(jnp.logaddexp(0.0, z) - y * z)

        @jax.jit
        def step(state: Any, X: jax.Array, y: jax.Array) -> tuple[Any, jax.Array]:
            params, m, v, t = state
            value, grads = jax.value_and_grad(loss)(params, X, y)
            t = t + 1
            m = jax.tree.map(lambda a, g: 0.9 * a + 0.1 * g, m, grads)
            v = jax.tree.map(lambda a, g: 0.999 * a + 0.001 * g * g, v, grads)
            scale = LEARNING_RATE * jnp.sqrt(1 - 0.999**t) / (1 - 0.9**t)
            params = jax.tree.map(
                lambda p, a, b: p - scale * a / (jnp.sqrt(b) + 1e-8), params, m, v
            )
            return (params, m, v, t), value

        @jax.jit
        def correct(params: Any, X: jax.Array, y: jax.Array) -> jax.Array:
            return jnp.sum((logits(params, X) > 0) == (y > 0.5))

        zeros = jax.tree.map(jnp.zeros_like, params)
        state = (params, zeros, zeros, jnp.zeros((), jnp.int32))

        # One endless iterator: an "epoch" is a number of steps, as usual with Grain.
        # Its state (the position in the shuffled shard order and in the current block) is a
        # small dict: `batches.get_state()` to save, `batches.set_state(...)` to resume.
        steps_per_epoch = train_rows // BATCH_SIZE
        batches = iter(pipeline(train_source, seed=0, epochs=None, train=True, device=device))
        for e in range(args.epochs):
            start = time.perf_counter()
            total = jnp.zeros(())
            for _ in range(steps_per_epoch):
                batch = next(batches)
                state, value = step(state, batch["X"], batch["y"])
                total = total + value
            train_loss = float(total) / steps_per_epoch
            elapsed = time.perf_counter() - start

            hits = rows = 0
            for batch in pipeline(val_source, seed=0, epochs=1, train=False, device=device):
                hits += int(correct(state[0], batch["X"], batch["y"]))
                rows += len(batch["y"])
            print(
                f"epoch {e + 1:>2} | train loss {train_loss:.4f} | val acc {hits / rows:.3f} | "
                f"{steps_per_epoch * BATCH_SIZE / elapsed / 1e6:.2f} M rows/s"
            )
        # The endless iterator's readers stop with it, then the pools close their connections.
        del batches
        train_source.close()
        val_source.close()


if __name__ == "__main__":
    main()

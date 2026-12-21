"""Offline training data benchmarks. See benchmarks/README.md for the measurement protocol."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from itertools import islice
from pathlib import Path

import mew
import numpy as np

import ducky

ROWS = 65539  # exercise partial batches and uneven shards
BATCH = 256
WIDTH = 16
CONTEXT = 128
SEED = 42


@contextmanager
def corpus() -> Iterator[str]:
    """The same four local shards for each case. Generation is outside the timed loop."""
    with tempfile.TemporaryDirectory() as directory, ducky.connect() as con:
        columns = ", ".join(f"(hash(i, {k}) % 256)::FLOAT / 256 AS x{k}" for k in range(WIDTH))
        for shard in range(4):
            path = Path(directory) / f"part-{shard}.parquet"
            con.execute(f"""
                COPY (SELECT i AS id, {columns},
                    list_transform(range({CONTEXT + 1}),
                                   lambda j: (hash(i,j) % 256)::INTEGER) AS ids
                    FROM range({ROWS * shard // 4}, {ROWS * (shard + 1) // 4}) t(i))
                TO '{path}' (FORMAT parquet)
            """)
        yield f"{directory}/*.parquet"


def stream(path, *, matrix=False, shuffle=False, prefetch=0, backend="numpy"):
    x = (
        ducky.matrix({f"x{k}": ducky.feature(f"x{k}") for k in range(WIDTH)})
        if matrix
        else ducky.tensor("ids", CONTEXT + 1, dtype="i32")
    )
    return ducky.stream(
        path,
        fields={"id": ducky.vector("id", dtype="i64"), "x": x},
        key="id",
        batch_size=BATCH,
        backend=backend,
        prefetch=prefetch,
        shuffle=ducky.shuffle(16, seed=SEED) if shuffle else None,
    )


def verify(loader, width=CONTEXT + 1):
    """Verify exact coverage before timing. Exhausting the loader also warms its workers."""
    ids = []
    for batch in loader:
        assert batch["x"].shape == (len(batch["id"]), width)
        ids.append(np.asarray(batch["id"]))
    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(ROWS))


def epochs(state, loader):
    for _ in state:
        rows = sum(len(batch["id"]) for batch in loader)
        if rows != ROWS:
            raise RuntimeError(f"epoch returned {rows} rows")
    state.set_items_processed(state.iterations * ROWS)


@mew.benchmark(tags="training", use_real_time=True, min_time=0.2)
def bench_stream_matrix(state: mew.State):
    with corpus() as path:
        data = stream(path, matrix=True)
        verify(data, WIDTH)
        epochs(state, data)


@mew.parametrize(
    [
        {"shuffle": False, "prefetch": 0},
        {"shuffle": True, "prefetch": 0},
        {"shuffle": False, "prefetch": 2},
        {"shuffle": False, "prefetch": 4},
    ],
    ids=["plain", "shuffle16", "prefetch2", "prefetch4"],
    tags="training",
    use_real_time=True,
    min_time=0.2,
)
def bench_stream_tensor(state: mew.State, shuffle: bool, prefetch: int):
    with corpus() as path:
        data = stream(path, shuffle=shuffle, prefetch=prefetch)
        verify(data)
        epochs(state, data)


@mew.benchmark(tags="training", use_real_time=True, min_time=0.2)
def bench_first_batch(state: mew.State):
    with corpus() as path:
        data = stream(path)
        for _ in state:
            iterator = iter(data)
            try:
                next(iterator)
            finally:
                with state.pause():
                    iterator.close()


@mew.benchmark(tags="training", use_real_time=True, min_time=0.2)
def bench_cold_first_batch(state: mew.State):
    """Include stream construction so deferred setup cannot hide in the fixture."""
    with corpus() as path:
        for _ in state:
            data = stream(path)
            iterator = iter(data)
            try:
                next(iterator)
            finally:
                with state.pause():
                    iterator.close()
                    del iterator, data


@mew.benchmark(tags="training", use_real_time=True, min_time=0.2)
def bench_resume(state: mew.State):
    with corpus() as path:
        data = stream(path, shuffle=True)
        it = iter(data)
        for _ in range(ROWS // BATCH // 2):
            next(it)
        checkpoint = data.state_dict()
        expected = next(it)["id"]
        it.close()
        for _ in state:
            data.load_state_dict(checkpoint)
            it = iter(data)
            actual = next(it)["id"]
            with state.pause():
                it.close()
                np.testing.assert_array_equal(actual, expected)


@mew.parametrize(
    [{"workers": n} for n in (0, 2, 4)],
    ids=["0", "2", "4"],
    tags="workers",
    use_real_time=True,
    min_time=0.2,
)
def bench_stream_workers(state: mew.State, workers: int):
    from torch.utils.data import DataLoader

    with corpus() as path:
        data = stream(path, backend="torch", shuffle=True, prefetch=2)
        loader = DataLoader(
            data, batch_size=None, num_workers=workers, persistent_workers=workers > 0
        )
        verify(loader)
        epochs(state, loader)


@mew.benchmark(tags="training", use_real_time=True, min_time=0.2)
def bench_sequence_windows(state: mew.State):
    # A SQL baseline for overlapping windows. Each document has 1024 tokens.
    with ducky.connect() as con:
        con.execute("""
            CREATE TABLE tokens AS
            SELECT i // 1024 AS doc, (hash(i) % 256)::INTEGER AS token, i % 1024 AS pos
            FROM range(262144) t(i)
        """)
        query = f"""
            SELECT list(token ORDER BY pos)::INTEGER[{CONTEXT + 1}] AS ids
            FROM tokens, range(0, 1024-{CONTEXT}, {CONTEXT}) AS starts(i)
            WHERE pos BETWEEN i AND i+{CONTEXT}
            GROUP BY doc,i
        """
        for _ in state:
            windows = con.sql(query).to_numpy()["ids"]
        assert windows.shape == (256 * 7, CONTEXT + 1)
        state.set_items_processed(state.iterations * len(windows) * CONTEXT)


@mew.parametrize(
    [{"resident": True}, {"resident": False}],
    ids=["resident", "stream"],
    tags="train_step",
    min_warmup_time=0.2,
    use_real_time=True,
    min_time=0.2,
)
def bench_train_throughput(state: mew.State, resident: bool):
    _train(state, resident, 16)


@mew.parametrize(
    [{"resident": True}, {"resident": False}],
    ids=["resident", "stream"],
    tags="sustained",
    min_warmup_time=0.2,
    use_real_time=True,
    min_time=0.2,
)
def bench_train_sustained(state: mew.State, resident: bool):
    """Use every full batch to amortize iterator startup and early teardown."""
    _train(state, resident, ROWS // BATCH)


def _train(state: mew.State, resident: bool, steps: int):
    """Identical next-token updates, comparing device-resident batches with streamed ones."""
    import torch

    device = torch.device(os.environ.get("DUCKY_BENCH_DEVICE", "cpu"))
    torch.manual_seed(SEED)
    with corpus() as path:
        data = stream(path, backend="torch", prefetch=2)
        verify(data)

        def batches():
            for batch in islice(data, steps):
                yield batch["x"].to(device, dtype=torch.long)

        cached = list(batches()) if resident else None
        model = torch.nn.Sequential(torch.nn.Embedding(256, 32), torch.nn.Linear(32, 256)).to(
            device
        )
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        for _ in state:
            for ids in cached if cached is not None else batches():
                opt.zero_grad(set_to_none=True)
                logits = model(ids[:, :-1])
                loss = torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1), ids[:, 1:].reshape(-1)
                )
                loss.backward()
                opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elif device.type == "mps":
                torch.mps.synchronize()
        state.set_items_processed(state.iterations * steps * BATCH * CONTEXT)

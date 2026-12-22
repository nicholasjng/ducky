from typing import Any

import numpy as np
import pytest

import ducky

N = 10_000
SPLIT = ducky.split(0.8, seed=1)
FIELDS = {
    "X": ducky.tensor("emb", 2),
    "x": ducky.vector("x", standardize=True),
    "y": ducky.vector("y", dtype="i64"),
}


@pytest.fixture(scope="module")
def parquet_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("stream") / "data.parquet"
    ducky.connect().execute(
        f"COPY (SELECT i AS id, [i, -i]::FLOAT[2] AS emb, i::DOUBLE AS x, i % 3 AS y "
        f"FROM range({N}) t(i)) TO '{p}'"
    )
    return str(p)


@pytest.fixture(scope="module")
def parquet_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("stream_files")
    con = ducky.connect()
    for f in range(4):
        con.execute(
            f"COPY (SELECT {f} * 1000 + i AS id, ({f} * 1000 + i)::DOUBLE AS x "
            f"FROM range(1000) t(i)) TO '{d}/part{f}.parquet'"
        )
    return str(d / "*.parquet")


def ids(stream, field="X"):
    """The first X component, which is the row id, of every streamed row."""
    batches = [b[field] for b in stream]
    return np.concatenate([b[:, 0] if b.ndim == 2 else b for b in batches])


def test_sequential_matches_dataset_fold(parquet_path):
    ds = ducky.dataset(parquet_path, fields=FIELDS, split=SPLIT)
    stream = ducky.stream(parquet_path, fields=FIELDS, split=SPLIT, batch_size=256)
    batches = list(stream)
    for name in FIELDS:
        got = np.concatenate([b[name] for b in batches])
        np.testing.assert_allclose(got, ds["train"][name], rtol=1e-6)
    assert all(len(b["X"]) == 256 for b in batches[:-1])


def test_val_fold_and_drop_last(parquet_path):
    ds = ducky.dataset(parquet_path, fields=FIELDS, split=SPLIT)
    stream = ducky.stream(
        parquet_path, fields=FIELDS, split=SPLIT, fold="val", batch_size=300, drop_last=True
    )
    batches = list(stream)
    assert all(len(b["y"]) == 300 for b in batches)
    assert len(batches) == ds["val"].n_rows // 300


def test_unknown_fold_rejected(parquet_path):
    with pytest.raises(ValueError, match="unknown fold"):
        ducky.stream(parquet_path, fields=FIELDS, split=SPLIT, fold="test", batch_size=8)


@pytest.mark.parametrize("shuffle", [ducky.shuffle(4, seed=3), ducky.shuffle("global", seed=3)])
def test_shuffle_permutes_and_reshuffles_per_epoch(parquet_path, shuffle):
    plain = ids(ducky.stream(parquet_path, fields=FIELDS, split=SPLIT, batch_size=128))
    stream = ducky.stream(parquet_path, fields=FIELDS, split=SPLIT, batch_size=128, shuffle=shuffle)
    first, second = ids(stream), ids(stream)
    np.testing.assert_array_equal(np.sort(first), np.sort(plain))
    assert not np.array_equal(first, plain)
    assert not np.array_equal(first, second)
    assert stream.epoch == 2
    stream.set_epoch(0)
    np.testing.assert_array_equal(ids(stream), first)


def test_buffer_shuffle_with_buffer_smaller_than_input(parquet_path):
    # A one-batch buffer still yields every row exactly once.
    stream = ducky.stream(
        parquet_path, fields=FIELDS, batch_size=1000, shuffle=ducky.shuffle(1, seed=0)
    )
    np.testing.assert_array_equal(np.sort(ids(stream)), np.arange(N))


def test_resume_from_state_dict(parquet_path):
    kwargs: dict[str, Any] = {
        "fields": FIELDS,
        "batch_size": 256,
        "shuffle": ducky.shuffle(4, seed=5),
    }
    stream = ducky.stream(parquet_path, **kwargs)
    full = [b["X"] for b in stream]
    stream.set_epoch(0)
    it = iter(stream)
    for _ in range(3):
        next(it)
    state = stream.state_dict()
    assert state == {"epoch": 0, "batch": 3}
    it.close()

    resumed = ducky.stream(parquet_path, **kwargs)
    resumed.load_state_dict(state)
    rest = [b["X"] for b in resumed]
    assert len(rest) == len(full) - 3
    for got, want in zip(rest, full[3:], strict=True):
        np.testing.assert_array_equal(got, want)


def test_iteration_cut_short_is_not_resumed(parquet_path):
    stream = ducky.stream(parquet_path, fields=FIELDS, batch_size=256, split=SPLIT)
    full = ids(stream)
    stream.set_epoch(0)
    next(iter(stream))  # a peek, say at the batch shapes
    np.testing.assert_array_equal(ids(stream), full)
    assert stream.state_dict() == {"epoch": 1, "batch": 0}


@pytest.mark.parametrize("key", [None, "id"])
def test_shards_partition_the_fold(parquet_path, key):
    whole = ids(ducky.stream(parquet_path, fields=FIELDS, split=SPLIT, key=key, batch_size=256))
    parts = [
        ids(
            ducky.stream(
                parquet_path,
                fields=FIELDS,
                split=SPLIT,
                key=key,
                batch_size=256,
                shard=(r, 3),
                even_shards=False,
            )
        )
        for r in range(3)
    ]
    assert all(len(p) for p in parts)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.sort(whole))


def test_file_shards_partition_the_fold(parquet_dir):
    fields = {"x": ducky.vector("x", dtype="f64")}
    split = ducky.split(0.5, seed=0)
    whole = ids(ducky.stream(parquet_dir, fields=fields, split=split, key="id", batch_size=64), "x")
    parts = [
        ids(
            ducky.stream(
                parquet_dir,
                fields=fields,
                split=split,
                key="id",
                batch_size=64,
                shard=(r, 2),
                even_shards=False,
            ),
            "x",
        )
        for r in range(2)
    ]
    # Each shard reads two of the four files, so the ids split by thousands.
    assert {int(v) // 1000 for v in parts[0]} == {0, 2}
    assert {int(v) // 1000 for v in parts[1]} == {1, 3}
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.sort(whole))


@pytest.mark.parametrize("shuffle", [None, ducky.shuffle(2), ducky.shuffle("global")])
@pytest.mark.parametrize("files", [False, True])
def test_even_shards_take_the_same_steps(parquet_path, parquet_dir, files, shuffle):
    source, key = (parquet_dir, "id") if files else (parquet_path, None)
    fields = {"x": ducky.vector("x", dtype="f64")}
    whole = ids(ducky.stream(source, fields=fields, split=SPLIT, key=key, batch_size=64), "x")
    parts = []
    for r in range(3):
        stream = ducky.stream(
            source,
            fields=fields,
            split=SPLIT,
            key=key,
            batch_size=64,
            shard=(r, 3),
            shuffle=shuffle,
        )
        parts.append(ids(stream, "x"))
        parts.append(ids(stream, "x"))  # the count is cached for later epochs
    sizes = {len(p) for p in parts}
    assert len(sizes) == 1
    assert len(whole) - 3 * sizes.pop() < 3 * 64  # trimmed, but only a little
    together = np.concatenate(parts[::2])
    assert len(np.unique(together)) == len(together)
    assert set(together) <= set(whole)


def test_even_shards_keep_balanced_files(parquet_dir):
    fields = {"x": ducky.vector("x", dtype="f64")}
    parts = [
        ids(ducky.stream(parquet_dir, fields=fields, key="id", batch_size=64, shard=(r, 2)), "x")
        for r in range(2)
    ]
    assert {int(v) // 1000 for v in parts[0]} == {0, 2}
    assert len(parts[0]) == len(parts[1]) == 2000


def test_key_assigns_the_same_folds_as_dataset(parquet_dir):
    fields = {"x": ducky.vector("x", dtype="f64")}
    split = ducky.split(0.5, seed=0)
    ds = ducky.dataset(parquet_dir, fields=fields, split=split, key="id")
    for shard in [None, (0, 2)]:
        got = ids(
            ducky.stream(
                parquet_dir, fields=fields, split=split, key="id", batch_size=64, shard=shard
            ),
            "x",
        )
        assert set(got) <= set(ds["train"]["x"])
    whole = ids(ducky.stream(parquet_dir, fields=fields, split=split, key="id", batch_size=64), "x")
    np.testing.assert_array_equal(np.sort(whole), np.sort(ds["train"]["x"]))


def test_category_codes_match_dataset(parquet_path):
    fields = {"y": ducky.category("y::VARCHAR"), "id": ducky.vector("id", dtype="i64")}
    ds = ducky.dataset(parquet_path, fields=fields, split=SPLIT)
    stream = ducky.stream(parquet_path, fields=fields, split=SPLIT, fold="val", batch_size=500)
    assert stream.categories == ds.categories == {"y": ["0", "1", "2"]}
    got = np.concatenate([b["y"] for b in stream])
    np.testing.assert_array_equal(got, ds["val"]["y"])


def test_prefetch_matches_inline(parquet_path):
    kwargs: dict[str, Any] = {
        "fields": FIELDS,
        "batch_size": 512,
        "shuffle": ducky.shuffle(2, seed=0),
    }
    a = ids(ducky.stream(parquet_path, prefetch=0, **kwargs))
    b = ids(ducky.stream(parquet_path, prefetch=3, **kwargs))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("shuffle", [None, ducky.shuffle("global")])
def test_abandoning_an_iteration_stops_the_producer(parquet_path, shuffle):
    import threading

    stream = ducky.stream(parquet_path, fields=FIELDS, batch_size=16, shuffle=shuffle)
    it = iter(stream)
    next(it)
    it.close()
    assert not [t for t in threading.enumerate() if t.name == "ducky-stream"]


def test_nulls_fill_floats_and_reject_integers(tmp_path):
    p = tmp_path / "nulls.parquet"
    ducky.connect().execute(
        f"COPY (SELECT CASE WHEN i = 3 THEN NULL ELSE i END::DOUBLE AS x, "
        f"CASE WHEN i = 3 THEN NULL ELSE i END AS n FROM range(10) t(i)) TO '{p}'"
    )
    x = ids(ducky.stream(str(p), fields={"x": ducky.vector("x", dtype="f64")}, batch_size=4), "x")
    assert np.isnan(x[3])
    assert np.nansum(x) == 45 - 3
    with pytest.raises(ducky.Error, match="contains NULLs"):
        list(ducky.stream(str(p), fields={"n": ducky.vector("n", dtype="i64")}, batch_size=4))


def test_errors_propagate_from_the_producer(parquet_path):
    stream = ducky.stream(parquet_path, fields={"z": ducky.vector("no_such_column")}, batch_size=8)
    with pytest.raises(ducky.Error, match="no_such_column"):
        list(stream)


@pytest.mark.parametrize("backend", ["torch", "jax", "mlx"])
def test_backends(parquet_path, backend):
    pytest.importorskip("mlx.core" if backend == "mlx" else backend)
    stream = ducky.stream(parquet_path, fields=FIELDS, batch_size=1000, backend=backend)
    batch = next(iter(stream))
    assert tuple(batch["X"].shape) == (1000, 2)
    np.testing.assert_array_equal(
        np.asarray(batch["X"]),
        next(iter(ducky.stream(parquet_path, fields=FIELDS, batch_size=1000)))["X"],
    )


def test_dataloader_workers_shard_automatically(parquet_path):
    torch = pytest.importorskip("torch")
    stream = ducky.stream(parquet_path, fields=FIELDS, batch_size=500, backend="torch")
    assert isinstance(stream, torch.utils.data.IterableDataset)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=2)
    got = np.concatenate([b["X"][:, 0].numpy() for b in loader])
    np.testing.assert_array_equal(np.sort(got), np.arange(N))


def test_validation():
    with pytest.raises(ValueError, match="positive int or 'global'"):
        ducky.shuffle(0)
    with pytest.raises(ValueError, match="batch_size"):
        ducky.stream("x.parquet", fields=FIELDS, batch_size=0)
    with pytest.raises(ValueError, match="shard"):
        ducky.stream("x.parquet", fields={"y": ducky.vector("y")}, batch_size=1, shard=(2, 2))


@pytest.mark.parametrize("batch_size", [1, 7, 64, 100, 1000])
@pytest.mark.parametrize("drop_last", [False, True])
def test_batcher_keeps_rows_in_order_across_blocks(batch_size, drop_last):
    from ducky._stream import _Batcher

    batcher = _Batcher(batch_size, drop_last, None, None)
    sizes = [3, 100, 1, 64, 250, 7, 0, 99]
    start, out = 0, []
    for k in sizes:
        block = {"a": np.arange(start, start + k), "b": np.arange(start, start + k)[:, None] * 2.0}
        start += k
        for batch in batcher.push(block):
            assert len(batch["a"]) == batch_size
            out.append(batch)
        block["a"][:] = -1  # neither a batch nor the rows left over may alias the block
    out.extend(batcher.finish())
    rows = np.concatenate([b["a"] for b in out]) if out else np.empty(0, dtype=int)
    kept = (start // batch_size) * batch_size if drop_last else start
    assert rows.tolist() == list(range(kept))
    assert all((b["b"][:, 0] == b["a"] * 2.0).all() for b in out)


def test_close_wakes_producer_blocked_on_full_queue():
    import threading

    from ducky._stream import _prefetched

    full = threading.Event()
    finished = threading.Event()
    consumed = []

    def producer(_):
        try:
            for i in range(10):
                consumed.append(i)
                if i == 2:
                    full.set()  # batch 1 already occupies the only slot
                yield {"x": np.array([i])}
        finally:
            finished.set()

    iterator = _prefetched(producer, 1, False)
    assert next(iterator)["x"][0] == 0
    assert full.wait(5)
    iterator.close()
    assert finished.is_set()
    assert consumed == [0, 1, 2]


def test_stream_reuses_database_with_independent_cursors(parquet_path, monkeypatch):
    from ducky import _stream

    calls = []

    def opened():
        calls.append(1)
        return ducky.connect()

    monkeypatch.setattr(_stream, "connect", opened)
    data = ducky.stream(parquet_path, fields=FIELDS, batch_size=256, prefetch=0)
    first = iter(data)
    next(first)
    np.testing.assert_array_equal(ids(data), np.arange(N))
    np.testing.assert_array_equal(ids(first), np.arange(256, N))
    assert len(calls) == 1


def test_stream_pickle_reopens_database(parquet_path):
    import pickle

    data = ducky.stream(parquet_path, fields=FIELDS, batch_size=512)
    expected = ids(data)
    restored = pickle.loads(pickle.dumps(data))
    np.testing.assert_array_equal(ids(restored), expected)
    np.testing.assert_array_equal(ids(data), expected)


def test_borrowed_connection_survives_abandoned_stream(con):
    stream = ducky.stream(
        "rows", con=con, fields={"i": ducky.vector("i", dtype="i64")}, batch_size=16
    )
    con.execute("CREATE TABLE rows AS SELECT i FROM range(10000) t(i)")
    it = iter(stream)
    next(it)
    it.close()
    assert con.sql("SELECT count(*) FROM rows").fetchitem() == 10000


@pytest.mark.parametrize("drop_last", [False, True])
def test_shuffle_reuses_slots_without_changing_seeded_order(drop_last):
    from ducky._stream import _Batcher

    batcher = _Batcher(3, drop_last, 6, np.random.default_rng(42))
    start = 0
    batches = []
    for size in (2, 7, 1, 13):
        values = np.arange(start, start + size)
        block = {"id": values, "matrix": np.stack([values, -values], axis=1)}
        batches.extend(batcher.push(block))
        for column in block.values():
            column.fill(-1)
        start += size
    batches.extend(batcher.finish())
    # Reference order before slot reuse, including growth after the first draws.
    expected = [
        [0, 5, 6],
        [7, 3, 4],
        [13, 18, 21],
        [1, 12, 15],
        [2, 9, 10],
        [14, 19, 22],
        [8, 17, 20],
    ]
    if not drop_last:
        expected.append([16, 11])
    assert [b["id"].tolist() for b in batches] == expected
    for b in batches:
        np.testing.assert_array_equal(b["matrix"][:, 0], b["id"])
        np.testing.assert_array_equal(b["matrix"][:, 1], -b["id"])

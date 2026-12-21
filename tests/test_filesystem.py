import gc
import io
import re
import threading
import weakref

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fsspec.implementations.memory import MemoryFileSystem

import ducky


def memory_fs(**methods) -> MemoryFileSystem:
    """A memory filesystem with a store of its own, so tests share no files."""
    attrs = {"store": {}, "pseudo_dirs": [""], "cachable": False, **methods}
    return type("TestMemoryFileSystem", (MemoryFileSystem,), attrs)()


def parquet_bytes(table: pa.Table) -> bytes:
    buf = io.BytesIO()
    pq.write_table(table, buf, row_group_size=10_000)
    return buf.getvalue()


@pytest.fixture
def fs():
    return memory_fs()


@pytest.fixture
def con(fs):
    con = ducky.connect()
    con.register_filesystem(fs)
    yield con
    con.close()


def test_reads_a_csv(con, fs):
    fs.pipe("memory://data/a.csv", b"x,y\n1,a\n2,b\n")
    assert con.sql("SELECT * FROM read_csv('memory://data/a.csv')").fetchall() == [
        (1, "a"),
        (2, "b"),
    ]


def test_globs_parquet_shards_and_names_them_as_written(con, fs):
    for i in range(3):
        fs.pipe(f"memory://shards/p{i}.parquet", parquet_bytes(pa.table({"i": [i] * 5})))
    fs.pipe("memory://shards/notes.txt", b"not a shard")
    rows = con.sql(
        "SELECT filename, count(*), sum(i) "
        "FROM read_parquet('memory://shards/*.parquet', filename=true) GROUP BY ALL ORDER BY 1"
    ).fetchall()
    assert rows == [(f"memory://shards/p{i}.parquet", 5, 5 * i) for i in range(3)]


def test_opens_a_globbed_file_without_looking_it_up_again(con):
    looked_up = []

    def info(self, path, **kwargs):
        looked_up.append(path)
        return MemoryFileSystem.info(self, path, **kwargs)

    fs = memory_fs(info=info)
    for i in range(4):
        fs.pipe(f"memory://s/p{i}.parquet", parquet_bytes(pa.table({"i": [i]})))
    con.register_filesystem(fs, protocols="lookups")
    assert con.sql("SELECT sum(i) FROM 'lookups://s/*.parquet'").fetchitem() == 6
    assert not [p for p in looked_up if p.endswith(".parquet")]


def test_reads_large_files_on_several_threads(con, fs):
    n = 400_000
    fs.pipe("memory://big.parquet", parquet_bytes(pa.table({"i": pa.array(range(n))})))
    reads = []
    threads = set()
    cat_file = fs.cat_file

    def counting_cat_file(path, start=None, end=None, **kwargs):
        reads.append((start, end))
        threads.add(threading.get_ident())
        return cat_file(path, start=start, end=end, **kwargs)

    fs.cat_file = counting_cat_file
    con.execute("SET threads = 4")
    assert con.sql("SELECT count(*), sum(i) FROM 'memory://big.parquet'").fetchall() == [
        (n, n * (n - 1) // 2)
    ]
    # A read per column chunk, positional, from DuckDB's worker threads.
    assert len(reads) > 1
    assert all(end - start > 0 for start, end in reads)
    assert len(threads) > 1


def test_copy_writes_a_file(con, fs):
    con.execute("COPY (SELECT range AS i FROM range(1000)) TO 'memory://out/r.parquet'")
    table = pq.read_table(io.BytesIO(fs.cat_file("memory://out/r.parquet")))
    assert table.num_rows == 1000
    assert con.sql("SELECT sum(i) FROM 'memory://out/r.parquet'").fetchitem() == 499_500


def test_copy_overwrites_a_file(con, fs):
    con.execute("COPY (SELECT 1 AS i) TO 'memory://out.csv'")
    con.execute("COPY (SELECT 2 AS i) TO 'memory://out.csv'")
    assert fs.cat_file("memory://out.csv") == b"i\n2\n"


def test_copy_writes_partitions(con, fs):
    con.execute(
        "COPY (SELECT i % 3 AS k, i FROM range(30) r(i)) "
        "TO 'memory://parts' (FORMAT parquet, PARTITION_BY (k))"
    )
    assert len(fs.glob("memory://parts/*/*.parquet")) == 3
    rows = con.sql(
        "SELECT k, count(*) FROM read_parquet('memory://parts/*/*.parquet', "
        "hive_partitioning=true) GROUP BY k ORDER BY k"
    ).fetchall()
    assert rows == [(0, 10), (1, 10), (2, 10)]


def test_a_missing_file_is_not_found(con):
    with pytest.raises(
        ducky.Error, match=re.escape('No files found that match the pattern "memory://no.csv"')
    ):
        con.sql("SELECT * FROM read_csv('memory://no.csv')")


def test_an_error_of_the_filesystem_reaches_the_query(con):
    def cat_file(self, path, start=None, end=None, **kwargs):
        raise ConnectionError("storage is down")

    fs = memory_fs(cat_file=cat_file)
    fs.pipe("memory://a.csv", b"x\n1\n")
    con.register_filesystem(fs, protocols="broken")
    with pytest.raises(ducky.Error, match="storage is down"):
        con.sql("SELECT * FROM read_csv('broken://a.csv')")


def test_a_custom_protocol_names_the_filesystem(con, fs):
    fs.pipe("memory://data/a.csv", b"x\n7\n")
    con.register_filesystem(fs, protocols=["train", "eval"])
    assert con.sql("SELECT x FROM 'train://data/a.csv'").fetchitem() == 7
    assert con.sql("SELECT x FROM 'eval://data/*.csv'").fetchitem() == 7
    con.execute("COPY (SELECT 8 AS x) TO 'eval://data/b.csv'")
    assert fs.cat_file("memory://data/b.csv") == b"x\n8\n"


def test_a_protocol_registers_once(con, fs):
    with pytest.raises(ducky.Error, match="already been registered"):
        con.register_filesystem(fs)


def test_protocols_must_be_names(con, fs):
    with pytest.raises(ValueError, match="must not be empty"):
        con.register_filesystem(fs, protocols="://")
    with pytest.raises(TypeError, match="must be a str"):
        con.register_filesystem(fs, protocols=[1])


def test_every_connection_to_the_database_sees_it(con, fs):
    fs.pipe("memory://a.csv", b"x\n1\n")
    cursor = con.cursor()
    try:
        assert cursor.sql("SELECT x FROM 'memory://a.csv'").fetchitem() == 1
    finally:
        cursor.close()


def test_the_database_frees_the_filesystem_when_it_closes():
    fs = memory_fs()
    ref = weakref.ref(fs)
    con = ducky.connect()
    con.register_filesystem(fs)
    del fs
    gc.collect()
    assert ref() is not None
    con.close()
    del con
    gc.collect()
    assert ref() is None


def test_open_write_preserves_existing_bytes(fs):
    from ducky._filesystem import FsspecAdapter

    adapter = FsspecAdapter(fs)
    path = "memory://sentinel"
    with pytest.raises(FileNotFoundError):
        adapter.open_write(path, create=False, truncate=False, append=False, exclusive=False)
    assert not fs.exists(path)
    fs.pipe(path, b"sentinel")
    with pytest.raises(FileExistsError):
        adapter.open_write(path, create=True, truncate=False, append=False, exclusive=True)
    assert fs.cat_file(path) == b"sentinel"
    for create in (True, False):
        writer, size = adapter.open_write(
            path, create=create, truncate=False, append=False, exclusive=False
        )
        with writer:
            assert size == 8
            writer.write(b"S")
        assert fs.cat_file(path) == b"Sentinel"
    writer, size = adapter.open_write(
        path, create=True, truncate=False, append=True, exclusive=False
    )
    with writer:
        assert size == 8
        writer.write(b"!")
    assert fs.cat_file(path) == b"Sentinel!"


def test_exclusive_create_race_keeps_other_writer(fs, monkeypatch):
    from ducky._filesystem import FsspecAdapter

    original = fs.open

    def racing_open(path, mode):
        with original(path, "xb") as other:
            other.write(b"winner")
        return original(path, mode)

    monkeypatch.setattr(fs, "open", racing_open)
    with pytest.raises(FileExistsError):
        FsspecAdapter(fs).open_write(
            "memory://race", create=True, truncate=False, append=False, exclusive=True
        )
    assert fs.cat_file("memory://race") == b"winner"


def test_copy_writer_can_retain_buffers(con, fs, monkeypatch):
    retained = []
    original = fs.open

    class Writer:
        def __init__(self, file):
            self.file = file

        def write(self, data):
            assert isinstance(data, bytes)
            retained.append(memoryview(data)[:])
            return len(data)

        def close(self):
            self.file.close()

    monkeypatch.setattr(fs, "open", lambda path, mode: Writer(original(path, mode)))
    con.execute("COPY (SELECT i FROM range(100000) t(i) ORDER BY i) TO 'memory://retained.csv'")
    assert retained
    assert b"".join(retained) == b"i\n" + b"".join(b"%d\n" % i for i in range(100000))

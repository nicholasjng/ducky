"""Dense extraction and complete, ordered training windows on CPU."""

import mew
import numpy as np

import ducky

_CASES = [
    (kind, path) for kind in ("tokens", "series") for path in ("sql", "slices", "packed", "views")
]


@mew.parametrize(
    [{"nullable": n, "chunks": c} for n in (False, True) for c in (False, True)],
    ids=["dense", "dense-chunks", "nullable", "nullable-chunks"],
    tags="extraction",
    min_time=0.25,
    use_real_time=True,
)
def bench_extract(state: mew.State, nullable: bool, chunks: bool):
    with ducky.connect() as con:
        value = "if(i % 97 = 0 AND j = 63, NULL, j)" if nullable else "j"
        con.execute(f"""
            CREATE TABLE t AS SELECT list_transform(range(129), lambda j: {value})
                ::FLOAT[129] AS x FROM range(32768) t(i)
        """)
        query = "SELECT x FROM t"
        ref = con.sql(query).to_numpy()["x"]
        assert ref.shape == (32768, 129)
        assert np.isnan(ref).sum() == (338 if nullable else 0)
        check = con.sql(query)
        np.testing.assert_equal(
            np.concatenate([b["x"] for b in iter(lambda: check.fetch_numpy_chunk(True), None)]), ref
        )
        del ref
        for _ in state:
            result = con.sql(query)
            if chunks:
                while (batch := result.fetch_numpy_chunk(True)) is not None:
                    _ = batch["x"]
            else:
                result.to_numpy()


def setup(con, kind, path):
    tokens = kind == "tokens"
    length, stride, groups = (129, 128, 256) if tokens else (65, 4, 32)
    value = "(hash(i) % 32000)::INTEGER" if tokens else "[i,i+1,i+2,i+3]::FLOAT[4]"
    dtype = "INTEGER" if tokens else "FLOAT[4]"
    con.execute(f"""
        CREATE TABLE observations AS
        SELECT (i // 1024)::INTEGER AS g, i % 1024 AS pos, {value} AS x
        FROM range({groups * 1024}) t(i)
    """)
    sql = f"""
        WITH windows AS (
            SELECT g, pos, list(x) OVER (
                PARTITION BY g ORDER BY pos ROWS BETWEEN CURRENT ROW
                AND {length - 1} FOLLOWING
            ) AS w FROM observations
        )
        SELECT w::{dtype}[{length}] AS x FROM windows
        WHERE pos % {stride} = 0 AND pos <= {1024 - length} ORDER BY g,pos
    """
    if path in ("slices", "packed"):
        sql = f"""
            WITH sequences AS (
                SELECT g, list(x ORDER BY pos) AS xs FROM observations GROUP BY g
            )
            SELECT xs[i+1:i+{length}]::{dtype}[{length}] AS x
            FROM sequences, range(0, {1025 - length}, {stride}) starts(i)
            ORDER BY g,i
        """
    if path == "packed":
        con.execute("CREATE TABLE packed AS " + sql)
        sql = "SELECT x FROM packed"

    def batches():
        if path == "views":
            raw = con.sql("SELECT g,x FROM observations ORDER BY g,pos").to_numpy()
            yield from ducky.window_batches(
                raw["x"], groups=raw["g"], length=length, stride=stride, batch_size=256
            )
        else:
            data = con.sql(sql).to_numpy()["x"]
            for i in range(0, len(data), 256):
                yield data[i : i + 256]

    return batches, length, stride


@mew.parametrize(
    [{"kind": k, "path": p} for k, p in _CASES],
    ids=[f"{k}-{p}" for k, p in _CASES],
    tags="windows",
    min_time=0.25,
    use_real_time=True,
)
def bench_windows(state: mew.State, kind: str, path: str):
    with ducky.connect() as con:
        batches, length, stride = setup(con, kind, path)
        raw = con.sql("SELECT x FROM observations ORDER BY g,pos").to_numpy()["x"]
        expected = np.stack(
            [
                raw[i : i + length]
                for i in range(len(raw))
                if i % 1024 <= 1024 - length and i % stride == 0
            ]
        )
        np.testing.assert_array_equal(np.concatenate(list(batches())), expected)
        del expected, raw
        for _ in state:
            for batch in batches():
                assert batch.flags.c_contiguous


def peak_memory():
    import resource
    import sys

    with ducky.connect() as con:
        batches, _, _ = setup(con, *sys.argv[1:])
        size = sum(batch.nbytes for batch in batches())
        print(*sys.argv[1:], size, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    peak_memory()

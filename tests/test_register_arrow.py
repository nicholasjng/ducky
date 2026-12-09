"""Tests for Connection.register_arrow."""

import gc
import weakref

import pyarrow as pa
import pytest

import ducky


def test_pyarrow_table(con) -> None:
    tbl = pa.Table.from_pydict({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    con.register_arrow("t", tbl)
    assert con.execute("SELECT count(*) FROM t").fetchall() == [(3,)]
    assert con.execute("SELECT y, sum(x) FROM t GROUP BY y ORDER BY y").fetchall() == [
        ("a", 1),
        ("b", 2),
        ("c", 3),
    ]


def test_multi_shot(con) -> None:
    tbl = pa.Table.from_pydict({"x": list(range(10))})
    con.register_arrow("t", tbl)
    # Materialized into a table, so the second SELECT sees the same rows, not an exhausted stream.
    first = con.execute("SELECT sum(x) FROM t").fetchall()
    second = con.execute("SELECT sum(x) FROM t").fetchall()
    assert first == second == [(45,)]


def test_source_can_be_dropped(con) -> None:
    tbl = pa.Table.from_pydict({"x": [7, 8, 9]})
    con.register_arrow("t", tbl)
    del tbl
    gc.collect()
    assert con.execute("SELECT sum(x) FROM t").fetchall() == [(24,)]


def test_replace_on_reregister(con) -> None:
    con.register_arrow("t", pa.Table.from_pydict({"x": [1]}))
    con.register_arrow("t", pa.Table.from_pydict({"x": [99]}))
    assert con.execute("SELECT * FROM t").fetchall() == [(99,)]


def test_reregister_with_different_schema(con) -> None:
    con.register_arrow("t", pa.Table.from_pydict({"x": [1]}))
    assert con.execute("SELECT * FROM t").fetchall() == [(1,)]
    # A different shape under the same name must re-plan, not reuse the old plan's schema.
    con.register_arrow("t", pa.Table.from_pydict({"a": ["u"], "b": [2]}))
    assert con.execute("SELECT * FROM t").fetchall() == [("u", 2)]


def test_large_single_batch_sliced_emit(con) -> None:
    # One batch far beyond STANDARD_VECTOR_SIZE, so every window past row 0 is a zero-copy slice.
    # That includes the VARCHAR column's.
    n = 10_000
    tbl = pa.Table.from_pydict(
        {"i": list(range(n)), "s": [f"row-{j}" for j in range(n)]}
    ).combine_chunks()
    assert tbl.column("i").num_chunks == 1
    con.register_arrow("t", tbl)
    assert con.execute("SELECT count(*), sum(i) FROM t").fetchall() == [(n, n * (n - 1) // 2)]
    # Rows from a non-aligned window, materialized through a filter + sort.
    rows = con.execute("SELECT i, s FROM t WHERE i BETWEEN 5000 AND 5002 ORDER BY i").fetchall()
    assert rows == [(5000, "row-5000"), (5001, "row-5001"), (5002, "row-5002")]
    # INSERT ... SELECT pushes the sliced vectors into a table sink.
    con.execute("CREATE TABLE copy_t AS SELECT * FROM t")
    assert con.execute("SELECT count(*), min(s), max(i) FROM copy_t").fetchall() == [
        (n, "row-0", n - 1)
    ]


def test_prepared_statement_rescans_arrow_source(con) -> None:
    con.register_arrow("t", pa.Table.from_pydict({"x": [1, 2, 3]}))
    # Each execution opens a fresh stream from the registered source.
    # A plan bound once therefore stays re-executable.
    stmt = con.prepare("SELECT sum(x) FROM t")
    assert stmt.execute().fetchitem() == 6
    assert stmt.execute().fetchitem() == 6


def test_polars_dataframe(con) -> None:
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"x": [10, 20, 30, 40], "g": ["a", "a", "b", "b"]})
    con.register_arrow("p", df)
    assert con.execute("SELECT g, avg(x) FROM p GROUP BY g ORDER BY g").fetchall() == [
        ("a", 15.0),
        ("b", 35.0),
    ]


def test_rejects_non_arrow(con) -> None:
    with pytest.raises(Exception, match="__arrow_c_stream__"):
        con.register_arrow("z", 42)


@pytest.mark.parametrize(
    "name",
    ["", "1bad", "has space", "with-dash", "drop;table"],
)
def test_rejects_bad_name(name: str, con) -> None:
    with pytest.raises(Exception, match=r"(?i)(invalid|empty) table name"):
        con.register_arrow(name, pa.Table.from_pydict({"x": [1]}))


def test_large_scan_spans_many_slices(con) -> None:
    # 50k rows make the table function emit many vector-size slices.
    con.register_arrow("big", pa.table({"i": pa.array(range(50_000), pa.int64())}))
    assert con.sql("SELECT count(*) FROM big").fetchitem() == 50_000
    assert con.sql("SELECT sum(i) FROM big").fetchitem() == sum(range(50_000))
    assert con.sql("SELECT i FROM big WHERE i % 20000 = 0 ORDER BY i").fetchall() == [
        (0,),
        (20000,),
        (40000,),
    ]


def test_multi_batch_and_nested_types(con) -> None:
    b1 = pa.record_batch(
        {
            "id": pa.array([1, 2], pa.int64()),
            "tags": pa.array([["a"], ["b", "c"]], pa.list_(pa.string())),
        }
    )
    b2 = pa.record_batch(
        {"id": pa.array([3], pa.int64()), "tags": pa.array([[]], pa.list_(pa.string()))}
    )
    con.register_arrow("nested", pa.Table.from_batches([b1, b2]))
    assert con.sql("SELECT id, tags FROM nested ORDER BY id").fetchall() == [
        (1, ["a"]),
        (2, ["b", "c"]),
        (3, []),
    ]


def test_scan_joins_real_table(con) -> None:
    con.register_arrow("nums", pa.table({"i": pa.array([1, 2, 3], pa.int64())}))
    con.execute("CREATE TABLE labels (i BIGINT, label VARCHAR)")
    con.execute("INSERT INTO labels VALUES (2, 'two')")
    assert con.sql(
        "SELECT n.i, l.label FROM nums n JOIN labels l USING (i) ORDER BY n.i"
    ).fetchall() == [(2, "two")]


def test_unknown_table_still_errors(con) -> None:
    con.register_arrow("known", pa.table({"i": pa.array([1], pa.int64())}))
    with pytest.raises(ducky.Error, match=r"(?i)nonexistent"):
        con.sql("SELECT * FROM nonexistent").fetchall()


class _CountingSource:
    """Counts the streams a scan opens. ``stated`` adds the schema half of the capsule interface."""

    def __init__(self, table, stated):
        self.table, self.streams = table, 0
        if stated:
            self.__arrow_c_schema__ = table.schema.__arrow_c_schema__

    def __arrow_c_stream__(self, requested_schema=None):
        self.streams += 1
        return self.table.__arrow_c_stream__(requested_schema)


def test_a_source_that_states_its_schema_is_streamed_once_per_scan(con):
    table = pa.table({"a": [1, 2, 3], "s": ["x", "y", "z"]})
    stated, unstated = _CountingSource(table, True), _CountingSource(table, False)
    con.register_arrow("stated", stated)
    con.register_arrow("unstated", unstated)
    assert con.sql("SELECT sum(a), max(s) FROM stated").fetchall() == [(6, "z")]
    assert stated.streams == 1
    assert con.sql("SELECT sum(a), max(s) FROM stated").fetchall() == [(6, "z")]
    assert stated.streams == 2
    # Without a stated schema, planning opens a stream to read it.
    assert con.sql("SELECT sum(a) FROM unstated").fetchall() == [(6,)]
    assert unstated.streams == 2


def test_replacing_a_source_whose_destructor_scans(con):
    # The replaced object is destroyed outside the registry's lock, which its destructor needs.
    class Source:
        def __init__(self, table):
            self.table = table

        def __arrow_c_stream__(self, requested_schema=None):
            return self.table.__arrow_c_stream__(requested_schema)

        def __del__(self):
            seen.append(con.sql("SELECT count(*) FROM other").fetchall())

    seen = []
    con.register_arrow("other", pa.table({"a": [1]}))
    con.register_arrow("src", Source(pa.table({"a": [1, 2]})))
    con.register_arrow("src", pa.table({"a": [1, 2, 3]}))
    assert seen == [[(1,)]]
    assert con.sql("SELECT count(*) FROM src").fetchall() == [(3,)]


def test_registering_in_a_rolled_back_transaction_keeps_the_scan(con):
    # The scan function is the database's, and must not go with a connection's transaction.
    con.execute("BEGIN")
    con.register_arrow("t", pa.table({"x": [1]}))
    cur = con.cursor()
    assert cur.sql("SELECT count(*) FROM t").fetchall() == [(1,)]
    con.execute("ROLLBACK")
    assert con.sql("SELECT count(*) FROM t").fetchall() == [(1,)]
    con.register_arrow("u", pa.table({"x": [1, 2]}))
    assert cur.sql("SELECT count(*) FROM u").fetchall() == [(2,)]


def test_unregister_arrow_releases_the_source(con):
    source = _CountingSource(pa.table({"x": [1, 2]}), stated=True)
    ref = weakref.ref(source)
    con.register_arrow("t", source)
    del source
    cur = con.cursor()
    assert cur.sql("SELECT count(*) FROM t").fetchall() == [(2,)]
    # Another connection keeps the database's sources alive, so closing this one frees nothing.
    cur.unregister_arrow("T")
    gc.collect()
    assert ref() is None
    for c in (con, cur):
        with pytest.raises(ducky.Error, match="does not exist"):
            c.sql("SELECT count(*) FROM t")
    con.unregister_arrow("t")  # not registered: nothing to do


class _RestatedSource:
    """States one schema and streams another, as a data frame with its own string layout may."""

    def __init__(self, table, stated):
        self.table, self.stated = table, stated

    def __arrow_c_schema__(self):
        if self.stated is None:
            raise RuntimeError("no schema today")
        return self.stated.__arrow_c_schema__()

    def __arrow_c_stream__(self, requested_schema=None):
        return self.table.__arrow_c_stream__(requested_schema)


def test_a_stated_schema_may_differ_in_layout_from_the_stream(con):
    table = pa.table({"a": [1, 2], "s": pa.array(["x", "y"], pa.large_string())})
    stated = pa.schema([("a", pa.int64()), ("s", pa.string())])
    con.register_arrow("t", _RestatedSource(table, stated))
    assert con.sql("SELECT sum(a), max(s) FROM t").fetchall() == [(3, "y")]
    assert con.sql("SELECT sum(a), max(s) FROM t").fetchall() == [(3, "y")]


def test_a_stated_schema_of_other_types_is_refused(con):
    table = pa.table({"a": [1, 2]})
    con.register_arrow("t", _RestatedSource(table, pa.schema([("a", pa.string())])))
    with pytest.raises(ducky.Error, match="schema"):
        con.sql("SELECT a FROM t").fetchall()
    con.register_arrow("t", _RestatedSource(table, pa.schema([("b", pa.int64())])))
    with pytest.raises(ducky.Error, match="schema"):
        con.sql("SELECT * FROM t").fetchall()


def test_a_source_that_fails_to_state_its_schema_is_planned_from_its_stream(con):
    con.register_arrow("t", _RestatedSource(pa.table({"a": [1, 2]}), None))
    assert con.sql("SELECT sum(a) FROM t").fetchall() == [(3,)]


def test_a_scan_that_reads_no_column_counts_the_batches(con):
    schema = pa.schema([("s", pa.string()), ("x", pa.int64())])
    batches = [
        pa.record_batch([[str(i) for i in range(n)], list(range(n))], schema=schema)
        for n in (5000, 0, 1, 3000)
    ]
    con.register_arrow("t", pa.Table.from_batches(batches))
    assert con.sql("SELECT count(*) FROM t").fetchitem() == 8001
    assert con.sql("SELECT count(*) FROM (SELECT 1 FROM t LIMIT 4100)").fetchitem() == 4100
    assert con.sql("SELECT count(*), count(s), sum(x) FROM t").fetchall() == [
        (8001, 8001, sum(range(5000)) + sum(range(3000)))
    ]
    con.register_arrow("empty", pa.table({"x": pa.array([], pa.int64())}))
    assert con.sql("SELECT count(*) FROM empty").fetchitem() == 0


def test_a_parallel_scan_keeps_the_order_of_its_rows(con):
    n = 500_000
    table = pa.table({"i": range(n), "s": [str(i) for i in range(n)]})
    for source in (table, pa.Table.from_batches(table.to_batches(max_chunksize=3000))):
        con.register_arrow("t", source)
        assert con.arrow("SELECT * FROM t").equals(table)
        con.execute("CREATE OR REPLACE TABLE copy AS SELECT * FROM t")
        assert con.arrow("SELECT * FROM copy").equals(table)
        assert con.sql("SELECT i FROM t LIMIT 5 OFFSET 250000").fetchall() == [
            (i,) for i in range(250_000, 250_005)
        ]


def test_a_source_that_states_its_rows_gives_the_planner_an_estimate(con):
    con.register_arrow("t", pa.table({"x": range(5000)}))
    assert "~5,000 rows" in con.sql("EXPLAIN SELECT * FROM t").fetchall()[0][1]
    con.register_arrow("r", pa.table({"x": range(5000)}).to_reader())
    assert "5,000" not in con.sql("EXPLAIN SELECT * FROM r").fetchall()[0][1]

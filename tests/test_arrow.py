"""Arrow export and streaming."""

from __future__ import annotations

import pytest

import ducky

pytest.importorskip("pyarrow")

# One expression per combined-batch-compatible type.
_FAST_EXPRS = {
    "TINYINT": "(i % 100)::TINYINT",
    "SMALLINT": "i::SMALLINT",
    "INTEGER": "i::INTEGER",
    "BIGINT": "i::BIGINT",
    "UTINYINT": "(i % 200)::UTINYINT",
    "USMALLINT": "i::USMALLINT",
    "UINTEGER": "i::UINTEGER",
    "UBIGINT": "i::UBIGINT",
    "FLOAT": "i::FLOAT",
    "DOUBLE": "(i * 1.5)::DOUBLE",
    "DATE": "(DATE '2000-01-01' + (i || ' days')::INTERVAL)::DATE",
    "TIME": "(TIME '00:00:00' + (i * 1000 || ' microseconds')::INTERVAL)::TIME",
    "TIMESTAMP": "(TIMESTAMP '2000-01-01' + (i || ' seconds')::INTERVAL)",
    "TIMESTAMP_TZ": "(TIMESTAMP '2000-01-01' + (i || ' seconds')::INTERVAL)::TIMESTAMPTZ",
    "TIMESTAMP_S": "(TIMESTAMP '2000-01-01' + (i || ' seconds')::INTERVAL)::TIMESTAMP_S",
    "TIMESTAMP_MS": "(TIMESTAMP '2000-01-01' + (i || ' seconds')::INTERVAL)::TIMESTAMP_MS",
    "TIMESTAMP_NS": "(TIMESTAMP '2000-01-01' + (i || ' seconds')::INTERVAL)::TIMESTAMP_NS",
}

# n > STANDARD_VECTOR_SIZE (2048) so the fallback yields many chunks and the
# fast path must concatenate.
_N = 20_000


def test_arrow_batches_streams_per_chunk(con):
    import pyarrow as pa

    con.execute("CREATE TABLE t AS SELECT range AS a, range * 2 AS b FROM range(5000)")
    # Result.arrow_batches() yields a lazy RecordBatchReader, one batch per chunk.
    reader = con.sql("SELECT * FROM t").arrow_batches()
    assert isinstance(reader, pa.RecordBatchReader)
    batches = list(reader)
    assert len(batches) > 1  # 5000 rows > STANDARD_VECTOR_SIZE → multiple chunks
    assert sum(b.num_rows for b in batches) == 5000
    assert pa.Table.from_batches(batches).equals(con.sql("SELECT * FROM t").arrow())
    # Also reachable via the Connection (delegates to the current result).
    rows = sum(b.num_rows for b in con.execute("SELECT * FROM t").arrow_batches())
    assert rows == 5000


def test_arrow_reader_born_as_arrow(con):
    import pyarrow as pa

    con.execute("CREATE TABLE t AS SELECT range AS a, range * 2 AS b FROM range(20000)")
    # Connection.arrow_reader(query): DuckDB's collector assembles batches during execution.
    reader = con.arrow_reader("SELECT * FROM t", rows_per_batch=2048)
    assert isinstance(reader, pa.RecordBatchReader)
    batches = list(reader)
    assert sum(b.num_rows for b in batches) == 20000
    table = pa.Table.from_batches(batches)
    assert table.sort_by("a").equals(con.sql("SELECT * FROM t ORDER BY a").arrow())
    # A second execution reuses the cached statement and starts clean.
    again = list(con.arrow_reader("SELECT * FROM t", rows_per_batch=2048))
    assert sum(b.num_rows for b in again) == 20000


def test_arrow_reader_rejects_nonpositive_batch_size(con):
    with pytest.raises(ValueError, match="rows_per_batch must be positive"):
        con.arrow_reader("SELECT 1", rows_per_batch=0)


def test_arrow_query_overload_born_as_arrow(con):
    import pyarrow as pa

    con.execute("CREATE TABLE t AS SELECT range AS a, range * 2 AS b FROM range(20000)")
    # arrow(query) collects, while arrow() converts the current result.
    collected = con.arrow("SELECT * FROM t")
    assert isinstance(collected, pa.Table)
    converted = con.execute("SELECT * FROM t").arrow()
    assert collected.sort_by("a").equals(converted.sort_by("a"))
    assert collected.num_rows == 20000


def test_arrow_collected_parameter_binding(con):
    con.execute("CREATE TABLE t AS SELECT range AS a, range * 2 AS b FROM range(20000)")
    table = con.arrow("SELECT * FROM t WHERE a >= ? AND a < ?", [100, 200])
    assert table.num_rows == 100
    assert table.column("a").to_pylist() == list(range(100, 200))
    reader = con.arrow_reader("SELECT * FROM t WHERE a < ?", [50], rows_per_batch=16)
    assert sum(b.num_rows for b in reader) == 50
    named = con.arrow("SELECT * FROM t WHERE a = $x", {"x": 12345})
    assert named.column("b").to_pylist() == [24690]
    # A bound query then an unbound one reuses the cached statement, unbound clean.
    assert con.arrow("SELECT count(*) AS n FROM t").column("n").to_pylist() == [20000]


def test_arrow_parameters_bind_as_execute_binds_them(con):
    import datetime as dt
    import decimal
    import uuid

    import numpy as np

    params = [
        None,
        True,
        7,
        2**70,
        -(2**70),
        1.5,
        "héllo",
        b"\x00\x01",
        dt.datetime(2024, 1, 2, 3, 4, 5, 6),
        dt.datetime(2024, 1, 2, tzinfo=dt.UTC),
        dt.date(2024, 2, 29),
        dt.time(12, 34, 56, 7),
        dt.timedelta(days=2, seconds=3, microseconds=4),
        decimal.Decimal("-123.4500"),
        decimal.Decimal("NaN"),
        uuid.UUID("12345678-1234-5678-1234-567812345678"),
        np.int32(5),
    ]
    # Compare as text, which both paths render the same way.
    query = "SELECT " + ", ".join(f"${i + 1}::VARCHAR AS c{i}" for i in range(len(params)))
    row = con.arrow(query, params).to_pylist()[0]
    assert tuple(row.values()) == con.execute(query, params).fetchone()
    # An untyped NULL, not a NULL of some type.
    typeof = "SELECT typeof($1) AS t"
    assert con.arrow(typeof, [None]).column("t").to_pylist() == list(
        con.execute(typeof, [None]).fetchone()
    )


def test_arrow_takes_one_statement(con):
    with pytest.raises(ducky.Error, match="one statement"):
        con.arrow("SELECT 1; SELECT 2")


@pytest.mark.parametrize("expr", _FAST_EXPRS.values(), ids=list(_FAST_EXPRS))
def test_fast_path_equals_fallback(expr: str, con) -> None:
    # All-eligible result -> combined fast path (a single chunk).
    fast = con.execute(f"SELECT {expr} AS v FROM range({_N}) s(i)").arrow()
    # A VARCHAR column makes the result ineligible -> per-chunk fallback.
    fallback = con.execute(f"SELECT {expr} AS v, i::VARCHAR x FROM range({_N}) s(i)").arrow()

    assert fast.num_rows == _N
    assert fast.column("v").num_chunks == 1
    assert fallback.column("v").num_chunks > 1
    assert fast.column("v").combine_chunks().equals(fallback.column("v").combine_chunks())


def test_fast_path_nulls_across_chunks(con) -> None:
    # Nulls scattered across chunk boundaries must land in the right bitmap bits.
    n = 50_000
    q = f"SELECT CASE WHEN i % 11 = 0 THEN NULL ELSE i END::INT AS v FROM range({n}) s(i)"
    tbl = con.execute(q).arrow()
    assert tbl.column("v").num_chunks == 1
    assert tbl.column("v").null_count == sum(1 for i in range(n) if i % 11 == 0)
    assert tbl.column("v").to_pylist() == [None if i % 11 == 0 else i for i in range(n)]


def test_fast_path_multi_column_combined(con) -> None:
    tbl = con.execute(
        "SELECT i::INT a, (i * 2)::BIGINT b, (i * 1.5)::DOUBLE c FROM range(10000) s(i)"
    ).arrow()
    assert tbl.column("a").num_chunks == 1
    assert tbl.column("a").to_pylist()[:3] == [0, 1, 2]
    assert tbl.column("c").to_pylist()[:3] == [0.0, 1.5, 3.0]


def test_fallback_handles_strings_and_nested(con) -> None:
    # Ineligible types still export correctly via the per-chunk fallback.
    tbl = con.execute("SELECT i::VARCHAR s, [i, i + 1] AS lst FROM range(5000) s(i)").arrow()
    assert tbl.num_rows == 5000
    assert tbl.column("s").to_pylist()[:3] == ["0", "1", "2"]
    assert tbl.column("lst").to_pylist()[0] == [0, 1]


def test_empty_result_emits_no_rows(con) -> None:
    tbl = con.execute("SELECT i::INT v FROM range(10) s(i) WHERE i < 0").arrow()
    assert tbl.num_rows == 0
    assert tbl.column_names == ["v"]


def test_result_export_matches_born_as_arrow(con) -> None:
    con.execute("SET arrow_output_version='1.4'")
    con.execute("SET produce_arrow_string_view=true")
    q = (
        "SELECT i, 'v' || i s, (i * 1.5)::DECIMAL(18,3) d, [i] l, {'a': i} st, "
        "INTERVAL (i) DAY iv FROM range(5000) r(i) ORDER BY i"
    )
    exported = con.sql(q).arrow()
    assert exported.schema.field("s").type == "string_view"
    assert exported.equals(con.arrow(q))


def test_result_export_keeps_settings_and_outlives_close(con) -> None:
    import pyarrow as pa

    con.execute("SET arrow_output_version='1.4'")
    con.execute("SET produce_arrow_string_view=true")
    reader = con.sql("SELECT 'v' || i s FROM range(5000) r(i)").arrow_batches()
    con.execute("RESET produce_arrow_string_view")
    con.close()
    table = reader.read_all()
    assert table.schema.field("s").type == pa.string_view()
    assert table.num_rows == 5000


def test_arrow_reader_runs_the_query_as_it_is_read(con):
    import pyarrow as pa

    con.execute("CREATE TABLE t AS SELECT range AS a FROM range(300000)")
    reader = con.arrow_reader("SELECT a FROM t", rows_per_batch=3000)
    batches = list(reader)
    assert max(b.num_rows for b in batches) == 3000
    assert pa.Table.from_batches(batches).column("a").to_pylist() == list(range(300000))
    # A reader that is closed or dropped before its end frees the connection.
    reader = con.arrow_reader("SELECT * FROM range(10000000)", rows_per_batch=1000)
    assert reader.read_next_batch().num_rows == 1000
    with pytest.raises(ducky.Error, match="open result"):
        con.sql("SELECT 1")
    reader.close()
    assert con.sql("SELECT 42").fetchitem() == 42
    reader = con.arrow_reader("SELECT * FROM range(10000000)", rows_per_batch=1000)
    del reader
    assert con.sql("SELECT 43").fetchitem() == 43
    assert con.arrow_reader("SELECT 1 AS x WHERE false").read_all().num_rows == 0


def test_arrow_reader_reports_a_failure_and_frees_the_connection(con):
    query = "SELECT CASE WHEN range = 500000 THEN error('boom') ELSE range END FROM range(1000000)"
    reader = con.arrow_reader(query, rows_per_batch=1000)
    with pytest.raises(OSError, match="boom"):
        reader.read_all()
    assert con.sql("SELECT 44").fetchitem() == 44


def test_arrow_reader_runs_python_functions_and_reads_on_another_thread(con):
    import threading

    con.create_function("inc", lambda b: b + 1, ["BIGINT"], "BIGINT")
    reader = con.arrow_reader("SELECT inc(range) AS x FROM range(300000)", rows_per_batch=4096)
    rows = []
    thread = threading.Thread(target=lambda: rows.append(reader.read_all().num_rows))
    thread.start()
    thread.join()
    assert rows == [300000]

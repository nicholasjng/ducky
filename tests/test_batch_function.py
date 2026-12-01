# pyarrow.compute's stubs miss most kernels.
# ty: ignore[missing-attribute]
import gc
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import ducky

N = 50_000


@pytest.fixture
def con():
    con = ducky.connect()
    con.execute("CREATE TABLE t AS SELECT i, 'r' || i AS s FROM range(?) r(i)", [N])
    yield con
    con.close()


def test_maps_each_chunk_of_a_table(con):
    sizes = []

    def double(rb):
        sizes.append(rb.num_rows)
        assert rb.schema.names == ["i", "s"]
        return pa.record_batch({"i2": pc.multiply(rb["i"], 2), "s": rb["s"]})

    con.create_batch_function("double", double, {"i2": "BIGINT", "s": "VARCHAR"})
    rows = con.sql("SELECT count(*), sum(i2), min(s) FROM double((SELECT i, s FROM t))").fetchall()
    assert rows == [(N, 2 * sum(range(N)), "r0")]
    assert sum(sizes) == N
    assert len(sizes) > 1


def test_result_may_have_more_rows_than_a_vector(con):
    # 5 rows out for each row in: every chunk's result spans several output chunks.
    con.create_batch_function(
        "explode", lambda rb: {"i": np.repeat(rb["i"].to_numpy(), 5)}, {"i": "BIGINT"}
    )
    rows = con.sql("SELECT count(*), sum(i), count(DISTINCT i) FROM explode((SELECT i FROM t))")
    assert rows.fetchall() == [(5 * N, 5 * sum(range(N)), N)]


def test_result_may_have_fewer_rows_or_none(con):
    def evens(rb):
        if rb["i"][0].as_py() == 0:
            return None  # no rows for the first chunk
        return rb.filter(pc.equal(pc.bit_wise_and(rb["i"], 1), 0)).select(["i"])

    con.create_batch_function("evens", evens, {"i": "BIGINT"})
    skipped = con.sql("SELECT count(*) FROM t WHERE i % 2 = 0").fetchitem()
    kept = con.sql("SELECT count(*), max(i % 2) FROM evens((SELECT i FROM t))").fetchall()
    assert 0 < kept[0][0] < skipped
    assert kept[0][1] == 0
    assert con.sql("SELECT count(*) FROM evens((SELECT i FROM t WHERE false))").fetchitem() == 0


def test_result_is_matched_by_name_and_cast_to_the_declared_types(con):
    def swapped(rb):
        return pa.table({"s": rb["s"], "i": pc.cast(rb["i"], pa.int32())})

    con.create_batch_function("swapped", swapped, {"i": "BIGINT", "s": "VARCHAR"})
    result = con.sql("SELECT * FROM swapped((SELECT * FROM t WHERE i < 3)) ORDER BY i")
    assert result.types == ["BIGINT", "VARCHAR"]
    assert result.fetchall() == [(0, "r0"), (1, "r1"), (2, "r2")]


def test_composes_with_the_rest_of_a_query(con):
    con.create_batch_function("inc", lambda rb: {"i": pc.add(rb["i"], 1)}, {"i": "BIGINT"})
    sql = "SELECT t.s FROM inc((SELECT i FROM t WHERE i < 2)) AS m JOIN t ON t.i = m.i ORDER BY 1"
    assert con.sql(sql).fetchall() == [("r1",), ("r2",)]
    # A cursor sees the function too, since it is the database's.
    assert con.cursor().sql("SELECT sum(i) FROM inc((SELECT 1 AS i))").fetchitem() == 2


def test_nulls_and_nested_types_round_trip(con):
    con.create_batch_function("same", lambda rb: rb, {"x": "INTEGER[]", "y": "DOUBLE"})
    values = "(VALUES ([1, 2], 1.5), (NULL, NULL), ([], 2.5)) v(x, y)"
    rows = con.sql(f"SELECT * FROM same((SELECT * FROM {values}))").fetchall()
    assert sorted(rows, key=repr) == sorted([([1, 2], 1.5), (None, None), ([], 2.5)], key=repr)


def test_errors_surface_with_the_python_traceback(con):
    con.create_batch_function("boom", lambda rb: 1 / 0, {"i": "BIGINT"})
    with pytest.raises(ducky.Error, match="ZeroDivisionError"):
        con.sql("SELECT * FROM boom((SELECT 1 AS i))").fetchall()
    con.create_batch_function("wrong", lambda rb: {"other": rb["i"]}, {"i": "BIGINT"})
    with pytest.raises(ducky.Error, match="batch function error"):
        con.sql("SELECT * FROM wrong((SELECT 1 AS i))").fetchall()
    # The connection still works.
    assert con.sql("SELECT 1").fetchitem() == 1


def test_registration_validates_its_arguments(con):
    with pytest.raises(ducky.Error, match="non-empty dict"):
        con.create_batch_function("f", lambda rb: rb, {})
    with pytest.raises(ducky.Error, match="invalid DuckDB type"):
        con.create_batch_function("f", lambda rb: rb, {"i": "NOT_A_TYPE"})
    with pytest.raises(ducky.Error, match="name"):
        con.create_batch_function("", lambda rb: rb, {"i": "BIGINT"})


def test_callable_is_released_with_the_database():
    class Model:
        def __call__(self, rb):
            return rb

    con = ducky.connect()
    model = Model()
    ref = weakref.ref(model)
    con.create_batch_function("m", model, {"i": "BIGINT"})
    del model
    assert con.sql("SELECT * FROM m((SELECT 7::BIGINT AS i))").fetchall() == [(7,)]
    con.close()
    del con
    gc.collect()
    assert ref() is None

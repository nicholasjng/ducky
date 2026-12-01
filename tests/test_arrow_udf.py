# pyarrow.compute's stubs miss most kernels.
# ty: ignore[missing-attribute]
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import ducky


def test_varchar_in_out(con):
    con.create_arrow_function("up", pc.utf8_upper, parameters=["VARCHAR"], return_type="VARCHAR")
    rows = con.sql("SELECT up(x) FROM (VALUES ('hi'), ('there'), (NULL)) t(x)").fetchall()
    assert rows == [("HI",), ("THERE",), (None,)]


def test_return_schema_follows_arrow_settings(con):
    # The result is cast to the return type's Arrow type, which the settings change.
    con.create_arrow_function("up", pc.utf8_upper, parameters=["VARCHAR"], return_type="VARCHAR")
    assert con.sql("SELECT up('a')").fetchall() == [("A",)]
    con.execute("SET arrow_large_buffer_size = true")
    assert con.sql("SELECT up('b')").fetchall() == [("B",)]
    con.execute("SET arrow_large_buffer_size = false")
    assert con.sql("SELECT up('c')").fetchall() == [("C",)]


def test_multi_arg_positional(con):

    def concat(a, b):
        return pc.binary_join_element_wise(a, b, "-")

    con.create_arrow_function(
        "join_dash", concat, parameters=["VARCHAR", "VARCHAR"], return_type="VARCHAR"
    )
    [(v,)] = con.sql("SELECT join_dash('foo', 'bar')").fetchall()
    assert v == "foo-bar"


def test_list_output(con):

    def to_pair(x):
        return pa.ListArray.from_arrays(
            pa.array([0, 2, 4, 6], type=pa.int32()),
            pa.compute.cast(
                pa.concat_arrays([pa.array([v, v + 1]) for v in x.to_pylist()]),
                pa.int64(),
            ),
        )

    con.create_arrow_function("pair", to_pair, parameters=["BIGINT"], return_type="BIGINT[]")
    rows = con.sql("SELECT pair(i) FROM range(3) t(i) ORDER BY i").fetchall()
    assert rows == [([0, 1],), ([1, 2],), ([2, 3],)]


def test_struct_output(con):

    def split(x):
        lo = pc.bit_wise_and(x, pa.scalar(0xFFFF, type=pa.int64()))
        hi = pc.shift_right(x, pa.scalar(16, type=pa.int64()))
        return pa.StructArray.from_arrays([lo, hi], ["lo", "hi"])

    con.create_arrow_function(
        "split", split, parameters=["BIGINT"], return_type="STRUCT(lo BIGINT, hi BIGINT)"
    )
    [(v,)] = con.sql("SELECT split(CAST(70000 AS BIGINT))").fetchall()
    assert v == {"lo": 70000 & 0xFFFF, "hi": 70000 >> 16}


def test_decimal_round_trip(con):

    def add_tax(x):
        return pc.multiply(x, pa.scalar(Decimal("1.10"), type=pa.decimal128(5, 2)))

    con.create_arrow_function(
        "tax", add_tax, parameters=["DECIMAL(5,2)"], return_type="DECIMAL(7,4)"
    )
    [(v,)] = con.sql("SELECT tax(CAST(10.00 AS DECIMAL(5,2)))").fetchall()
    assert v == Decimal("11.0000")


def test_widened_return_is_cast_to_declared_type(con):
    def add_tax(x):
        return pc.multiply(x, pa.scalar(Decimal("1.10"), type=pa.decimal128(5, 2)))

    con.create_arrow_function(
        "tax_many", add_tax, parameters=["DECIMAL(5,2)"], return_type="DECIMAL(7,4)"
    )
    rows = con.sql(
        "SELECT tax_many(CAST(v AS DECIMAL(5,2))) "
        "FROM (VALUES (10.00), (20.00), (30.00), (40.00)) t(v)"
    ).fetchall()
    assert [r[0] for r in rows] == [
        Decimal("11.0000"),
        Decimal("22.0000"),
        Decimal("33.0000"),
        Decimal("44.0000"),
    ]


def test_chunk_boundary(con):
    n = 5000
    con.create_arrow_function(
        "len_py", pc.utf8_length, parameters=["VARCHAR"], return_type="INTEGER"
    )
    arr = con.sql(f"SELECT len_py(CAST(i AS VARCHAR)) AS v FROM range({n}) t(i)").to_numpy()["v"]
    expected = np.array([len(str(i)) for i in range(n)], dtype=np.int32)
    np.testing.assert_array_equal(arr, expected)


def test_dict_named_params(con):

    def concat(cols):
        assert list(cols.keys()) == ["a", "b"]
        return pc.binary_join_element_wise(cols["a"], cols["b"], "-")

    con.create_arrow_function(
        "join_dash", concat, parameters={"a": "VARCHAR", "b": "VARCHAR"}, return_type="VARCHAR"
    )
    [(v,)] = con.sql("SELECT join_dash('foo', 'bar')").fetchall()
    assert v == "foo-bar"


def test_record_batch_mode(con):

    def upper(rb):
        assert isinstance(rb, pa.RecordBatch)
        return pc.utf8_upper(rb.column(0))

    con.create_arrow_function(
        "up_rb", upper, parameters=["VARCHAR"], return_type="VARCHAR", record_batch=True
    )
    rows = con.sql("SELECT up_rb(x) FROM (VALUES ('hi'), (NULL)) t(x)").fetchall()
    assert rows == [("HI",), (None,)]


def test_record_batch_schema_names_with_dict_params(con):

    def concat(rb):
        assert rb.schema.names == ["a", "b"]
        return pc.binary_join_element_wise(rb.column("a"), rb.column("b"), "-")

    con.create_arrow_function(
        "join_dash_rb",
        concat,
        parameters={"a": "VARCHAR", "b": "VARCHAR"},
        return_type="VARCHAR",
        record_batch=True,
    )
    [(v,)] = con.sql("SELECT join_dash_rb('foo', 'bar')").fetchall()
    assert v == "foo-bar"


def test_empty_parameters_errors(con):
    with pytest.raises(ducky.Error, match="at least one parameter"):
        con.create_arrow_function("f", lambda x: x, parameters=[], return_type="VARCHAR")


def test_invalid_type_errors(con):
    with pytest.raises(ducky.Error, match="invalid"):
        con.create_arrow_function(
            "f", lambda x: x, parameters=["NOT_A_TYPE"], return_type="VARCHAR"
        )


def test_user_exception_propagates(con):

    def boom(x):
        raise ValueError("nope")

    con.create_arrow_function("boom", boom, parameters=["VARCHAR"], return_type="VARCHAR")
    with pytest.raises(ducky.Error, match="nope"):
        con.sql("SELECT boom('hi')").fetchall()


def test_wrong_row_count_errors(con):

    def shrink(x):
        return x.slice(0, 1)

    con.create_arrow_function("shrink", shrink, parameters=["VARCHAR"], return_type="VARCHAR")
    with pytest.raises(ducky.Error, match="rows; expected"):
        con.sql("SELECT shrink(x) FROM (VALUES ('a'), ('b'), ('c')) t(x)").fetchall()


def test_arrow_udf_constant_arguments(con):
    con.create_arrow_function("add", pc.add, parameters=["BIGINT", "BIGINT"], return_type="BIGINT")
    assert con.sql("SELECT add(2, 3)").fetchall() == [(5,)]
    assert con.sql("SELECT sum(add(i, 7)) FROM range(5000) t(i)").fetchall() == [
        (sum(range(5000)) + 7 * 5000,)
    ]


def test_arrow_udf_type_created_in_the_open_transaction(con):
    con.execute("BEGIN")
    con.execute("CREATE TYPE mood AS ENUM ('sad', 'happy')")
    con.create_arrow_function(
        "label", lambda m: m.cast("string"), parameters=["mood"], return_type="VARCHAR"
    )
    assert con.sql("SELECT label('happy'::mood)").fetchall() == [("happy",)]
    con.execute("COMMIT")

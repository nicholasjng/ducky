import pytest

import ducky

pl = pytest.importorskip("polars")


@pytest.mark.parametrize("n", [0, 4097])
def test_direct_polars_matches_result(con, n):
    from polars.testing import assert_frame_equal

    query = """
        SELECT i, CASE WHEN i % 2 = 0 THEN 'café' END AS label,
               [i, NULL] AS items, {'value': i} AS record
        FROM range(?) t(i) ORDER BY i
    """
    assert_frame_equal(con.pl(query, [n]), con.execute(query, [n]).pl())


def test_direct_polars_preserves_cursor(con):
    con.execute("SELECT i FROM range(3) t(i) ORDER BY i")
    assert con.fetchone() == (0,)
    assert con.pl(query="SELECT $x", parameters={"x": 42}).item() == 42
    with pytest.raises(ducky.Error, match="one statement"):
        con.pl("SELECT 1; SELECT 2")
    assert con.pl(True).collect()["i"].to_list() == [1, 2]


def test_direct_polars_lazy_executes_once(con):
    con.execute("CREATE TABLE t (i INTEGER)")
    frame = con.pl("INSERT INTO t VALUES (?) RETURNING i", (7,), lazy=True)
    assert isinstance(frame, pl.LazyFrame)
    assert con.pl("SELECT count(*) FROM t").item() == 1
    assert frame.collect().item() == frame.collect().item() == 7
    assert con.pl("SELECT count(*) FROM t").item() == 1

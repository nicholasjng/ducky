"""SQL scripts share a connection and expose only the final result."""

import pytest

import ducky


def test_script_repeats_prefix_and_binds_final_statement(con):
    con.execute("CREATE TABLE t(s VARCHAR)")
    script = """
        INSERT INTO t VALUES ('a;b'); -- ignore ; here
        SELECT * FROM range(10000);
        SELECT count(*) FROM t WHERE s = ?; /* trailing ; */
    """
    for count in (1, 2):
        assert con.execute(script, ["a;b"]) is con
        assert con.fetchone() == (count,)


@pytest.mark.parametrize("method", ["sql", "query"])
def test_script_streams_last_statement(con, method):
    result = getattr(con, method)(
        "CREATE TEMP TABLE t AS FROM range(5000) r(i); SELECT i + $n FROM t ORDER BY i",
        True,
        parameters={"n": 2},
    )
    assert result.fetchall() == [(i,) for i in range(2, 5002)]


def test_script_error_stops_before_next_write(con):
    con.execute("CREATE TABLE t(i INTEGER)")
    with pytest.raises(ducky.Error, match="bad row"):
        con.execute("""
            INSERT INTO t VALUES (1);
            SELECT CASE WHEN i = 9999 THEN error('bad row') ELSE i END FROM range(10000) r(i);
            INSERT INTO t VALUES (2)
        """)
    assert con.sql("FROM t").fetchall() == [(1,)]


def test_script_respects_explicit_transaction(con):
    con.execute("CREATE TABLE t(i INTEGER)")
    with pytest.raises(ducky.Error, match="bad row"):
        con.sql("BEGIN; INSERT INTO t VALUES (1); SELECT error('bad row')")
    con.execute("ROLLBACK")
    assert con.sql("FROM t").fetchall() == []


def test_script_rejects_prefix_parameters(con):
    with pytest.raises(ducky.Error, match="parameters"):
        con.execute("SELECT ?; SELECT ?", [1])


def test_script_syntax_error_and_empty_input(con):
    with pytest.raises(ducky.Error, match="Parser Error"):
        con.sql("SELECT 1; SELECT FROM")
    with pytest.raises(ducky.Error, match="no statement"):
        con.execute("; -- empty")


def test_single_statement_apis_do_not_run_prefix(con):
    con.execute("CREATE TABLE t(i INTEGER)")
    script = "INSERT INTO t VALUES (1); SELECT 2"
    with pytest.raises(ducky.Error, match="one statement"):
        con.prepare(script)
    with pytest.raises(ducky.Error, match="one statement"):
        con.executemany(script, [()])
    assert con.sql("FROM t").fetchall() == []

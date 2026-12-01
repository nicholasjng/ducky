"""Tests for the `ducky.profile` context manager and `ducky.format_profiling_info`."""

from __future__ import annotations

import os
import sys

import pytest

import ducky


def test_profile_snapshots_info_on_exit(con):
    with ducky.profile(con) as p:
        con.execute("SELECT count(*) FROM range(1000)").fetchall()
    # Snapshot was taken before settings reset, so .info survives the with-block.
    assert p.info is not None
    assert "metrics" in p.info
    assert "children" in p.info


def test_profile_restores_settings_after_block(con):
    assert con.execute("SELECT current_setting('enable_profiling')").fetchitem() is None
    assert con.execute("SELECT current_setting('profiling_mode')").fetchitem() is None

    with ducky.profile(con):
        assert con.execute("SELECT current_setting('enable_profiling')").fetchitem() == "no_output"

    assert con.execute("SELECT current_setting('enable_profiling')").fetchitem() is None
    assert con.execute("SELECT current_setting('profiling_mode')").fetchitem() is None


def test_profile_preserves_prior_user_setting(con):
    # A prior user enable_profiling is restored on exit rather than blindly unset.
    con.execute("SET enable_profiling='query_tree'")
    with ducky.profile(con):
        assert con.execute("SELECT current_setting('enable_profiling')").fetchitem() == "no_output"
    assert con.execute("SELECT current_setting('enable_profiling')").fetchitem() == "query_tree"
    # Tidy up so this test doesn't pollute global state for parallel runs.
    con.execute("RESET enable_profiling")


def test_profile_detailed_mode_unlocks_extra_metrics(con):
    with ducky.profile(con, mode="detailed") as p:
        con.execute("SELECT count(*) FROM range(10_000)").fetchall()

    def all_keys(node):
        keys = set(node["metrics"].keys())
        for c in node["children"]:
            keys |= all_keys(c)
        return keys

    keys = all_keys(p.info)
    # Detailed mode reliably surfaces these.
    # The standard set lacks cpu_time on operators below the summary.
    assert "cpu_time" in keys
    assert "intermediate_rows" in keys


def test_profile_restores_on_exception(con):
    with pytest.raises(RuntimeError, match="boom"), ducky.profile(con):
        raise RuntimeError("boom")
    assert con.execute("SELECT current_setting('enable_profiling')").fetchitem() is None


def test_profile_result_does_not_pin_connection(con):
    # A long-lived ProfileResult must not keep a transient connection open.
    # Connection has no weakref support, hence the refcount check.
    before = sys.getrefcount(con)
    with ducky.profile(con) as p:
        con.execute("SELECT 1").fetchall()
    assert p._con is None
    after = sys.getrefcount(con)
    assert after == before, f"profile leaked a reference (before={before}, after={after})"


def test_profile_result_refresh_after_exit_raises(con):
    with ducky.profile(con) as p:
        con.execute("SELECT 1").fetchall()
    with pytest.raises(RuntimeError, match="inside the"):
        p.refresh()


def test_profile_refresh_inside_block_overwrites_info(con):
    with ducky.profile(con) as p:
        con.execute("SELECT 1").fetchall()
        first = p.refresh()
        assert first is not None
        con.execute("SELECT 2").fetchall()
        second = p.refresh()
        assert second is not None
        # Different queries produce distinct trees (SQL text differs in summary).
        first_summary = next((c for c in first["children"] if "sql" in c["metrics"]), None)
        second_summary = next((c for c in second["children"] if "sql" in c["metrics"]), None)
        assert first_summary
        assert second_summary
        assert first_summary["metrics"]["sql"] != second_summary["metrics"]["sql"]


def test_format_profiling_info_none_message():
    out = ducky.format_profiling_info(None)
    assert "profiling not enabled" in out
    assert "ducky.profile(con)" in out


def test_format_profiling_info_renders_operator_tree(con):
    with ducky.profile(con) as p:
        con.execute("SELECT count(*) FROM range(1000) t(i) WHERE i % 3 = 0").fetchall()

    rendered = str(p)
    assert rendered.startswith("SQL: ")
    assert "total=" in rendered
    assert "RESULT_COLLECTOR" in rendered
    # range() expands to a TABLE_SCAN-like node.
    assert "SCAN" in rendered or "TABLE_FUNCTION" in rendered or "GENERATE" in rendered


def test_format_profiling_info_str_equals_function(con):
    with ducky.profile(con) as p:
        con.execute("SELECT 42").fetchall()
    assert str(p) == ducky.format_profiling_info(p.info)


def test_set_profile_sink_fires_per_query(con):
    captured: list[tuple[str, dict]] = []
    con.set_profile_sink(lambda sql, info: captured.append((sql, info)))
    con.execute("SELECT 1").fetchall()
    con.execute("SELECT count(*) FROM range(100) t(i)").fetchall()
    assert len(captured) == 2
    sqls = [c[0] for c in captured]
    assert sqls == ["SELECT 1", "SELECT count(*) FROM range(100) t(i)"]
    for _, info in captured:
        assert "metrics" in info
        assert "children" in info


def test_set_profile_sink_sample_n(con):
    sqls: list[str] = []
    con.set_profile_sink(lambda sql, _info: sqls.append(sql), sample=3)
    for k in range(7):
        con.execute(f"SELECT {k}").fetchall()
    # Fires on 1st, 4th, 7th.
    assert sqls == ["SELECT 0", "SELECT 3", "SELECT 6"]


def test_set_profile_sink_none_disables(con):
    sqls: list[str] = []
    con.set_profile_sink(lambda sql, _info: sqls.append(sql))
    con.execute("SELECT 1").fetchall()
    assert sqls == ["SELECT 1"]
    con.set_profile_sink(None)
    con.execute("SELECT 2").fetchall()
    assert sqls == ["SELECT 1"]


def test_set_profile_sink_detailed_mode(con):
    captured: list[dict] = []
    con.set_profile_sink(lambda _sql, info: captured.append(info), mode="detailed")
    con.execute("SELECT count(*) FROM range(1000) t(i)").fetchall()
    assert captured

    def all_keys(node):
        keys = set(node["metrics"].keys())
        for c in node["children"]:
            keys |= all_keys(c)
        return keys

    keys = all_keys(captured[0])
    assert "cpu_time" in keys
    assert "intermediate_rows" in keys


def test_set_profile_sink_rejects_non_callable(con):
    with pytest.raises(ducky.Error, match="callable or None"):
        con.set_profile_sink(42)


def test_set_profile_sink_rejects_bad_mode(con):
    with pytest.raises(ducky.Error, match=r"standard.*detailed"):
        con.set_profile_sink(lambda _s, _i: None, mode="bogus")


def test_set_profile_sink_skips_streaming(con):
    # A streaming result's chunks aren't pulled yet, so its profile would be the previous query's.
    # So the sink skips it.
    sqls: list[str] = []
    con.set_profile_sink(lambda sql, _info: sqls.append(sql))
    con.execute("SELECT 1").fetchall()
    con.execute("SELECT 2 FROM range(10) t(i)", streaming=True).fetchall()
    con.execute("SELECT 3").fetchall()
    assert "SELECT 1" in sqls
    assert "SELECT 3" in sqls
    assert "SELECT 2 FROM range(10) t(i)" not in sqls


def test_set_profile_sink_swallows_sink_errors(con):
    # A buggy sink must not break the query, so its exception goes to sys.unraisablehook.
    import sys

    def bad(_sql, _info):
        raise RuntimeError("sink boom")

    # Retaining the UnraisableHookArgs would pin its traceback, and through it this test's locals.
    seen = []
    previous_hook = sys.unraisablehook
    sys.unraisablehook = lambda args: seen.append(args.exc_type)
    try:
        con.set_profile_sink(bad)
        assert con.execute("SELECT 1").fetchall() == [(1,)]
    finally:
        sys.unraisablehook = previous_hook
    assert seen == [RuntimeError]


def test_jsonl_profile_sink_writes_lines(tmp_path, con):
    import json

    path = tmp_path / "p.jsonl"
    con.set_profile_sink(ducky.jsonl_profile_sink(path))
    con.execute("SELECT count(*) FROM range(50) t(i)").fetchall()
    con.execute("SELECT 7").fetchall()
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    rec = json.loads(lines[0])
    assert set(rec) == {"ts", "sql", "info"}
    assert rec["sql"] == "SELECT count(*) FROM range(50) t(i)"
    assert "metrics" in rec["info"]


def test_jsonl_profile_sink_with_info_false(tmp_path, con):
    import json

    path = tmp_path / "p.jsonl"
    con.set_profile_sink(ducky.jsonl_profile_sink(path, with_info=False))
    con.execute("SELECT 1").fetchall()
    rec = json.loads(path.read_text().splitlines()[0])
    assert "info" not in rec
    assert "summary" in rec
    # Summary block carries top-line numbers as strings.
    assert "total_time" in rec["summary"]


def test_jsonl_profile_sink_thread_safe_under_concurrent_writers(tmp_path):
    # jsonl_profile_sink serializes writes with a lock.
    # A broken lock would show as interleaved lines, dropped writes or invalid JSON.
    import json
    import threading

    path = tmp_path / "p.jsonl"
    sink = ducky.jsonl_profile_sink(path, with_info=False)

    n_threads = 8
    queries_per_thread = 25
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            con = ducky.connect()
            con.set_profile_sink(sink)
            for i in range(queries_per_thread):
                con.execute(f"SELECT {n * queries_per_thread + i}").fetchall()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    lines = path.read_text().splitlines()
    assert len(lines) == n_threads * queries_per_thread
    for line in lines:
        record = json.loads(line)  # raises if a write interleaved/corrupted this line
        assert "summary" in record


def test_profile_config_from_env_off_without_dir(monkeypatch):
    monkeypatch.delenv("DUCKY_PROFILE_DIR", raising=False)
    assert ducky.ProfileConfig.from_env() is None


def test_profile_config_from_env_reads_all_knobs(monkeypatch, tmp_path):
    monkeypatch.setenv("DUCKY_PROFILE_DIR", str(tmp_path))
    monkeypatch.setenv("DUCKY_PROFILE_SAMPLE", "4")
    monkeypatch.setenv("DUCKY_PROFILE_MODE", "detailed")
    from ducky import _profile

    _profile._env_sink_cache.clear()

    cfg = ducky.ProfileConfig.from_env()
    assert cfg is not None
    assert callable(cfg.sink)
    assert cfg.sample == 4
    assert cfg.mode == "detailed"


def test_profile_config_constructor_defaults():
    # Defaults match set_profile_sink's.
    def sink(_sql, _info):
        return None

    cfg = ducky.ProfileConfig(sink)
    assert cfg.sink is sink
    assert cfg.sample == 1
    assert cfg.mode == "standard"


def test_connect_installs_env_sink(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("DUCKY_PROFILE_DIR", str(tmp_path))
    monkeypatch.setenv("DUCKY_PROFILE_SAMPLE", "2")
    # Force a fresh cache entry so a prior test's sink doesn't leak in.
    from ducky import _profile

    _profile._env_sink_cache.clear()

    # The sink installs at connect time, which the `con` fixture would precede.
    con = ducky.connect()
    for k in range(5):
        con.execute(f"SELECT {k}").fetchall()

    path = tmp_path / f"profile-{os.getpid()}.jsonl"
    assert path.exists()
    lines = path.read_text().splitlines()
    # sample=2 over 5 queries → records on 1st, 3rd, 5th.
    assert len(lines) == 3
    sqls = [json.loads(line)["sql"] for line in lines]
    assert sqls == ["SELECT 0", "SELECT 2", "SELECT 4"]


def test_connect_env_sink_compact(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("DUCKY_PROFILE_DIR", str(tmp_path))
    monkeypatch.setenv("DUCKY_PROFILE_NO_INFO", "1")
    from ducky import _profile

    _profile._env_sink_cache.clear()

    # See test_connect_installs_env_sink: must connect() after setenv.
    con = ducky.connect()
    con.execute("SELECT 1").fetchall()
    line = (tmp_path / f"profile-{os.getpid()}.jsonl").read_text().splitlines()[0]
    rec = json.loads(line)
    assert "info" not in rec
    assert "summary" in rec


def test_profile_keeps_operator_text(con):
    con.execute("CREATE TABLE t AS SELECT i FROM range(1000) r(i)")
    with ducky.profile(con) as p:
        con.execute("SELECT count(*) FROM t WHERE i > 500").fetchall()
    assert p.info is not None
    summary = next(c for c in p.info["children"] if "sql" in c["metrics"])
    assert summary["metrics"]["sql"] == "SELECT count(*) FROM t WHERE i > 500"

    def nodes(node):
        yield node
        for c in node["children"]:
            yield from nodes(c)

    scan = next(n for n in nodes(p.info) if n["metrics"].get("type") == "TABLE_SCAN")
    assert scan["metrics"]["name"] == "SEQ_SCAN"
    assert "Table=memory.main.t" in scan["metrics"]["extra_info"]
    assert "Filters=" in scan["metrics"]["extra_info"]


def test_profile_refuses_while_result_streams(con):
    con.execute("SET enable_profiling='no_output'")
    result = con.execute("SELECT * FROM range(10_000_000)", streaming=True)
    with pytest.raises(ducky.Error, match="open result"):
        con.get_profiling_info()
    result.fetchall()
    assert con.get_profiling_info() is not None


def test_set_profile_sink_reaches_cursors_and_pools(con):
    # Profiling is a setting of each connection, so a cursor turns it on for itself.
    captured: list[tuple[str, dict]] = []
    con.set_profile_sink(lambda sql, info: captured.append((sql, info)), mode="detailed")
    cur = con.cursor()
    cur.execute("SELECT 1").fetchall()
    with con.pool(1) as pool:
        pool.execute("SELECT 2")
    assert [sql for sql, _ in captured] == ["SELECT 1", "SELECT 2"]
    assert all("metrics" in info for _, info in captured)

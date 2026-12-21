"""Fitted preprocessing across disjoint sources."""

import json

import numpy as np
import pytest

import ducky


def test_separate_sources_and_json_roundtrip(tmp_path):
    path = tmp_path / "model.json"
    with ducky.connect() as con:
        con.execute("""
            CREATE TABLE observations AS
            FROM (VALUES (1, 'west', 1), (3, 'east', 0), (NULL, 'missing', 0)) t(x, region, flag)
        """)
        fitted = ducky.pipeline(
            fields={
                "X": ducky.matrix(
                    {
                        "z": ducky.feature("x", standardize=True),
                        "a": ducky.feature("x * 2"),
                    }
                ),
                "code": ducky.category("region", dtype="i8"),
                "pair": ducky.tensor("[x, -x]", 2, dtype="i32"),
                "y": ducky.vector("flag"),
            },
            drop_nulls=["x"],
        ).fit("observations", con=con)
    assert fitted.statistics == {"X__z": (2, 1)}
    assert fitted.categories == {"code": ["east", "west"]}
    fitted.save(path)
    assert "observations" not in path.read_text()
    path.write_text(json.dumps(json.loads(path.read_text()), sort_keys=True))
    restored = ducky.load_pipeline(path)
    assert restored.categories == fitted.categories
    assert restored.statistics == fitted.statistics
    new = tmp_path / "unlabelled.parquet"
    with ducky.connect() as con:
        con.execute(f"""
            COPY (FROM (VALUES (12, 'west'), (22, 'north'), (32, NULL), (NULL, 'east'))
                  t(x, region)) TO '{new}'
        """)
    names = ["code", "pair", "X"]
    ds = restored.dataset(str(new), include=names)
    assert ds.field_names == names
    assert ds.feature_names == ["z", "a"]
    assert ds.categories == fitted.categories
    assert ds["train"]["code"].dtype == np.int8
    np.testing.assert_array_equal(ds["train"]["code"], [1, -1, -1])
    np.testing.assert_array_equal(ds["train"]["X"], [[10, 24], [20, 44], [30, 64]])
    np.testing.assert_array_equal(ds["train"]["pair"], [[12, -12], [22, -22], [32, -32]])
    loader = restored.stream(str(new), batch_size=2, include=names)
    assert loader.categories == fitted.categories
    batches = list(loader)
    for name in names:
        np.testing.assert_array_equal(np.concatenate([b[name] for b in batches]), ds["train"][name])


@pytest.mark.parametrize("ranked", [True, False])
def test_fit_uses_only_train_fold(con, ranked):
    con.execute("CREATE TABLE t AS SELECT i, i::VARCHAR AS label FROM range(100) t(i)")
    split = ducky.split(0.7, seed=13, group="i" if ranked else None)
    fields = {
        "i": ducky.vector("i", dtype="i64"),
        "x": ducky.vector("i", standardize=True),
        "code": ducky.category("label"),
    }
    fitted = ducky.pipeline(fields=fields).fit("t", split=split, con=con, key="i")
    expected = ducky.dataset("t", fields=fields, split=split, con=con, key="i")
    got = fitted.dataset("t", split=split, con=con, key="i")
    assert fitted.categories == expected.categories
    assert (got["val"]["code"] == -1).all()
    for fold in ("train", "val"):
        a, b = got[fold], expected[fold]
        for name in fields:
            np.testing.assert_allclose(a[name][a.i.argsort()], b[name][b.i.argsort()])
    if not ranked:
        stream = fitted.stream("t", batch_size=13, fold="val", split=split, con=con, key="i")
        np.testing.assert_allclose(np.concatenate([b["x"] for b in stream]), got["val"]["x"])


def test_enum_ordinals_and_given_labels_frozen(tmp_path, con):
    con.execute("CREATE TYPE training AS ENUM ('red', 'blue')")
    con.execute("CREATE TYPE serving AS ENUM ('blue', 'green', 'red')")
    con.execute("CREATE TABLE t AS SELECT 'red'::training AS color, true AS b")
    con.execute("""
        CREATE TABLE v AS SELECT c::serving AS color, b FROM
        (VALUES ('red', false), ('blue', true), ('green', NULL)) t(c,b)
    """)
    fitted = ducky.pipeline(
        fields={
            "color": ducky.category("color"),
            "b": ducky.category("b", [True, False]),
        }
    ).fit("t", con=con)
    path = tmp_path / "enum.json"
    fitted.save(path)
    ds = ducky.load_pipeline(path).dataset("v", con=con)
    assert ds.categories == {"color": ["red", "blue"], "b": [True, False]}
    np.testing.assert_array_equal(ds["train"]["color"], [0, 1, -1])
    np.testing.assert_array_equal(ds["train"]["b"], [1, 0, -1])


def test_constant_scale_and_shorthand(con):
    con.execute("CREATE TABLE t AS SELECT 4 AS x, 1 AS y")
    con.execute("CREATE TABLE later AS SELECT 8 AS x")
    p = ducky.pipeline(
        columns={"x": ducky.feature("x", standardize=True)}, target=ducky.target("y")
    )
    fitted = p.fit("t", con=con)
    assert fitted.dataset("later", include=["X"], con=con)["train"].X.item() == 4
    with pytest.raises(ValueError, match="unknown"):
        fitted.dataset("later", include=["z"], con=con)


def test_invalid_training_and_metadata(tmp_path, con):
    con.execute("CREATE TABLE t AS SELECT NULL::FLOAT AS x")
    p = ducky.pipeline(fields={"x": ducky.vector("x", standardize=True)})
    with pytest.raises(ValueError, match="non-NULL"):
        p.fit("t", con=con)
    with pytest.raises(ValueError, match="named 'train'"):
        p.fit("t", split=ducky.split({"a": 0.3, "b": 0.7}), con=con)
    con.execute("DELETE FROM t")
    with pytest.raises(ValueError, match="at least one"):
        p.fit("t", con=con)
    con.execute("INSERT INTO t VALUES (1)")
    path = tmp_path / "bad.json"
    p.fit("t", con=con).save(path)
    data = json.loads(path.read_text())
    data["statistics"] = {}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="statistics"):
        ducky.load_pipeline(path)
    path.write_text('{"version": 999}')
    with pytest.raises(ValueError, match="version"):
        ducky.load_pipeline(path)

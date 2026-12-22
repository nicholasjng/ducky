from datetime import date, timedelta

import numpy as np
import pytest

import ducky


def test_cutoffs_and_ties():
    split = ducky.temporal_split(
        order_by="d",
        train_from=date(2020, 1, 2),
        train_until="2020-01-03",
        val_until="2020-01-06",
        gap="1 day",
    )
    with ducky.connect() as con:
        con.execute("""CREATE TABLE series AS
            SELECT id, DATE '2020-01-01' + (i-1) AS d FROM
            (VALUES (7,7),(8,4),(1,1),(6,6),(5,5),(4,4),(3,3),(2,2),(9,NULL)) t(id,i)""")
        fields = {"id": ducky.vector("id")}
        rows = ducky.dataset("series", fields=fields, split=split, key="id", con=con)
        for fold, ids in {"train": [2], "val": [4, 8, 5], "test": [7]}.items():
            np.testing.assert_array_equal(rows[fold]["id"], ids)
            batches = ducky.stream(
                "series", fields=fields, split=split, key="id", fold=fold, batch_size=2, con=con
            )
            np.testing.assert_array_equal(np.concatenate([b["id"] for b in batches]), ids)


@pytest.mark.parametrize("expanding", [True, False])
def test_walk_forward(expanding):
    windows = list(
        ducky.walk_forward(
            order_by="i",
            start=1,
            stop=10,
            train=3,
            validation=2,
            gap=1,
            step=3,
            expanding=expanding,
        )
    )
    assert len(windows) == 2
    spec = ducky.pipeline(
        fields={"x": ducky.vector("i", standardize=True), "label": ducky.category("label")}
    )
    with ducky.connect() as con:
        con.execute(
            "CREATE TABLE series AS SELECT i, i::VARCHAR AS label "
            "FROM range(13) t(i) ORDER BY i DESC"
        )
        for window, end in zip(windows, [4, 7], strict=True):
            start = 1 if expanding else end - 3
            fitted = spec.fit("series", split=window, con=con)
            mean, std = fitted.statistics["x"]
            assert mean == np.mean(np.arange(start, end))
            assert fitted.categories["label"] == list(map(str, range(start, end)))
            rows = fitted.dataset("series", split=window, con=con)
            expected = (np.arange(end + 1, end + 3) - mean) / std
            np.testing.assert_allclose(rows["val"]["x"], expected)
            np.testing.assert_array_equal(rows["val"]["label"], [-1, -1])
            batches = fitted.stream("series", split=window, con=con, fold="val", batch_size=2)
            np.testing.assert_allclose(next(iter(batches))["x"], expected)
        con.execute("UPDATE series SET label='future', i=i+100 WHERE i>=7")
        again = spec.fit("series", split=windows[-1], con=con)
        assert again.statistics == fitted.statistics
        assert again.categories == fitted.categories


def test_utc_cutoff():
    split = ducky.temporal_split(order_by="t", train_until="2020-01-01T02:00:00+02:00")
    with ducky.connect() as con:
        con.execute("""CREATE TABLE series AS SELECT i,
            TIMESTAMPTZ '2020-01-01 00:00:00+00' + i * INTERVAL '1 hour' AS t
            FROM range(-1,2) r(i)""")
        rows = ducky.dataset("series", fields={"id": ducky.vector("i")}, split=split, con=con)
        np.testing.assert_array_equal(rows["train"]["id"], [-1])
        np.testing.assert_array_equal(rows["val"]["id"], [0, 1])


def test_elapsed_windows():
    windows = list(
        ducky.walk_forward(
            order_by="d",
            start="2024-02-28",
            stop="2024-03-02",
            train=timedelta(days=1),
            validation="12 hours",
            gap="6 hours",
        )
    )
    assert [str(w.val_from) for w in windows] == [
        "2024-02-29 06:00:00",
        "2024-02-29 18:00:00",
        "2024-03-01 06:00:00",
    ]


@pytest.mark.parametrize("step", [0, -1])
def test_invalid_ranges(step):
    with pytest.raises(ValueError, match="positive"):
        list(ducky.walk_forward(order_by="i", start=0, stop=5, train=2, validation=1, step=step))


def test_gap_consumes_validation():
    with pytest.raises(ValueError, match="gap"):
        ducky.temporal_split(order_by="i", train_until=2, val_until=4, gap=2)

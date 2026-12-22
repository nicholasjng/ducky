import numpy as np
import pytest

import ducky


@pytest.mark.parametrize("stride", [1, 3, 5])
@pytest.mark.parametrize("grouped", [True, False])
def test_windows(stride, grouped):
    values = np.arange(60, dtype=np.float32).reshape(3, 20).T
    groups = np.repeat([1, 2, 1, 3, 4], [2, 7, 3, 7, 1]) if grouped else None
    runs = (
        [values[:2], values[2:9], values[9:12], values[12:19], values[19:]] if grouped else [values]
    )
    expected = np.stack([r[i : i + 3] for r in runs for i in range(0, len(r) - 2, stride)])
    batches = list(
        ducky.window_batches(values, groups=groups, length=3, stride=stride, batch_size=4)
    )
    assert all(b.flags.c_contiguous and b.dtype == values.dtype for b in batches)
    assert [len(b) for b in batches] == [
        len(expected[i : i + 4]) for i in range(0, len(expected), 4)
    ]
    values[:] = 0
    np.testing.assert_array_equal(np.concatenate(batches), expected)


def test_token_targets(con):
    data = con.sql(
        "SELECT i // 7 AS doc, i::INT AS token FROM range(14) t(i) ORDER BY i"
    ).to_numpy()
    a, b = ducky.window_batches(data["token"], length=4, stride=3, batch_size=3, groups=data["doc"])
    np.testing.assert_array_equal(a, [[0, 1, 2, 3], [3, 4, 5, 6], [7, 8, 9, 10]])
    np.testing.assert_array_equal(b, [[10, 11, 12, 13]])
    a[0, -1] = -1
    assert a[1, 0] == 3


def test_window_errors_and_short_runs():
    x = np.arange(5)
    assert not list(ducky.window_batches(x, length=6, batch_size=1))
    assert not list(ducky.window_batches(x, length=2, groups=x, batch_size=1))
    with pytest.raises(ValueError, match="length"):
        list(ducky.window_batches(x, length=0, batch_size=1))
    with pytest.raises(ValueError, match="batch_size"):
        list(ducky.window_batches(x, length=2, batch_size=-1))
    with pytest.raises(ValueError, match="stride"):
        list(ducky.window_batches(x, length=2, batch_size=1, stride=True))
    with pytest.raises(ValueError, match="groups"):
        list(ducky.window_batches(x, length=2, batch_size=1, groups=x[:2]))

"""Build training batches from ordered, in-memory observations."""

from collections.abc import Iterator

import numpy as np


def window_batches(
    values: np.ndarray,
    *,
    length: int,
    batch_size: int,
    stride: int = 1,
    groups: np.ndarray | None = None,
) -> Iterator[np.ndarray]:
    """Yield independent, contiguous batches shaped (batch, length, *features).

    Each change in the one-dimensional groups array starts a new sequence.
    Order by sequence and position first. Split at gaps and fold boundaries
    before calling. Incomplete windows are discarded, partial batches kept.
    The input stays resident and only the current batch of windows is copied.
    """
    for name, size in (("length", length), ("batch_size", batch_size), ("stride", stride)):
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if values.ndim == 0:
        raise ValueError("values must have a time axis")
    if groups is not None and groups.shape != (len(values),):
        raise ValueError("groups must have one entry per observation")
    if len(values) < length:
        return

    view = np.lib.stride_tricks.sliding_window_view(values, length, axis=0)
    windows = np.moveaxis(view, -1, 1)
    if groups is None:
        for i in range(0, len(windows), batch_size * stride):
            yield windows[i : i + batch_size * stride : stride].copy()
        return

    # Map global window numbers to starts without expanding every window.
    # Empty runs have repeated cumulative counts and searchsorted skips them.
    changes = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    bounds = np.r_[0, changes, len(values)]
    counts = np.maximum(0, (np.diff(bounds) - length) // stride + 1)
    offsets = np.r_[0, counts.cumsum()]
    total = int(offsets[-1])
    for i in range(0, total, batch_size):
        ids = np.arange(i, min(i + batch_size, total))
        runs = np.searchsorted(offsets, ids, side="right") - 1
        starts = bounds[runs] + (ids - offsets[runs]) * stride
        yield np.ascontiguousarray(windows[starts])

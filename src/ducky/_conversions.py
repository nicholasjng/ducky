"""Convert query results to Arrow and array-library objects."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import jax
    import mlx.core as mx
    import numpy as np
    import pandas as pd
    import polars
    import pyarrow
    import torch

    from ._core import Chunk


class _ArrowStream(Protocol):
    """An object implementing the Arrow C stream interface."""

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...


class ArrowSource(_ArrowStream, Protocol):
    def _arrow_chunk_stream(self) -> Any: ...


class _ChunkSource(Protocol):
    """Anything that produces ducky :class:`Chunk` objects on demand."""

    def to_numpy(self, columns: Iterable[str] | None = None) -> dict[str, np.ndarray]: ...

    def fetch_chunk(self) -> Chunk | None: ...


def arrow(source: ArrowSource) -> pyarrow.Table:
    """Return ``source`` as a ``pyarrow.Table``."""
    import pyarrow as pa

    return pa.table(source)


def arrow_batches(source: ArrowSource) -> pyarrow.RecordBatchReader:
    """Stream one Arrow record batch per DuckDB chunk."""
    import pyarrow as pa

    return pa.RecordBatchReader._import_from_c_capsule(source._arrow_chunk_stream())


class _CollectedArrowSource(Protocol):
    """A ducky :class:`Connection` that can execute a query straight into Arrow."""

    def _arrow_collected_stream(
        self, query: str, parameters: Any = ..., rows_per_batch: int = ...
    ) -> Any: ...


class _StreamedArrowSource(Protocol):
    """A ducky :class:`Connection` that can run a query as an Arrow stream."""

    def _arrow_streamed_stream(
        self, query: str, parameters: Any = ..., rows_per_batch: int = ...
    ) -> Any: ...


def arrow_reader(
    con: _StreamedArrowSource,
    query: str,
    parameters: Any = None,
    rows_per_batch: int = 1_000_000,
) -> pyarrow.RecordBatchReader:
    """Execute ``query`` and stream batches of up to ``rows_per_batch`` rows."""
    if rows_per_batch < 1:
        raise ValueError("rows_per_batch must be positive")
    import pyarrow as pa

    # DuckDB assembles each batch when the reader asks for it, so no Python runs per batch.
    # The stream leaves the connection's current result (what con.fetchall() reads) in place.
    # It holds the connection until it is read to its end or released, and another statement
    # on the connection raises until then.
    return pa.RecordBatchReader._import_from_c_capsule(
        con._arrow_streamed_stream(query, parameters, rows_per_batch)
    )


def arrow_query(con: _CollectedArrowSource, query: str, parameters: Any = None) -> pyarrow.Table:
    """Execute ``query`` and return the complete result as an Arrow table."""
    import pyarrow as pa

    return pa.RecordBatchReader._import_from_c_capsule(
        con._arrow_collected_stream(query, parameters, 1_000_000)
    ).read_all()


def df(source: ArrowSource) -> pd.DataFrame:
    """Return ``source`` as a ``pandas.DataFrame`` (via Arrow)."""
    return arrow(source).to_pandas()


class _PolarsStream:
    """Expose the single collected stream through the Arrow PyCapsule protocol."""

    def __init__(self, capsule: Any) -> None:
        self._capsule = capsule

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self._capsule


def pl_query(
    con: _CollectedArrowSource, query: str, parameters: Any = None, lazy: bool = False
) -> polars.DataFrame | polars.LazyFrame:
    """Collect directly into Polars without disturbing the current cursor."""
    import polars  # noqa: F401  Check availability before SQL can have side effects.

    return pl(_PolarsStream(con._arrow_collected_stream(query, parameters, 1_000_000)), lazy)


def pl(source: _ArrowStream, lazy: bool = False) -> polars.DataFrame | polars.LazyFrame:
    """Return ``source`` as a polars ``DataFrame`` (or ``LazyFrame`` if ``lazy``)."""
    import polars

    # Since polars 2.0, polars.from_arrow turns a non-pyarrow Arrow stream into a struct Series.
    frame = polars.DataFrame(source)
    return frame.lazy() if lazy else frame


def fetchnumpy(source: _ChunkSource) -> dict[str, np.ndarray]:
    """Return numeric and temporal columns as NumPy arrays."""
    return source.to_numpy()


# Chunk views are zero-copy, so their NULL slots hold whatever DuckDB left there.
# with_validity=True, COALESCE in SQL, or arrow() handle NULLs.


def chunks(source: _ChunkSource) -> Iterator[Chunk]:
    """Iterate over ``source`` one :class:`Chunk` at a time.

    Drains the underlying result.
    """
    while (chunk := source.fetch_chunk()) is not None:
        yield chunk


def _select(names: list[str], columns: Iterable[str] | None) -> list[str]:
    if columns is None:
        return names
    names_set = set(names)
    selected = list(columns)
    missing = [c for c in selected if c not in names_set]
    if missing:
        raise KeyError(f"unknown column(s): {missing!r}; available: {names!r}")
    return selected


def iter_batches(
    source: _ChunkSource,
    columns: Iterable[str] | None = None,
    with_validity: bool = False,
) -> Iterator[dict[str, np.ndarray] | dict[str, tuple[np.ndarray, np.ndarray | None]]]:
    """Yield NumPy columns per chunk, optionally with uint8 validity masks."""
    if columns is None and not with_validity:
        fetch_numpy_chunk = getattr(source, "fetch_numpy_chunk", None)
        if fetch_numpy_chunk is not None:
            while (batch := fetch_numpy_chunk()) is not None:
                yield batch
            return

    names: list[str] | None = None
    for chunk in chunks(source):
        if names is None:  # column names are constant across a result's chunks
            names = _select(chunk.columns, columns)
        if with_validity:
            yield {n: (chunk.column(n), chunk.validity(n)) for n in names}
        else:
            yield {n: chunk.column(n) for n in names}


def to_numpy(source: _ChunkSource, columns: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Return selected columns as NumPy arrays."""
    return source.to_numpy(columns)


def iter_batches_torch(
    source: _ChunkSource,
    columns: Iterable[str] | None = None,
    device: torch.device | str | int | None = None,
) -> Iterator[dict[str, torch.Tensor]]:
    """Yield Torch tensors per chunk, moving them to ``device`` if set."""
    import torch

    names: list[str] | None = None
    for chunk in chunks(source):
        if names is None:
            names = _select(chunk.columns, columns)
        batch = {}
        for n in names:
            t = torch.from_dlpack(chunk.dlpack(n))
            if device is not None:
                t = t.to(device)
            batch[n] = t
        yield batch


def to_torch(
    source: _ChunkSource,
    columns: Iterable[str] | None = None,
    device: torch.device | str | int | None = None,
) -> dict[str, torch.Tensor]:
    """Return selected columns as Torch tensors."""
    import torch

    arrays = source.to_numpy(columns)
    if device is None:
        return {name: torch.from_numpy(arr) for name, arr in arrays.items()}
    return {name: torch.from_numpy(arr).to(device) for name, arr in arrays.items()}


def iter_batches_jax(
    source: _ChunkSource,
    columns: Iterable[str] | None = None,
    device: jax.Device | None = None,
) -> Iterator[dict[str, jax.Array]]:
    """Yield JAX arrays per chunk on ``device``."""
    import jax.numpy as jnp

    names: list[str] | None = None
    for chunk in chunks(source):
        if names is None:
            names = _select(chunk.columns, columns)
        yield {n: jnp.asarray(chunk.dlpack(n), device=device) for n in names}


def to_jax(
    source: _ChunkSource,
    columns: Iterable[str] | None = None,
    device: jax.Device | None = None,
) -> dict[str, jax.Array]:
    """Return selected columns as JAX arrays on ``device``."""
    import jax.numpy as jnp

    arrays = source.to_numpy(columns)
    return {name: jnp.asarray(arr, device=device) for name, arr in arrays.items()}


def iter_batches_mlx(
    source: _ChunkSource,
    columns: Iterable[str] | None = None,
) -> Iterator[dict[str, mx.array]]:
    """Yield MLX arrays per chunk.

    ``DOUBLE`` columns become float32.
    """
    names: list[str] | None = None
    for chunk in chunks(source):
        if names is None:
            names = _select(chunk.columns, columns)
        yield {n: chunk.mlx(n) for n in names}


def to_mlx(
    source: _ChunkSource,
    columns: Iterable[str] | None = None,
) -> dict[str, mx.array]:
    """Return selected columns as MLX arrays.

    ``DOUBLE`` becomes float32.
    """
    import mlx.core as mx

    arrays = source.to_numpy(columns)
    return {name: mx.array(arr) for name, arr in arrays.items()}

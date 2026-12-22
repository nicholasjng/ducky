"""ducky: tiny, fast nanobind bindings for DuckDB's C API."""

from typing import Unpack

from ._conversions import ArrowSource
from ._core import (
    DEFAULT,
    Appender,
    Connection,
    Error,
    PreparedStatement,
    Result,
    __duckdb_version__,
    config_options,
)
from ._core import connect as _connect
from ._dataset import (
    Category,
    Dataset,
    DTypeLike,
    Feature,
    Fold,
    Matrix,
    Split,
    Target,
    Tensor,
    Vector,
    category,
    dataset,
    feature,
    matrix,
    split,
    target,
    tensor,
    vector,
)
from ._pipeline import FittedPipeline, Pipeline, load_pipeline, pipeline
from ._pool import Pool
from ._profile import (
    ProfileConfig,
    format_profiling_info,
    jsonl_profile_sink,
    profile,
)
from ._progress import progress_bar
from ._stream import Shuffle, Stream, shuffle, stream
from ._temporal import TemporalSplit, temporal_split, walk_forward
from ._typing import DuckDBConfig
from ._windows import window_batches


def connect(
    database: str = ":memory:",
    **config: Unpack[DuckDBConfig],
) -> Connection:
    """Open a DuckDB database with optional configuration settings."""

    def coerce(value: object) -> str:
        # DuckDB expects lowercase Boolean strings.
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, str):
            return value
        return str(value)

    coerced = {key: coerce(value) for key, value in config.items()}
    con = _connect(database, coerced or None)

    if cfg := ProfileConfig.from_env():
        con.set_profile_sink(cfg.sink, sample=cfg.sample, mode=cfg.mode)

    return con


__all__ = [
    "DEFAULT",
    "Appender",
    "ArrowSource",
    "Category",
    "Connection",
    "DTypeLike",
    "Dataset",
    "DuckDBConfig",
    "Error",
    "Feature",
    "FittedPipeline",
    "Fold",
    "Matrix",
    "Pipeline",
    "Pool",
    "PreparedStatement",
    "ProfileConfig",
    "Result",
    "Shuffle",
    "Split",
    "Stream",
    "Target",
    "TemporalSplit",
    "Tensor",
    "Vector",
    "__duckdb_version__",
    "category",
    "config_options",
    "connect",
    "dataset",
    "feature",
    "format_profiling_info",
    "jsonl_profile_sink",
    "load_pipeline",
    "matrix",
    "pipeline",
    "profile",
    "progress_bar",
    "shuffle",
    "split",
    "stream",
    "target",
    "temporal_split",
    "tensor",
    "vector",
    "walk_forward",
    "window_batches",
]

__version__ = "0.1.0"

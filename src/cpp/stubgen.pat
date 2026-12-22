# nanobind stubgen pattern file.
#
# Each .def has a single signature string, so methods whose return type
# depends on a boolean argument get their ``@typing.overload`` variants here.

Connection\.pl$:
    \from typing import overload, Literal
    \import polars
    @overload
    def pl(self, lazy: Literal[False] = False) -> polars.DataFrame: ...
    @overload
    def pl(self, lazy: Literal[True]) -> polars.LazyFrame: ...
    @overload
    def pl(self, lazy: bool) -> polars.DataFrame | polars.LazyFrame: ...
    @overload
    def pl(self, query: str, parameters: list | tuple | dict[str, Any] | None = None, *, lazy: Literal[False] = False) -> polars.DataFrame: ...
    @overload
    def pl(self, query: str, parameters: list | tuple | dict[str, Any] | None = None, *, lazy: Literal[True]) -> polars.LazyFrame: ...
    @overload
    def pl(self, query: str, parameters: list | tuple | dict[str, Any] | None = None, *, lazy: bool) -> polars.DataFrame | polars.LazyFrame: ...

Result\.pl$:
    \from typing import overload, Literal
    \import polars
    @overload
    def pl(self, lazy: Literal[False] = False) -> polars.DataFrame: ...
    @overload
    def pl(self, lazy: Literal[True]) -> polars.LazyFrame: ...
    @overload
    def pl(self, lazy: bool) -> polars.DataFrame | polars.LazyFrame: ...

# __exit__: the default ``types.TracebackType`` collides with Appender's
# ``types`` property, which at class scope shadows the imported module.
\.__exit__$:
    \from types import TracebackType
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        \doc

# iter_batches: dict values are bare ndarrays when with_validity=False,
# (values, mask) tuples when with_validity=True.
\.iter_batches$:
    @overload
    def iter_batches(self, columns: Iterable[str] | None = None, with_validity: Literal[False] = False) -> Iterator[dict[str, numpy.ndarray]]: ...
    @overload
    def iter_batches(self, columns: Iterable[str] | None = None, *, with_validity: Literal[True]) -> Iterator[dict[str, tuple[numpy.ndarray, numpy.ndarray | None]]]: ...
    def iter_batches(self, columns: Iterable[str] | None = None, with_validity: bool = False) -> Iterator[dict[str, numpy.ndarray] | dict[str, tuple[numpy.ndarray, numpy.ndarray | None]]]:
        \doc

# Chunk.mlx: the default sig emits `mlx.core.array`, which collides with the
# `mlx` method itself -- same class of bug as __exit__ above (at class scope,
# the bare name `mlx` resolves to the method, not the imported module).
# Import mlx.core under its conventional alias so the annotation never needs
# the bare `mlx` token.
\.mlx$:
    \import mlx.core as mx
    def mlx(self, key: int | str) -> mx.array:
        \doc

# iter_batches_mlx / to_mlx: use the same alias as Chunk.mlx, so the stub
# imports mlx.core once, under one name.
\.iter_batches_mlx$:
    \import mlx.core as mx
    def iter_batches_mlx(self, columns: Iterable[str] | None = None) -> Iterator[dict[str, mx.array]]:
        \doc

\.to_mlx$:
    \import mlx.core as mx
    def to_mlx(self, columns: Iterable[str] | None = None) -> dict[str, mx.array]:
        \doc

# Connection._query: stubgen skips private members, but ducky's own Python
# modules call this one, so the type checker needs its signature.
\.Connection\._query$:
    def _query(self, query: str, parameters: list | tuple | dict[str, Any] | None = None, streaming: bool = False) -> Result:
        \doc

# Connection.pool: Pool lives in a sibling module of the package. The stub is
# generated from a top-level ``_core``, so name the module relative to the
# stub's final location.
\.Connection\.pool$:
    \from ._pool import Pool
    def pool(self, size: int = 4, *, init: Callable[[Connection], None] | None = None) -> Pool:
        \doc

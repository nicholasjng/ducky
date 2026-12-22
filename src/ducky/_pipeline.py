"""Fit SQL feature transforms once, then apply them to independent sources."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ._core import Connection, connect
from ._dataset import (
    Category,
    Dataset,
    Feature,
    Field,
    Matrix,
    SplitSpec,
    Target,
    Vector,
    _check_columns,
    _encode_category,
    _fit_categories,
    _fit_statistics,
    _normalize_fields,
    _quote_literal,
    _raw_sql,
    _standardize,
    _train_filter,
    category,
    dataset,
    matrix,
    tensor,
)
from ._stream import Shuffle, Stream, stream


@dataclass(frozen=True)
class Pipeline:
    """A feature specification that has not yet seen training data."""

    _fields: dict[str, Field]
    _drop_nulls: list[str] | None

    def fit(
        self,
        source: str,
        *,
        split: SplitSpec | None = None,
        key: str | None = None,
        con: Connection | None = None,
    ) -> FittedPipeline:
        """Learn from the train fold, or all surviving rows if split is omitted.

        The source, connection and split are not retained. Supply the split and key
        again when transforming the original source to reproduce the same folds.
        """
        raw, ranges = _raw_sql(source, self._drop_nulls, split, key)
        train = _train_filter(ranges, "_bucket")
        if train is None:
            raise ValueError("fit requires a fold named 'train'")
        ctes = f"WITH raw AS ({raw})"
        with connect() if con is None else nullcontext(con) as conn:
            # Bind passthrough expressions too, even if they need no learned state.
            expressions = ", ".join(spec.expr for _, _, spec in _check_columns(self._fields))
            conn.sql(f"SELECT {expressions} FROM {_quote_literal(source)} LIMIT 0")
            stats = _fit_statistics(conn, ctes, train, self._fields)
            if (
                not stats
                and conn.sql(f"{ctes} SELECT 1 FROM raw WHERE {train} LIMIT 1").fetchone() is None
            ):
                raise ValueError("fit requires at least one training row")
            found = _fit_categories(conn, _quote_literal(source), ctes, train, self._fields)
        # Native enum ordinals belong to this source only. Match by label on every later source.
        labels = {
            name: values if texts is None else texts for name, (values, texts) in found.items()
        }
        values = {name: categories for name, (categories, _) in found.items()}
        return FittedPipeline(self._fields, self._drop_nulls, stats, values, labels)


def pipeline(
    *,
    fields: Mapping[str, Field] | None = None,
    columns: dict[str, Feature] | None = None,
    target: Target | None = None,
    drop_nulls: list[str] | None = None,
) -> Pipeline:
    """Describe fields as in dataset(). Apply drop_nulls before both fitting and transforming."""
    specs = _normalize_fields(fields, columns, target)
    _check_columns(specs)
    return Pipeline(deepcopy(specs), deepcopy(drop_nulls))


@dataclass(frozen=True)
class FittedPipeline:
    """Training statistics and vocabularies independent of a database connection."""

    _fields: dict[str, Field]
    _drop_nulls: list[str] | None
    _stats: dict[str, tuple[float, float]]
    _categories: dict[str, list[Any]]
    _labels: dict[str, list[str]]

    def __post_init__(self) -> None:
        columns = _check_columns(self._fields)
        expected = {alias for alias, _, spec in columns if spec.standardize}
        if self._stats.keys() != expected:
            raise ValueError("statistics do not match standardized fields")
        for name, (mean, std) in self._stats.items():
            if not math.isfinite(mean) or not math.isfinite(std) or std < 0:
                raise ValueError(f"invalid training statistics for {name!r}")
        names = {name for name, spec in self._fields.items() if isinstance(spec, Category)}
        if self._categories.keys() != names or self._labels.keys() != names:
            raise ValueError("vocabularies do not match categorical fields")
        for name, labels in self._labels.items():
            if (
                not isinstance(labels, list)
                or not labels
                or not all(isinstance(label, str) for label in labels)
                or not isinstance(self._categories[name], list)
                or len(set(labels)) != len(labels)
                or len(labels) != len(self._categories[name])
            ):
                raise ValueError(f"invalid category labels for {name!r}")

    @property
    def statistics(self) -> dict[str, tuple[float, float]]:
        """Training (mean, population standard deviation) by field or matrix__column."""
        return dict(self._stats)

    @property
    def categories(self) -> dict[str, list[Any]]:
        """Training vocabularies in code order. Unknown and NULL values receive -1."""
        return deepcopy(self._categories)

    def _project(self, include: Sequence[str] | None) -> dict[str, Field]:
        def scale[T: (Feature, Vector)](name: str, spec: T) -> T:
            if not spec.standardize:
                return spec
            mean, std = self._stats[name]
            expr = _standardize(spec.expr, f"{mean!r}::DOUBLE", f"{std!r}::DOUBLE")
            return replace(spec, expr=expr, standardize=False)

        names = list(self._fields) if include is None else list(include)
        if isinstance(include, str) or not names or len(set(names)) != len(names):
            raise ValueError("include must be a nonempty sequence of distinct field names")
        projected: dict[str, Field] = {}
        for name in names:
            if name not in self._fields:
                raise ValueError(f"unknown pipeline field {name!r}")
            spec = self._fields[name]
            if isinstance(spec, Matrix):
                projected[name] = Matrix(
                    {k: scale(f"{name}__{k}", feature) for k, feature in spec.columns.items()}
                )
            elif isinstance(spec, Category):
                projected[name] = _encode_category(spec, self._labels[name])
            elif isinstance(spec, Vector):
                projected[name] = scale(name, spec)
            else:
                projected[name] = spec
        return projected

    def dataset(
        self,
        source: str,
        *,
        include: Sequence[str] | None = None,
        split: SplitSpec | None = None,
        key: str | None = None,
        con: Connection | None = None,
        backend: str = "numpy",
        device: Any = None,
    ) -> Dataset[Any]:
        """Materialize without refitting. Use include to omit absent targets at inference."""
        fields = self._project(include)
        result = dataset(
            source,
            fields=fields,
            drop_nulls=deepcopy(self._drop_nulls),
            split=split,
            key=key,
            con=con,
            backend=backend,
            device=device,
        )
        result.categories = {n: v for n, v in self.categories.items() if n in fields}
        return result

    def stream(
        self,
        source: str,
        *,
        batch_size: int,
        include: Sequence[str] | None = None,
        fold: str = "train",
        split: SplitSpec | None = None,
        key: str | None = None,
        shuffle: Shuffle | None = None,
        drop_last: bool = False,
        shard: tuple[int, int] | None = None,
        even_shards: bool | None = None,
        backend: str = "numpy",
        device: Any = None,
        prefetch: int = 2,
        read_ahead: str = "128MB",
        con: Connection | None = None,
    ) -> Stream[Any]:
        """Stream the selected fields using the fitted training transforms."""
        fields = self._project(include)
        result = stream(
            source,
            fields=fields,
            drop_nulls=deepcopy(self._drop_nulls),
            batch_size=batch_size,
            fold=fold,
            split=split,
            key=key,
            shuffle=shuffle,
            drop_last=drop_last,
            shard=shard,
            even_shards=even_shards,
            backend=backend,
            device=device,
            prefetch=prefetch,
            read_ahead=read_ahead,
            con=con,
        )
        result.categories = {n: v for n, v in self.categories.items() if n in fields}
        return result

    def save(self, path: str | Path) -> None:
        """Save field SQL, training statistics and JSON scalar categories."""
        fields = []
        for name, spec in self._fields.items():
            if isinstance(spec, Matrix):
                # Column order is part of the model input, even if JSON keys are sorted.
                config = {"columns": [[k, asdict(v)] for k, v in spec.columns.items()]}
            elif isinstance(spec, Category):
                values = self._categories[name]
                if not all(isinstance(v, str | int | float | bool) for v in values):
                    raise TypeError(
                        f"category {name!r} must use JSON scalars to save; cast to VARCHAR"
                    )
                config = {
                    "expr": spec.expr,
                    "dtype": spec.dtype,
                    "categories": values,
                    "labels": self._labels[name],
                }
            else:
                config = asdict(spec)
            fields.append({"name": name, "kind": type(spec).__name__, **config})
        payload = {
            "version": 1,
            "fields": fields,
            "statistics": self._stats,
            "drop_nulls": self._drop_nulls,
        }
        Path(path).write_text(
            json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )


def load_pipeline(path: str | Path) -> FittedPipeline:
    """Load a trusted fitted pipeline. Expressions in the file execute as SQL on use."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("unsupported pipeline format version")
    fields: dict[str, Field] = {}
    values = {}
    labels = {}
    try:
        for record in data["fields"]:
            name = record.pop("name")
            kind = record.pop("kind")
            if not isinstance(name, str) or name in fields:
                raise ValueError(f"invalid or duplicate field name {name!r}")
            if kind == "Matrix":
                columns = record["columns"]
                group = matrix({k: Feature(**v) for k, v in columns})
                fields[name] = group
                if len(group.columns) != len(columns):
                    raise ValueError(f"duplicate columns in matrix {name!r}")
            elif kind == "Category":
                labels[name] = record.pop("labels")
                values[name] = record.pop("categories")
                fields[name] = category(**record)
            elif kind == "Tensor":
                fields[name] = tensor(record["expr"], tuple(record["shape"]), dtype=record["dtype"])
            elif kind == "Vector":
                fields[name] = Vector(**record)
            else:
                raise ValueError(f"unknown pipeline field kind {kind!r}")
        stats = {k: (float(mean), float(std)) for k, (mean, std) in data["statistics"].items()}
        drop = data["drop_nulls"]
        if drop is not None and (
            not isinstance(drop, list) or not all(isinstance(n, str) for n in drop)
        ):
            raise ValueError("invalid pipeline drop_nulls")
        return FittedPipeline(fields, drop, stats, values, labels)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid fitted pipeline: {exc}") from exc

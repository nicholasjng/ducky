"""Chronological splits over integer indices or timestamps."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

type Boundary = int | date | str
type Duration = int | timedelta | str
type _Point = int | datetime


def _point(value: Boundary) -> _Point:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.utcoffset() is not None else value
    if isinstance(value, date):
        return datetime.combine(value, time.min)
    if isinstance(value, int) and not isinstance(value, bool):
        return int(value)
    raise ValueError("use an integer, date, datetime or ISO timestamp as a time boundary")


def _duration(value: Duration, origin: _Point, *, allow_zero: bool = False) -> int | timedelta:
    if isinstance(value, bool):
        raise TypeError("invalid duration")
    if isinstance(origin, int):
        if not isinstance(value, int):
            raise TypeError("integer boundaries require integer durations")
        positive = value > 0
        zero = value == 0
    else:
        if isinstance(value, str):
            match = re.fullmatch(r"(\d+)\s+(week|day|hour|minute|second)s?", value.strip())
            if not match:
                raise ValueError("expected a fixed duration such as '7 days' or '1 hour'")
            value = timedelta(**{match[2] + "s": int(match[1])})
        elif isinstance(value, int):
            value = timedelta(days=value)
        if not isinstance(value, timedelta):
            raise TypeError("expected a timedelta, duration string or whole days")
        positive = value > timedelta(0)
        zero = value == timedelta(0)
    if not positive and not (allow_zero and zero):
        raise ValueError("gap must be nonnegative" if allow_zero else "duration must be positive")
    return value


def _before(a: _Point, b: _Point) -> bool:
    if isinstance(a, int) and isinstance(b, int):
        return a < b
    if (
        isinstance(a, datetime)
        and isinstance(b, datetime)
        and (a.tzinfo is None) == (b.tzinfo is None)
    ):
        return a < b
    raise ValueError("time boundaries must have compatible types and time zones")


def _advance(point: _Point, delta: int | timedelta) -> _Point:
    if isinstance(point, int) and isinstance(delta, int):
        return point + delta
    if isinstance(point, datetime) and isinstance(delta, timedelta):
        return point + delta
    raise ValueError("incompatible time units")


def _literal(point: _Point) -> str:
    if isinstance(point, int):
        return str(point)
    kind = "TIMESTAMPTZ" if point.tzinfo else "TIMESTAMP"
    return f"{kind} '{point.isoformat()}'"


@dataclass(frozen=True)
class TemporalSplit:
    """Half-open folds. All boundaries refer to the time of the target row."""

    order_by: str
    train_from: _Point | None
    train_until: _Point
    val_from: _Point
    val_until: _Point | None
    test_from: _Point | None

    def __post_init__(self) -> None:
        if not self.order_by.strip():
            raise ValueError("order_by must be a non-empty SQL expression")
        if self.test_from is not None and self.val_until is None:
            raise ValueError("a test fold requires a validation end")
        if self.train_from is not None and not _before(self.train_from, self.train_until):
            raise ValueError("training range must be nonempty")
        if _before(self.val_from, self.train_until):
            raise ValueError("training and validation overlap")
        if self.val_until is not None:
            if not _before(self.val_from, self.val_until):
                raise ValueError("validation must extend past the gap")
            if self.test_from is not None and _before(self.test_from, self.val_until):
                raise ValueError("validation and test overlap")

    def _ranges(self) -> list[tuple[str, int, int]]:
        names = ["train", "val"]
        if self.test_from is not None:
            names.append("test")
        return [(name, i, i + 1) for i, name in enumerate(names)]

    def _bucket_sql(self) -> str:
        # Gaps, NULL times and observations outside a backtest window get no fold.
        t = "_ducky_time"
        train = f"{t} < {_literal(self.train_until)}"
        if self.train_from is not None:
            train += f" AND {t} >= {_literal(self.train_from)}"
        val = f"{t} >= {_literal(self.val_from)}"
        if self.val_until is not None:
            val += f" AND {t} < {_literal(self.val_until)}"
        cases = f"CASE WHEN {train} THEN 0 WHEN {val} THEN 1"
        if self.test_from is not None:
            cases += f" WHEN {t} >= {_literal(self.test_from)} THEN 2"
        return cases + " END"


def temporal_split(
    *,
    order_by: str,
    train_until: Boundary,
    val_until: Boundary | None = None,
    gap: Duration = 0,
    train_from: Boundary | None = None,
) -> TemporalSplit:
    """Train before train_until, then validate, optionally testing from val_until.

    A gap excludes time immediately after each cutoff. Integers count index units
    for integer boundaries and days for dates. NULL timestamps are excluded.
    """
    end = _point(train_until)
    delay = _duration(gap, end, allow_zero=True)
    val_end = _point(val_until) if val_until is not None else None
    return TemporalSplit(
        order_by,
        None if train_from is None else _point(train_from),
        end,
        _advance(end, delay),
        val_end,
        None if val_end is None else _advance(val_end, delay),
    )


def walk_forward(
    *,
    order_by: str,
    start: Boundary,
    stop: Boundary,
    train: Duration,
    validation: Duration,
    step: Duration | None = None,
    gap: Duration = 0,
    expanding: bool = True,
) -> Iterator[TemporalSplit]:
    """Yield complete train/validation windows within [start, stop).

    Training grows from start unless expanding=False. Step defaults to the
    validation width. Fixed durations use elapsed time, with aware times in UTC.
    """
    first, limit = _point(start), _point(stop)
    if not _before(first, limit):
        raise ValueError("start must precede stop")
    width = _duration(train, first)
    horizon = _duration(validation, first)
    stride = horizon if step is None else _duration(step, first)
    delay = _duration(gap, first, allow_zero=True)
    origin = first
    while True:
        train_end = _advance(origin, width)
        val_start = _advance(train_end, delay)
        val_end = _advance(val_start, horizon)
        if _before(limit, val_end):
            return
        yield TemporalSplit(
            order_by, first if expanding else origin, train_end, val_start, val_end, None
        )
        origin = _advance(origin, stride)

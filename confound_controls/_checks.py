"""Argument checks shared by the public entry points."""

from __future__ import annotations

import datetime as dt
import math
import operator

import numpy as np

_SECOND = np.timedelta64(1, "s")


def as_index(value, name: str) -> int:
    """`value` as a Python int, or a TypeError that names `name`.

    For every argument used as a position or a count (a slice bound, a
    `range()` length, a number of resamples). `int` was a hint, not a check:
    a float reached the slice or the `range()` and leaked Python's own
    TypeError, which names neither the argument nor the function (#39), and
    where numpy took it instead it was truncated without a word -- a control
    span of length 2.5 came back as if it were valid.

    Accepts exactly what Python's own indexing accepts (`operator.index`):
    `int`, numpy integer scalars and 0-d integer arrays. A whole-number float
    such as 2.0 is refused, not rounded: whether 4.9999999 means 5 is the
    caller's call, as with every other cast this package refuses to make.
    """
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__} {value!r}; "
            f"positions and counts are not rounded or truncated"
        ) from None


def require_threshold(value, name: str):
    """`value`, or a ValueError that names `name` if it is NaN.

    For every threshold a result is compared against. Every comparison with
    NaN is False, so a NaN threshold did not fail: it decided every result the
    same way, silently -- a NaN `recovery_threshold` made nothing robust, a NaN
    `max_ci_width` made nothing inconclusive.
    """
    if value != value:  # noqa: PLR0124 - only NaN is unequal to itself
        raise ValueError(
            f"{name} is NaN; every comparison with NaN is False, so it would "
            f"decide every result the same way without saying so"
        )
    return value


def is_finite_number(value) -> bool:
    """True if `value` is a finite real number; False otherwise, never an error.

    For the invariants of the interval types. They asked
    `np.isfinite([point, lo, hi])`, which is undefined for anything that is not
    a number: a `None` -- the NULL SQLite stores for a NaN, read back -- leaked
    numpy's "ufunc 'isfinite' not supported" TypeError instead of the
    interval's own refusal. A value that is not a number is not a finite one.
    """
    try:
        return math.isfinite(value)
    except TypeError:
        return False


def restore_and_check(obj, state) -> None:
    """Restore a pickled frozen dataclass's fields, then run its invariant.

    `pickle.loads` does not call `__init__`, so an invariant kept only in
    `__post_init__` never saw a pickle written before it existed: a swapped
    interval loaded as if valid, and `verdict` called it INVERTED. A class
    whose `__setstate__` calls this is checked on load as on construction.
    """
    for name, value in state.items():
        object.__setattr__(obj, name, value)
    obj.__post_init__()


def refuse_complex(values, name: str) -> None:
    """A ValueError that names `name` if `values` holds any complex number.

    For every argument about to be cast with `dtype=float`. The cast keeps only
    the real part, and numpy merely warns, so a result came back computed on
    numbers the caller never passed. The dtype is not enough: an object array
    (a DataFrame with a bool column beside a numeric one, say) can hold numpy
    complex scalars, which the cast truncates just the same, so each cell of
    an object array is looked at. Python's own `complex` in an object array
    made the cast raise a TypeError that named neither argument nor function.
    """
    cells = np.asarray(values)
    if np.iscomplexobj(cells) or (cells.dtype == object and any(map(np.iscomplexobj, cells.flat))):
        raise ValueError(f"{name} is complex; casting it to float would drop the imaginary part")


def as_float(values, name: str) -> np.ndarray:
    """`values` as a float array, with every time read as a time.

    For every confound about to be cast with `dtype=float`. numpy allows that
    cast for datetime64 and timedelta64, and what it gives is a raw count of
    the array's own unit: a missing date or duration (NaT) became -2**63, a
    finite number the NaN/inf refusal never saw, and the same dates in days
    and in seconds were compared as numbers 86400x apart. A time-zone-aware
    column, which pandas hands over as an object array of Timestamps, could
    not be cast at all and leaked float()'s TypeError.

    Here a date or time is seconds since 1970-01-01 UTC (a time-zone-aware one
    is read as its instant; a naive one, as numpy and pandas read it, as UTC),
    a duration is seconds, and NaT is NaN, whether they come as a datetime64
    or timedelta64 array or as cells of an object array (pandas Timestamp,
    Timedelta and NaT, Python datetime, date and timedelta, numpy scalars).
    Anything else is cast as before. A duration in months or years has no
    length in seconds, so it is refused, by name.
    """
    cells = np.asarray(values)
    if cells.dtype.kind in "mM":
        return _seconds(cells, name)
    if cells.dtype == object:
        cells = np.array([_cell_seconds(cell, name) for cell in cells.flat], dtype=object).reshape(
            cells.shape
        )
    return np.asarray(cells, dtype=float)


def _seconds(times: np.ndarray, name: str) -> np.ndarray:
    """A datetime64 array as seconds since the epoch, a timedelta64 one as seconds; NaT as NaN."""
    unit, _ = np.datetime_data(times.dtype)
    if times.dtype.kind == "M":
        if unit in ("Y", "M", "generic"):
            # Calendar units start on a day boundary, so this is exact.
            times, unit = times.astype("M8[D]"), "D"
        times = times - np.datetime64(0, unit)
    elif unit in ("Y", "M"):
        raise TypeError(
            f"{name} holds durations in {'years' if unit == 'Y' else 'months'}, "
            f"which have no fixed length in seconds; convert them to days or finer first"
        )
    return times / _SECOND


def _cell_seconds(cell, name: str):
    """One object-array cell as `_seconds` reads it if it is a time; otherwise unchanged."""
    if hasattr(cell, "to_datetime64"):  # pandas Timestamp (aware -> UTC) and NaT
        cell = cell.to_datetime64()
    elif hasattr(cell, "to_timedelta64"):  # pandas Timedelta
        cell = cell.to_timedelta64()
    elif isinstance(cell, dt.datetime):
        if cell.utcoffset() is not None:
            cell = cell.astimezone(dt.timezone.utc).replace(tzinfo=None)
        cell = np.datetime64(cell, "us")
    elif isinstance(cell, dt.date):
        cell = np.datetime64(cell, "D")
    elif isinstance(cell, dt.timedelta):
        cell = np.timedelta64(cell, "us")
    if isinstance(cell, (np.datetime64, np.timedelta64)):
        return float(_seconds(np.asarray(cell), name))
    return cell

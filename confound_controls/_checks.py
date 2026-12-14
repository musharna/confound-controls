"""Argument checks shared by the public entry points."""

from __future__ import annotations

import operator

import numpy as np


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

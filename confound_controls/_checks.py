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


def as_seed(value, name: str = "seed") -> int | None:
    """`value` as a Python int (or None), or a TypeError that names `name`.

    For every seed handed to numpy's RandomState or to scikit-learn. `seed: int`
    was a hint, not a check: a float seed (one read back from JSON or out of a
    numpy array is a float64) reached numpy, whose "Cannot cast scalar from
    dtype('float64') to dtype('int64')" names no argument, or scikit-learn,
    whose refusal names `random_state`, a parameter the caller never passed.
    Accepts what `as_index` accepts, and for the same reason refuses 3.0
    rather than truncating it. None, numpy's "seed from the OS", is passed on
    as it always was.
    """
    if value is None:
        return None
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__} {value!r}; "
            f"a seed is not rounded or truncated"
        ) from None


def one_per_sample(values, name: str) -> np.ndarray:
    """`values` as a 1-D array, one entry per sample, or an error naming `name`.

    For the labels and every score vector of an AUROC entry point. These were
    handed to `len()` or scikit-learn as given, so a scalar (or a one-shot
    iterator, which np.asarray makes a 0-d object array) leaked Python's
    "len() of unsized object", and a whole predict_proba matrix reached
    scikit-learn, whose "y should be a 1d array" blamed the labels for the
    scores' shape. A single column is one entry per sample and is taken as
    one, as scikit-learn took it.
    """
    arr = np.asarray(values)
    if arr.ndim == 0:
        raise TypeError(
            f"{name} must be a sequence with one entry per sample, got a scalar {arr.item()!r}"
        )
    if arr.ndim == 2 and arr.shape[1] == 1:
        return arr[:, 0]
    if arr.ndim != 1:
        raise ValueError(
            f"{name} must hold one entry per sample (a 1-D array or a single column); "
            f"got shape {arr.shape}. For a predict_proba matrix, pass its "
            f"positive-class column, proba[:, 1]"
        )
    return arr


def require_finite(values: np.ndarray, name: str) -> None:
    """A ValueError that names `name` if `values` holds NaN, None or an infinity.

    For every number an AUROC ranks or a model is fitted on. Leaving the check
    to scikit-learn named no argument ("Input contains NaN."), and
    `sklearn.set_config(assume_finite=True)`, process-wide, turns that check
    off: a NaN was then ranked as a number and came back as a confident
    result. An object array is looked at cell by cell, since that is how a
    pandas column holding a missing value arrives.
    """
    if values.dtype.kind == "f":
        bad = not np.isfinite(values).all()
    elif values.dtype.kind == "O":
        bad = any(
            c is None or (isinstance(c, (float, np.floating)) and not np.isfinite(c))
            for c in values.flat
        )
    else:
        bad = False
    if bad:
        raise ValueError(
            f"{name} has NaN or infinite values; a missing or infinite entry "
            f"is not a measurement to rank"
        )


def binary_classes(y: np.ndarray, name: str = "y"):
    """The (negative, positive) labels of `y`, or a ValueError naming `name`.

    scikit-learn's roc_auc_score scores the larger label as the positive
    class, whatever the labels are spelled: -1/1, 1/2, False/True or two
    strings. A third label reached it and was refused as "multi_class must be
    in ('ovo', 'ovr')", an argument no entry point here takes.
    """
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError(f"AUROC needs both classes present in {name}")
    if len(classes) > 2:
        raise ValueError(
            f"AUROC needs a binary {name}; got {len(classes)} classes: {classes[:5].tolist()}"
            + (" ..." if len(classes) > 5 else "")
        )
    negative, positive = classes
    return negative, positive

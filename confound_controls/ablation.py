"""Score an ablated input with the same model and see what survives.

Extracted from an internal grammar-shuffle script
(byte-identical in a second internal project). There the ablation was a
dinucleotide-preserving shuffle of promoter sequences, applied zero-shot to a
frozen probe: if AUROC collapses toward chance, the model was reading order
rather than composition.

Nothing about that argument is specific to sequences. The general shape is:
take a model's scores on real input, take its scores on input with the
structure of interest destroyed but the nuisance properties preserved, and ask
whether the difference clears zero.

The source got one thing right that is worth keeping and generalising -- it
refused to run when the ablation had not changed anything:

    assert not np.allclose(shuffled, real), \\
        "shuffled embeddings identical to real - shuffle/embeds broken"

Without that check, a broken ablation produces scores identical to the real
ones, the delta is exactly zero, the interval hugs zero, and the module reports
"the model survives ablation" -- the strongest possible result, obtained by
doing nothing. That failure is silent, and it is the same shape as the vacuous
matched control in `matching.py`: an inert control returns the original answer,
which reads as the hypothesis surviving.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from ._checks import (
    as_index,
    as_seed,
    binary_classes,
    one_per_sample,
    require_finite,
    require_threshold,
)

# What survived the ablation.
STRUCTURE_DEPENDENT = "structure-dependent"  # ablation collapsed it to chance
STRUCTURE_INDEPENDENT = "structure-independent"  # ablated scores still separate
PARTIAL = "partial"
INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class AblationResult:
    auroc_real: float
    auroc_ablated: float
    delta: float
    delta_lo: float
    delta_hi: float
    ablated_lo: float
    ablated_hi: float
    verdict: str
    n_resamples_used: int

    @property
    def ablated_includes_chance(self) -> bool:
        return self.ablated_lo <= 0.5 <= self.ablated_hi


def _missing(a: np.ndarray) -> np.ndarray:
    """Where `a` holds a missing value: NaN, NaT, or a NaN inside an object array.

    A missing value is unequal to everything, itself included, so `a != a`
    finds it. Structured dtypes are left out on purpose: numpy compares a whole
    record, so one NaN field would mark the record missing even where its other
    fields changed. A float or complex array gets here only beside a
    non-numeric one (an object array holding the same floats, say); beside a
    numeric one, allclose(equal_nan=True) matches its NaNs.
    """
    if a.dtype.kind in {"f", "c", "m", "M", "O"}:
        return a != a  # noqa: PLR0124 - only a missing value is unequal to itself
    return np.zeros(a.shape, dtype=bool)


def _as_array(x) -> np.ndarray:
    """`x` as an array; a ragged nest of sequences as a 1-D object array of them.

    np.asarray refuses a list of rows of different lengths (tokenised sequences,
    per-sample embeddings), which is a shape this guard is meant to take.
    """
    try:
        return np.asarray(x)
    except ValueError:
        rows = list(x)
        out = np.empty(len(rows), dtype=object)
        for i, row in enumerate(rows):
            out[i] = row
        return out


def _is_container(x) -> bool:
    try:
        return np.ndim(x) > 0
    except ValueError:  # a ragged nest, which np.asarray (and so np.ndim) refuses
        return True


def _is_missing_cell(x) -> bool:
    """Whether a cell is unequal to itself, as `_missing` asks of a whole array.

    pandas' `pd.NA != pd.NA` is NA, which refuses bool(): NA is its missing
    value, so that counts as missing too.
    """
    try:
        return bool(x != x)  # noqa: PLR0124 - only a missing value is unequal to itself
    except TypeError:
        return True


def _same_cell(r, a) -> bool:
    """Whether two cells of an object array hold the same value.

    The question numpy's `==` and `_missing` ask of each cell, with an answer
    where theirs was an error. A cell compared with `==` gives numpy a value it
    turns into a bool; pandas' NA gives NA, which refuses, and an array-valued
    cell (a column of embeddings) gives an array of two or more, which is
    ambiguous. NA is a missing value; an array-like cell is compared as an
    array, by the same rules as a whole input.
    """
    try:
        if bool(r == a):
            return True
    except (TypeError, ValueError):
        if _is_container(r) or _is_container(a):
            return _identical(_as_array(r), _as_array(a))
    return _is_missing_cell(r) and _is_missing_cell(a)


def _instant(x):
    """An aware datetime as one that compares by instant; anything else as is.

    Python compares two datetimes that share a tzinfo on the wall clock and
    ignores `fold` (PEP 495), so 01:30 EDT and 01:30 EST on the night clocks go
    back -- an hour apart -- compare equal. With its own offset as a fixed zone
    the wall clock IS the instant. Every other cell, a naive datetime included,
    is returned unchanged.
    """
    if isinstance(x, dt.datetime) and x.tzinfo is not None:
        offset = x.utcoffset()
        if offset is not None:
            return x.replace(tzinfo=dt.timezone(offset))
    return x


def _as_instants(a: np.ndarray) -> np.ndarray:
    """`a` with each aware datetime cell replaced by `_instant` of it."""
    out = np.empty(a.shape, dtype=object)
    flat = out.reshape(-1)
    for i, x in enumerate(a.flat):
        flat[i] = _instant(x)
    return out


def _identical(real: np.ndarray, ablated: np.ndarray) -> bool:
    if real.shape != ablated.shape:
        return False
    kinds = real.dtype.kind + ablated.dtype.kind
    # The tolerant comparison needs BOTH sides numeric. It used to take any
    # pair with one float or complex side, and np.allclose leaked numpy's
    # TypeError beside an object array (the same floats from a mixed-type
    # DataFrame) and DTypePromotionError beside a str or datetime one.
    if set(kinds) <= set("biufc") and set(kinds) & set("fc"):
        # equal_nan=True: NaN != NaN by default, so two IDENTICAL arrays
        # containing NaN slipped past the guard built to catch identical input.
        # atol=0: allclose's default absolute tolerance (1e-8) is in the
        # caller's units, so a full permutation of values below ~1e-8 read as
        # "identical". Float noise is relative; only the relative tolerance is.
        return bool(np.allclose(real, ablated, rtol=1e-5, atol=0.0, equal_nan=True))
    if "O" in kinds:
        real, ablated = _as_instants(real), _as_instants(ablated)
    # The same hole on the exact path: NaT, and a NaN held in an object
    # array (how pandas stores a missing value in an object column), are
    # unequal to themselves too, so identical inputs holding one compared
    # as changed. A position missing on both sides now counts as equal.
    try:
        return bool(np.all((real == ablated) | (_missing(real) & _missing(ablated))))
    except (TypeError, ValueError):
        if "O" not in kinds:
            raise
    # An object cell whose comparison is not a bool (pd.NA, an embedding)
    # made numpy raise for the whole array: ask the same question cell by cell.
    return all(_same_cell(r, a) for r, a in zip(real.ravel(), ablated.ravel()))


def assert_ablation_changed_input(real, ablated, *, name: str = "ablation") -> None:
    """Refuse an ablation that did not alter its input.

    Call this on the ABLATED REPRESENTATION (sequences, embeddings, features) --
    not on the scores. Identical scores can also arise from a model that
    genuinely ignores the ablated structure, which is a finding; identical
    inputs are a broken pipeline, and the two must not be confused.

    Either input may be an array, a pandas object, or a nested list; rows of
    different lengths, and object cells that are themselves arrays, are
    compared cell by cell by the same rules. A value missing on both sides
    (NaN, NaT, pd.NA) counts as unchanged.
    """
    real = _as_array(real)
    ablated = _as_array(ablated)
    if real.shape != ablated.shape:
        raise ValueError(
            f"{name}: shapes differ, real={real.shape} ablated={ablated.shape}; "
            f"these are meant to be the same inputs with structure destroyed"
        )
    if _identical(real, ablated):
        raise ValueError(
            f"{name}: the ablated input is identical to the real input, so the "
            f"ablation did nothing. Every downstream comparison would report "
            f"the model as surviving it -- the strongest possible result, "
            f"obtained by doing nothing."
        )


def ablation_control(
    y,
    p_real,
    p_ablated,
    *,
    n: int = 2000,
    seed: int = 42,
    max_ci_width: float | None = None,
) -> AblationResult:
    """Compare real vs ablated scores with a paired bootstrap.

    Both the delta interval and the ablated AUROC's own interval are reported,
    because they answer different questions: the delta says the ablation
    changed something, the ablated interval says whether anything is left.
    """
    # A scalar, or a one-shot iterator, leaked len()'s "len() of unsized
    # object"; the checks are shared with bootstrap_auroc and paired_delta_auroc.
    y = one_per_sample(y, "y")
    p_real = one_per_sample(p_real, "p_real")
    p_ablated = one_per_sample(p_ablated, "p_ablated")
    if not (len(y) == len(p_real) == len(p_ablated)):
        raise ValueError(
            f"lengths differ: y={len(y)}, real={len(p_real)}, ablated={len(p_ablated)}"
        )
    for name, values in (("y", y), ("p_real", p_real), ("p_ablated", p_ablated)):
        require_finite(values, name)
    negative, positive = binary_classes(y)
    n = as_index(n, "n")  # a float leaked range()'s TypeError (#39)
    if n < 1:
        raise ValueError(f"n must be at least 1 resample, got {n}")
    seed = as_seed(seed)
    # `(d_hi - d_lo) > nan` is False, so a NaN cap classified an interval of
    # any width as if the caller had not asked for one, and nothing said so.
    if max_ci_width is not None:
        require_threshold(max_ci_width, "max_ci_width")

    real_auc = roc_auc_score(y, p_real)
    abl_auc = roc_auc_score(y, p_ablated)

    rng = np.random.RandomState(seed)
    idx = np.arange(len(y))
    deltas, ablated_aucs = [], []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        a = roc_auc_score(y[b], p_ablated[b])
        deltas.append(roc_auc_score(y[b], p_real[b]) - a)
        ablated_aucs.append(a)

    # Fewer than half, exactly. The bar was `n // 2`, which floors to 0 at n=1:
    # a run whose only resample missed a class then took percentiles of an
    # empty list and leaked IndexError. For odd n it also accepted 2 of 5.
    if 2 * len(deltas) < n:
        raise ValueError(
            f"only {len(deltas)} of {n} resamples contained both classes; the "
            f"intervals would rest on too few replicates to mean anything "
            f"(n_pos={int((y == positive).sum())}, n_neg={int((y == negative).sum())})"
        )

    d_lo, d_hi = np.percentile(deltas, [2.5, 97.5])
    a_lo, a_hi = np.percentile(ablated_aucs, [2.5, 97.5])
    delta_excludes_zero = d_lo > 0 or d_hi < 0
    # Separation is DISTANCE from chance, not height above it: a perfectly
    # reversed ranking (auroc 0) discriminates exactly as well as auroc 1. The
    # source asked `a_lo > 0.5`, so an ablation that changed nothing at all read
    # as a partial collapse whenever the scores ran the other way.
    ablated_excludes_chance = a_lo > 0.5 or a_hi < 0.5
    ablated_includes_chance = not ablated_excludes_chance

    if max_ci_width is not None and (d_hi - d_lo) > max_ci_width:
        verdict = INCONCLUSIVE
    elif ablated_includes_chance and delta_excludes_zero:
        verdict = STRUCTURE_DEPENDENT
    elif ablated_excludes_chance and not delta_excludes_zero:
        # Ablated scores still separate, and the drop is not distinguishable
        # from zero: the structure was never what the model was using.
        verdict = STRUCTURE_INDEPENDENT
    else:
        verdict = PARTIAL

    return AblationResult(
        auroc_real=float(real_auc),
        auroc_ablated=float(abl_auc),
        delta=float(real_auc - abl_auc),
        delta_lo=float(d_lo),
        delta_hi=float(d_hi),
        ablated_lo=float(a_lo),
        ablated_hi=float(a_hi),
        verdict=verdict,
        n_resamples_used=len(deltas),
    )

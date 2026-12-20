"""Ablation-control tests, including the inert-ablation refusal."""

import re

import numpy as np
import pytest

from confound_controls import (
    ABLATION_INCONCLUSIVE,
    STRUCTURE_DEPENDENT,
    STRUCTURE_INDEPENDENT,
    ablation_control,
    assert_ablation_changed_input,
)
from confound_controls.ablation import PARTIAL


def _case(n=400, seed=0, survives=False):
    """Real scores separate; ablated ones either collapse or survive."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    real = y + rng.normal(0, 0.4, n)
    ablated = (y + rng.normal(0, 0.4, n)) if survives else rng.normal(0, 1, n)
    return y, real, ablated


def test_a_collapsing_ablation_is_structure_dependent():
    y, real, ablated = _case()
    res = ablation_control(y, real, ablated)
    assert res.verdict == STRUCTURE_DEPENDENT
    assert res.ablated_includes_chance
    assert res.delta > 0 and res.delta_lo > 0


def test_a_surviving_ablation_is_structure_independent():
    y, real, ablated = _case(survives=True)
    res = ablation_control(y, real, ablated)
    assert res.verdict == STRUCTURE_INDEPENDENT
    assert res.ablated_lo > 0.5


def test_the_two_cases_are_actually_different():
    # Positive control for the pair above.
    y, _, collapsed = _case()
    _, _, survived = _case(survives=True)
    from confound_controls import bootstrap_auroc

    assert bootstrap_auroc(y, collapsed).point < 0.6
    assert bootstrap_auroc(y, survived).point > 0.9


def test_an_inert_ablation_is_refused_on_the_INPUT():
    """The failure the source guarded against, generalised.

    A broken ablation leaves the input unchanged, so the scores match exactly,
    the delta is zero, and the control reports the model as surviving -- the
    strongest possible result, obtained by doing nothing.
    """
    real = np.arange(40, dtype=float).reshape(10, 4)
    with pytest.raises(ValueError, match="identical to the real input"):
        assert_ablation_changed_input(real, real.copy())

    # Positive control: a genuinely altered input passes the same check, so the
    # guard is discriminating rather than always raising.
    altered = real.copy()
    altered[0, 0] += 1.0
    assert_ablation_changed_input(real, altered)


def test_the_inert_guard_works_on_non_float_inputs():
    # Sequences, tokens, labels -- np.allclose would raise on these.
    real = np.array(["ACGT", "TTGA", "CCGG"])
    with pytest.raises(ValueError, match="identical to the real input"):
        assert_ablation_changed_input(real, real.copy())
    assert_ablation_changed_input(real, np.array(["ACGT", "TTGA", "GGCC"]))


def test_shape_mismatch_is_an_error_not_an_ablation():
    with pytest.raises(ValueError, match="shapes differ"):
        assert_ablation_changed_input(np.zeros((4, 2)), np.zeros((4, 3)))


def test_an_inert_ablation_would_otherwise_read_as_survival():
    # Demonstrates WHY the input guard exists: identical scores produce exactly
    # the reassuring answer. Nothing in the score-level statistics can catch it,
    # which is why the check belongs on the input.
    y, real, _ = _case()
    res = ablation_control(y, real, real)
    assert res.delta == 0.0
    assert res.verdict == STRUCTURE_INDEPENDENT, (
        "an inert ablation reports the model as surviving -- this is the "
        "failure mode assert_ablation_changed_input exists to prevent"
    )


def test_a_wide_interval_is_inconclusive_when_opted_in():
    rng = np.random.default_rng(7)
    y = np.r_[np.ones(10, int), np.zeros(10, int)]
    real = y + rng.normal(0, 1.0, 20)
    ablated = rng.normal(0, 1, 20)
    res = ablation_control(y, real, ablated, n=500, max_ci_width=0.05)
    assert res.verdict == ABLATION_INCONCLUSIVE


def test_a_nan_max_ci_width_is_refused_not_ignored():
    # Regression (fail-loud audit): `(d_hi - d_lo) > nan` is False, so a NaN
    # cap returned a confident verdict for the wide interval the cap exists
    # to call inconclusive, as if the caller had not asked for one.
    rng = np.random.default_rng(7)
    y = np.r_[np.ones(10, int), np.zeros(10, int)]
    real = y + rng.normal(0, 1.0, 20)
    ablated = rng.normal(0, 1, 20)
    # Positive control: the cap of the test above makes it inconclusive.
    assert ablation_control(y, real, ablated, n=500, max_ci_width=0.05).verdict == (
        ABLATION_INCONCLUSIVE
    )
    with pytest.raises(ValueError) as exc:
        ablation_control(y, real, ablated, n=500, max_ci_width=np.nan)
    assert str(exc.value) == (
        "max_ci_width is NaN; every comparison with NaN is False, so it would "
        "decide every result the same way without saying so"
    )


def test_degenerate_inputs_raise():
    y, real, ablated = _case()
    with pytest.raises(ValueError, match="lengths differ"):
        ablation_control(y, real[:-1], ablated)
    with pytest.raises(ValueError, match="both classes"):
        ablation_control(np.ones(10), np.arange(10.0), np.arange(10.0))


def test_inert_ablation_is_caught_even_when_the_inputs_contain_nan():
    # np.allclose defaults to equal_nan=False, so NaN != NaN and two IDENTICAL
    # arrays slipped past the guard whose entire job is to catch identical input.
    import numpy as np
    import pytest

    from confound_controls import assert_ablation_changed_input

    x = np.array([np.nan, 1.0, 2.0])
    with pytest.raises(ValueError, match="identical"):
        assert_ablation_changed_input(x, x.copy())


def test_ablated_scores_that_separate_INVERSELY_still_count_as_separating():
    # A perfectly reversed ranking (auroc 0) separates the classes exactly as
    # well as auroc 1; only the sign differs. The source asked `a_lo > 0.5`, so
    # an ablation that changed nothing was reported as "partial" collapse.
    import numpy as np

    from confound_controls import STRUCTURE_INDEPENDENT, ablation_control

    y = np.r_[np.ones(100, int), np.zeros(100, int)]
    inverted = 1 - y  # auroc 0.0, perfectly separating
    res = ablation_control(y, inverted, inverted, n=200, seed=0)
    assert res.verdict == STRUCTURE_INDEPENDENT, res


# --- Exact-value pins (#16). Each survivor of the nightly mutation run was a
# line no assertion observed; these pin every field, the boundaries and every
# message, so a changed constant or comparison changes a compared value.


def _pinned_case(ablated_sd=None):
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(20, int), np.zeros(20, int)]
    real = y + rng.normal(0, 0.4, 40)
    if ablated_sd is None:
        ablated = rng.normal(0, 1, 40)
    else:
        ablated = y + rng.normal(0, ablated_sd, 40)
    return y, real, ablated


def _approx(x):
    return pytest.approx(x, abs=1e-12)


def test_the_default_call_is_pinned_field_by_field():
    # Defaults n=2000 and seed=42 decide every interval below; a different
    # count, seed, or an unseeded RandomState gives different numbers.
    from sklearn.metrics import roc_auc_score

    y, real, ablated = _pinned_case()
    res = ablation_control(y, real, ablated)
    assert res.auroc_real == _approx(roc_auc_score(y, real))
    assert res.auroc_real == _approx(0.9675)
    assert res.auroc_ablated == _approx(roc_auc_score(y, ablated))
    assert res.auroc_ablated == _approx(0.5175)
    assert res.delta == _approx(0.45)
    assert res.delta_lo == _approx(0.260616819827346)
    assert res.delta_hi == _approx(0.634089860200373)
    assert res.ablated_lo == _approx(0.3359150215792839)
    assert res.ablated_hi == _approx(0.7042606516290727)
    assert res.verdict == STRUCTURE_DEPENDENT
    assert res.n_resamples_used == 2000
    assert type(res.n_resamples_used) is int
    for field in ("auroc_real", "auroc_ablated", "delta", "delta_lo", "delta_hi"):
        assert type(getattr(res, field)) is float, field


def test_an_ablation_that_dents_but_does_not_destroy_separation_is_partial():
    # Ablated scores still separate (interval above 0.5) AND the drop clears
    # zero: neither of the two clean verdicts applies.
    y, real, ablated = _pinned_case(ablated_sd=1.0)
    res = ablation_control(y, real, ablated, n=500, seed=0)
    assert res.verdict == PARTIAL
    assert res.ablated_lo == _approx(0.5962121212121212)
    assert res.ablated_hi == _approx(0.8927269820971867)
    assert res.delta_lo == _approx(0.06376973684210527)
    assert res.delta_hi == _approx(0.37474937343358394)
    assert res.auroc_ablated == _approx(0.7575)
    assert res.n_resamples_used == 500


def test_an_ablated_interval_sitting_exactly_on_chance_includes_chance():
    # Constant ablated scores: every resample's AUROC is exactly 0.5, so the
    # interval is [0.5, 0.5]. Both bounds are inclusive; this is total collapse.
    y, real, _ = _pinned_case()
    res = ablation_control(y, real, np.zeros(40), n=200, seed=0)
    assert res.ablated_lo == 0.5 and res.ablated_hi == 0.5
    assert res.ablated_includes_chance
    assert res.verdict == STRUCTURE_DEPENDENT
    assert res.delta_lo > 0


def test_max_ci_width_is_a_strict_upper_bound_on_the_delta_width():
    y, real, ablated = _pinned_case()
    base = ablation_control(y, real, ablated, n=300, seed=0)
    width = base.delta_hi - base.delta_lo
    assert base.verdict == STRUCTURE_DEPENDENT and base.delta_lo > 0

    # Exactly the width: allowed. (A sum d_hi + d_lo would exceed it here.)
    at = ablation_control(y, real, ablated, n=300, seed=0, max_ci_width=width)
    assert at.verdict == STRUCTURE_DEPENDENT
    # One ulp narrower: refused as inconclusive.
    below = ablation_control(
        y, real, ablated, n=300, seed=0, max_ci_width=float(np.nextafter(width, 0))
    )
    assert below.verdict == ABLATION_INCONCLUSIVE


# Four samples, one positive: a resample has both classes about 68% of the
# time. Under RandomState(seed) and len 4, the valid/invalid pattern of the
# first resamples is: seed 0 -> 1 0 0 1 1, seed 4 -> 0, seed 12 -> 0 0 1 1 0,
# seed 30 -> 0 1 0 0.
_Y4 = np.array([1, 0, 0, 0])
_REAL4 = np.array([0.9, 0.1, 0.2, 0.3])
_ABL4 = np.array([0.2, 0.1, 0.9, 0.3])


def _too_few(k, n):
    # The class counts of _Y4, which explain the refusal, as both siblings report them.
    return (
        f"^only {k} of {n} resamples contained both classes; the intervals "
        f"would rest on too few replicates to mean anything \\(n_pos=1, n_neg=3\\)$"
    )


def test_exactly_half_the_resamples_is_enough_and_fewer_is_refused():
    # Valid: seed 0, n=4 -> resamples 1 and 4 usable, 2 of 4 is exactly half.
    # An early `break` at the first unusable resample would keep only 1.
    ok = ablation_control(_Y4, _REAL4, _ABL4, n=4, seed=0)
    assert ok.n_resamples_used == 2
    assert ok.delta_lo == _approx(0.5125) and ok.delta_hi == _approx(0.9875)
    assert ok.verdict == PARTIAL

    with pytest.raises(ValueError, match=_too_few(1, 4)):
        ablation_control(_Y4, _REAL4, _ABL4, n=4, seed=30)


def test_odd_n_needs_a_true_half_not_a_floored_one():
    # n=5: 3 usable passes; 2 usable is 40%, which `n // 2` (=2) let through.
    ok = ablation_control(_Y4, _REAL4, _ABL4, n=5, seed=0)
    assert ok.n_resamples_used == 3
    with pytest.raises(ValueError, match=_too_few(2, 5)):
        ablation_control(_Y4, _REAL4, _ABL4, n=5, seed=12)


def test_a_single_unusable_resample_is_a_ValueError_not_an_IndexError():
    # Regression: `len(deltas) < n // 2` floored the bar to 0 at n=1, so a run
    # whose only resample missed a class reached np.percentile([]) and leaked
    # IndexError instead of the "too few replicates" refusal.
    with pytest.raises(ValueError, match=_too_few(0, 1)):
        ablation_control(_Y4, _REAL4, _ABL4, n=1, seed=4)
    # Positive control: the same n=1 with a usable resample succeeds.
    ok = ablation_control(_Y4, _REAL4, _ABL4, n=1, seed=0)
    assert ok.n_resamples_used == 1
    assert ok.delta_lo == ok.delta_hi == 0.5


@pytest.mark.parametrize("n", [0, -3])
def test_a_non_positive_resample_count_is_refused(n):
    # Regression: n <= 0 ran zero resamples and leaked IndexError.
    with pytest.raises(ValueError, match=rf"^n must be at least 1 resample, got {n}$"):
        ablation_control(_Y4, _REAL4, _ABL4, n=n, seed=0)
    assert ablation_control(_Y4, _REAL4, _ABL4, n=1, seed=0).n_resamples_used == 1


def _not_an_integer_n(value):
    return (
        "^"
        + re.escape(
            f"n must be an integer, got {type(value).__name__} {value!r}; "
            f"positions and counts are not rounded or truncated"
        )
        + "$"
    )


@pytest.mark.parametrize(
    "n", [1.0, 2.5, np.float64(1.0)], ids=["whole", "fractional", "np.float64"]
)
def test_a_non_integer_resample_count_is_refused_by_name(n):
    # Regression (#39): a float n reached range() and leaked Python's own
    # "'float' object cannot be interpreted as an integer", naming nothing.
    with pytest.raises(TypeError, match=_not_an_integer_n(n)):
        ablation_control(_Y4, _REAL4, _ABL4, n=n, seed=0)
    # Positive control: n=1 as a numpy integer is the same run as a Python 1.
    assert ablation_control(_Y4, _REAL4, _ABL4, n=np.int64(1), seed=0) == ablation_control(
        _Y4, _REAL4, _ABL4, n=1, seed=0
    )


def test_degenerate_input_messages_are_exact():
    y, real, ablated = _case()
    with pytest.raises(ValueError, match=r"^lengths differ: y=400, real=399, ablated=400$"):
        ablation_control(y, real[:-1], ablated)
    with pytest.raises(ValueError, match=r"^AUROC needs both classes present in y$"):
        ablation_control(np.ones(10), np.arange(10.0), np.arange(10.0))
    # Positive control: the same arrays, unbroken, run.
    assert ablation_control(y, real, ablated, n=100).n_resamples_used == 100


# --- assert_ablation_changed_input, pinned (#16). Survivors 1 and 2 changed the
# default `name`, which no test read; 9, 12 and 15 sent a float-and-integer pair
# to the exact comparison instead of the tolerant one, and no test mixed dtypes.

_INERT = (
    "the ablated input is identical to the real input, so the ablation did "
    "nothing. Every downstream comparison would report the model as surviving "
    "it -- the strongest possible result, obtained by doing nothing."
)
_SHAPES = "these are meant to be the same inputs with structure destroyed"


def _refusal(real, ablated, **kwargs):
    """The guard's whole refusal message; the test fails if it did not refuse."""
    with pytest.raises(ValueError) as refused:
        assert_ablation_changed_input(real, ablated, **kwargs)
    return str(refused.value)


def test_every_refusal_is_exact_and_names_the_ablation():
    real = np.array([0.0, 1.0, 2.0])
    # The default name leads both refusals. Mutants 1 and 2 changed it (to a
    # padded and an upper-case spelling); only a whole-message check reads it.
    assert _refusal(real, real.copy()) == "ablation: " + _INERT
    assert _refusal(np.zeros((4, 2)), np.zeros((4, 3))) == (
        f"ablation: shapes differ, real=(4, 2) ablated=(4, 3); {_SHAPES}"
    )
    # A caller's name replaces it in both.
    assert _refusal(real, real.copy(), name="dinucleotide shuffle") == (
        "dinucleotide shuffle: " + _INERT
    )
    assert _refusal(real, real[:2], name="dinucleotide shuffle") == (
        f"dinucleotide shuffle: shapes differ, real=(3,) ablated=(2,); {_SHAPES}"
    )
    # Positive control: the same input, actually ablated, passes. The guard
    # returns None and nothing else.
    assert assert_ablation_changed_input(real, real[::-1]) is None
    assert assert_ablation_changed_input(real, real[::-1], name="dinucleotide shuffle") is None


_NEAR_3 = 3.0 + 1e-9  # equal to 3 within allclose's tolerance, unequal exactly


@pytest.mark.parametrize(
    ("real", "ablated"),
    [
        (np.array([1, 2, 3]), np.array([1.0, 2.0, _NEAR_3])),
        (np.array([1.0, 2.0, _NEAR_3]), np.array([1, 2, 3])),
        (np.array([1, 2, 3]), np.array([1, 2, 3 + 1e-9j])),
        (np.array([1, 2, 3 + 1e-9j]), np.array([1, 2, 3])),
    ],
    ids=["int-float", "float-int", "int-complex", "complex-int"],
)
def test_a_float_on_EITHER_side_selects_the_tolerant_comparison(real, ablated):
    # An ablation that only round-tripped integer input through float
    # arithmetic did nothing, and must be refused. Mutant 9 (`or` -> `and`)
    # needed a float on BOTH sides; 12 and 15 ("fc" -> "FC") ignored real's
    # dtype and ablated's respectively. Each compared exactly instead.
    assert not np.array_equal(real, ablated)  # the exact comparison misses it
    assert _refusal(real, ablated) == "ablation: " + _INERT
    # Positive control: the same dtypes with a real change pass.
    changed = ablated.copy()
    changed[1] += 1
    assert assert_ablation_changed_input(real, changed) is None


def test_integers_on_both_sides_compare_exactly():
    # The other side of the same dispatch: no float anywhere, so equality is
    # exact. One unit on a large integer id is a change, although allclose's
    # relative tolerance (1e-5 * 1e9 = 1e4) would call the pair identical.
    real = np.array([10**9, 7])
    moved = np.array([10**9 + 1, 7])
    assert np.allclose(real, moved)  # the tolerant comparison misses it
    assert assert_ablation_changed_input(real, moved) is None
    # Positive control: the refusal still fires on this path.
    assert _refusal(real, real.copy()) == "ablation: " + _INERT


# --- A missing value on the exact path (#16). The float path has matched NaN to
# NaN since 1551a09 (`equal_nan=True`). The exact path, which takes every other
# dtype, compared with `==`, and NaT and a NaN held in an object array are
# unequal to themselves too: two identical inputs holding one passed the guard.

_DAYS, _SECONDS = "datetime64[D]", "timedelta64[s]"
_HOLDING_A_MISSING_VALUE = {
    # real; the same values, rebuilt; one present value changed; the gap filled
    "datetime-NaT": (
        np.array(["2020-01-01", "NaT", "2020-01-03"], dtype=_DAYS),
        np.array(["2020-01-01", "NaT", "2020-01-03"], dtype=_DAYS),
        np.array(["2020-01-01", "NaT", "2020-01-04"], dtype=_DAYS),
        np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype=_DAYS),
    ),
    "timedelta-NaT": (
        np.array([1, "NaT", 3], dtype=_SECONDS),
        np.array([1, "NaT", 3], dtype=_SECONDS),
        np.array([1, "NaT", 4], dtype=_SECONDS),
        np.array([1, 2, 3], dtype=_SECONDS),
    ),
    # Sequences with a gap, as pandas stores one in an object column. The
    # rebuilt copy holds a different NaN object, so identity cannot match them.
    "object-NaN": (
        np.array(["ACGT", np.nan, "TTGA"], dtype=object),
        np.array(["ACGT", float("nan"), "TTGA"], dtype=object),
        np.array(["ACGT", np.nan, "GGCC"], dtype=object),
        np.array(["ACGT", "CCAA", "TTGA"], dtype=object),
    ),
}


@pytest.mark.parametrize("case", list(_HOLDING_A_MISSING_VALUE))
def test_identical_inputs_holding_a_missing_value_are_refused(case):
    real, same, changed, filled = _HOLDING_A_MISSING_VALUE[case]
    # Positive controls on the same path: changing a present value, filling
    # the gap, and dropping a value to missing are all changes...
    assert assert_ablation_changed_input(real, changed) is None
    assert assert_ablation_changed_input(real, filled) is None
    assert assert_ablation_changed_input(filled, real) is None
    # ...and identical input with no missing value is refused.
    assert _refusal(filled, filled.copy()) == "ablation: " + _INERT
    # Regression: identical input WITH a missing value passed the guard.
    assert _refusal(real, same) == "ablation: " + _INERT


# --- A float or complex input beside a non-numeric one. Any float or complex
# side sent BOTH to np.allclose, which cannot take an object, str or datetime
# array: float embeddings beside the same values held in an object array (what
# a mixed-type DataFrame's .to_numpy() gives) leaked numpy's TypeError ("ufunc
# 'isfinite' not supported for the input types"), and a str or datetime partner
# leaked DTypePromotionError, from a guard whose job is to answer "did the
# ablation change anything".
_FLOATS = np.array([0.5, np.nan, 2.0])


def test_a_float_input_beside_a_non_numeric_one_is_compared_not_crashed():
    # Regression: the same values in an object array are identical, NaN
    # included, and are refused as such.
    same = np.array([0.5, float("nan"), 2.0], dtype=object)
    assert _refusal(_FLOATS, same) == "ablation: " + _INERT
    assert _refusal(same, _FLOATS) == "ablation: " + _INERT
    assert _refusal(_FLOATS.astype(complex), same) == "ablation: " + _INERT
    # Regression: an object, str or datetime partner that differs is a change.
    for changed in (
        np.array([0.5, float("nan"), 3.0], dtype=object),
        np.array([0.5, 1.0, 2.0], dtype=object),  # the gap filled
        np.array(["0.5", "nan", "2.0"]),
        np.array(["2020-01-01", "NaT", "2020-01-03"], dtype="datetime64[D]"),
    ):
        assert assert_ablation_changed_input(_FLOATS, changed) is None
        assert assert_ablation_changed_input(changed, _FLOATS) is None
    # Positive control: two numeric inputs keep the tolerant comparison, so a
    # float error far inside allclose's tolerance is still "identical"...
    assert _refusal(_FLOATS, _FLOATS + 1e-12) == "ablation: " + _INERT
    assert _refusal(np.array([0, 1, 2]), np.array([0.0, 1.0, 2.0])) == "ablation: " + _INERT
    # ...and a real change to a float input still passes.
    assert assert_ablation_changed_input(_FLOATS, np.array([0.5, np.nan, 2.5])) is None


# --- Object cells whose comparison is not a bool. The exact path compared an
# object array with numpy's `==`, which turns each cell's comparison into a
# bool. pandas' missing value `pd.NA` compares to NA, which refuses bool(), so
# a string column with a gap leaked `TypeError: boolean value of NA is
# ambiguous`; an ndarray cell (a pandas column of per-sample embeddings, the
# representation the docstring says to check) compares element-wise and leaked
# numpy's `ValueError: The truth value of an array ... is ambiguous` -- whether
# or not the ablation had changed anything.


def _strings_with_a_gap(*values):
    import pandas as pd

    return pd.Series(pd.array(list(values), dtype="string"))


def test_a_pandas_NA_cell_is_a_missing_value_not_a_crash():
    real = _strings_with_a_gap("ACGT", None, "TTGA")
    # Regression: identical input holding pd.NA is refused as identical...
    assert _refusal(real, _strings_with_a_gap("ACGT", None, "TTGA")) == "ablation: " + _INERT
    # ...and a changed value beside the gap, or the gap filled, is a change.
    assert assert_ablation_changed_input(real, _strings_with_a_gap("ACGT", None, "GGCC")) is None
    assert assert_ablation_changed_input(real, _strings_with_a_gap("ACGT", "CCAA", "TTGA")) is None
    assert assert_ablation_changed_input(_strings_with_a_gap("ACGT", "CCAA", "TTGA"), real) is None
    # NA beside a NaN held in an object array: both missing, so identical.
    nan_gap = np.array(["ACGT", np.nan, "TTGA"], dtype=object)
    assert _refusal(real, nan_gap) == "ablation: " + _INERT
    # Positive control: the same strings with no gap keep both outcomes.
    full = _strings_with_a_gap("ACGT", "CCAA", "TTGA")
    assert _refusal(full, full.copy()) == "ablation: " + _INERT
    assert assert_ablation_changed_input(full, _strings_with_a_gap("ACGT", "CCAA", "GGCC")) is None


def _cells(*arrays):
    """An object array whose cells are arrays, as a DataFrame column of them."""
    out = np.empty(len(arrays), dtype=object)
    for i, a in enumerate(arrays):
        out[i] = np.asarray(a)
    return out


@pytest.mark.parametrize("ragged", [False, True], ids=["same-length", "ragged"])
def test_an_object_column_of_embeddings_is_compared_cell_by_cell(ragged):
    import pandas as pd

    second = [3.0, 4.0, 5.0] if ragged else [3.0, 4.0]
    real = pd.Series(list(_cells([1.0, 2.0], second)))
    # Regression: identical embeddings are refused, not crashed on...
    assert _refusal(real, pd.Series(list(_cells([1.0, 2.0], second)))) == "ablation: " + _INERT
    # ...and changed ones pass: a value, a cell's length, a NaN filled.
    assert assert_ablation_changed_input(real, _cells([1.0, 2.5], second)) is None
    assert assert_ablation_changed_input(real, _cells([1.0, 2.0, 0.0], second)) is None
    gap = _cells([1.0, np.nan], second)
    assert assert_ablation_changed_input(gap, _cells([1.0, 2.0], second)) is None
    # A cell is compared as the same float array would be at the top level:
    # NaN matches NaN, and float error inside allclose's tolerance is no change.
    assert _refusal(gap, _cells([1.0, np.nan], second)) == "ablation: " + _INERT
    assert _refusal(real, _cells([1.0, 2.0 + 1e-12], second)) == "ablation: " + _INERT
    # Positive control: the same values as a plain 2-D float array still work.
    if not ragged:
        flat = np.array([[1.0, 2.0], [3.0, 4.0]])
        assert _refusal(flat, flat.copy()) == "ablation: " + _INERT
        assert assert_ablation_changed_input(flat, flat[::-1]) is None


def test_a_ragged_list_of_token_lists_is_compared_not_crashed():
    # Tokenised sequences of different lengths: np.asarray refuses the list
    # ("inhomogeneous shape") and the guard leaked that ValueError.
    real = [["AC", "GT"], ["TT", "GA", "CC"]]
    assert _refusal(real, [["AC", "GT"], ["TT", "GA", "CC"]]) == "ablation: " + _INERT
    assert assert_ablation_changed_input(real, [["GT", "AC"], ["TT", "GA", "CC"]]) is None
    assert assert_ablation_changed_input(real, [["AC", "GT", "CC"], ["TT", "GA"]]) is None
    # Made rectangular, it is a different shape, refused as for any array.
    assert _refusal(real, [["AC", "GT"], ["TT", "GA"]]) == (
        f"ablation: shapes differ, real=(2,) ablated=(2, 2); {_SHAPES}"
    )
    # Positive control: rectangular token lists take the ordinary str path.
    square = [["AC", "GT"], ["TT", "GA"]]
    assert _refusal(square, [list(row) for row in square]) == "ablation: " + _INERT
    assert assert_ablation_changed_input(square, [["AC", "GT"], ["TT", "AG"]]) is None


def test_object_input_numpy_can_compare_never_goes_cell_by_cell(monkeypatch):
    # A column of strings or floats is the common object input. numpy compares
    # it in one call; the cell-by-cell fallback costs ~85x as much per cell
    # (0.44 s against 0.005 s on 200k strings), so it must not run there.
    from confound_controls import ablation

    def _only_where_numpy_cannot(r, a):
        raise AssertionError(f"cell-by-cell ran on {r!r}, {a!r}")

    monkeypatch.setattr(ablation, "_same_cell", _only_where_numpy_cannot)
    words = np.array(["ACGT", "TTGA", float("nan"), 2.5, 3, None], dtype=object)
    assert _refusal(words, words.copy()) == "ablation: " + _INERT
    assert assert_ablation_changed_input(words, words[::-1]) is None
    assert _refusal(_FLOATS, _FLOATS.astype(object)) == "ablation: " + _INERT
    # Positive control: a cell numpy cannot compare does reach the fallback.
    with pytest.raises(AssertionError, match="cell-by-cell ran"):
        assert_ablation_changed_input(_cells([1.0, 2.0]), _cells([1.0, 2.0]))


def test_a_structured_array_beside_another_dtype_still_leaks_numpy_TypeError():
    # Not fixed here, pinned so a change is deliberate: numpy cannot compare a
    # structured array with a plain one, or with one of other fields, and
    # whether such a pair is "changed" or "not the same inputs" is the owner's
    # call (see the PR's "Needs owner decision"). Only object input falls back.
    records = np.array([(1, 2.0)], dtype=[("a", int), ("b", float)])
    with pytest.raises(TypeError, match="Cannot compare structured or void to non-void"):
        assert_ablation_changed_input(records, np.array([1.0]))
    renamed = np.array([(1, 2.0)], dtype=[("x", int), ("y", float)])
    with pytest.raises(TypeError, match="Cannot compare structured arrays unless"):
        assert_ablation_changed_input(records, renamed)
    # Positive control: structured beside structured of the same fields works.
    assert _refusal(records, records.copy()) == "ablation: " + _INERT
    changed = records.copy()
    changed["b"] = 3.0
    assert assert_ablation_changed_input(records, changed) is None


# --- Invariants, table-driven. Hypothesis is not a locked dependency (see
# tests/test_properties.py, which skips without it), so the module's main
# invariants are checked here over fixed tables that run everywhere.

# (n samples, positive fraction, real noise, ablated noise or None, seed)
_TABLE = [
    (40, 0.5, 0.4, None, 0),
    (40, 0.5, 0.4, 1.0, 1),
    (60, 0.25, 0.6, 0.6, 2),
    (30, 0.5, 2.0, None, 3),
    (24, 0.5, 0.1, 0.1, 4),
    (50, 0.2, 1.0, 3.0, 5),
    (16, 0.5, 0.5, None, 6),
    (80, 0.5, 1.5, 1.5, 7),
]
# Few resamples: the invariants hold for any n, and each call costs ~2 ms per resample.
_N = 40
_TABLE_IDS = [f"n{n}-pos{f}-r{r}-a{a}-s{s}" for n, f, r, a, s in _TABLE]


def _table_case(n, frac, real_sd, ablated_sd, seed):
    rng = np.random.default_rng(seed)
    k = max(2, round(n * frac))
    y = np.r_[np.ones(k, int), np.zeros(n - k, int)]
    real = y + rng.normal(0, real_sd, n)
    ablated = rng.normal(0, 1, n) if ablated_sd is None else y + rng.normal(0, ablated_sd, n)
    return y, real, ablated


def _verdict_from_fields(res, max_ci_width=None):
    """The documented decision, recomputed from the reported intervals."""
    delta_excludes_zero = res.delta_lo > 0 or res.delta_hi < 0
    if max_ci_width is not None and res.delta_hi - res.delta_lo > max_ci_width:
        return ABLATION_INCONCLUSIVE
    if res.ablated_includes_chance and delta_excludes_zero:
        return STRUCTURE_DEPENDENT
    if not res.ablated_includes_chance and not delta_excludes_zero:
        return STRUCTURE_INDEPENDENT
    return PARTIAL


@pytest.mark.parametrize("case", _TABLE, ids=_TABLE_IDS)
def test_every_field_keeps_its_invariants(case):
    from sklearn.metrics import roc_auc_score

    y, real, ablated = _table_case(*case)
    n = _N
    res = ablation_control(y, real, ablated, n=n, seed=case[-1])
    assert res.auroc_real == roc_auc_score(y, real)
    assert res.auroc_ablated == roc_auc_score(y, ablated)
    assert res.delta == res.auroc_real - res.auroc_ablated
    assert -1.0 <= res.delta_lo <= res.delta_hi <= 1.0
    assert 0.0 <= res.ablated_lo <= res.ablated_hi <= 1.0
    assert 2 * res.n_resamples_used >= n and res.n_resamples_used <= n
    assert res.ablated_includes_chance == (res.ablated_lo <= 0.5 <= res.ablated_hi)
    assert res.verdict == _verdict_from_fields(res)
    # Every width bar gives the verdict the fields say it should: below the
    # width, at it, and none at all.
    width = res.delta_hi - res.delta_lo
    for bar in (None, width, float(np.nextafter(width, 0)), 0.0, 1.0):
        again = ablation_control(y, real, ablated, n=n, seed=case[-1], max_ci_width=bar)
        assert again.verdict == _verdict_from_fields(res, bar), bar
    # Positive control for the recomputation: it does distinguish verdicts.
    assert _verdict_from_fields(res, float(np.nextafter(width, 0))) == ABLATION_INCONCLUSIVE


@pytest.mark.parametrize("case", _TABLE, ids=_TABLE_IDS)
def test_the_result_depends_on_ranks_labels_and_seed_only(case):
    import pandas as pd

    y, real, ablated = _table_case(*case)
    seed = case[-1]
    base = ablation_control(y, real, ablated, n=_N, seed=seed)
    # Same seed, same answer; the container does not matter.
    assert ablation_control(y, real, ablated, n=_N, seed=seed) == base
    assert ablation_control(list(y), list(real), list(ablated), n=_N, seed=seed) == base
    assert ablation_control(pd.Series(y), pd.Series(real), tuple(ablated), n=_N, seed=seed) == base
    # AUROC reads only the order of the scores: a strictly increasing map of
    # both score vectors changes nothing.
    assert ablation_control(y, np.exp(real), 3 * ablated + 1, n=_N, seed=seed) == base
    # Labels: any two values, the larger one positive.
    for pos, neg in ((True, False), (1, -1), ("pos", "neg"), (7.0, 2.0)):
        relabelled = np.where(y == 1, pos, neg)
        assert ablation_control(relabelled, real, ablated, n=_N, seed=seed) == base
    # Positive control: the seed and the labels DO reach the result. (The seed
    # is shown on a case that is not perfectly separated, where every
    # resample's AUROC is 1 whatever the seed.)
    y1, real1, ablated1 = _table_case(*_TABLE[1])
    assert ablation_control(y1, real1, ablated1, n=_N, seed=seed) != ablation_control(
        y1, real1, ablated1, n=_N, seed=seed + 1
    )
    flipped = ablation_control(1 - y, real, ablated, n=_N, seed=seed)
    assert flipped.auroc_real == pytest.approx(1 - base.auroc_real, abs=1e-12)


@pytest.mark.parametrize("case", _TABLE, ids=_TABLE_IDS)
def test_swapping_real_and_ablated_negates_the_delta(case):
    y, real, ablated = _table_case(*case)
    seed = case[-1]
    fwd = ablation_control(y, real, ablated, n=_N, seed=seed)
    rev = ablation_control(y, ablated, real, n=_N, seed=seed)
    assert rev.delta == -fwd.delta
    assert rev.delta_lo == pytest.approx(-fwd.delta_hi, abs=1e-12)
    assert rev.delta_hi == pytest.approx(-fwd.delta_lo, abs=1e-12)
    assert rev.n_resamples_used == fwd.n_resamples_used
    # Reversing the ablated ranking mirrors its AUROC about chance, and so its
    # interval: distance from chance, not height above it, decides separation.
    mirrored = ablation_control(y, real, -ablated, n=_N, seed=seed)
    assert mirrored.auroc_ablated == pytest.approx(1 - fwd.auroc_ablated, abs=1e-12)
    assert mirrored.ablated_lo == pytest.approx(1 - fwd.ablated_hi, abs=1e-12)
    assert mirrored.ablated_hi == pytest.approx(1 - fwd.ablated_lo, abs=1e-12)
    assert mirrored.ablated_includes_chance == fwd.ablated_includes_chance
    # An inert ablation: a delta of exactly zero in every resample.
    inert = ablation_control(y, real, real.copy(), n=_N, seed=seed)
    assert inert.delta == inert.delta_lo == inert.delta_hi == 0.0


# Inputs of every shape the guard takes: each beside its copy is refused, each
# beside the same input with one cell changed passes, in either order.
def _guard_table():
    import pandas as pd

    nan = float("nan")
    return {
        "float": (np.array([0.5, nan, 2.0]), np.array([0.5, nan, 2.5])),
        "complex": (np.array([1 + 1j, 2.0]), np.array([1 + 2j, 2.0])),
        "int": (np.array([10**12, 3]), np.array([10**12 + 1, 3])),
        "bool": (np.array([True, False]), np.array([True, True])),
        "str": (np.array(["ACGT", "TTGA"]), np.array(["ACGT", "TTGC"])),
        "bytes": (np.array([b"AC", b"GT"]), np.array([b"AC", b"TG"])),
        "datetime": (
            np.array(["2020-01-01", "NaT"], dtype="datetime64[D]"),
            np.array(["2020-01-02", "NaT"], dtype="datetime64[D]"),
        ),
        "2d-float": (np.arange(6.0).reshape(2, 3), np.arange(6.0).reshape(2, 3)[:, ::-1]),
        "object-mixed": (
            np.array(["AC", nan, 3, None], dtype=object),
            np.array(["AC", nan, 4, None], dtype=object),
        ),
        "pd-string-NA": (
            pd.Series(pd.array(["AC", None], dtype="string")),
            pd.Series(pd.array(["CA", None], dtype="string")),
        ),
        "pd-Int64-NA": (
            pd.array([1, None, 3], dtype="Int64"),
            pd.array([1, None, 4], dtype="Int64"),
        ),
        "array-cells": (_cells([1.0, nan], [2.0]), _cells([1.0, nan], [2.5])),
        "nested-object": (
            _cells(_cells([1.0], ["AC"]), [3]),
            _cells(_cells([1.0], ["CA"]), [3]),
        ),
        "ragged-lists": ([[1, 2], [3]], [[1, 2], [4]]),
        "list-of-tuples": ([(1, "a"), (2, "b")], [(1, "a"), (2, "c")]),
        "scalar": (np.float64(1.5), np.float64(2.5)),
        "empty-cell": (_cells([], [1.0]), _cells([0.0], [1.0])),
        # A cell that is itself ragged, which np.ndim cannot even measure.
        "ragged-in-a-cell": (_raw_cells([[1, 2], [3]], [4]), _raw_cells([[1, 2], [5]], [4])),
        # ...holding arrays, whose list `==` cannot answer either.
        "ragged-arrays-in-a-cell": (
            _raw_cells([np.array([1.0, 2.0]), np.array([3.0])], [4]),
            _raw_cells([np.array([1.0, 2.0]), np.array([3.5])], [4]),
        ),
        # An embedding beside a missing one (None), in either column.
        "array-or-missing-cell": (
            _raw_cells(np.array([1.0, 2.0]), None),
            _raw_cells(np.array([1.0, 2.0]), np.array([3.0, 4.0])),
        ),
    }


def _raw_cells(*values):
    """An object array holding `values` exactly as given, lists included."""
    out = np.empty(len(values), dtype=object)
    for i, v in enumerate(values):
        out[i] = v
    return out


@pytest.mark.parametrize("kind", list(_guard_table()))
def test_the_guard_refuses_a_copy_and_passes_a_change_in_either_order(kind):
    import copy

    real, changed = _guard_table()[kind]
    for x in (real, changed):
        assert _refusal(x, copy.deepcopy(x)) == "ablation: " + _INERT
        assert _refusal(x, copy.deepcopy(x), name=kind) == f"{kind}: " + _INERT
    assert assert_ablation_changed_input(real, changed) is None
    assert assert_ablation_changed_input(changed, real) is None


def test_object_input_the_old_comparison_answered_keeps_its_answer():
    # The cell-by-cell rules apply only where numpy's own `==` could not answer
    # (pd.NA, cells of two or more values). Where it did answer, its answer
    # stands, even where the new rules would differ:
    nan = float("nan")
    lists_with_nan = ([[1.0, nan]], [[1.0, float("nan")]])  # distinct NaN objects
    near_lists = ([[0.1, 0.2]], [[0.1, 0.2 + 1e-12]])
    near_single = (_cells([2.0]), _cells([2.0 + 1e-12]))  # 1-value cells answer `==`
    near_floats = (np.array([2.0], dtype=object), np.array([2.0 + 1e-12], dtype=object))
    for real, ablated in (
        (_raw_cells(*lists_with_nan[0]), _raw_cells(*lists_with_nan[1])),
        (_raw_cells(*near_lists[0]), _raw_cells(*near_lists[1])),
        near_single,
        near_floats,
    ):
        assert assert_ablation_changed_input(real, ablated) is None
    # ...while the same values in cells of two or more go by the new rules.
    assert _refusal(_cells([2.0, 1.0]), _cells([2.0 + 1e-12, 1.0])) == "ablation: " + _INERT
    # Positive control: an identical 1-value cell, NaN included, is refused.
    assert _refusal(_cells([nan]), _cells([nan])) == "ablation: " + _INERT
    assert _refusal(_cells([2.0]), _cells([2.0])) == "ablation: " + _INERT

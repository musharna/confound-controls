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
    return (
        f"^only {k} of {n} resamples contained both classes; the intervals "
        f"would rest on too few replicates to mean anything$"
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

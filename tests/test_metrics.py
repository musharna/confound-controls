"""bootstrap_auroc: refusals read whole, thresholds tested at the boundary."""

import re

import numpy as np
import pytest

from confound_controls import (
    DRIVEN,
    INCONCLUSIVE,
    INVERTED,
    PARTIAL,
    ROBUST,
    AurocCI,
    bootstrap_auroc,
    recovery,
    verdict,
)


def _too_few(k, n, n_pos, n_neg):
    return (
        rf"^only {k} of {n} bootstrap resamples contained both classes; the interval "
        rf"would be built from too few replicates to mean anything "
        rf"\(n_pos={n_pos}, n_neg={n_neg}\)$"
    )


# Four rows, one positive: under RandomState(seed) the lone n=1 resample is
# rows [0, 3, 1, 0] for seed 0 (both classes) and misses the positive for
# seed 4. Seed 0's resample has AUROC 0.5 while the full data has 1/3, so an
# interval that echoed the point estimate would read differently.
_Y4 = np.array([1, 0, 0, 0])
_P4 = np.array([0.2, 0.1, 0.9, 0.3])

# Two rows, one per class: a resample has both classes with probability 1/2,
# so the count of usable resamples straddles half of n. Every usable resample
# has AUROC 0 (the positive scores lower), so an accepted run is (0, 0, 0).
_Y2 = np.array([1, 0])
_P2 = np.array([0.2, 0.8])


def _assert_lone_usable_resample(ci):
    # roc_auc_score's trapezoid gives 1/3 to within rounding, not bit-exactly.
    assert ci.point == pytest.approx(1 / 3, abs=1e-12)
    assert (ci.lo, ci.hi) == (0.5, 0.5)


def test_a_single_unusable_resample_is_a_ValueError_not_an_IndexError():
    # Regression: `len(stats) < n // 2` floored the bar to 0 at n=1, so a run
    # whose only resample missed a class reached np.percentile([]) and leaked
    # IndexError instead of the "too few replicates" refusal.
    with pytest.raises(ValueError, match=_too_few(0, 1, 1, 3)):
        bootstrap_auroc(_Y4, _P4, n=1, seed=4)
    # Positive control: the same rows and n=1 with a usable resample succeed,
    # and the interval is that resample's AUROC, not the point estimate.
    _assert_lone_usable_resample(bootstrap_auroc(_Y4, _P4, n=1, seed=0))


@pytest.mark.parametrize("n", [0, -3])
def test_a_non_positive_resample_count_is_refused(n):
    # Regression: n <= 0 ran zero resamples and leaked IndexError.
    with pytest.raises(ValueError, match=rf"^n must be at least 1 resample, got {n}$"):
        bootstrap_auroc(_Y4, _P4, n=n, seed=0)
    # Positive control: the smallest valid n runs.
    _assert_lone_usable_resample(bootstrap_auroc(_Y4, _P4, n=1, seed=0))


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
        bootstrap_auroc(_Y4, _P4, n=n, seed=0)
    # Positive control: n=1 as a numpy integer is the same run as a Python 1.
    assert bootstrap_auroc(_Y4, _P4, n=np.int64(1), seed=0) == bootstrap_auroc(
        _Y4, _P4, n=1, seed=0
    )


def test_resample_floor_is_a_true_half_of_n_for_odd_n():
    # n=9: the bar is 4.5, so 5 usable passes and 4 is refused. (Until #16 the
    # bar was `n // 2` = 4, which let 4 of 9 through.)
    # seed 1: 5 usable, the fewest an odd n=9 accepts.
    assert bootstrap_auroc(_Y2, _P2, n=9, seed=1) == AurocCI(0.0, 0.0, 0.0)
    # seed 0: 4 usable, exactly the old floored bar -> now refused.
    with pytest.raises(ValueError, match=_too_few(4, 9, 1, 1)):
        bootstrap_auroc(_Y2, _P2, n=9, seed=0)
    # seed 13: 3 usable -> refused.
    with pytest.raises(ValueError, match=_too_few(3, 9, 1, 1)):
        bootstrap_auroc(_Y2, _P2, n=9, seed=13)


def test_even_n_accepts_exactly_half_and_refuses_one_fewer():
    # seed 0, n=10: 5 usable, exactly half -> accepted.
    assert bootstrap_auroc(_Y2, _P2, n=10, seed=0) == AurocCI(0.0, 0.0, 0.0)
    # seed 3, n=10: 4 usable -> refused.
    with pytest.raises(ValueError, match=_too_few(4, 10, 1, 1)):
        bootstrap_auroc(_Y2, _P2, n=10, seed=3)


# --- Exact pins (#16: 21 mutants survived on tests that checked properties,
# matched refusals on a substring, and never called the defaults by value).

EXACT = 1e-12

# 20 positives, 20 negatives, distinct integer scores 0..39, AUROC 0.715. The
# percentiles land between distinct bootstrap AUROCs, so the pin moves under
# n=2001 (lo by 2e-5), seed=43, an unseeded RNG, and percentiles 3.5 / 98.5.
_Y40 = np.r_[np.ones(20, int), np.zeros(20, int)]
_P40 = np.array(
    [31, 26, 35, 30, 20, 32, 39, 37, 15, 7, 16, 28, 0, 25, 8, 14, 19, 23, 33, 38]
    + [12, 34, 4, 21, 29, 13, 3, 2, 6, 18, 1, 9, 10, 24, 17, 22, 5, 11, 27, 36]
)


def test_default_call_is_pinned_exactly():
    ci = bootstrap_auroc(_Y40, _P40)
    assert ci.point == pytest.approx(0.715, abs=EXACT)
    assert ci.lo == pytest.approx(0.5421783358652386, abs=EXACT)
    assert ci.hi == pytest.approx(0.8671953124999999, abs=EXACT)
    assert all(type(v) is float for v in (ci.point, ci.lo, ci.hi))
    # The defaults are n=2000, seed=42, and the same call twice is the same
    # result, not merely close.
    assert bootstrap_auroc(_Y40, _P40, n=2000, seed=42) == ci
    assert bootstrap_auroc(_Y40, _P40) == ci


def test_a_different_seed_is_a_different_interval_on_the_same_point():
    ci = bootstrap_auroc(_Y40, _P40, seed=43)
    assert ci.point == pytest.approx(0.715, abs=EXACT)
    assert ci.lo == pytest.approx(0.5513566112250322, abs=EXACT)
    assert ci.hi == pytest.approx(0.8596856725146197, abs=EXACT)


def test_a_length_mismatch_names_both_lengths():
    with pytest.raises(ValueError, match=r"^y has 3 entries, p has 2$"):
        bootstrap_auroc([1, 0, 1], [0.1, 0.2])
    with pytest.raises(ValueError, match=r"^y has 2 entries, p has 3$"):
        bootstrap_auroc([1, 0], [0.1, 0.2, 0.3])
    # Positive control: equal lengths run.
    assert bootstrap_auroc([1, 0], [0.9, 0.1], n=10, seed=0) == AurocCI(1.0, 1.0, 1.0)


def test_a_single_class_is_refused_with_the_whole_message():
    for y in (np.ones(10), np.zeros(10)):
        with pytest.raises(ValueError, match=r"^AUROC needs both classes present in y$"):
            bootstrap_auroc(y, np.arange(10.0))
    # Positive control: both classes present, perfectly separated.
    ci = bootstrap_auroc(np.r_[np.ones(50), np.zeros(50)], np.r_[np.ones(50), np.zeros(50)])
    assert ci == AurocCI(1.0, 1.0, 1.0)


def test_too_few_resamples_message_names_the_class_counts():
    # Unequal classes (1 positive, 2 negatives) so a message that counts the
    # wrong class, or the complement, reads differently.
    y = np.array([1, 0, 0])
    p = np.array([0.2, 0.8, 0.1])
    msg = (
        "only 1 of 4 bootstrap resamples contained both classes; the interval "
        "would be built from too few replicates to mean anything (n_pos=1, n_neg=2)"
    )
    with pytest.raises(ValueError) as exc:
        bootstrap_auroc(y, p, n=4, seed=3)
    assert str(exc.value) == msg

    # Positive control on the same rows: seed 0 keeps resamples 1, 3 and 4
    # (AUROC 0, 1, 1; resample 2 is all negatives). Counting stopped at the
    # unusable draw would leave one replicate and be refused.
    ci = bootstrap_auroc(y, p, n=4, seed=0)
    assert ci.point == 0.5
    assert ci.lo == pytest.approx(0.05, abs=EXACT)
    assert ci.hi == 1.0


# --- verdict and recovery (#16): their tests sat far from every threshold, so
# `>=` for `>` at the width cap and the recovery threshold, and `hi + lo` for
# `hi - lo`, survived. Each threshold is tested exactly at it and one float step
# past it, on values whose arithmetic is exact.

_UP = np.nextafter


def test_recovery_exactly_at_the_default_threshold_is_robust():
    # (0.85 - 0.5) / (1.0 - 0.5) is exactly 0.7 in float64, the default
    # threshold; one ulp lower in the point is below it.
    assert recovery(0.85, 1.0) == 0.7
    assert recovery(_UP(0.85, 0), 1.0) < 0.7
    ci = AurocCI(0.85, 0.6, 0.95)
    assert verdict(ci, anchor=1.0) == ROBUST
    assert verdict(ci, anchor=1.0, recovery_threshold=0.70) == ROBUST
    below = AurocCI(_UP(0.85, 0), 0.6, 0.95)
    assert verdict(below, anchor=1.0) == PARTIAL
    # The threshold is the caller's: recovery 0.5 is PARTIAL by default, ROBUST at 0.5.
    assert verdict(AurocCI(0.75, 0.6, 0.95), anchor=1.0) == PARTIAL
    assert verdict(AurocCI(0.75, 0.6, 0.95), anchor=1.0, recovery_threshold=0.5) == ROBUST


def test_an_interval_exactly_as_wide_as_the_cap_is_not_inconclusive():
    # 0.75 - 0.25 is exactly 0.5. The cap refuses intervals WIDER than it.
    at_cap = AurocCI(0.5, 0.25, 0.75)
    assert verdict(at_cap, anchor=0.9, max_ci_width=0.5) == DRIVEN
    assert verdict(at_cap, anchor=0.9, max_ci_width=_UP(0.5, 0)) == INCONCLUSIVE
    # The width is hi - lo: a narrow interval far from 0 is not wide, however
    # large hi + lo is.
    narrow = AurocCI(0.58, 0.55, 0.6)
    assert verdict(narrow, anchor=0.9, max_ci_width=0.5) == PARTIAL
    # Off by default: the same wide interval with no cap is classified.
    assert verdict(AurocCI(0.75, 0.30, 0.98), anchor=0.9) == DRIVEN


def test_every_verdict_on_one_anchor():
    # One anchor, one interval per outcome, each written out.
    anchor = 0.9
    assert verdict(AurocCI(0.85, 0.80, 0.90), anchor) == ROBUST
    assert verdict(AurocCI(0.55, 0.45, 0.65), anchor) == DRIVEN
    assert verdict(AurocCI(0.58, 0.52, 0.64), anchor) == PARTIAL
    assert verdict(AurocCI(0.42, 0.36, 0.48), anchor) == INVERTED
    assert verdict(AurocCI(0.55, 0.20, 0.90), anchor, max_ci_width=0.3) == INCONCLUSIVE
    # Recovery alone does not make a result robust: a high point on an interval
    # that straddles chance is confound-driven.
    assert verdict(AurocCI(0.85, 0.45, 0.95), anchor) == DRIVEN
    # The vocabulary, spelled as published.
    assert (ROBUST, DRIVEN, PARTIAL, INCONCLUSIVE, INVERTED) == (
        "confound-robust",
        "confound-driven",
        "partial",
        "inconclusive",
        "inverted",
    )


def test_an_interval_touching_chance_does_not_exclude_it():
    # excludes_chance is strict on both sides: lo == 0.5 or hi == 0.5 touches it.
    assert not AurocCI(0.6, 0.5, 0.7).excludes_chance
    assert AurocCI(0.6, _UP(0.5, 1), 0.7).excludes_chance
    assert not AurocCI(0.4, 0.3, 0.5).excludes_chance
    assert AurocCI(0.4, 0.3, _UP(0.5, 0)).excludes_chance
    assert verdict(AurocCI(0.4, 0.3, 0.5), anchor=0.9) == DRIVEN
    assert verdict(AurocCI(0.4, 0.3, _UP(0.5, 0)), anchor=0.9) == INVERTED


def test_recovery_refuses_an_anchor_at_or_below_chance_with_the_whole_message():
    for anchor in (0.5, 0.3):
        with pytest.raises(ValueError) as exc:
            recovery(0.8, anchor)
        assert str(exc.value) == (
            f"anchor must be above chance to divide by its signal; got {anchor}. "
            "An anchor at or below 0.5 has no above-chance signal to recover, "
            "so the ratio is a non-quantity, not a small number."
        )
    # Positive control: one ulp above chance is accepted, and the ratio is
    # (auroc - 0.5) / (anchor - 0.5) on exact operands.
    assert recovery(0.75, _UP(0.5, 1)) > 0
    assert recovery(0.75, 1.0) == 0.5
    assert recovery(0.25, 1.0) == -0.5
    assert recovery(1.0, 0.75) == 2.0


# --- An interval that is not an interval (#16, found running down verdict's
# `ci.hi < 0.5` survivor, which only an interval with lo > hi could observe).
# AurocCI took any three numbers, and verdict classified them: a real
# 0.45-0.60 interval passed with its bounds swapped read as INVERTED instead of
# DRIVEN, and an all-NaN "interval" -- no measurement at all -- read as
# confound-driven, the very report INCONCLUSIVE exists to prevent.


@pytest.mark.parametrize(
    ("point", "lo", "hi"),
    [
        (0.52, 0.60, 0.45),  # bounds swapped
        (0.6, 0.98, 0.30),  # swapped, so a width test sees a negative width
        (np.nan, np.nan, np.nan),
        (0.8, np.nan, 0.9),
        (0.8, 0.6, np.nan),
        (np.nan, 0.6, 0.9),
        # Infinite values satisfy lo <= hi, and read as the most confident
        # verdict there is: AurocCI(inf, 0.6, 0.9) was ROBUST (review, #42).
        (np.inf, 0.6, 0.9),
        (0.7, 0.6, np.inf),
        (0.7, -np.inf, 0.9),
        (-np.inf, 0.6, 0.9),
    ],
    ids=[
        "swapped",
        "swapped-wide",
        "all-nan",
        "nan-lo",
        "nan-hi",
        "nan-point",
        "inf-point",
        "inf-hi",
        "minus-inf-lo",
        "minus-inf-point",
    ],
)
def test_an_interval_with_lo_above_hi_or_a_non_finite_value_is_refused(point, lo, hi):
    with pytest.raises(ValueError) as exc:
        AurocCI(point, lo, hi)
    assert str(exc.value) == (
        f"AurocCI needs finite values with lo <= hi; got point={point}, lo={lo}, hi={hi}"
    )
    # Positive control: the same numbers as a well-formed interval are
    # accepted and classified.
    ok = AurocCI(0.52, 0.45, 0.60)
    assert (ok.point, ok.lo, ok.hi) == (0.52, 0.45, 0.60)
    assert verdict(ok, anchor=0.9) == DRIVEN


def test_a_zero_width_interval_is_still_an_interval():
    # lo == hi is what bootstrap_auroc returns when every resample agrees
    # (see the (0, 0, 0) and (1, 1, 1) pins above); the check is lo <= hi.
    assert AurocCI(1.0, 1.0, 1.0).excludes_chance
    assert verdict(AurocCI(0.5, 0.5, 0.5), anchor=0.9) == DRIVEN


# --- An anchor or a threshold that is not a number decided the verdict -------
# (fail-loud audit). `anchor <= 0.5` and `recovery >= recovery_threshold` are
# both False for NaN, so a NaN anchor came back as recovery NaN and verdict
# PARTIAL on an interval that is ROBUST against the real anchor; a percentage
# anchor (62.9 for 0.629) shrank recovery a hundredfold to the same PARTIAL; a
# NaN max_ci_width turned the width cap off without a word.

_NOT_AN_AUROC = (
    "must be an AUROC, a finite number in [0, 1]; got {}. Recovery is a ratio "
    "of distances from chance, so NaN, an infinity or a percentage would "
    "rescale every verdict silently."
)


@pytest.mark.parametrize(
    "bad", [np.nan, np.inf, -np.inf, 62.9, np.nextafter(1.0, 2.0), -0.25], ids=str
)
def test_an_anchor_that_is_not_an_auroc_is_refused_not_classified(bad):
    ci = AurocCI(0.62, 0.58, 0.66)
    # Positive control: against the real anchor this interval is robust.
    assert recovery(0.62, 0.629) == pytest.approx(0.12 / 0.129)
    assert verdict(ci, 0.629) == ROBUST
    # Exactly 1.0 is an AUROC; one ulp above it is not.
    assert recovery(0.75, 1.0) == 0.5
    for call in (lambda: recovery(0.62, bad), lambda: verdict(ci, bad)):
        with pytest.raises(ValueError) as exc:
            call()
        assert str(exc.value) == "anchor " + _NOT_AN_AUROC.format(bad)


@pytest.mark.parametrize(
    "bad", [np.nan, np.inf, -np.inf, np.nextafter(1.0, 2.0), np.nextafter(0.0, -1.0)], ids=str
)
def test_recovery_refuses_an_auroc_that_is_not_one(bad):
    # Positive control: both ends of [0, 1] are AUROCs.
    assert recovery(0.0, 0.75) == -2.0
    assert recovery(1.0, 0.75) == 2.0
    with pytest.raises(ValueError) as exc:
        recovery(bad, 0.75)
    assert str(exc.value) == "auroc " + _NOT_AN_AUROC.format(bad)


_NAN_THRESHOLD = (
    "{} is NaN; every comparison with NaN is False, so it would decide every "
    "result the same way without saying so"
)


def test_a_nan_recovery_threshold_is_refused_not_compared():
    ci = AurocCI(0.85, 0.80, 0.90)
    assert verdict(ci, 0.9, recovery_threshold=0.7) == ROBUST  # positive control
    with pytest.raises(ValueError) as exc:
        verdict(ci, 0.9, recovery_threshold=np.nan)
    assert str(exc.value) == _NAN_THRESHOLD.format("recovery_threshold")


def test_a_nan_max_ci_width_is_refused_not_ignored():
    wide = AurocCI(0.55, 0.20, 0.90)
    # Positive control: a real cap marks it inconclusive, and None turns it off.
    assert verdict(wide, 0.9, max_ci_width=0.3) == INCONCLUSIVE
    assert verdict(wide, 0.9, max_ci_width=None) == DRIVEN
    with pytest.raises(ValueError) as exc:
        verdict(wide, 0.9, max_ci_width=np.nan)
    assert str(exc.value) == _NAN_THRESHOLD.format("max_ci_width")


# --- A non-finite anchor or AUROC, as #44's fuzz found it. A NaN anchor is what
# recent scikit-learn's roc_auc_score returns for single-class labels, so it is
# a value a caller can hold without noticing; verdict(AurocCI(0.9, 0.85, 0.95),
# anchor=nan) said "partial". An infinite anchor gave recovery 0.0, so a result
# could never be robust. The fail-loud audit (#45) refuses both with one check
# per argument; this pins it in every pair of slots the fuzz reached.
_NAN, _INF = float("nan"), float("inf")


@pytest.mark.parametrize(
    ("auroc", "anchor"),
    [(0.8, _NAN), (0.8, _INF), (0.8, -_INF), (_NAN, 0.7), (_INF, 0.7), (-_INF, 0.7)],
)
def test_recovery_refuses_a_non_finite_auroc_or_anchor_with_the_whole_message(auroc, anchor):
    named, bad = ("auroc", auroc) if not np.isfinite(auroc) else ("anchor", anchor)
    with pytest.raises(ValueError) as exc:
        recovery(auroc, anchor)
    assert str(exc.value) == f"{named} " + _NOT_AN_AUROC.format(bad)
    if np.isfinite(auroc):
        # Regression: verdict scored against the non-measurement.
        with pytest.raises(ValueError) as exc:
            verdict(AurocCI(0.9, 0.85, 0.95), anchor)
        assert str(exc.value) == "anchor " + _NOT_AN_AUROC.format(anchor)
    # Positive control: finite values in the same slots still divide.
    assert recovery(0.75, 1.0) == 0.5
    assert verdict(AurocCI(0.9, 0.85, 0.95), 0.9) == ROBUST


# --- A ROBUST verdict on an interval that clears chance from BELOW. verdict's
# ROBUST branch asked `ci.excludes_chance`, which is True on either side of
# 0.5, and scored recovery on the point estimate, which a percentile
# bootstrap can leave outside its own interval. So an interval wholly below
# chance -- the docstring's and README's INVERTED -- read as confound-robust
# whenever its point was high enough, and battery_passes counted it a pass.


def test_an_interval_below_chance_is_never_robust_whatever_its_point():
    # A real bootstrap_auroc result, not a hand-built one: both resamples rank
    # the classes the wrong way round, the full data the right way.
    ci = bootstrap_auroc([0, 0, 1, 0, 0, 0], [4.0, 0.0, 3.0, 5.0, 2.0, 1.0], n=2, seed=2)
    assert ci.point == pytest.approx(0.6, abs=EXACT)
    assert ci.lo == pytest.approx(0.2075, abs=EXACT)
    assert ci.hi == pytest.approx(0.4925, abs=EXACT)
    assert recovery(ci.point, 0.6) == pytest.approx(1.0, abs=EXACT)
    assert verdict(ci, anchor=0.6) == INVERTED
    # Hand-built, the same shape, and a recovery threshold low enough that a
    # point below chance clears it: still the reversal, not robustness.
    assert verdict(AurocCI(0.9, 0.3, 0.45), anchor=0.9) == INVERTED
    assert verdict(AurocCI(0.4, 0.35, 0.45), anchor=0.9, recovery_threshold=-1.0) == INVERTED
    # Positive control: the same point and anchor on an interval above chance
    # are robust, and one ulp above chance at lo is enough.
    assert verdict(AurocCI(0.6, 0.55, 0.65), anchor=0.6) == ROBUST
    assert verdict(AurocCI(0.6, _UP(0.5, 1), 0.65), anchor=0.6) == ROBUST


# --- verdict validated its anchor only on the branches past the width cap, so
# an anchor that recovery refuses (NaN, infinite, at or below chance) came
# back INCONCLUSIVE whenever the interval was wide, and raised when it was
# narrow: the same bad argument was refused or accepted depending on the data.


@pytest.mark.parametrize("anchor", [_NAN, _INF, 62.9, 0.5, 0.3])
def test_a_bad_anchor_is_refused_even_when_the_interval_is_too_wide(anchor):
    wide = AurocCI(0.55, 0.20, 0.90)
    with pytest.raises(ValueError, match=r"^anchor must be (an AUROC|above chance)"):
        verdict(wide, anchor, max_ci_width=0.3)
    # Positive control: the same wide interval on a valid anchor is inconclusive.
    assert verdict(wide, 0.9, max_ci_width=0.3) == INCONCLUSIVE


# --- A scalar y or p reached `y.shape[0]` on a 0-d array and leaked a bare
# `IndexError: tuple index out of range`, naming neither argument.


@pytest.mark.parametrize(
    ("y", "p", "name"),
    [(1, 0.5, "y"), (1, [0.5], "y"), ([1, 0], 0.5, "p"), (np.int64(1), [0.5], "y")],
    ids=["both", "y", "p", "np-scalar-y"],
)
def test_a_scalar_y_or_p_is_refused_by_name(y, p, name):
    with pytest.raises(TypeError) as exc:
        bootstrap_auroc(y, p, n=10)
    assert str(exc.value) == (
        f"{name} must be a sequence with one entry per sample, got a scalar "
        f"{np.asarray(y if name == 'y' else p).item()!r}"
    )
    # Positive control: one-entry-per-sample sequences of the same values run.
    assert bootstrap_auroc([1, 0], [0.9, 0.1], n=10, seed=0) == AurocCI(1.0, 1.0, 1.0)


# --- The "too few resamples" refusal counted positives as `y == 1` and
# negatives as `y == 0`. scikit-learn scores the LARGER of two labels as the
# positive class, so on {-1, 1} labels the message said n_neg=0, and on
# {1, 2} it reported the negatives as positives and n_neg=0.


@pytest.mark.parametrize(
    ("y", "n_pos", "n_neg"),
    [
        ([1, -1, -1], 1, 2),
        ([2, 1, 1], 1, 2),
        ([True, False, False], 1, 2),
        ([1, 0, 0], 1, 2),
    ],
    ids=["minus-one-one", "one-two", "bool", "zero-one"],
)
def test_too_few_resamples_counts_the_classes_scikit_learn_scored(y, n_pos, n_neg):
    p = np.array([0.2, 0.8, 0.1])
    with pytest.raises(ValueError, match=_too_few(1, 4, n_pos, n_neg)):
        bootstrap_auroc(np.array(y), p, n=4, seed=3)
    # Positive control: the same rows with a seed that keeps enough resamples
    # give the same interval whatever the two labels are called.
    assert bootstrap_auroc(np.array(y), p, n=4, seed=0) == bootstrap_auroc(
        np.array([1, 0, 0]), p, n=4, seed=0
    )

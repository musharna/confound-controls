"""Boundary-value audit of every public entry point.

Zero, one, the largest finite float, one ulp either side of each threshold,
empty and zero-length collections, NaN and negative numbers. Each test pins an
exact value and carries its own positive control: the legitimate path at the
same boundary is asserted in the same test as the refusal or the defect.

Tests marked ``xfail(strict=True)`` reproduce a defect that is still in the
code; each one names the exception it fails with today (``raises=``), so a
failure for any other reason is reported, and the marker must come off when
the defect is fixed (strict: an unexpected pass fails the suite).

Scales: a power of two multiplies every float exactly, so a computation that
is units-invariant gives the same bits at ``x * 2**k`` as at ``x``, until the
float range itself runs out. The existing units tests stop at 2**+-1000; the
largest finite float is just under 2**1024.
"""

from __future__ import annotations

import linecache
import random
import re
from pathlib import Path

import numpy as np
import pytest

import confound_controls as cc
from confound_controls import (
    DRIVEN,
    INVERTED,
    ROBUST,
    AurocCI,
    BalanceReport,
    ControlSpan,
    GroupedDelta,
    ShuffleResult,
)

_PACKAGE = Path(cc.__file__).resolve().parent
_UP = np.nextafter


def _refused_by_package(exc: BaseException) -> bool:
    """True for a ValueError or TypeError raised by one of this package's own
    `raise` lines; False for one leaked from numpy, scipy, sklearn or Python."""
    if not isinstance(exc, (ValueError, TypeError)):
        return False
    tb = exc.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    path = Path(tb.tb_frame.f_code.co_filename).resolve()
    line = linecache.getline(str(path), tb.tb_lineno).strip()
    return path.parent == _PACKAGE and line.startswith("raise")


class _FixedDraw(random.Random):
    """A random.Random whose every randint returns `value`, so a test chooses
    exactly where sample_control_span puts its control span."""

    def __init__(self, value: int) -> None:
        super().__init__(0)
        self.value = value

    def randint(self, a: int, b: int) -> int:
        assert a <= self.value <= b, (a, self.value, b)
        return self.value


def test_the_refusal_detector_tells_a_package_raise_from_a_leaked_one():
    # Positive control for the helper itself: the package's own "n must be at
    # least 1" is a refusal; numpy's error on a reduction over nothing is not.
    with pytest.raises(ValueError, match=r"^n must be at least 1 resample, got 0$") as own:
        cc.bootstrap_auroc([0, 1], [0.1, 0.9], n=0)
    assert _refused_by_package(own.value)
    # Not matched on numpy's wording, which is numpy's to change; the helper
    # judges where the error was raised, not what it says.
    with pytest.raises(ValueError) as leaked:
        np.max(np.array([]))
    assert not _refused_by_package(leaked.value)


# --- metrics: recovery, AurocCI, verdict, bootstrap_auroc --------------------


def test_recovery_at_the_chance_edge_of_the_anchor():
    with pytest.raises(ValueError, match=r"^anchor must be above chance .*got 0\.5\. "):
        cc.recovery(0.6, 0.5)
    just_above = float(_UP(0.5, 1.0))
    assert cc.recovery(0.5, just_above) == 0.0
    assert cc.recovery(just_above, just_above) == 1.0
    # Both ends of the AUROC range against the strongest anchor.
    assert cc.recovery(1.0, 1.0) == 1.0
    assert cc.recovery(0.0, 1.0) == -1.0
    assert cc.recovery(0.75, 1.0) == 0.5


@pytest.mark.parametrize(
    ("auroc", "anchor", "bad"),
    [
        (0.75, 1.5, "anchor"),
        (0.75, float(_UP(1.0, 2.0)), "anchor"),
        (1.5, 0.75, "auroc"),
        (float(_UP(1.0, 2.0)), 0.75, "auroc"),
        (-0.5, 0.75, "auroc"),
        (float(_UP(0.0, -1.0)), 0.75, "auroc"),
    ],
    ids=[
        "anchor-1.5",
        "anchor-ulp-above-1",
        "auroc-1.5",
        "auroc-ulp-above-1",
        "auroc-minus-0.5",
        "auroc-ulp-below-0",
    ],
)
def test_recovery_refuses_a_value_that_is_not_an_auroc(auroc, anchor, bad):
    # Was a strict xfail on this PR (0.25, 4.0 and -4.0 came back); fixed on
    # master by "fix(metrics): refuse a non-AUROC anchor ...". Kept as a
    # regression test with the exact edges of [0, 1].
    # Positive control: both ends of the range itself are AUROCs.
    assert cc.recovery(0.75, 1.0) == 0.5
    assert cc.recovery(1.0, 0.75) == 2.0
    assert cc.recovery(0.0, 0.75) == -2.0
    value = anchor if bad == "anchor" else auroc
    with pytest.raises(
        ValueError,
        match=rf"^{bad} must be an AUROC, a finite number in \[0, 1\]; got {re.escape(str(value))}\. ",
    ):
        cc.recovery(auroc, anchor)


def test_auroc_ci_excludes_chance_is_strict_at_one_half_from_either_side():
    assert not AurocCI(0.6, 0.5, 0.7).excludes_chance
    assert AurocCI(0.6, float(_UP(0.5, 1.0)), 0.7).excludes_chance
    assert not AurocCI(0.4, 0.3, 0.5).excludes_chance
    assert AurocCI(0.4, 0.3, float(_UP(0.5, 0.0))).excludes_chance
    # Degenerate intervals at both ends of the range are measurements.
    assert AurocCI(1.0, 1.0, 1.0).excludes_chance
    assert AurocCI(0.0, 0.0, 0.0).excludes_chance
    with pytest.raises(ValueError, match=r"^AurocCI needs finite values with lo <= hi; got "):
        AurocCI(0.6, float(_UP(0.7, 1.0)), 0.7)


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="AurocCI accepts bounds outside [0, 1]; verdict calls AurocCI(1.5, 1.2, 1.8) robust",
)
@pytest.mark.parametrize(
    "fields", [(1.5, 1.2, 1.8), (0.6, -0.2, 0.9)], ids=["above-one", "below-zero"]
)
def test_auroc_ci_refuses_bounds_outside_the_auroc_range(fields):
    # Positive control: the extremes of the range itself construct.
    assert AurocCI(1.0, 0.0, 1.0).hi == 1.0
    assert cc.verdict(AurocCI(1.0, 1.0, 1.0), anchor=1.0) == ROBUST
    with pytest.raises(ValueError):
        AurocCI(*fields)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="verdict calls an interval below chance ROBUST when recovery_threshold is negative",
)
def test_verdict_never_calls_an_interval_below_chance_robust():
    below = AurocCI(0.3, 0.25, 0.35)
    # Positive control: with the default threshold the reversal is reported.
    assert cc.verdict(below, anchor=0.8) == INVERTED
    assert cc.verdict(AurocCI(0.8, 0.7, 0.9), anchor=0.8, recovery_threshold=-1.0) == ROBUST
    try:
        label = cc.verdict(below, anchor=0.8, recovery_threshold=-1.0)
    except ValueError as exc:  # refusing a negative threshold is also a fix
        assert _refused_by_package(exc)
        return
    assert label == INVERTED, label  # today: "confound-robust"


def test_bootstrap_auroc_at_two_samples_and_one_resample():
    # y=[0, 1]: a resample holds both classes half the time. Seed 0's single
    # resample does, seed 1's does not; both answers are exact.
    assert cc.bootstrap_auroc([0, 1], [0.1, 0.9], n=1, seed=0) == AurocCI(1.0, 1.0, 1.0)
    with pytest.raises(
        ValueError,
        match=r"^only 0 of 1 bootstrap resamples contained both classes; .*"
        r"\(n_pos=1, n_neg=1\)$",
    ):
        cc.bootstrap_auroc([0, 1], [0.1, 0.9], n=1, seed=1)
    with pytest.raises(ValueError, match=r"^AUROC needs both classes present in y$"):
        cc.bootstrap_auroc([], [], n=1)
    with pytest.raises(ValueError, match=r"^n must be at least 1 resample, got -1$"):
        cc.bootstrap_auroc([0, 1], [0.1, 0.9], n=-1)


_ZERO_D_LEAKS = {
    "bootstrap_auroc": IndexError,  # y.shape[0] on a 0-d array
    "paired_delta_auroc": AssertionError,  # Python's "len() of unsized object"
    "ablation_control": AssertionError,
}


@pytest.mark.parametrize(
    "fn",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                strict=True,
                raises=leak,
                reason=f"{name} leaks Python's own error for 0-d (scalar) y and scores",
            ),
        )
        for name, leak in _ZERO_D_LEAKS.items()
    ],
)
def test_scalar_labels_and_scores_are_refused_by_the_package(fn):
    entry = getattr(cc, fn)
    extra = () if fn == "bootstrap_auroc" else ([0.9, 0.1],)
    # Positive control: two samples, both classes, one resample that holds both.
    assert entry([0, 1], [0.1, 0.9], *extra, n=1, seed=0) is not None
    extra0 = () if fn == "bootstrap_auroc" else (0.5,)
    try:
        entry(0, 0.5, *extra0, n=1)
    except (ValueError, TypeError) as exc:
        assert _refused_by_package(exc), f"{type(exc).__name__}: {exc}"
    else:
        pytest.fail("a scalar y with a single class was accepted")


# --- matching -----------------------------------------------------------------

_POS = np.array([[1.0], [3.0], [2.0], [2.5]])
_NEG = np.array([[0.0], [1.0], [2.0], [0.5], [1.5]])
_IDS = list("abcde")
_NEAREST_DISTANCES = [0.0, 1.0954451150103321, 0.5477225575051661, 2.1908902300206643]


def test_match_negatives_at_one_positive_one_negative_and_the_caliper_edge():
    one = cc.match_negatives([[1.0]], ["a"], [[3.0]])
    assert one == cc.MatchResult(["a"], [], 1, 1, [0], [2.0], None)
    assert one.complete and not one.selective
    # The caliper is inclusive: exactly the distance matches, one ulp under does not.
    at = cc.match_negatives([[1.0]], ["a"], [[3.0]], caliper=2.0)
    assert at.matched_ids == ["a"] and at.caliper == 2.0
    under = float(_UP(2.0, 0.0))
    below = cc.match_negatives([[1.0]], ["a"], [[3.0]], caliper=under)
    assert below == cc.MatchResult([], [0], 1, 1, [], [], under)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match=rf"^caliper must be positive, got {bad!r}$"):
            cc.match_negatives([[1.0]], ["a"], [[3.0]], caliper=bad)


def test_match_negatives_with_zero_positives_or_zero_negatives():
    assert cc.match_negatives(np.empty((0, 1)), ["a", "b"], [[3.0], [4.0]]) == (
        cc.MatchResult([], [], 0, 2)
    )
    none = cc.match_negatives([[1.0], [2.0]], [], np.empty((0, 1)))
    assert none == cc.MatchResult([], [0, 1], 2, 0)
    assert not none.complete and not none.selective
    with pytest.raises(ValueError, match=r"^pos_vecs and neg_vecs have no confound columns; "):
        cc.match_negatives(np.empty((2, 0)), ["a"], np.empty((1, 0)))


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="match_negatives('nearest') leaks scipy's 'data must be finite' for finite "
    "confounds near the float maximum: the column mean overflows",
)
def test_nearest_matching_is_units_invariant_up_to_the_float_maximum():
    reference = cc.match_negatives(_POS, _IDS, _NEG)
    assert reference.matched_ids == ["b", "c", "e", "d"]
    assert reference.distances == _NEAREST_DISTANCES
    # Positive control: the existing units tests' edge, same bits out.
    assert cc.match_negatives(_POS * 2.0**1000, _IDS, _NEG * 2.0**1000) == reference
    # Largest value here is 3 * 2**1021 ~ 6.7e307, finite and matchable.
    assert cc.match_negatives(_POS * 2.0**1021, _IDS, _NEG * 2.0**1021) == reference


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="propensity matching near the float maximum silently fits an intercept-only "
    "model and pairs every positive at distance 0",
)
def test_propensity_matching_is_units_invariant_up_to_the_float_maximum():
    ref_pos, ref_neg = cc.propensity_logit(_POS, _NEG)
    reference = cc.match_negatives(_POS, _IDS, _NEG, method="propensity")
    assert reference.matched_ids == ["d", "c", "b", "e"]
    # Positive control: same bits out at the existing units tests' edge.
    big_pos, big_neg = cc.propensity_logit(_POS * 2.0**1000, _NEG * 2.0**1000)
    assert np.array_equal(big_pos, ref_pos) and np.array_equal(big_neg, ref_neg)
    huge = cc.match_negatives(_POS * 2.0**1022, _IDS, _NEG * 2.0**1022, method="propensity")
    # Today: ['a', 'b', 'c', 'd'], every distance 0.0, every logit log(4/5).
    assert huge.matched_ids == reference.matched_ids, huge


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="caliper=inf with method='propensity' matches nothing when every logit is equal "
    "(inf * 0 = nan caliper)",
)
def test_an_infinite_propensity_caliper_is_no_caliper_even_with_no_logit_spread():
    ones, ids = np.ones((1, 1)), ["n0", "n1", "n2"]
    pool = np.ones((3, 1))
    uncapped = cc.match_negatives(ones, ids, pool, method="propensity")
    assert uncapped == cc.MatchResult(["n0"], [], 1, 3, [0], [0.0], None)
    # Positive controls: a finite caliper on the same data, and an infinite one
    # where the logits do spread, both match like no caliper at all.
    assert cc.match_negatives(ones, ids, pool, method="propensity", caliper=1.0).matched_ids == [
        "n0"
    ]
    spread = cc.match_negatives(_POS, _IDS, _NEG, method="propensity", caliper=float("inf"))
    assert spread.matched_ids == ["d", "c", "b", "e"]
    capped = cc.match_negatives(ones, ids, pool, method="propensity", caliper=float("inf"))
    # Today: caliper=nan and unmatched_positions=[0].
    assert capped.matched_ids == ["n0"] and capped.distances == [0.0], capped


# --- balance ------------------------------------------------------------------

_SMD_POS = np.array([[1.0], [3.0], [2.0]])
_SMD_NEG = np.array([[0.0], [1.0], [2.0]])


def test_smd_with_one_row_per_group_and_a_binary_column():
    # One row each: no spread, so a difference is infinite and agreement is 0.
    assert cc.standardized_mean_differences([[1.0]], [[0.0]]) == [float("inf")]
    assert cc.standardized_mean_differences([[0.0]], [[1.0]]) == [float("-inf")]
    assert cc.standardized_mean_differences([[1.0], [1.0]], [[1.0]]) == [0.0]
    # 0/1 column: p(1-p) variances 0.25 and 0, pooled sd sqrt(0.125).
    assert cc.standardized_mean_differences([[1.0], [0.0]], [[0.0], [0.0]]) == [1.414213562373095]
    with pytest.raises(ValueError, match=r"^need both groups; got 0 positives and 1 negatives$"):
        cc.standardized_mean_differences([], [[1.0]])


def test_balanced_is_inclusive_at_its_threshold():
    def report(smd):
        return BalanceReport(["x"], [0.5], [smd], [1.0], 1, 1)

    assert report(0.1).balanced(0.1)
    assert report(-0.1).balanced(0.1)
    assert not report(float(_UP(0.1, 1.0))).balanced(0.1)
    assert report(0.0).balanced(0.0)
    with pytest.raises(ValueError, match=r"^m: matching did not balance 'x': \|SMD\| = 0\.100 "):
        report(float(_UP(0.1, 1.0))).require_balanced(0.1, name="m")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="standardized_mean_differences squares raw deviations: an SMD of 1.0 reads "
    "0.0 (balanced) at 2**600 and inf at 2**-600; the variance ratio reads nan",
)
@pytest.mark.parametrize("power", [600, -600])
def test_smd_and_variance_ratio_are_units_invariant_across_the_float_range(power):
    assert cc.standardized_mean_differences(_SMD_POS, _SMD_NEG) == [1.0]
    # Positive control: same bits out where the squares stay in range.
    near = 2.0 ** (200 if power > 0 else -200)
    assert cc.standardized_mean_differences(_SMD_POS * near, _SMD_NEG * near) == [1.0]
    assert cc.balance_report(
        _SMD_POS * near, _SMD_NEG * near, _SMD_POS * near, _SMD_NEG * near
    ).variance_ratio_after == [1.0]
    s = 2.0**power
    smd = cc.standardized_mean_differences(_SMD_POS * s, _SMD_NEG * s)
    assert smd == [pytest.approx(1.0, rel=1e-12)], smd  # today: [0.0] or [inf]
    rep = cc.balance_report(_SMD_POS * s, _SMD_NEG * s, _SMD_POS * s, _SMD_NEG * s)
    assert not rep.balanced()
    assert rep.variance_ratio_after == [pytest.approx(1.0, rel=1e-12)]  # today: [nan]


# --- sequence: dinucleotide_counts, dinucleotide_shuffle, knockout_span -------


def test_dinucleotide_counts_at_lengths_zero_to_three():
    assert cc.dinucleotide_counts("") == {}
    assert cc.dinucleotide_counts("A") == {}
    assert cc.dinucleotide_counts("AA") == {"AA": 1}
    assert cc.dinucleotide_counts("AAA") == {"AA": 2}
    assert cc.dinucleotide_counts("ACA") == {"AC": 1, "CA": 1}


def test_shuffle_of_sequences_too_short_or_too_uniform_to_change():
    for seq in ("", "A", "AC"):
        assert cc.dinucleotide_shuffle(seq, 0) == ShuffleResult(seq, False, 0)
    # A homopolymer is walked once and comes back identical, reported as such.
    assert cc.dinucleotide_shuffle("AAAA", 3) == ShuffleResult("AAAA", False, 1)
    with pytest.raises(ValueError, match=r"^dinucleotide shuffle returned the input unchanged "):
        cc.dinucleotide_shuffle("AAAA", 3).require_changed()
    # Positive control: a sequence with room to move does change.
    moved = cc.dinucleotide_shuffle("ACGTTGCAACGTAGCTAGCATGCA", 3)
    assert moved.changed and moved.attempts >= 1
    assert cc.dinucleotide_counts(moved.sequence) == cc.dinucleotide_counts(
        "ACGTTGCAACGTAGCTAGCATGCA"
    )


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="dinucleotide_shuffle accepts a negative attempts and reports "
    "ShuffleResult(attempts=-3)",
)
def test_shuffle_refuses_a_negative_number_of_attempts():
    # Positive control: one attempt is a real attempt.
    assert cc.dinucleotide_shuffle("ACGTTGCAACGTAGCTAGCATGCA", 3, attempts=1).attempts == 1
    with pytest.raises(ValueError):
        cc.dinucleotide_shuffle("ACGTTGCAACGTAGCTAGCATGCA", 3, attempts=-3)


_SHUFFLEABLE = "ACGTTGCAACGTAGCTAGCATGCA"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a NaN seed shuffles differently on every call: random.Random hashes it, and "
    "hash(nan) is the object's id",
)
def test_a_nan_seed_is_reproducible_or_refused():
    # Positive control: distinct float objects with an ordinary value agree.
    halves = [float("1.5") for _ in range(20)]
    assert len({cc.dinucleotide_shuffle(_SHUFFLEABLE, s).sequence for s in halves}) == 1
    nans = [float("nan") for _ in range(20)]  # kept alive, so 20 distinct ids
    try:
        outs = {cc.dinucleotide_shuffle(_SHUFFLEABLE, s).sequence for s in nans}
    except (ValueError, TypeError) as exc:  # refusing a NaN seed is also a fix
        assert _refused_by_package(exc)
        return
    assert len(outs) == 1, f"{len(outs)} different shuffles from one (seq, seed)"


def test_knockout_span_at_both_ends_of_the_sequence():
    seq = "ACGTTGCAACGTAGCTAGCATGCA"
    whole = cc.knockout_span(seq, 0, len(seq), 3)
    assert whole == cc.dinucleotide_shuffle(seq, 3)
    tail = cc.knockout_span(seq, len(seq) - 2, len(seq), 3)
    assert tail == ShuffleResult(seq, False, 0)  # a 2-base span cannot move
    for start, end in ((3, 3), (-1, 4), (0, len(seq) + 1), (5, 4)):
        with pytest.raises(
            ValueError,
            match=rf"^span \[{start}, {end}\) is not inside a sequence of length {len(seq)}$",
        ):
            cc.knockout_span(seq, start, end, 3)


# --- sequence: sample_control_span --------------------------------------------


def test_control_span_that_fills_the_sequence_or_touches_a_real_span():
    assert cc.sample_control_span(5, 5, [], random.Random(0)) == ControlSpan(0, 5, True)
    with pytest.raises(ValueError, match=r"^control span length 6 is longer than the sequence"):
        cc.sample_control_span(5, 6, [], random.Random(0))
    with pytest.raises(ValueError, match=r"^control span length must be positive, got 0$"):
        cc.sample_control_span(5, 0, [], random.Random(0))
    # Real span [2, 4); a length-2 control touching it end to end is clear,
    # one sharing a single base is not.
    expected = {0: True, 1: False, 2: False, 3: False, 4: True}
    for start, clear in expected.items():
        got = cc.sample_control_span(6, 2, [(2, 4)], _FixedDraw(start), attempts=1)
        assert got == ControlSpan(start, 2, clear), start


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="sample_control_span treats an empty real span (s == e) as overlapping a "
    "control that straddles it",
)
def test_an_empty_real_span_overlaps_no_control_span():
    # Positive control: a one-base real span at [2, 3) does overlap [1, 3).
    assert cc.sample_control_span(4, 2, [(2, 3)], _FixedDraw(1), attempts=1) == ControlSpan(
        1, 2, False
    )
    assert cc.sample_control_span(4, 2, [], _FixedDraw(1), attempts=1) == ControlSpan(1, 2, True)
    try:
        got = cc.sample_control_span(4, 2, [(2, 2)], _FixedDraw(1), attempts=1)
    except ValueError as exc:  # refusing an empty span is also a fix
        assert _refused_by_package(exc)
        return
    assert got == ControlSpan(1, 2, True), got  # today: disjoint=False


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="sample_control_span accepts a real span with end < start and lets a control "
    "land inside it, reported disjoint",
)
def test_a_real_span_written_backwards_is_not_silently_ignored():
    # Positive control: the same span written forwards blocks a control inside it.
    assert cc.sample_control_span(10, 2, [(2, 6)], _FixedDraw(3), attempts=1) == ControlSpan(
        3, 2, False
    )
    try:
        got = cc.sample_control_span(10, 2, [(6, 2)], _FixedDraw(3), attempts=1)
    except ValueError as exc:  # refusing it is the fix this test expects
        assert _refused_by_package(exc)
        return
    assert got.disjoint is False, got  # today: ControlSpan(3, 2, disjoint=True)


# --- sequence: grouped_delta_ci -----------------------------------------------

_REAL = np.array([1.0, 1.5, 1.25, 1.75, 1.0])


def test_grouped_delta_at_its_min_groups_edge_and_one_resample():
    groups = np.arange(5)
    assert cc.grouped_delta_ci(np.arange(5.0), np.zeros(5), groups, n=1, seed=0) == (
        GroupedDelta(2.0, 2.6, 2.6, 5)
    )
    with pytest.raises(ValueError, match=r"^only 5 distinct group\(s\); a cluster bootstrap "):
        cc.grouped_delta_ci(np.arange(5.0), np.zeros(5), groups, n=1, min_groups=6)
    with pytest.raises(ValueError, match=r"^n must be at least 1 resample, got 0$"):
        cc.grouped_delta_ci(np.arange(5.0), np.zeros(5), groups, n=0)
    with pytest.raises(ValueError, match=r"^no observations$"):
        cc.grouped_delta_ci([], [], [], n=1)
    # One observation, one group, when the caller lowers the bar to it.
    assert cc.grouped_delta_ci([1.0], [0.0], ["a"], n=10, min_groups=1) == (
        GroupedDelta(1.0, 1.0, 1.0, 1)
    )


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="grouped_delta_ci leaks KeyError(nan) when a group label is NaN",
)
def test_a_nan_group_label_is_resampled_or_refused():
    labels = np.arange(6.0)
    real = np.arange(6.0)
    # Positive control: six numeric labels, six groups.
    assert cc.grouped_delta_ci(real, np.zeros(6), labels, n=50).n_groups == 6
    labels[-1] = np.nan
    try:
        got = cc.grouped_delta_ci(real, np.zeros(6), labels, n=50)
    except ValueError as exc:  # refusing a missing group label is also a fix
        assert _refused_by_package(exc)
        return
    assert got.n_groups == 6 and got.mean == 2.5, got


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="grouped_delta_ci leaks numpy's 'Calling nonzero on 0d arrays' for scalar input",
)
def test_scalar_scores_are_one_observation_or_refused():
    one = cc.grouped_delta_ci([1.0], [0.0], ["a"], n=10, min_groups=1)
    assert one == GroupedDelta(1.0, 1.0, 1.0, 1)
    try:
        got = cc.grouped_delta_ci(1.0, 0.0, "a", n=10, min_groups=1)
    except (ValueError, TypeError) as exc:
        assert _refused_by_package(exc), f"{type(exc).__name__}: {exc}"
        return
    assert got == one


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="grouped_delta_ci refuses finite scores near the float maximum as 'needs "
    "finite values': the mean of the deltas overflows",
)
def test_grouped_delta_is_units_invariant_up_to_the_float_maximum():
    groups = np.arange(5)
    ref = cc.grouped_delta_ci(_REAL, np.zeros(5), groups, n=50, seed=0)
    # Positive control: same bits out at 2**1000.
    s = 2.0**1000
    big = cc.grouped_delta_ci(_REAL * s, np.zeros(5), groups, n=50, seed=0)
    assert big == GroupedDelta(ref.mean * s, ref.lo * s, ref.hi * s, 5)
    s = 2.0**1022  # largest score 1.75 * 2**1022 ~ 7.9e307
    huge = cc.grouped_delta_ci(_REAL * s, np.zeros(5), groups, n=50, seed=0)
    assert (huge.mean, huge.lo, huge.hi) == pytest.approx(
        (ref.mean * s, ref.lo * s, ref.hi * s), rel=1e-12
    )


# --- incremental validity ------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="incremental_validity leaks scikit-learn's '0 feature(s)' error for confound "
    "arrays with no columns",
)
def test_incremental_validity_with_zero_confound_columns():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(30), np.ones(30)].astype(int)
    feature = y + rng.normal(size=60)
    one_col = rng.normal(size=(60, 1))
    # Positive control: one confound column runs to a verdict.
    assert (
        cc.incremental_validity(one_col, one_col, feature, feature, y, y, n=50).verdict == cc.ADDS
    )
    try:
        cc.incremental_validity(np.empty((60, 0)), np.empty((60, 0)), feature, feature, y, y, n=50)
    except ValueError as exc:
        assert _refused_by_package(exc), f"leaked: {exc}"
    else:
        pytest.fail("an (n, 0) confound array was accepted")


# --- battery -------------------------------------------------------------------


def test_empty_battery_spec_and_results_are_refused_and_one_result_decides():
    with pytest.raises(ValueError, match=r"^spec is empty; there is nothing to control for$"):
        cc.run_battery(None, {}, {}, 0.8)
    with pytest.raises(ValueError, match=r"^no results; an empty battery cannot pass$"):
        cc.battery_passes({})

    def result(label):
        return cc.ConfoundResult("x", AurocCI(0.8, 0.7, 0.9), 1.0, label, 10, 10, True, True)

    assert cc.battery_passes({"x": result(ROBUST)}) is True
    assert cc.battery_passes({"x": result(DRIVEN)}) is False

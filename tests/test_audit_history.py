"""Regressions from history: one test per bug this repo has already shipped.

Each test names the commit (or LESSONS.md entry) that fixed its bug and pins
the fixed behaviour by value, beside a positive control that the legitimate
path still works. A test whose bug was fixed in a commit with a buggy parent
was run against that parent and seen to fail there for the stated reason; the
bugs fixed at extraction (described in the module docstrings and in 1551a09,
the first commit) have no buggy parent, so those tests were seen to fail on a
scratch copy of the package with the old code put back.

The `xfail(strict=True)` tests at the end are bugs of the same classes that
are still live: siblings the lessons say to sweep for, which the sweep missed.
Each one fails today for the reason in its `reason=`; once fixed it XPASSes,
which strict mode turns into a failure, so the mark has to come off with the fix.

The package is imported as a module, not by name, so a test of a function
that did not exist yet at an old commit fails alone instead of breaking the
import of the whole file there.
"""

from __future__ import annotations

import inspect
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

try:
    import tomllib
except ImportError:  # Python 3.10: pytest itself depends on tomli there
    import tomli as tomllib


def _msg(text: str) -> str:
    """A whole refusal as a `match=` pattern: every character, nothing more."""
    return "^" + re.escape(text) + "$"


# A 50-base sequence whose last base, T, occurs once: the one edge into it must
# be drawn as its predecessor's last edge, so many seeds need a retry (whose
# reseed is where #44 and review #44 broke) and every success is a real change.
SEQ = "ACGGACCAGAGCCGAAGCACGGCAGCAGACCGAGGACGCAACGGAGCCAT"
# Seed 0 succeeds on attempt 15 with this shuffle; seed 3 on attempt 29.
SEQ_SEED0 = "ACACCAGAGGGGACCACCAAGCAGAAGCGCGCCGCGGACGCAGAGACGAT"
SEQ_SEED3 = "ACAGCGCAGAGCCAAGACCGAGGCCACGAGAACGGGGACCGCAGCACGAT"
# Seed "a" (and b"a", which random.Random seeds identically) on attempt 34.
SEQ_SEED_A = "AGCACACAAGACGACGGCGCCACGAGGCGAGCGAGAACCCCAGAGGGCAT"

# Two samples, one per class: each bootstrap resample holds both classes with
# probability 1/2. With numpy's legacy RandomState, which is stable across
# versions, seed 0's first resample holds both and seed 1's does not; over 9
# resamples seed 0 gets exactly 4 usable and seed 1 exactly 5.
Y2 = np.array([0, 1])
UP = np.array([0.2, 0.8])  # AUROC 1.0 on Y2
DOWN = np.array([0.8, 0.2])  # AUROC 0.0 on Y2


def _counts_equal(a: str, b: str) -> bool:
    return cc.dinucleotide_counts(a) == cc.dinucleotide_counts(b)


def _frame(pos_gc, neg_gc) -> pd.DataFrame:
    rows = [(f"p{i}", 1, float(g)) for i, g in enumerate(pos_gc)]
    rows += [(f"n{j}", 0, float(g)) for j, g in enumerate(neg_gc)]
    return pd.DataFrame(rows, columns=["id", "label", "gc"])


def _exact_frame():
    """Positives at gc 0..9; negatives at 0..9 and far off at 100..109.

    Nearest matching pairs each positive with the negative at its own gc, at
    distance 0. Positive i scores i/10 + 0.05 and negative j scores j/10, so on
    the matched set a positive outranks a negative iff i >= j: 55 of 100 pairs,
    AUROC 0.55 exactly.
    """
    df = _frame(range(10), list(range(10)) + list(range(100, 110)))
    probs = {f"p{i}": i / 10 + 0.05 for i in range(10)}
    probs |= {f"n{j}": (j / 10 if j < 10 else 0.0) for j in range(20)}
    return df, probs


def _obj_complex(a) -> np.ndarray:
    """`a` as an object array of numpy complex scalars, e.g. a DataFrame object column."""
    a = np.asarray(a, dtype=complex)
    out = np.empty(a.shape, dtype=object)
    for i, v in np.ndenumerate(a):
        out[i] = np.complex128(v)
    return out


# --------------------------------------------------------------------------
# 1551a09: five defects found before the first commit
# --------------------------------------------------------------------------


def test_1551a09_control_span_longer_than_the_sequence_is_refused():
    # Was: the start range was clamped, and a span running off the end came
    # back flagged disjoint=True, so fewer bases were scrambled than asked for.
    with pytest.raises(
        ValueError,
        match=_msg(
            "control span length 11 is longer than the sequence (10), so no placement "
            "fits; the source clamped the range and returned a span running off the end, "
            "flagged as if it were valid."
        ),
    ):
        cc.sample_control_span(10, 11, [], random.Random(0))
    # Positive control: a span exactly as long as the sequence fits, at 0.
    assert cc.sample_control_span(10, 10, [], random.Random(0)) == cc.ControlSpan(0, 10, True)


@pytest.mark.parametrize(
    "make_rng",
    [lambda: np.random.default_rng(0), lambda: np.random.RandomState(0), lambda: random.Random(0)],
    ids=["Generator", "RandomState", "random.Random"],
)
def test_1551a09_the_last_legal_start_is_reachable_with_every_rng(make_rng):
    # Spans [0, 7) is taken; a length-3 control in a length-10 sequence fits
    # only at start 7, flush with the end. Was: numpy's randint and integers
    # exclude their upper bound, so 7 was never drawn and the span was
    # reported unplaceable; a Generator raised AttributeError (no .randint).
    assert cc.sample_control_span(10, 3, [(0, 7)], make_rng()) == cc.ControlSpan(7, 3, True)
    # Positive control: an overlapping start is still reported as one.
    assert cc.sample_control_span(10, 3, [(0, 10)], make_rng(), attempts=0).disjoint is False


@pytest.mark.parametrize(
    ("make_rng", "start"),
    [
        (lambda: np.random.default_rng(0), 6),
        (lambda: np.random.RandomState(0), 4),
        (lambda: random.Random(0), 6),
    ],
    ids=["Generator", "RandomState", "random.Random"],
)
def test_1551a09_the_fallback_draw_reports_whether_it_is_clear(make_rng, start):
    # attempts=0 goes straight to the fallback draw. Was: disjoint hardcoded
    # False, so a span that landed clear of every real span (here there are
    # none) was reported as overlapping and discarded.
    assert cc.sample_control_span(10, 3, [], make_rng(), attempts=0) == cc.ControlSpan(
        start, 3, True
    )
    # Positive control: the same draw against a span covering everything.
    assert cc.sample_control_span(10, 3, [(0, 10)], make_rng(), attempts=0) == cc.ControlSpan(
        start, 3, False
    )


def test_1551a09_evaluate_confound_refuses_duplicate_ids():
    # Was: probabilities are looked up by id and the evaluated set is rebuilt
    # by id, so a duplicate dragged its twin into a "1:1" evaluation.
    df, probs = _exact_frame()
    dup = df.copy()
    dup.loc[dup["id"] == "n4", "id"] = "n3"
    with pytest.raises(
        ValueError,
        match=_msg(
            "gc: 1 duplicate id(s) in column 'id' (e.g. ['n3']). An id must name exactly "
            "one row: probabilities are looked up by id and the evaluated set is rebuilt "
            "by id, so a duplicate silently drags its twin into the evaluation and the "
            "reported 1:1 design is not 1:1."
        ),
    ):
        cc.evaluate_confound(dup, probs, ["gc"], 0.75, name="gc", bootstrap_n=200)
    # Positive control: unique ids evaluate 10 positives against 10 negatives.
    r = cc.evaluate_confound(df, probs, ["gc"], 0.75, name="gc", bootstrap_n=200)
    assert (r.n_positives, r.n_matched_negatives, r.ci.point) == (10, 10, 0.55)


def test_1551a09_identical_input_holding_nan_is_refused():
    # Was: np.allclose with equal_nan=False, so NaN != NaN and two identical
    # arrays holding a NaN passed the guard built to catch identical input.
    real = np.array([0.1, np.nan, 0.3])
    with pytest.raises(
        ValueError,
        match=_msg(
            "emb: the ablated input is identical to the real input, so the ablation did "
            "nothing. Every downstream comparison would report the model as surviving it "
            "-- the strongest possible result, obtained by doing nothing."
        ),
    ):
        cc.assert_ablation_changed_input(real, real.copy(), name="emb")
    # Positive control: one changed value is a change, NaN or not.
    assert cc.assert_ablation_changed_input(real, np.array([0.1, np.nan, 0.4])) is None


def test_1551a09_ablation_reads_a_reversed_ranking_as_separation():
    # Scores that rank every negative above every positive (AUROC 0) separate
    # as well as AUROC 1. An ablation that changed nothing must read as
    # structure-independent whichever way the scores run. Was: `a_lo > 0.5`,
    # so the reversed case read as PARTIAL.
    y = np.r_[np.zeros(10), np.ones(10)]
    rev = np.linspace(1.0, 0.0, 20)
    r = cc.ablation_control(y, rev, rev, n=50)
    assert (r.auroc_ablated, r.ablated_lo, r.ablated_hi) == (0.0, 0.0, 0.0)
    assert r.verdict == cc.STRUCTURE_INDEPENDENT
    # Positive control: the same scores the right way round.
    fwd = rev[::-1].copy()
    assert cc.ablation_control(y, fwd, fwd, n=50).verdict == cc.STRUCTURE_INDEPENDENT


def test_1551a09_an_interval_below_chance_is_inverted_not_partial():
    # Was: an interval lying entirely below 0.5 excluded chance and fell
    # through to PARTIAL ("signal is real but diminished").
    assert cc.verdict(cc.AurocCI(0.2, 0.1, 0.3), anchor=0.8) == cc.INVERTED
    # Positive control: a real but diminished signal is still PARTIAL
    # (recovery (0.6-0.5)/(0.8-0.5) = 1/3 < 0.7).
    assert cc.verdict(cc.AurocCI(0.6, 0.55, 0.65), anchor=0.8) == cc.PARTIAL


# --------------------------------------------------------------------------
# 7da4080 (#11, 0.4.0): a match that balanced nothing, and unmatched positives
# --------------------------------------------------------------------------


def test_7da4080_a_complete_selective_but_imbalanced_match_is_refused():
    # Ten positives at gc 10; one negative at 10 and nineteen at 0. Greedy 1:1
    # matching pairs one positive at distance 0 and the other nine with gc-0
    # negatives: complete, selective, still confounded. Was: scored as valid.
    df = _frame([10.0] * 10, [10.0] + [0.0] * 19)
    probs = {f"p{i}": 0.9 for i in range(10)} | {f"n{j}": j / 20 for j in range(20)}
    with pytest.raises(
        ValueError,
        match=_msg(
            "gc: matching did not balance 'gc': |SMD| = 5.692 after matching (was 6.008) "
            "exceeds 0.1. The matched set is still confounded, so a classifier that "
            "separates it has not been shown to be robust to this confound. Pass "
            "caliper=... to drop positives with no close negative (try 0.2), supply a "
            "larger negative pool, or pass max_smd=None to inspect the result anyway."
        ),
    ):
        cc.evaluate_confound(df, probs, ["gc"], 0.75, name="gc", bootstrap_n=200)
    # Positive control: a match that does balance gc passes the same check.
    good_df, good_probs = _exact_frame()
    r = cc.evaluate_confound(good_df, good_probs, ["gc"], 0.75, name="gc", bootstrap_n=200)
    assert (r.balance.smd_after, r.balance.n_positives_after) == ([0.0], 10)


def test_7da4080_only_matched_positives_are_scored():
    # Ten positives, five negatives: positives 0..4 match the negatives at
    # their own gc, 5..9 find none. Was: all ten positives were scored against
    # the five matched negatives, under a result claiming a 1:1 design.
    df = _frame(range(10), range(5))
    probs = {f"p{i}": i / 10 + 0.05 for i in range(10)} | {f"n{j}": j / 10 for j in range(5)}
    r = cc.evaluate_confound(
        df,
        probs,
        ["gc"],
        0.75,
        name="gc",
        bootstrap_n=200,
        require_complete_match=False,
        require_selective_match=False,
    )
    assert (r.n_positives, r.n_matched_negatives) == (5, 5)
    assert (r.match_complete, r.unmatched_positions) == (False, [5, 6, 7, 8, 9])
    # Positive i outranks negative j iff i >= j: 15 of 25 pairs.
    assert r.ci.point == 0.6


# --------------------------------------------------------------------------
# ddb659e (#18): balance_report indexed its groups before checking their shapes
# --------------------------------------------------------------------------


def test_ddb659e_balance_report_refuses_mismatched_columns_before_indexing():
    pos = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]])
    neg = pos + 1.0
    with pytest.raises(ValueError, match=_msg("matched: confound count differs: 2 vs 1")):
        cc.balance_report(pos, neg, pos[:2], neg[:2, :1])
    # Positive control: matching shapes give a report, every column shifted by
    # 1 against a per-group SD of sqrt(5/3) (ddof=1 over 0..3).
    rep = cc.balance_report(pos, neg, pos[:2], neg[:2])
    assert rep.smd_before == pytest.approx([-((3 / 5) ** 0.5)] * 2, rel=1e-15)
    assert (rep.columns, rep.n_positives_after) == (["x0", "x1"], 2)


# --------------------------------------------------------------------------
# 3b3f3e3, d889b5d, 1c0f960 (#16): the `n // 2` resample floor, three copies
# --------------------------------------------------------------------------


def test_3b3f3e3_ablation_control_refuses_n_below_1_and_sub_half_resamples():
    with pytest.raises(ValueError, match=_msg("n must be at least 1 resample, got 0")):
        cc.ablation_control(Y2, UP, DOWN, n=0)
    # n=1 and its one resample misses a class: was `np.percentile([])` IndexError.
    with pytest.raises(
        ValueError,
        match=_msg(
            "only 0 of 1 resamples contained both classes; the intervals would rest on "
            "too few replicates to mean anything"
        ),
    ):
        cc.ablation_control(Y2, UP, DOWN, n=1, seed=1)
    # 4 of 9 is fewer than half; `n // 2` = 4 let it through.
    with pytest.raises(ValueError, match="^only 4 of 9 resamples"):
        cc.ablation_control(Y2, UP, DOWN, n=9, seed=0)
    # Positive controls: 5 of 9 is enough, and so is a lone usable resample.
    assert cc.ablation_control(Y2, UP, DOWN, n=9, seed=1).n_resamples_used == 5
    assert cc.ablation_control(Y2, UP, DOWN, n=1, seed=0) == cc.AblationResult(
        auroc_real=1.0,
        auroc_ablated=0.0,
        delta=1.0,
        delta_lo=1.0,
        delta_hi=1.0,
        ablated_lo=0.0,
        ablated_hi=0.0,
        verdict="partial",
        n_resamples_used=1,
    )


def test_d889b5d_paired_delta_auroc_refuses_n_below_1_and_sub_half_resamples():
    with pytest.raises(ValueError, match=_msg("n must be at least 1 resample, got 0")):
        cc.paired_delta_auroc(Y2, DOWN, UP, n=0)
    with pytest.raises(
        ValueError,
        match=_msg(
            "only 0 of 1 resamples contained both classes; the interval would rest on "
            "too few replicates to mean anything (n_pos=1, n_neg=1)"
        ),
    ):
        cc.paired_delta_auroc(Y2, DOWN, UP, n=1, seed=1)
    with pytest.raises(ValueError, match="^only 4 of 9 resamples"):
        cc.paired_delta_auroc(Y2, DOWN, UP, n=9, seed=0)
    assert cc.paired_delta_auroc(Y2, DOWN, UP, n=9, seed=1).n_resamples_used == 5
    assert cc.paired_delta_auroc(Y2, DOWN, UP, n=1, seed=0) == cc.DeltaResult(
        auroc_base=0.0,
        auroc_augmented=1.0,
        delta=1.0,
        lo=1.0,
        hi=1.0,
        p_delta_le_0=0.0,
        verdict=cc.ADDS,
        n_resamples_used=1,
    )


def test_1c0f960_bootstrap_auroc_refuses_n_below_1_and_sub_half_resamples():
    with pytest.raises(ValueError, match=_msg("n must be at least 1 resample, got 0")):
        cc.bootstrap_auroc(Y2, UP, n=0)
    with pytest.raises(
        ValueError,
        match=_msg(
            "only 0 of 1 bootstrap resamples contained both classes; the interval would "
            "be built from too few replicates to mean anything (n_pos=1, n_neg=1)"
        ),
    ):
        cc.bootstrap_auroc(Y2, UP, n=1, seed=1)
    with pytest.raises(ValueError, match="^only 4 of 9 bootstrap resamples"):
        cc.bootstrap_auroc(Y2, UP, n=9, seed=0)
    assert cc.bootstrap_auroc(Y2, UP, n=9, seed=1) == cc.AurocCI(1.0, 1.0, 1.0)
    assert cc.bootstrap_auroc(Y2, UP, n=1, seed=0) == cc.AurocCI(1.0, 1.0, 1.0)


# --------------------------------------------------------------------------
# Complex input cut to its real part by a float cast (#16, #26)
# --------------------------------------------------------------------------


def _incremental_case(feature_train):
    """Constant confounds (base model AUROC 0.5) and a feature that separates the
    test labels perfectly (augmented AUROC 1.0): every resample's delta is 0.5."""
    y = np.r_[np.zeros(10), np.ones(10)]
    x = np.zeros((20, 1))
    return cc.incremental_validity(x, x, feature_train, y.copy(), y, y, n=20)


def test_f197f90_incremental_validity_refuses_complex_features():
    y = np.r_[np.zeros(10), np.ones(10)]
    with pytest.raises(
        ValueError,
        match=_msg("feature_train is complex; casting it to float would drop the imaginary part"),
    ):
        _incremental_case(y + 0j)
    # Positive control: the same feature as floats.
    assert _incremental_case(y.copy()) == cc.DeltaResult(
        auroc_base=0.5,
        auroc_augmented=1.0,
        delta=0.5,
        lo=0.5,
        hi=0.5,
        p_delta_le_0=0.0,
        verdict=cc.ADDS,
        n_resamples_used=20,
    )


# One binary confound: x=1 for 3 of 4 positives and 1 of 4 negatives, so the
# fitted P(positive | x) is 3/4 at x=1 and 1/4 at x=0, logit +-log(3).
PROP_POS = np.array([[1.0], [1.0], [1.0], [0.0]])
PROP_NEG = np.array([[1.0], [0.0], [0.0], [0.0]])
LOG3 = float(np.log(3.0))


def test_dd87fb5_propensity_logit_refuses_complex_confounds():
    with pytest.raises(
        ValueError,
        match=_msg("pos_vecs is complex; casting it to float would drop the imaginary part"),
    ):
        cc.propensity_logit(PROP_POS + 1j, PROP_NEG)
    pos_logit, neg_logit = cc.propensity_logit(PROP_POS, PROP_NEG)
    assert pos_logit == pytest.approx([LOG3, LOG3, LOG3, -LOG3], rel=1e-12)
    assert neg_logit == pytest.approx([LOG3, -LOG3, -LOG3, -LOG3], rel=1e-12)


def test_abb10d9_propensity_logit_refuses_complex_values_in_an_object_array():
    # The dtype of an object array does not say what it holds. Was: the cell
    # values were cast to their real part with only a ComplexWarning.
    with pytest.raises(
        ValueError,
        match=_msg("neg_vecs is complex; casting it to float would drop the imaginary part"),
    ):
        cc.propensity_logit(PROP_POS, _obj_complex(PROP_NEG + 1j))
    # Positive control: real values in an object array, the same bits as floats.
    obj = PROP_NEG.astype(object)
    assert [a.tolist() for a in cc.propensity_logit(PROP_POS, obj)] == [
        a.tolist() for a in cc.propensity_logit(PROP_POS, PROP_NEG)
    ]


def test_2e7e9f5_grouped_delta_ci_refuses_complex_scores():
    real = np.arange(1.0, 11.0)
    with pytest.raises(
        ValueError,
        match=_msg("ko is complex; casting it to float would drop the imaginary part"),
    ):
        cc.grouped_delta_ci(real, real - 1.0 + 0.5j, np.arange(10), n=50)
    # Positive control: a delta of exactly 1 in every row and every resample.
    assert cc.grouped_delta_ci(real, real - 1.0, np.arange(10), n=50) == cc.GroupedDelta(
        1.0, 1.0, 1.0, 10
    )


MATCH_POS = np.array([[0.0], [3.0]])
MATCH_NEG = np.array([[0.1], [2.9], [10.0]])


def test_2dd9d84_match_negatives_refuses_complex_confounds():
    for method in ("nearest", "propensity"):
        with pytest.raises(
            ValueError,
            match=_msg("pos_vecs is complex; casting it to float would drop the imaginary part"),
        ):
            cc.match_negatives(MATCH_POS + 1j, ["a", "b", "c"], MATCH_NEG, method=method)
    # Positive control: each positive takes the negative 0.1 from it.
    r = cc.match_negatives(MATCH_POS, ["a", "b", "c"], MATCH_NEG)
    assert (r.matched_ids, r.matched_positions, r.unmatched_positions) == (["a", "b"], [0, 1], [])


def test_f3b66d2_balance_refuses_complex_confounds_in_any_container():
    pos = np.array([[0.0], [1.0], [2.0]])
    neg = np.array([[0.0], [1.0], [3.0]])
    # Groups that differ only in their imaginary part read as balanced, SMD 0.0.
    with pytest.raises(
        ValueError,
        match=_msg("pos is complex; casting it to float would drop the imaginary part"),
    ):
        cc.standardized_mean_differences(pos + 1j, neg)
    with pytest.raises(
        ValueError,
        match=_msg("unmatched: neg is complex; casting it to float would drop the imaginary part"),
    ):
        cc.balance_report(pos, _obj_complex(neg + 1j), pos, neg)
    # Positive control: means 1 and 4/3, variances 1 and 7/3, pooled SD sqrt(5/3).
    assert cc.standardized_mean_differences(pos, neg) == pytest.approx(
        [(-1 / 3) / (5 / 3) ** 0.5], rel=1e-15
    )


# --------------------------------------------------------------------------
# a6463d4 (#16): a non-str sequence came back "unchanged" on every seed
# --------------------------------------------------------------------------


def test_a6463d4_dinucleotide_shuffle_refuses_a_non_str_sequence():
    with pytest.raises(
        TypeError,
        match=_msg("seq must be a str, got tuple; the shuffle is assembled and returned as a str"),
    ):
        cc.dinucleotide_shuffle(tuple(SEQ), 0)
    # Positive control: the same bases as a str shuffle, seeded.
    assert cc.dinucleotide_shuffle(SEQ, 0) == cc.ShuffleResult(SEQ_SEED0, True, 15)


# --------------------------------------------------------------------------
# 7aa0b1b (#16) and bc656e5: the ablation guard's exact-comparison branch
# --------------------------------------------------------------------------

_IDENTICAL = (
    "ablation: the ablated input is identical to the real input, so the ablation did "
    "nothing. Every downstream comparison would report the model as surviving it -- "
    "the strongest possible result, obtained by doing nothing."
)


def test_7aa0b1b_identical_input_holding_nat_or_an_object_nan_is_refused():
    dates = np.array(["2026-01-01", "NaT", "2026-01-03"], dtype="datetime64[D]")
    objs = np.array(["a", np.nan, "c"], dtype=object)
    for real in (dates, objs):
        with pytest.raises(ValueError, match=_msg(_IDENTICAL)):
            cc.assert_ablation_changed_input(real, real.copy())
    # Positive controls: one changed cell is a change in either container.
    changed = np.array(["2026-01-01", "NaT", "2026-01-04"], dtype="datetime64[D]")
    assert cc.assert_ablation_changed_input(dates, changed) is None
    assert (
        cc.assert_ablation_changed_input(objs, np.array(["a", np.nan, "d"], dtype=object)) is None
    )


def test_bc656e5_ablation_guard_compares_a_float_input_with_a_non_numeric_one():
    real = np.array([1.0, 2.0, np.nan])
    # The same floats in an object array (a mixed-type DataFrame's .to_numpy()).
    # Was: np.allclose leaked numpy's TypeError ("ufunc 'isfinite' not supported").
    with pytest.raises(ValueError, match=_msg(_IDENTICAL)):
        cc.assert_ablation_changed_input(real, real.astype(object))
    # Positive control: a str partner is a change. Was: DTypePromotionError.
    assert cc.assert_ablation_changed_input(real, np.array(["1.0", "2.0", "nan"])) is None


# --------------------------------------------------------------------------
# 5acba3a and 1a61bd1 (#16): an SD of raw squares lost confounds at the float edges
# --------------------------------------------------------------------------


def test_5acba3a_nearest_matching_is_the_same_at_any_power_of_two_scale():
    # Column 0 decides the match: standardised, negative "a" is 2.22 SDs away
    # and "b" 2.90. Was: at 2**-600 column 0's squared deviations underflowed,
    # it stayed in raw units and vanished from the distance; at 2**600 they
    # overflowed and it standardised to 0. Either way "b" (2.0 SDs on column 1
    # alone) was picked.
    pos = np.array([[0.0, 0.0]])
    neg = np.array([[0.0, 1.0], [1.0, 0.9]])
    base = cc.match_negatives(pos, ["a", "b"], neg)
    assert base.matched_ids == ["a"]  # positive control at scale 1
    for exp in (-600, 600):
        s = np.array([2.0**exp, 1.0])
        r = cc.match_negatives(pos * s, ["a", "b"], neg * s)
        assert (r.matched_ids, r.distances) == (["a"], base.distances), exp


def test_1a61bd1_propensity_logit_is_the_same_at_any_power_of_two_scale():
    pos = np.array([[0.0], [1.0], [2.0], [3.0]])
    neg = np.array([[1.0], [2.0], [3.0], [4.0]])
    base = cc.propensity_logit(pos, neg)
    # Positive control: the confound is used (logits are not all equal) and
    # rises toward the negatives' end.
    assert base[0][0] > base[0][-1] > base[1][-1]
    # Was: at 2**-600 the column was dropped as constant (every logit 0.0);
    # at 2**600 the fit was refused as perfectly separating.
    for exp in (-600, 600):
        logits = cc.propensity_logit(pos * 2.0**exp, neg * 2.0**exp)
        assert [a.tolist() for a in logits] == [a.tolist() for a in base], exp


# --------------------------------------------------------------------------
# fda1562 and 72b7ec5 (#16): column labels taken from one frame of four
# --------------------------------------------------------------------------

_LABELS_DIFFER = (
    "column labels differ: pos has ['a', 'b'], neg has ['b', 'a']. Groups are compared "
    "column by column by position; use the same columns in the same order in each."
)


def _labelled():
    pos = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [5.0, 6.0, 9.0]})
    neg = pd.DataFrame({"a": [0.0, 1.0, 3.0], "b": [5.0, 6.0, 7.0]})
    return pos, neg


def test_fda1562_balance_report_refuses_frames_whose_labels_disagree():
    pos, neg = _labelled()
    # Was: values read by position, names from pos only, so neg's "b" column
    # was compared against pos's "a" under the label "a".
    with pytest.raises(ValueError, match=_msg(_LABELS_DIFFER)):
        cc.balance_report(pos, neg[["b", "a"]], pos, neg)
    # Positive control: frames that agree report each column under its name.
    rep = cc.balance_report(pos, neg, pos, neg)
    assert rep.columns == ["a", "b"]
    assert rep.smd_before == cc.standardized_mean_differences(pos.to_numpy(), neg.to_numpy())


# bandit's B608 heuristic (bandit/plugins/injection_sql.py, SIMPLE_SQL_RE).
_BANDIT_SQL = re.compile(
    r"(select\s.*from\s|delete\s+from\s|insert\s+into\s.*values\s|update\s.*set\s)",
    re.IGNORECASE | re.DOTALL,
)


def test_72b7ec5_the_label_mismatch_refusal_does_not_read_as_sql():
    # Was: "... select the same columns ... from each", which bandit's B608
    # flagged as SQL built from strings and turned the security job red (#34).
    # Positive control: the heuristic does flag that wording.
    assert _BANDIT_SQL.search("select the same columns, in the same order, from each one")
    pos, neg = _labelled()
    with pytest.raises(ValueError) as exc:
        cc.balance_report(pos, neg[["b", "a"]], pos, neg)
    assert str(exc.value) == _LABELS_DIFFER
    assert _BANDIT_SQL.search(str(exc.value)) is None


# --------------------------------------------------------------------------
# 8d1d930: evaluate_confound read `columns` twice and accepted none
# --------------------------------------------------------------------------


def test_8d1d930_evaluate_confound_reads_columns_once_and_refuses_none():
    df, probs = _exact_frame()
    with pytest.raises(
        ValueError, match=_msg("gc: no columns to match on; there is nothing to control for")
    ):
        cc.evaluate_confound(df, probs, [], 0.75, name="gc", bootstrap_n=200)
    # Was: the missing-column check spent the generator, the match ran on zero
    # columns and the KD-tree leaked IndexError. Positive control: a list.
    from_list = cc.evaluate_confound(df, probs, ["gc"], 0.75, name="gc", bootstrap_n=200)
    from_gen = cc.evaluate_confound(
        df, probs, (c for c in ["gc"]), 0.75, name="gc", bootstrap_n=200
    )
    assert from_gen == from_list
    assert from_list.ci == cc.AurocCI(0.55, 0.26015625000000003, 0.7708333333333334)


# --------------------------------------------------------------------------
# f3e624f (#16) and 0d03d6a (#42): interval types that took any three numbers
# --------------------------------------------------------------------------


def test_f3e624f_intervals_refuse_swapped_bounds_and_nan():
    with pytest.raises(
        ValueError,
        match=_msg("AurocCI needs finite values with lo <= hi; got point=0.5, lo=0.6, hi=0.45"),
    ):
        cc.AurocCI(0.5, 0.6, 0.45)  # was: verdict INVERTED
    with pytest.raises(
        ValueError, match=r"^AurocCI needs finite values with lo <= hi; got point=nan"
    ):
        cc.AurocCI(float("nan"), float("nan"), float("nan"))  # was: verdict DRIVEN
    with pytest.raises(
        ValueError,
        match=_msg("GroupedDelta needs finite values with lo <= hi; got mean=0.1, lo=0.4, hi=-0.1"),
    ):
        cc.GroupedDelta(0.1, 0.4, -0.1, 10)  # was: CONFIRMED by confirm_knockout
    # Positive controls: a zero-width interval, and a point outside its own
    # percentile interval, which a bootstrap can produce.
    assert cc.verdict(cc.AurocCI(0.9, 0.9, 0.9), anchor=0.9) == cc.ROBUST
    assert cc.AurocCI(0.7, 0.4, 0.6).hi == 0.6
    assert cc.GroupedDelta(0.0, 0.0, 0.0, 5).excludes_zero is False


def test_f3e624f_grouped_delta_ci_refuses_a_non_finite_score():
    real = np.arange(1.0, 11.0)
    bad = real.copy()
    bad[3] = np.inf
    # Was: GroupedDelta(inf, 4.84375, nan), which confirm_knockout confirmed.
    with pytest.raises(
        ValueError,
        match=_msg(
            "real has NaN or infinite values; the interval of a non-finite delta is not "
            "a measurement"
        ),
    ):
        cc.grouped_delta_ci(bad, real - 1.0, np.arange(10), n=50)
    assert cc.grouped_delta_ci(real, real - 1.0, np.arange(10), n=50).mean == 1.0


def test_0d03d6a_intervals_refuse_an_infinite_value():
    # Was: isnan, so AurocCI(inf, 0.6, 0.9) built and read as ROBUST.
    with pytest.raises(
        ValueError,
        match=_msg("AurocCI needs finite values with lo <= hi; got point=inf, lo=0.6, hi=0.9"),
    ):
        cc.AurocCI(float("inf"), 0.6, 0.9)
    with pytest.raises(
        ValueError,
        match=_msg("GroupedDelta needs finite values with lo <= hi; got mean=inf, lo=0.1, hi=0.4"),
    ):
        cc.GroupedDelta(float("inf"), 0.1, 0.4, 10)
    # Positive control: the finite interval beside it is robust.
    assert cc.verdict(cc.AurocCI(0.85, 0.6, 0.9), anchor=0.9) == cc.ROBUST


# --------------------------------------------------------------------------
# 447e3f0 (#39): positions, counts, rng and confounds checked by name
# --------------------------------------------------------------------------


def test_447e3f0_a_float_position_is_refused_by_name():
    # Was: 2.0 passed `0 <= start < end` and broke the slice with Python's own
    # "slice indices must be integers", naming neither argument nor function.
    with pytest.raises(
        TypeError,
        match=_msg(
            "start must be an integer, got float 2.0; positions and counts are not "
            "rounded or truncated"
        ),
    ):
        cc.knockout_span(SEQ, 2.0, 40, 0)
    # Positive control: a numpy integer is an index, and gives the int result.
    assert cc.knockout_span(SEQ, np.int64(2), 40, 0) == cc.knockout_span(SEQ, 2, 40, 0)
    assert cc.knockout_span(SEQ, 2, 40, 0).sequence[:2] == SEQ[:2]


def test_447e3f0_a_float_count_is_refused_not_truncated():
    # Was: under numpy, ControlSpan(length=2.5) came back as if valid.
    with pytest.raises(
        TypeError,
        match=_msg(
            "total must be an integer, got float 2.5; positions and counts are not "
            "rounded or truncated"
        ),
    ):
        cc.sample_control_span(10, 2.5, [], np.random.RandomState(0))
    assert cc.sample_control_span(10, 3, [(0, 7)], np.random.RandomState(0)) == cc.ControlSpan(
        7, 3, True
    )


def test_447e3f0_grouped_delta_ci_refuses_n_below_1():
    # Was: unlike its three sibling bootstraps, np.percentile([]) IndexError.
    real = np.arange(1.0, 11.0)
    with pytest.raises(ValueError, match=_msg("n must be at least 1 resample, got 0")):
        cc.grouped_delta_ci(real, real - 1.0, np.arange(10), n=0)
    assert cc.grouped_delta_ci(real, real - 1.0, np.arange(10), n=1) == cc.GroupedDelta(
        1.0, 1.0, 1.0, 10
    )


def test_447e3f0_an_unknown_rng_is_refused_by_kind():
    # Was: a bare AttributeError "... has no attribute 'randint'".
    with pytest.raises(
        TypeError,
        match=_msg(
            "rng must be a numpy.random.Generator, numpy.random.RandomState or "
            "random.Random, got object"
        ),
    ):
        cc.sample_control_span(10, 3, [], object())
    assert cc.sample_control_span(10, 3, [(0, 7)], random.Random(0)).start == 7


def test_447e3f0_a_nan_confound_is_refused_not_dropped():
    # Was: NaN made the column's SD NaN, `sd > 0` dropped it as constant, and
    # every positive matched at distance 0 on an intercept-only model.
    neg = MATCH_NEG.copy()
    neg[1, 0] = np.nan
    with pytest.raises(
        ValueError,
        match=_msg(
            "neg_vecs has NaN or infinite values; a missing or infinite confound cannot "
            "be matched on"
        ),
    ):
        cc.match_negatives(MATCH_POS, ["a", "b", "c"], neg, method="propensity")
    r = cc.match_negatives(MATCH_POS, ["a", "b", "c"], MATCH_NEG, method="propensity")
    assert (sorted(r.matched_ids), r.unmatched_positions) == (["a", "b"], [])
    assert min(r.distances) > 0  # matched on the confound, not on nothing


# --------------------------------------------------------------------------
# 247bdb7 (#44) and 355da69 (review, #44): the shuffle's retry reseed
# --------------------------------------------------------------------------


def test_247bdb7_a_str_or_bytes_seed_survives_the_retry():
    # Was: the retry computed `seed + 7919 * k`, a TypeError on a str seed.
    for seed in ("a", b"a"):
        assert cc.dinucleotide_shuffle(SEQ, seed) == cc.ShuffleResult(SEQ_SEED_A, True, 34)
    # None is OS-seeded, so its outcome cannot be pinned, and about 1 seed in 4
    # exhausts all 50 attempts on SEQ. Assert only what holds for every
    # outcome. Twenty calls all but guarantee the retry runs; it used to crash.
    for _ in range(20):
        r = cc.dinucleotide_shuffle(SEQ, None)
        assert _counts_equal(r.sequence, SEQ)
        assert r.changed == (r.sequence != SEQ)
        assert 1 <= r.attempts <= 50
    # Positive control: an int seed retries exactly as it did before the fix.
    assert cc.dinucleotide_shuffle(SEQ, 3) == cc.ShuffleResult(SEQ_SEED3, True, 29)


@pytest.mark.skipif(
    sys.version_info >= (3, 11),
    reason="random.Random takes numpy integers as seeds only on Python 3.10",
)
def test_355da69_a_numpy_integer_seed_shuffles_as_the_same_int():
    # Was: np.int64(3) was reseeded through random.Random as if it were a str,
    # and np.uint8(3) + 7919 overflowed.
    for seed in (np.int64(3), np.uint8(3)):
        assert cc.dinucleotide_shuffle(SEQ, seed) == cc.ShuffleResult(SEQ_SEED3, True, 29)
    assert cc.dinucleotide_shuffle(SEQ, 3) == cc.ShuffleResult(SEQ_SEED3, True, 29)


# --------------------------------------------------------------------------
# dcc05cb: confound arrays with no columns
# --------------------------------------------------------------------------


def test_dcc05cb_zero_confound_columns_are_refused_everywhere():
    pos, neg = np.empty((2, 0)), np.empty((3, 0))
    no_cols = "pos_vecs and neg_vecs have no confound columns; there is nothing to match on"
    for method in ("nearest", "propensity"):
        # Was: KD-tree IndexError (nearest), or a complete, selective match on
        # nothing at distance 0 (propensity).
        with pytest.raises(ValueError, match=_msg(no_cols)):
            cc.match_negatives(pos, ["a", "b", "c"], neg, method=method)
    with pytest.raises(ValueError, match=_msg(no_cols)):
        cc.propensity_logit(pos, neg)
    with pytest.raises(
        ValueError, match=_msg("unmatched: no confound columns; there is nothing to balance")
    ):
        cc.balance_report(pos, neg, pos, neg)  # was: a report whose summaries raised
    # Positive control: one column is enough.
    r = cc.match_negatives(MATCH_POS, ["a", "b", "c"], MATCH_NEG, method="propensity")
    assert r.n_matched == 2


# --------------------------------------------------------------------------
# 408e0d1: recovery took a NaN or infinite anchor
# --------------------------------------------------------------------------


def test_408e0d1_recovery_refuses_a_non_finite_anchor():
    with pytest.raises(
        ValueError,
        match=_msg(
            "anchor must be an AUROC, a finite number in [0, 1]; got nan. Recovery is a "
            "ratio of distances from chance, so NaN, an infinity or a percentage would "
            "rescale every verdict silently."
        ),
    ):
        # Was: `nan <= 0.5` is False, so this said PARTIAL.
        cc.verdict(cc.AurocCI(0.9, 0.85, 0.95), anchor=float("nan"))
    # The wording is 3e22b0b's, which widened 408e0d1's finite check to [0, 1].
    with pytest.raises(
        ValueError, match=r"^anchor must be an AUROC, a finite number in \[0, 1\]; got inf\."
    ):
        cc.recovery(0.9, float("inf"))  # was: 0.0, so nothing could be robust
    with pytest.raises(
        ValueError, match=r"^auroc must be an AUROC, a finite number in \[0, 1\]; got nan\."
    ):
        cc.recovery(float("nan"), 0.8)
    # Positive control: (0.75 - 0.5) / (1.0 - 0.5), exact in binary.
    assert cc.recovery(0.75, 1.0) == 0.5


# --------------------------------------------------------------------------
# LESSONS 2026-09-24 and 2026-12-11: mutmut's configuration
# --------------------------------------------------------------------------


def test_lesson_0924_mutmut_source_paths_are_explicit_and_copy_the_readme():
    # Was: mutmut guessed the package from the cwd basename; inside mutants/ it
    # guessed "mutants" and the nightly job checked 0 mutants for 6 nights.
    # Then tests/test_readme.py read a README.md mutmut had not copied.
    root = Path(__file__).resolve().parent.parent
    config = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    mutmut = config["tool"]["mutmut"]
    assert mutmut["source_paths"] == ["confound_controls"]
    assert mutmut["also_copy"] == ["README.md"]
    # Positive control: the explicit path is where the package really is.
    assert (root / mutmut["source_paths"][0]).resolve() == Path(cc.__file__).resolve().parent
    assert (root / "README.md").is_file()


# --------------------------------------------------------------------------
# Defects fixed at extraction, described in the module docstrings
# --------------------------------------------------------------------------


def test_extraction_matching_reports_positives_left_without_a_negative():
    # matching.py: the source broke out of its loop once the pool ran out and
    # returned fewer negatives than positives, saying nothing.
    r = cc.match_negatives(np.array([[0.0], [1.0], [2.0]]), ["a"], np.array([[0.0]]))
    assert (r.matched_ids, r.unmatched_positions, r.complete) == (["a"], [1, 2], False)
    with pytest.raises(
        ValueError,
        match=_msg(
            "matched only 1 of 3 positives; the negative pool ran out. Unmatched "
            "positive positions: [1, 2]"
        ),
    ):
        r.require_complete()
    # Positive control: a pool big enough is complete and passes through.
    ok = cc.match_negatives(MATCH_POS, ["a", "b", "c"], MATCH_NEG)
    assert ok.require_complete() is ok


def test_extraction_matching_refuses_a_match_that_took_the_whole_pool():
    r = cc.match_negatives(MATCH_POS, ["a", "b"], MATCH_NEG[:2])
    assert (r.complete, r.selective) == (True, False)
    with pytest.raises(
        ValueError,
        match=_msg(
            "matching consumed the entire negative pool (2 matched from 2 available), so "
            "it selected nothing and the control is vacuous -- the matched comparison "
            "equals the unmatched one and will report the confound as ruled out. Supply "
            "more negatives than positives, or pass require_selective_match=False if you "
            "intend this."
        ),
    ):
        r.require_selective()
    ok = cc.match_negatives(MATCH_POS, ["a", "b", "c"], MATCH_NEG)
    assert ok.require_selective() is ok


def test_extraction_an_unshuffleable_sequence_is_reported_not_returned_silently():
    # sequence.py: the source's fallback returned `seq` itself. With "ACG"*40
    # + "T" every success is the input again, and seed 1 never succeeds.
    seq = "ACG" * 40 + "T"
    r = cc.dinucleotide_shuffle(seq, 1)
    assert r == cc.ShuffleResult(seq, False, 50)
    with pytest.raises(
        ValueError, match=r"^dinucleotide shuffle returned the input unchanged after 50 attempts"
    ):
        r.require_changed()
    # Positive control: a sequence with room to move is shuffled and passes.
    ok = cc.dinucleotide_shuffle(SEQ, 0)
    assert ok.require_changed() is ok and _counts_equal(ok.sequence, SEQ)


def test_extraction_a_cluster_bootstrap_over_too_few_groups_is_refused():
    # sequence.py: the source's delta_ci resampled any number of groups.
    real = np.arange(1.0, 9.0)
    groups = np.repeat(np.arange(4), 2)
    with pytest.raises(
        ValueError,
        match=_msg(
            "only 4 distinct group(s); a cluster bootstrap resamples groups, so the "
            "interval would be drawn from at most 4 distinct values. Pass min_groups=1 "
            "to override if you know what that interval means."
        ),
    ):
        cc.grouped_delta_ci(real, real - 1.0, groups, n=20)
    assert cc.grouped_delta_ci(real, real - 1.0, groups, n=20, min_groups=1) == cc.GroupedDelta(
        1.0, 1.0, 1.0, 4
    )


def test_extraction_an_augmented_model_reliably_worse_is_harms():
    # incremental.py: the source's verdict was two-valued, so an interval
    # entirely below zero reported "no-added-signal".
    r = cc.paired_delta_auroc(Y2, UP, DOWN, n=9, seed=1)
    assert (r.delta, r.lo, r.hi, r.verdict) == (-1.0, -1.0, -1.0, cc.HARMS)
    assert cc.paired_delta_auroc(Y2, DOWN, UP, n=9, seed=1).verdict == cc.ADDS


def _result(name, verdict_):
    return cc.ConfoundResult(
        name=name,
        ci=cc.AurocCI(0.6, 0.55, 0.65),
        recovery=0.5,
        verdict=verdict_,
        n_positives=10,
        n_matched_negatives=10,
        match_complete=True,
        match_selective=True,
    )


def test_extraction_every_declared_confound_counts_toward_the_battery():
    # battery.py: the source decided pass/fail over a hardcoded subset of its
    # own confound names, so a confound added to the spec was left out.
    results = {"gc": _result("gc", cc.ROBUST), "my_new_one": _result("my_new_one", cc.PARTIAL)}
    assert cc.battery_passes(results) is False
    assert cc.battery_passes({"gc": results["gc"]}) is True


def test_extraction_the_anchor_is_required_not_a_study_constant():
    # metrics.py: the source compiled one study's ANCHOR = 0.629 into every verdict.
    for fn in (cc.recovery, cc.verdict, cc.evaluate_confound, cc.run_battery, cc.format_battery):
        assert inspect.signature(fn).parameters["anchor"].default is inspect.Parameter.empty
    assert not hasattr(cc.metrics, "ANCHOR")
    # Positive control: the anchor passed is the one scored against.
    assert cc.recovery(0.6, 0.7) == pytest.approx(0.5, rel=1e-15)
    assert cc.recovery(0.6, 0.9) == pytest.approx(0.25, rel=1e-15)


# --------------------------------------------------------------------------
# 2a21783, 7baf86b, 10711b6: complex cells in an object array, the dtype-only
# guards. Filed here as strict xfails, then fixed on master.
# --------------------------------------------------------------------------


def test_2a21783_match_negatives_refuses_complex_cells_in_an_object_array():
    # 2dd9d84 refused complex ndarrays; abb10d9 taught propensity_logit to look
    # inside object arrays, but match_negatives cast before propensity_logit
    # saw anything, so neither method was protected: the match was made on the
    # real part with only a ComplexWarning.
    for method in ("nearest", "propensity"):
        with pytest.raises(
            ValueError,
            match=_msg("pos_vecs is complex; casting it to float would drop the imaginary part"),
        ):
            cc.match_negatives(
                _obj_complex(MATCH_POS + 1j), ["a", "b", "c"], MATCH_NEG, method=method
            )
    # Positive control: real values in an object array match as floats do.
    r = cc.match_negatives(MATCH_POS.astype(object), ["a", "b", "c"], MATCH_NEG)
    assert r.matched_ids == ["a", "b"]


def test_7baf86b_grouped_delta_ci_refuses_complex_cells_in_an_object_array():
    # 2e7e9f5's guard asked np.iscomplexobj, which reads the dtype; the 12-10
    # lesson says a guard judges the values themselves. Was: GroupedDelta(1.0,
    # 1.0, 1.0, 10), the 0.5j knockout effect gone, with a ComplexWarning.
    real = np.arange(1.0, 11.0)
    with pytest.raises(
        ValueError,
        match=_msg("ko is complex; casting it to float would drop the imaginary part"),
    ):
        cc.grouped_delta_ci(real, _obj_complex(real - 1.0 + 0.5j), np.arange(10), n=50)
    assert cc.grouped_delta_ci(
        real, (real - 1.0).astype(object), np.arange(10), n=50
    ) == cc.GroupedDelta(1.0, 1.0, 1.0, 10)


def test_10711b6_incremental_validity_refuses_complex_cells_in_an_object_array():
    # The 12-10 lesson named this guard as having the gap. Was: a DeltaResult
    # on the real part, with a ComplexWarning.
    y = np.r_[np.zeros(10), np.ones(10)]
    with pytest.raises(
        ValueError,
        match=_msg("feature_train is complex; casting it to float would drop the imaginary part"),
    ):
        _incremental_case(_obj_complex(y + 1j))
    assert _incremental_case(y.astype(object)).verdict == cc.ADDS


# --------------------------------------------------------------------------
# Still live: siblings of fixed bugs that the sweeps missed (strict xfail)
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="grouped_delta_ci leaks KeyError(nan) when a group label is NaN: np.unique "
    "merges the NaNs but the resampled NaN is a new key (sequence.py:371-375)",
)
def test_open_grouped_delta_ci_takes_a_nan_group_label_without_a_key_error():
    # A missing group label (pandas' NaN in a float column) is the kind of
    # input the #39 lesson says to try on every path. Whether the fix refuses
    # it or resamples the NaN rows as one family, a bare KeyError is neither.
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, np.nan, np.nan])
    real = np.r_[np.ones(10), 3.0, 3.0]
    try:
        r = cc.grouped_delta_ci(real, np.zeros(12), groups, n=200)
    except ValueError as e:
        assert "group" in str(e)
    else:
        assert (r.mean, r.n_groups) == (16 / 12, 6)
    # Positive control: the same rows with the NaN family labelled 5.
    labelled = np.where(np.isnan(groups), 5, groups)
    r = cc.grouped_delta_ci(real, np.zeros(12), labelled, n=200)
    assert (r.mean, r.n_groups) == (16 / 12, 6)


@pytest.mark.xfail(
    strict=True,
    reason="dinucleotide_shuffle accepts a negative attempts and returns "
    "ShuffleResult(attempts=-1), blamed on the sequence (sequence.py:129)",
)
def test_open_dinucleotide_shuffle_refuses_a_negative_attempts():
    # 447e3f0 checked that `attempts` is an integer but not that it is a count:
    # the n < 1 refusal of the four bootstraps was not swept to it.
    with pytest.raises(ValueError, match="attempts"):
        cc.dinucleotide_shuffle(SEQ, 0, attempts=-1)
    assert cc.dinucleotide_shuffle(SEQ, 0, attempts=50).attempts == 15

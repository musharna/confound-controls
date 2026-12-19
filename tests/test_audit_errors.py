"""Error-reporting audit: every raise and error path reachable from the public API.

For each refusal the package makes, a test checks the exception TYPE exactly
(not a subclass, not "some exception"), the WHOLE message (so it names the bad
input and nothing has been truncated or swapped), that nothing was chained or
swallowed on the way out, and -- in the same test -- that the legitimate input
next to it still succeeds with an exact value (the positive control).

Tests marked `xfail(strict=True)` reproduce a defect found by this audit. Each
reason line states the bug; each test asserts the behaviour a fix would have to
produce, so the strict marker turns into an XPASS failure the moment the bug is
fixed and the marker must come off. They all fail with AssertionError
(`raises=AssertionError`): a positive control runs first, and the defect itself
is turned into an AssertionError by the helpers below, so a test can only
"xfail" by reaching the line that checks the bug. No source module is edited
here; the bugs are listed in the PR that adds this file.
"""

from __future__ import annotations

import random
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc
from confound_controls._checks import as_index

# --- helpers --------------------------------------------------------------------


def _raised(fn, *args, **kwargs) -> BaseException:
    """The exception `fn(*args, **kwargs)` raised; AssertionError if it returned instead."""
    try:
        out = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - returned for an EXACT type check by the caller
        return exc
    raise AssertionError(f"{getattr(fn, '__name__', fn)} returned {out!r} instead of refusing")


def _refuses(exc_type, message, fn, *args, **kwargs) -> BaseException:
    """`fn` raises exactly `exc_type` with exactly `message`, not chained to a hidden cause."""
    exc = _raised(fn, *args, **kwargs)
    assert type(exc) is exc_type, f"leaked {type(exc).__name__}: {exc}"
    assert str(exc) == message
    assert exc.__cause__ is None
    return exc


def _refuses_naming(exc_types, needles, fn, *args, **kwargs) -> BaseException:
    """`fn` raises one of `exc_types` whose message contains every one of `needles`.

    For the xfail tests: the exact wording of a message a fix has not written
    yet is the fixer's call, but which input it names is not.
    """
    exc = _raised(fn, *args, **kwargs)
    assert type(exc) in exc_types, f"leaked {type(exc).__name__}: {exc}"
    for needle in needles:
        # Whole words where the needle starts or ends with one: "y" must not be
        # found inside "only" or "multi_class".
        head = r"\b" if re.match(r"\w", needle) else ""
        tail = r"\b" if re.search(r"\w$", needle) else ""
        assert re.search(head + re.escape(needle) + tail, str(exc)), (
            f"message does not name {needle!r}: {exc}"
        )
    return exc


def test_helpers_tell_a_refusal_from_a_return_a_wrong_type_and_a_wrong_message():
    # Positive control for the helpers every test below relies on.
    exc = _refuses(
        ValueError,
        "anchor must be above chance to divide by its signal; got 0.5. "
        "An anchor at or below 0.5 has no above-chance signal to recover, so the "
        "ratio is a non-quantity, not a small number.",
        cc.recovery,
        0.8,
        0.5,
    )
    assert isinstance(exc, ValueError)
    with pytest.raises(AssertionError, match="returned 0.5 instead of refusing"):
        _raised(cc.recovery, 0.75, 1.0)
    with pytest.raises(AssertionError, match="leaked ValueError"):
        _refuses(TypeError, "x", cc.recovery, 0.8, 0.5)
    with pytest.raises(AssertionError):
        _refuses(ValueError, "a different message", cc.recovery, 0.8, 0.5)
    with pytest.raises(AssertionError, match="does not name 'pos_vecs'"):
        _refuses_naming((ValueError,), ["pos_vecs"], cc.recovery, 0.8, 0.5)


def _two_class():
    return np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.3, 0.4])


# --- _checks.as_index -----------------------------------------------------------


@pytest.mark.parametrize(
    "value, shown",
    [
        (2.0, "float 2.0"),
        ("3", "str '3'"),
        (None, "NoneType None"),
        (np.float64(1.0), "float64 np.float64(1.0)"),
    ],
)
def test_as_index_refuses_non_integers_by_name_and_hides_the_operator_error(value, shown):
    exc = _refuses(
        TypeError,
        f"n must be an integer, got {shown}; positions and counts are not rounded or truncated",
        as_index,
        value,
        "n",
    )
    # `raise ... from None`: the operator.index TypeError is deliberately not
    # shown, and nothing else is chained.
    assert exc.__suppress_context__ is True
    out = as_index(np.int64(3), "n")
    assert out == 3 and type(out) is int


# --- metrics ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "point, lo, hi",
    [
        (0.5, 0.6, 0.4),
        (float("nan"), 0.4, 0.6),
        (0.5, float("-inf"), 0.6),
        (float("inf"), 0.6, 0.9),
    ],
)
def test_auroc_ci_refuses_a_malformed_interval_and_names_every_field(point, lo, hi):
    _refuses(
        ValueError,
        f"AurocCI needs finite values with lo <= hi; got point={point}, lo={lo}, hi={hi}",
        cc.AurocCI,
        point,
        lo,
        hi,
    )
    ci = cc.AurocCI(0.5, 0.4, 0.6)
    assert (ci.point, ci.lo, ci.hi) == (0.5, 0.4, 0.6)


def test_bootstrap_auroc_refuses_mismatched_lengths_naming_both_counts():
    _refuses(ValueError, "y has 3 entries, p has 2", cc.bootstrap_auroc, [0, 1, 0], [0.1, 0.2])
    y, p = _two_class()
    assert cc.bootstrap_auroc(y, p, n=20, seed=0) == cc.AurocCI(1.0, 1.0, 1.0)


def test_bootstrap_auroc_refuses_a_single_class():
    _refuses(
        ValueError,
        "AUROC needs both classes present in y",
        cc.bootstrap_auroc,
        [1, 1, 1],
        [0.1, 0.2, 0.3],
    )
    assert cc.bootstrap_auroc([1, 0, 1], [0.9, 0.1, 0.8], n=5, seed=0).point == 1.0


@pytest.mark.parametrize("n", [0, -1])
def test_bootstrap_auroc_refuses_n_below_one(n):
    y, p = _two_class()
    _refuses(ValueError, f"n must be at least 1 resample, got {n}", cc.bootstrap_auroc, y, p, n=n)
    assert cc.bootstrap_auroc(y, p, n=1, seed=1) == cc.AurocCI(1.0, 1.0, 1.0)


def test_bootstrap_auroc_refuses_a_float_n_by_name():
    y, p = _two_class()
    _refuses(
        TypeError,
        "n must be an integer, got float 2.0; positions and counts are not rounded or truncated",
        cc.bootstrap_auroc,
        y,
        p,
        n=2.0,
    )
    assert cc.bootstrap_auroc(y, p, n=2, seed=0) == cc.AurocCI(1.0, 1.0, 1.0)


def test_bootstrap_auroc_refuses_too_few_two_class_resamples_with_the_class_counts():
    # One positive in 31: seed 0's single resample misses it, seed 1's does not.
    y = np.array([0] * 30 + [1])
    p = np.arange(31.0)
    _refuses(
        ValueError,
        "only 0 of 1 bootstrap resamples contained both classes; the interval would be built "
        "from too few replicates to mean anything (n_pos=1, n_neg=30)",
        cc.bootstrap_auroc,
        y,
        p,
        n=1,
        seed=0,
    )
    assert cc.bootstrap_auroc(y, p, n=1, seed=1) == cc.AurocCI(1.0, 1.0, 1.0)


@pytest.mark.parametrize(
    "auroc, anchor, arg, value",
    [
        (float("nan"), 0.9, "auroc", "nan"),
        (0.8, float("nan"), "anchor", "nan"),
        (float("inf"), 0.9, "auroc", "inf"),
        (0.8, float("-inf"), "anchor", "-inf"),
        (-0.1, 0.9, "auroc", "-0.1"),
        (0.8, 62.9, "anchor", "62.9"),  # a percentage, not an AUROC
    ],
)
def test_recovery_refuses_a_non_auroc_by_argument_name(auroc, anchor, arg, value):
    _refuses(
        ValueError,
        f"{arg} must be an AUROC, a finite number in [0, 1]; got {value}. Recovery is a ratio "
        f"of distances from chance, so NaN, an infinity or a percentage would rescale every "
        f"verdict silently.",
        cc.recovery,
        auroc,
        anchor,
    )
    # Both ends of [0, 1] are AUROCs.
    assert cc.recovery(0.75, 1.0) == 0.5
    assert cc.recovery(0.0, 1.0) == -1.0


@pytest.mark.parametrize("anchor", [0.5, 0.3])
def test_recovery_and_verdict_refuse_an_anchor_at_or_below_chance(anchor):
    message = (
        f"anchor must be above chance to divide by its signal; got {anchor}. An anchor at or "
        f"below 0.5 has no above-chance signal to recover, so the ratio is a non-quantity, not "
        f"a small number."
    )
    _refuses(ValueError, message, cc.recovery, 0.8, anchor)
    # verdict reaches recovery and must not swallow its refusal into a label.
    _refuses(ValueError, message, cc.verdict, cc.AurocCI(0.8, 0.7, 0.9), anchor)
    assert cc.verdict(cc.AurocCI(0.8, 0.7, 0.9), 0.75) == cc.ROBUST


# --- ablation ---------------------------------------------------------------------


def test_assert_ablation_changed_input_refuses_different_shapes_by_name():
    _refuses(
        ValueError,
        "emb: shapes differ, real=(3,) ablated=(4,); these are meant to be the same inputs "
        "with structure destroyed",
        cc.assert_ablation_changed_input,
        np.zeros(3),
        np.zeros(4),
        name="emb",
    )
    assert cc.assert_ablation_changed_input(np.zeros(3), np.array([0.0, 0.0, 1.0])) is None


@pytest.mark.parametrize(
    "real",
    [
        np.array([1.0, np.nan, 3.0]),
        np.array(["2026-01-01", "NaT"], dtype="datetime64[D]"),
        np.array([1.0, np.nan, "a"], dtype=object),
        np.array(["ACGT", "TTGA"]),
    ],
    ids=["float-nan", "datetime-nat", "object-nan", "str"],
)
def test_assert_ablation_changed_input_refuses_identical_input_including_missing_values(real):
    _refuses(
        ValueError,
        "ablation: the ablated input is identical to the real input, so the ablation did "
        "nothing. Every downstream comparison would report the model as surviving it -- the "
        "strongest possible result, obtained by doing nothing.",
        cc.assert_ablation_changed_input,
        real,
        real.copy(),
    )
    changed = real[::-1].copy()
    assert cc.assert_ablation_changed_input(real, changed) is None


def test_ablation_control_refuses_mismatched_lengths_naming_all_three():
    y, p = _two_class()
    _refuses(
        ValueError,
        "lengths differ: y=4, real=4, ablated=3",
        cc.ablation_control,
        y,
        p,
        p[:3],
    )
    res = cc.ablation_control(y, p, p[::-1], n=20, seed=0)
    assert (res.auroc_real, res.auroc_ablated, res.n_resamples_used) == (1.0, 0.0, 14)


def test_ablation_control_refuses_one_class_and_n_below_one():
    y, p = _two_class()
    _refuses(
        ValueError, "AUROC needs both classes present in y", cc.ablation_control, [1, 1, 1, 1], p, p
    )
    _refuses(
        ValueError, "n must be at least 1 resample, got 0", cc.ablation_control, y, p, p[::-1], n=0
    )
    _refuses(
        TypeError,
        "n must be an integer, got float 3.0; positions and counts are not rounded or truncated",
        cc.ablation_control,
        y,
        p,
        p[::-1],
        n=3.0,
    )
    assert cc.ablation_control(y, p, p, n=20, seed=0).verdict == cc.STRUCTURE_INDEPENDENT


def test_ablation_control_refuses_too_few_two_class_resamples():
    y = np.array([0] * 30 + [1])
    p = np.arange(31.0)
    _refuses(
        ValueError,
        "only 0 of 1 resamples contained both classes; the intervals would rest on too few "
        "replicates to mean anything",
        cc.ablation_control,
        y,
        p,
        p[::-1],
        n=1,
        seed=0,
    )
    assert cc.ablation_control(y, p, p[::-1], n=1, seed=1).n_resamples_used == 1


# --- incremental ------------------------------------------------------------------


def test_paired_delta_auroc_refuses_mismatched_lengths_one_class_and_bad_n():
    y, p = _two_class()
    _refuses(
        ValueError, "lengths differ: y=4, base=3, augmented=4", cc.paired_delta_auroc, y, p[:3], p
    )
    _refuses(
        ValueError, "AUROC needs both classes present in y", cc.paired_delta_auroc, [0] * 4, p, p
    )
    _refuses(
        ValueError, "n must be at least 1 resample, got -2", cc.paired_delta_auroc, y, p, p, n=-2
    )
    res = cc.paired_delta_auroc(y, p, p[::-1], n=20, seed=0)
    assert (res.delta, res.lo, res.hi, res.verdict) == (-1.0, -1.0, -1.0, cc.HARMS)


def test_paired_delta_auroc_refuses_too_few_two_class_resamples_with_the_class_counts():
    y = np.array([0] * 30 + [1])
    p = np.arange(31.0)
    _refuses(
        ValueError,
        "only 0 of 1 resamples contained both classes; the interval would rest on too few "
        "replicates to mean anything (n_pos=1, n_neg=30)",
        cc.paired_delta_auroc,
        y,
        p,
        p[::-1],
        n=1,
        seed=0,
    )
    assert cc.paired_delta_auroc(y, p, p[::-1], n=1, seed=1).n_resamples_used == 1


def _incremental_data():
    y = np.r_[np.zeros(10), np.ones(10)]
    conf_train = (np.arange(20.0) % 7).reshape(-1, 1)
    conf_test = (np.arange(20.0) % 5).reshape(-1, 1)
    feat_train = y + np.arange(20) % 3
    feat_test = y + np.arange(20) % 2
    return conf_train, conf_test, feat_train, feat_test, y, y


@pytest.mark.parametrize(
    "slot, name",
    [(0, "X_train_confounds"), (1, "X_test_confounds"), (2, "feature_train"), (3, "feature_test")],
)
def test_incremental_validity_refuses_a_complex_array_by_argument_name(slot, name):
    args = list(_incremental_data())
    args[slot] = np.asarray(args[slot], dtype=complex) + 1j
    _refuses(
        ValueError,
        f"{name} is complex; casting it to float would drop the imaginary part",
        cc.incremental_validity,
        *args,
        n=20,
    )
    assert cc.incremental_validity(*_incremental_data(), n=20).verdict == cc.ADDS


def test_incremental_validity_refuses_row_mismatches_naming_both_counts():
    ct, cs, ft, fs, ytr, yte = _incremental_data()
    _refuses(
        ValueError,
        "train rows differ: confounds=20, feature=19",
        cc.incremental_validity,
        ct,
        cs,
        ft[:19],
        fs,
        ytr,
        yte,
    )
    _refuses(
        ValueError,
        "test rows differ: confounds=19, feature=20",
        cc.incremental_validity,
        ct,
        cs[:19],
        ft,
        fs,
        ytr,
        yte,
    )
    assert cc.incremental_validity(ct, cs, ft, fs, ytr, yte, n=20).verdict == cc.ADDS


# --- balance ----------------------------------------------------------------------


def test_standardized_mean_differences_refuses_complex_by_group_name():
    _refuses(
        ValueError,
        "neg is complex; casting it to float would drop the imaginary part",
        cc.standardized_mean_differences,
        [[1.0], [3.0]],
        np.array([[0j], [2 + 1j]]),
    )
    obj = np.array([[np.complex128(1 + 1j)], [2.0]], dtype=object)
    _refuses(
        ValueError,
        "pos is complex; casting it to float would drop the imaginary part",
        cc.standardized_mean_differences,
        obj,
        [[0.0], [2.0]],
    )
    assert cc.standardized_mean_differences([[1.0], [3.0]], [[0.0], [2.0]]) == [0.7071067811865475]


@pytest.mark.parametrize(
    "pos, neg, message",
    [
        ([], [[1.0]], "need both groups; got 0 positives and 1 negatives"),
        ([[1.0]], np.zeros((0, 1)), "need both groups; got 1 positives and 0 negatives"),
        ([[1.0, 2.0]], [[1.0]], "confound count differs: 2 vs 1"),
        (np.zeros((2, 0)), np.zeros((3, 0)), "no confound columns; there is nothing to balance"),
    ],
    ids=["no-positives", "no-negatives", "column-count", "zero-columns"],
)
def test_standardized_mean_differences_refuses_degenerate_groups(pos, neg, message):
    _refuses(ValueError, message, cc.standardized_mean_differences, pos, neg)
    assert cc.standardized_mean_differences([[2.0], [2.0]], [[2.0]]) == [0.0]


def test_standardized_mean_differences_refuses_an_unknown_denominator_before_reading_data():
    # The denominator is checked first, so even unreadable groups get THIS message.
    _refuses(
        ValueError,
        "denominator must be one of ('pooled', 'positives'), got 'negatives'",
        cc.standardized_mean_differences,
        "not an array",
        None,
        denominator="negatives",
    )
    assert cc.standardized_mean_differences(
        [[1.0], [3.0]], [[0.0], [2.0]], denominator="positives"
    ) == [0.7071067811865475]


def test_standardized_mean_differences_names_the_reference_in_its_refusals():
    _refuses(
        ValueError,
        "reference: need both groups; got 0 positives and 2 negatives",
        cc.standardized_mean_differences,
        [[1.0]],
        [[2.0]],
        reference=(np.zeros((0, 1)), [[1.0], [2.0]]),
    )
    _refuses(
        ValueError,
        "confound count differs: 1 compared, 2 in the reference",
        cc.standardized_mean_differences,
        [[1.0]],
        [[2.0]],
        reference=([[1.0, 2.0]], [[1.0, 3.0]]),
    )
    # The reference's pooled SD, sqrt((2 + 2) / 2), not the compared groups' zero spread.
    assert cc.standardized_mean_differences(
        [[1.0]], [[0.0]], reference=([[0.0], [2.0]], [[0.0], [2.0]])
    ) == [1 / np.sqrt(2.0)]


def test_standardized_mean_differences_refuses_a_3d_group():
    _refuses(
        ValueError,
        "expected a 2-D (n_samples, n_confounds) array, got 3-D",
        cc.standardized_mean_differences,
        np.ones((2, 1, 1)),
        [[1.0]],
    )
    assert cc.standardized_mean_differences(np.array([1.0, 3.0]), np.array([0.0, 2.0])) == [
        0.7071067811865475
    ]


def _balanced_report():
    pos = np.array([[0.0], [1.0], [2.0], [3.0]])
    neg = np.array([[0.0], [1.0], [2.0], [3.0], [9.0], [9.0]])
    return cc.balance_report(pos, neg, pos, neg[:4], columns=["gc"])


def test_require_balanced_names_the_column_both_smds_the_threshold_and_the_caller():
    report = cc.balance_report(
        np.array([[1.0], [2.0]]),
        np.array([[0.0], [1.0]]),
        np.array([[1.0], [2.0]]),
        np.array([[0.0], [1.0]]),
        columns=["gc"],
    )
    # A mean difference of 1.0 over a pooled SD of sqrt(0.5), as numpy rounds it.
    assert report.smd_after == [1.414213562373095]
    _refuses(
        ValueError,
        "gc-check: matching did not balance 'gc': |SMD| = 1.414 after matching (was 1.414) "
        "exceeds 0.1. The matched set is still confounded, so a classifier that separates it "
        "has not been shown to be robust to this confound. Pass caliper=... to drop positives "
        "with no close negative (try 0.2), supply a larger negative pool, or pass max_smd=None "
        "to inspect the result anyway.",
        report.require_balanced,
        name="gc-check",
    )
    ok = _balanced_report()
    assert ok.require_balanced() is ok and ok.smd_after == [0.0]


def test_balance_report_refuses_disagreeing_column_labels_naming_both_groups():
    pos = pd.DataFrame({"gc": [0.0, 1.0], "len": [1.0, 2.0]})
    neg = pd.DataFrame({"len": [1.0, 2.0], "gc": [0.0, 1.0]})
    _refuses(
        ValueError,
        "column labels differ: pos has ['gc', 'len'], matched_neg has ['len', 'gc']. Groups are "
        "compared column by column by position; use the same columns in the same order in each.",
        cc.balance_report,
        pos,
        pos,
        pos,
        neg,
    )
    assert cc.balance_report(pos, pos, pos, pos).columns == ["gc", "len"]


def test_balance_report_names_the_group_pair_and_the_name_count_in_its_refusals():
    good = np.array([[0.0], [1.0]])
    _refuses(
        ValueError,
        "matched: need both groups; got 2 positives and 0 negatives",
        cc.balance_report,
        good,
        good,
        good,
        np.zeros((0, 1)),
    )
    _refuses(
        ValueError,
        "unmatched: confound count differs: 1 vs 2",
        cc.balance_report,
        good,
        np.zeros((2, 2)),
        good,
        good,
    )
    _refuses(
        ValueError,
        "2 column names for 1 confounds",
        cc.balance_report,
        good,
        good,
        good,
        good,
        columns=["a", "b"],
    )
    assert cc.balance_report(good, good, good, good, columns=["a"]).columns == ["a"]


# --- matching ---------------------------------------------------------------------


def test_require_complete_lists_at_most_ten_unmatched_positions():
    match = cc.match_negatives(np.arange(12.0).reshape(-1, 1), ["a"], [[0.0]])
    _refuses(
        ValueError,
        "matched only 1 of 12 positives; the negative pool ran out. Unmatched positive "
        "positions: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]...",
        match.require_complete,
    )
    short = cc.match_negatives([[0.0], [1.0], [2.0]], ["a"], [[0.0]])
    _refuses(
        ValueError,
        "matched only 1 of 3 positives; the negative pool ran out. Unmatched positive positions: [1, 2]",
        short.require_complete,
    )
    full = cc.match_negatives([[0.0]], ["a", "b"], [[0.0], [5.0]])
    assert full.require_complete() is full and full.matched_ids == ["a"]


def test_require_selective_says_how_much_of_the_pool_was_consumed():
    match = cc.match_negatives([[1.0], [2.0]], ["a", "b"], [[1.0], [2.0]])
    _refuses(
        ValueError,
        "matching consumed the entire negative pool (2 matched from 2 available), so it selected "
        "nothing and the control is vacuous -- the matched comparison equals the unmatched one "
        "and will report the confound as ruled out. Supply more negatives than positives, or "
        "pass require_selective_match=False if you intend this.",
        match.require_selective,
    )
    ok = cc.match_negatives([[0.0], [10.0]], ["a", "b", "c"], [[10.0], [0.0], [5.0]])
    assert ok.require_selective() is ok and ok.matched_ids == ["b", "a"]


_GOOD_POS = [[0.0], [10.0]]
_GOOD_IDS = ["a", "b", "c"]
_GOOD_NEG = [[10.0], [0.0], [5.0]]


@pytest.mark.parametrize(
    "pos, ids, neg, kwargs, exc_type, message",
    [
        (
            np.array([[1j]]),
            _GOOD_IDS,
            _GOOD_NEG,
            {},
            ValueError,
            "pos_vecs is complex; casting it to float would drop the imaginary part",
        ),
        (
            _GOOD_POS,
            _GOOD_IDS,
            np.array(_GOOD_NEG) + 0j,
            {},
            ValueError,
            "neg_vecs is complex; casting it to float would drop the imaginary part",
        ),
        (
            [0.0, 1.0],
            _GOOD_IDS,
            _GOOD_NEG,
            {},
            ValueError,
            "pos_vecs and neg_vecs must both be 2-D",
        ),
        (
            [[0.0, 1.0]],
            _GOOD_IDS,
            _GOOD_NEG,
            {},
            ValueError,
            "confound count differs: positives have 2, negatives have 1",
        ),
        (
            np.zeros((2, 0)),
            _GOOD_IDS,
            np.zeros((3, 0)),
            {},
            ValueError,
            "pos_vecs and neg_vecs have no confound columns; there is nothing to match on",
        ),
        (
            _GOOD_POS,
            ["a"],
            _GOOD_NEG,
            {},
            ValueError,
            "neg_ids has 1 entries but neg_vecs has 3 rows",
        ),
        (
            [[np.nan]],
            _GOOD_IDS,
            _GOOD_NEG,
            {},
            ValueError,
            "pos_vecs has NaN or infinite values; a missing or infinite confound cannot be matched on",
        ),
        (
            _GOOD_POS,
            _GOOD_IDS,
            [[np.inf], [0.0], [5.0]],
            {},
            ValueError,
            "neg_vecs has NaN or infinite values; a missing or infinite confound cannot be matched on",
        ),
        (
            _GOOD_POS,
            _GOOD_IDS,
            _GOOD_NEG,
            {"method": "knn"},
            ValueError,
            "method must be one of ('nearest', 'propensity'), got 'knn'",
        ),
        (
            _GOOD_POS,
            _GOOD_IDS,
            _GOOD_NEG,
            {"caliper": 0},
            ValueError,
            "caliper must be positive, got 0",
        ),
        (
            _GOOD_POS,
            _GOOD_IDS,
            _GOOD_NEG,
            {"caliper": -0.2},
            ValueError,
            "caliper must be positive, got -0.2",
        ),
        (
            _GOOD_POS,
            _GOOD_IDS,
            _GOOD_NEG,
            {"caliper": float("nan")},
            ValueError,
            "caliper must be positive, got nan",
        ),
    ],
    ids=[
        "complex-pos",
        "complex-neg",
        "1-D",
        "column-count",
        "zero-columns",
        "id-count",
        "nan-pos",
        "inf-neg",
        "method",
        "caliper-0",
        "caliper-negative",
        "caliper-nan",
    ],
)
def test_match_negatives_refusals_name_the_bad_argument(pos, ids, neg, kwargs, exc_type, message):
    _refuses(exc_type, message, cc.match_negatives, pos, ids, neg, **kwargs)
    ok = cc.match_negatives(_GOOD_POS, _GOOD_IDS, _GOOD_NEG)
    assert (ok.matched_ids, ok.distances) == (["b", "a"], [0.0, 0.0])


def test_match_negatives_checks_the_method_even_with_an_empty_pool():
    # An empty pool returns early, but only after every argument check.
    _refuses(
        ValueError,
        "method must be one of ('nearest', 'propensity'), got 'nn'",
        cc.match_negatives,
        [[0.0]],
        [],
        np.zeros((0, 1)),
        method="nn",
    )
    empty = cc.match_negatives([[0.0], [1.0]], [], np.zeros((0, 1)))
    assert (empty.matched_ids, empty.unmatched_positions, empty.n_pool) == ([], [0, 1], 0)


_NOT_CONVERGED = (
    "the propensity model did not converge: the confounds separate positives from negatives "
    "(almost) perfectly, or are collinear. With no overlap there is no negative that resembles "
    "a positive on these confounds, so matching cannot control for them."
)


@pytest.mark.parametrize(
    "pos, neg, message",
    [
        (
            np.array([[np.complex128(1j)]], dtype=object),
            [[0.0]],
            "pos_vecs is complex; casting it to float would drop the imaginary part",
        ),
        (
            [[0.0], [1.0]],
            np.array([[0.5 + 2j]]),
            "neg_vecs is complex; casting it to float would drop the imaginary part",
        ),
        (
            [[0.0], [np.nan]],
            [[0.5]],
            "pos_vecs has NaN or infinite values; a missing or infinite confound cannot be matched on",
        ),
        (np.zeros((0, 1)), [[0.5]], "a propensity model needs both positives and negatives"),
        (
            np.zeros((2, 0)),
            np.zeros((2, 0)),
            "pos_vecs and neg_vecs have no confound columns; there is nothing to match on",
        ),
        ([[0.0], [1.0]], [[5.0], [6.0]], _NOT_CONVERGED),
        # Two identical columns: the Hessian is singular, numpy raises
        # LinAlgError, and propensity_logit must turn it into ITS refusal, not
        # swallow it into a returned logit.
        (
            [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
            [[0.5, 0.5], [1.5, 1.5], [1.0, 1.0]],
            _NOT_CONVERGED,
        ),
    ],
    ids=[
        "object-complex-pos",
        "complex-neg",
        "nan",
        "no-positives",
        "zero-columns",
        "separated",
        "collinear",
    ],
)
def test_propensity_logit_refusals(pos, neg, message):
    _refuses(ValueError, message, cc.propensity_logit, pos, neg)
    pos_logit, neg_logit = cc.propensity_logit(
        [[0.0], [1.0], [2.0]], [[0.5], [1.5], [2.5], [0.2], [1.2]]
    )
    # Overlapping groups: a finite fit, one logit per sample, linear in the
    # confound (equal steps of 1.0 in x give equal steps in the logit).
    assert pos_logit.shape == (3,) and neg_logit.shape == (5,)
    assert np.isfinite(pos_logit).all() and np.isfinite(neg_logit).all()
    step = pos_logit[1] - pos_logit[0]
    assert step != 0 and pos_logit[2] - pos_logit[1] == pytest.approx(step, rel=1e-9)


# --- battery ----------------------------------------------------------------------


def _frame():
    """5 positives with an exact twin among 10 negatives; scores separate perfectly."""
    df = pd.DataFrame(
        {
            "id": [f"p{i}" for i in range(5)] + [f"n{i}" for i in range(10)],
            "label": [1] * 5 + [0] * 10,
            "gc": [0.1, 0.2, 0.3, 0.4, 0.5] + [0.1, 0.2, 0.3, 0.4, 0.5, 0.9, 0.95, 0.85, 0.8, 0.75],
        }
    )
    probs = {i: (0.9 if i.startswith("p") else 0.1) for i in df["id"]}
    return df, probs


def _evaluate(df, probs, columns=("gc",), anchor=0.75, **kwargs):
    kwargs.setdefault("bootstrap_n", 50)
    return cc.evaluate_confound(
        df, probs, list(columns) if not isinstance(columns, str) else columns, anchor, **kwargs
    )


def _assert_frame_scores_robust():
    df, probs = _frame()
    res = _evaluate(df, probs)
    assert (res.verdict, res.recovery, res.n_positives, res.n_matched_negatives) == (
        cc.ROBUST,
        2.0,
        5,
        5,
    )
    assert res.ci == cc.AurocCI(1.0, 1.0, 1.0) and res.balance.smd_after == [0.0]


def test_evaluate_confound_refuses_an_empty_column_list_by_confound_name():
    df, probs = _frame()
    _refuses(
        ValueError,
        "gc: no columns to match on; there is nothing to control for",
        cc.evaluate_confound,
        df,
        probs,
        iter(()),
        0.75,
        name="gc",
    )
    _assert_frame_scores_robust()


def test_evaluate_confound_names_every_missing_column_and_the_columns_present():
    df, probs = _frame()
    _refuses(
        ValueError,
        "confound: columns not in frame: ['gcx', 'ID']. Present: ['id', 'label', 'gc']",
        cc.evaluate_confound,
        df,
        probs,
        ["gcx"],
        0.75,
        id_column="ID",
    )
    _assert_frame_scores_robust()


def test_evaluate_confound_refuses_a_single_class_frame_with_both_counts():
    df, probs = _frame()
    _refuses(
        ValueError,
        "confound: need both classes; got 0 positive and 10 negative rows",
        _evaluate,
        df[df["label"] == 0],
        probs,
    )
    _assert_frame_scores_robust()


def test_evaluate_confound_refuses_duplicate_ids_and_shows_examples():
    df, probs = _frame()
    df.loc[14, "id"] = "n0"
    df.loc[13, "id"] = "p1"
    _refuses(
        ValueError,
        "confound: 2 duplicate id(s) in column 'id' (e.g. ['p1', 'n0']). An id must name exactly "
        "one row: probabilities are looked up by id and the evaluated set is rebuilt by id, so a "
        "duplicate silently drags its twin into the evaluation and the reported 1:1 design is "
        "not 1:1.",
        _evaluate,
        df,
        probs,
    )
    _assert_frame_scores_robust()


def test_evaluate_confound_raises_the_match_refusals_unless_told_otherwise():
    df, probs = _frame()
    few = df.iloc[list(range(5)) + [5, 6]]  # 5 positives, 2 negatives
    _refuses(
        ValueError,
        "matched only 2 of 5 positives; the negative pool ran out. Unmatched positive positions: [2, 3, 4]",
        _evaluate,
        few,
        probs,
    )
    exact = df.iloc[list(range(10))]  # 5 positives, 5 negatives: the whole pool
    _refuses(
        ValueError,
        "matching consumed the entire negative pool (5 matched from 5 available), so it selected "
        "nothing and the control is vacuous -- the matched comparison equals the unmatched one "
        "and will report the confound as ruled out. Supply more negatives than positives, or "
        "pass require_selective_match=False if you intend this.",
        _evaluate,
        exact,
        probs,
    )
    # Both opt-outs take: the vacuous match is then scored, not refused.
    res = _evaluate(exact, probs, require_selective_match=False)
    assert (res.match_selective, res.verdict) == (False, cc.ROBUST)


def test_evaluate_confound_says_when_the_caliper_left_nothing_to_score():
    df, probs = _frame()
    far = df.copy()
    far.loc[5:9, "gc"] = 5.0  # the positives' twins move out of reach
    _refuses(
        ValueError,
        "gc: no positive found a negative within caliper 1e-06; there is nothing to evaluate",
        _evaluate,
        far,
        probs,
        caliper=1e-6,
        name="gc",
    )
    res = _evaluate(df, probs, caliper=1e-6)
    assert (res.n_positives, res.match_complete, res.verdict) == (5, True, cc.ROBUST)


def test_evaluate_confound_refuses_an_imbalanced_match_by_confound_name():
    df, probs = _frame()
    df.loc[5:9, "gc"] = [0.6, 0.7, 0.8, 0.9, 1.0]  # twins gone; the nearest are all higher
    exc = _raised(_evaluate, df, probs, name="gc")
    assert type(exc) is ValueError
    assert str(exc).startswith("gc: matching did not balance 'gc': |SMD| = ")
    res = _evaluate(df, probs, name="gc", max_smd=None)
    assert res.balance.balanced() is False and res.balance.worst_column == "gc"


def test_evaluate_confound_refuses_ids_with_no_probability_and_shows_examples():
    df, probs = _frame()
    del probs["p0"], probs["n1"]
    _refuses(
        ValueError,
        "confound: 2 evaluated ids have no probability (e.g. ['p0', 'n1']). Scoring them as "
        "anything would invent data.",
        _evaluate,
        df,
        probs,
    )
    _assert_frame_scores_robust()


def test_evaluate_confound_lets_the_anchor_refusal_through():
    df, probs = _frame()
    _refuses(
        ValueError,
        "anchor must be above chance to divide by its signal; got 0.5. An anchor at or below 0.5 "
        "has no above-chance signal to recover, so the ratio is a non-quantity, not a small number.",
        _evaluate,
        df,
        probs,
        anchor=0.5,
    )
    _assert_frame_scores_robust()


def test_run_battery_refuses_an_empty_spec_and_names_the_failing_confound():
    df, probs = _frame()
    _refuses(
        ValueError,
        "spec is empty; there is nothing to control for",
        cc.run_battery,
        df,
        probs,
        {},
        0.75,
    )
    _refuses(
        ValueError,
        "length: columns not in frame: ['length']. Present: ['id', 'label', 'gc']",
        cc.run_battery,
        df,
        probs,
        {"gc": ["gc"], "length": ["length"]},
        0.75,
        bootstrap_n=50,
    )
    results = cc.run_battery(df, probs, {"gc": ["gc"]}, 0.75, bootstrap_n=50)
    assert results["gc"].name == "gc" and cc.battery_passes(results) is True


def test_battery_passes_and_format_battery_refuse_an_empty_battery():
    message = "no results; an empty battery cannot pass"
    _refuses(ValueError, message, cc.battery_passes, {})
    _refuses(ValueError, message, cc.format_battery, {}, 0.75)
    df, probs = _frame()
    results = cc.run_battery(df, probs, {"gc": ["gc"]}, 0.75, bootstrap_n=50)
    assert cc.format_battery(results, 0.75).endswith("BATTERY PASS: True")


# --- sequence -----------------------------------------------------------------------


def test_require_changed_reports_the_attempt_count():
    unchanged = cc.dinucleotide_shuffle("AC", 0)
    _refuses(
        ValueError,
        "dinucleotide shuffle returned the input unchanged after 0 attempts, so any ablation "
        "built on it is inert and will report the model as surviving an ablation that never "
        "happened. Short, low-complexity or homopolymeric sequences often cannot be reshuffled "
        "at all.",
        unchanged.require_changed,
    )
    ok = cc.dinucleotide_shuffle("ACGTTGCAAGCT", 0)
    assert ok.require_changed() is ok and ok == cc.ShuffleResult("ACGCTGCAAGTT", True, 2)


@pytest.mark.parametrize(
    "seq, shown", [(list("ACGT"), "list"), (b"ACGT", "bytes"), (None, "NoneType")]
)
def test_dinucleotide_shuffle_refuses_a_non_str_sequence_by_type(seq, shown):
    _refuses(
        TypeError,
        f"seq must be a str, got {shown}; the shuffle is assembled and returned as a str",
        cc.dinucleotide_shuffle,
        seq,
        0,
    )
    assert cc.dinucleotide_shuffle("ACGTTGCAAGCT", 0).sequence == "ACGCTGCAAGTT"


def test_dinucleotide_shuffle_refuses_a_float_attempt_count():
    _refuses(
        TypeError,
        "attempts must be an integer, got float 2.0; positions and counts are not rounded or truncated",
        cc.dinucleotide_shuffle,
        "ACGTTGCAAGCT",
        0,
        attempts=2.0,
    )
    assert cc.dinucleotide_shuffle("ACGTTGCAAGCT", 0, attempts=2).attempts == 2


@pytest.mark.parametrize(
    "start, end, exc_type, message",
    [
        (5, 50, ValueError, "span [5, 50) is not inside a sequence of length 19"),
        (6, 6, ValueError, "span [6, 6) is not inside a sequence of length 19"),
        (-1, 4, ValueError, "span [-1, 4) is not inside a sequence of length 19"),
        (
            1.0,
            5,
            TypeError,
            "start must be an integer, got float 1.0; positions and counts are not rounded or truncated",
        ),
        (
            1,
            "5",
            TypeError,
            "end must be an integer, got str '5'; positions and counts are not rounded or truncated",
        ),
    ],
)
def test_knockout_span_refuses_a_bad_span_by_bound_name(start, end, exc_type, message):
    seq = "AAAACGTTGCAAGCTAAAA"
    _refuses(exc_type, message, cc.knockout_span, seq, start, end, 0)
    assert cc.knockout_span(seq, 4, 15, 0) == cc.ShuffleResult("AAAACGCAAGTGCTTAAAA", True, 9)


def test_require_disjoint_reports_the_overlapping_start():
    overlapping = cc.ControlSpan(2, 10, False)
    _refuses(
        ValueError,
        "could not place a length-10 control span clear of the real spans; the returned start 2 "
        "OVERLAPS them, so the 'random control' is a partial real knockout and will be compared "
        "against itself. Use a longer sequence, a shorter total, or accept it explicitly.",
        overlapping.require_disjoint,
    )
    ok = cc.sample_control_span(30, 10, [(0, 10)], np.random.RandomState(0))
    assert ok.require_disjoint() is ok and ok == cc.ControlSpan(12, 10, True)


@pytest.mark.parametrize(
    "args, kwargs, exc_type, message",
    [
        (
            (30, 10, [], object()),
            {},
            TypeError,
            "rng must be a numpy.random.Generator, numpy.random.RandomState or random.Random, got object",
        ),
        ((30, 0, [], None), {}, ValueError, "control span length must be positive, got 0"),
        (
            (5, 10, [], None),
            {},
            ValueError,
            (
                "control span length 10 is longer than the sequence (5), so no placement fits; the "
                "source clamped the range and returned a span running off the end, flagged as if it "
                "were valid."
            ),
        ),
        (
            (30.0, 10, [], None),
            {},
            TypeError,
            "length must be an integer, got float 30.0; positions and counts are not rounded or truncated",
        ),
        (
            (30, 10, [], None),
            {"attempts": 1.5},
            TypeError,
            "attempts must be an integer, got float 1.5; positions and counts are not rounded or truncated",
        ),
    ],
    ids=["rng", "total-0", "too-long", "float-length", "float-attempts"],
)
def test_sample_control_span_refusals(args, kwargs, exc_type, message):
    _refuses(exc_type, message, cc.sample_control_span, *args, **kwargs)
    for rng in (np.random.RandomState(0), np.random.default_rng(0), random.Random(0)):
        span = cc.sample_control_span(30, 10, [(0, 10)], rng)
        assert span.disjoint and span.start >= 10 and span.end <= 30


@pytest.mark.parametrize(
    "mean, lo, hi", [(0.1, 0.3, -0.1), (float("nan"), 0.0, 1.0), (float("inf"), 0.0, 1.0)]
)
def test_grouped_delta_refuses_a_malformed_interval(mean, lo, hi):
    _refuses(
        ValueError,
        f"GroupedDelta needs finite values with lo <= hi; got mean={mean}, lo={lo}, hi={hi}",
        cc.GroupedDelta,
        mean,
        lo,
        hi,
        5,
    )
    assert cc.confirm_knockout(
        cc.GroupedDelta(1, 0.5, 1.5, 5), cc.GroupedDelta(0.1, -0.1, 0.3, 5)
    ) == (cc.CONFIRMED)


_REAL = [1.0, 2.0, 3.0, 4.0, 5.0]
_KO = [0.0] * 5
_GROUPS = [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    "args, kwargs, exc_type, message",
    [
        (
            (np.array(_REAL) + 1j, _KO, _GROUPS),
            {},
            ValueError,
            "real is complex; casting it to float would drop the imaginary part",
        ),
        (
            (_REAL, np.array(_KO, dtype=complex), _GROUPS),
            {},
            ValueError,
            "ko is complex; casting it to float would drop the imaginary part",
        ),
        (
            (_REAL, _KO, _GROUPS),
            {"n": 10.0},
            TypeError,
            "n must be an integer, got float 10.0; positions and counts are not rounded or truncated",
        ),
        (
            (_REAL, _KO, _GROUPS),
            {"min_groups": 2.5},
            TypeError,
            "min_groups must be an integer, got float 2.5; positions and counts are not rounded or truncated",
        ),
        ((_REAL, _KO, _GROUPS), {"n": 0}, ValueError, "n must be at least 1 resample, got 0"),
        (
            (_REAL, _KO[:4], _GROUPS),
            {},
            ValueError,
            "shapes differ: real=(5,), ko=(4,), groups=(5,)",
        ),
        (([], [], []), {}, ValueError, "no observations"),
        (
            ([1.0, np.nan, 3.0, 4.0, 5.0], _KO, _GROUPS),
            {},
            ValueError,
            "real has NaN or infinite values; the interval of a non-finite delta is not a measurement",
        ),
        (
            (_REAL, [0.0, 0.0, -np.inf, 0.0, 0.0], _GROUPS),
            {},
            ValueError,
            "ko has NaN or infinite values; the interval of a non-finite delta is not a measurement",
        ),
        (
            (_REAL, _KO, [0, 0, 1, 1, 2]),
            {},
            ValueError,
            (
                "only 3 distinct group(s); a cluster bootstrap resamples groups, so the interval "
                "would be drawn from at most 3 distinct values. Pass min_groups=1 to override if you "
                "know what that interval means."
            ),
        ),
    ],
    ids=[
        "complex-real",
        "complex-ko",
        "float-n",
        "float-min-groups",
        "n-0",
        "shapes",
        "empty",
        "nan-real",
        "inf-ko",
        "few-groups",
    ],
)
def test_grouped_delta_ci_refusals_name_the_bad_argument(args, kwargs, exc_type, message):
    _refuses(exc_type, message, cc.grouped_delta_ci, *args, **kwargs)
    assert cc.grouped_delta_ci([2.0] * 5, [1.0] * 5, _GROUPS, n=50, seed=0) == cc.GroupedDelta(
        1.0, 1.0, 1.0, 5
    )
    assert (
        cc.grouped_delta_ci(_REAL, _KO, [0, 0, 1, 1, 2], min_groups=3, n=50, seed=0).n_groups == 3
    )


# =====================================================================================
# Defects found by this audit. Each open one is xfail(strict=True) and asserts
# the behaviour a fix must produce, after a positive control on the valid path.
# Those fixed since (#45) keep their test, without the marker, pinned to the
# fix's exact message.
# =====================================================================================


def _object_complex(values):
    """`values` as an object array of numpy complex scalars, as a DataFrame object column holds them."""
    arr = np.asarray(values, dtype=complex)
    out = np.empty(arr.shape, dtype=object)
    out.flat[:] = [np.complex128(v) for v in arr.flat]
    return out


# Fixed in #45: the check looked only at the dtype, so complex cells in an
# object array were matched on their real part, with only a ComplexWarning.
@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_match_negatives_refuses_complex_values_held_in_an_object_array(method):
    pos = [[0.0], [1.0], [2.0]]
    neg = [[0.1], [1.1], [2.1], [0.6], [1.6], [3.0]]
    ok = cc.match_negatives(pos, list("abcdef"), neg, method=method)
    assert ok.complete and ok.n_matched == 3
    # Real parts equal the valid input; the imaginary parts separate the groups.
    bad = _object_complex(np.array(neg) + 50j)
    _refuses(
        ValueError,
        "neg_vecs is complex; casting it to float would drop the imaginary part",
        cc.match_negatives,
        pos,
        list("abcdef"),
        bad,
        method=method,
    )


# Fixed in #45 (as above, for the scores).
def test_grouped_delta_ci_refuses_complex_scores_held_in_an_object_array():
    assert cc.grouped_delta_ci([2.0] * 5, [1.0] * 5, _GROUPS, n=50, seed=0) == cc.GroupedDelta(
        1.0, 1.0, 1.0, 5
    )
    _refuses(
        ValueError,
        "real is complex; casting it to float would drop the imaginary part",
        cc.grouped_delta_ci,
        _object_complex([2 + 9j] * 5),
        [1.0] * 5,
        _GROUPS,
        n=50,
    )


# Fixed in #45 (as above, for the feature).
def test_incremental_validity_refuses_complex_values_held_in_an_object_array():
    data = list(_incremental_data())
    assert cc.incremental_validity(*data, n=20).verdict == cc.ADDS
    data[2] = _object_complex(np.asarray(data[2]) + 1j * np.arange(20))
    _refuses(
        ValueError,
        "feature_train is complex; casting it to float would drop the imaginary part",
        cc.incremental_validity,
        *data,
        n=20,
    )


# Fixed on master (#50): the too-few-resamples refusal counted negatives as
# y == 0, so with the {-1, 1} labels scikit-learn accepts it said n_neg=0.
@pytest.mark.parametrize(
    "fn", [cc.bootstrap_auroc, cc.paired_delta_auroc], ids=lambda f: f.__name__
)
def test_too_few_resamples_refusal_counts_negatives_for_minus_one_one_labels(fn):
    p = np.arange(31.0)
    scores = (p,) if fn is cc.bootstrap_auroc else (p, p[::-1])
    y01 = np.array([0] * 30 + [1])
    assert "(n_pos=1, n_neg=30)" in str(_raised(fn, y01, *scores, n=1, seed=0))
    # scikit-learn takes {-1, 1} labels: the point estimate is computed, so
    # the labels are valid input and the refusal must describe them.
    y_pm = np.array([-1] * 30 + [1])
    ok = fn(y_pm, *scores, n=1, seed=1)
    assert ok == (
        cc.AurocCI(1.0, 1.0, 1.0)
        if fn is cc.bootstrap_auroc
        else cc.DeltaResult(1.0, 0.0, -1.0, -1.0, -1.0, 1.0, cc.HARMS, 1)
    )
    _refuses(
        ValueError,
        "only 0 of 1 bootstrap resamples contained both classes; the interval would be built "
        "from too few replicates to mean anything (n_pos=1, n_neg=30)"
        if fn is cc.bootstrap_auroc
        else "only 0 of 1 resamples contained both classes; the interval would rest on too few "
        "replicates to mean anything (n_pos=1, n_neg=30)",
        fn,
        y_pm,
        *scores,
        n=1,
        seed=0,
    )


def test_paired_delta_auroc_refuses_more_than_two_classes_naming_y():
    # Fixed on master for paired_delta_auroc only; its two siblings are below.
    p = np.arange(6.0)
    _refuses(
        ValueError,
        "AUROC needs both classes present in y",
        cc.paired_delta_auroc,
        [0, 0, 0],
        p[:3],
        p[:3],
    )
    _refuses(
        ValueError,
        "AUROC needs a binary y; got 3 classes: [0, 1, 2]",
        cc.paired_delta_auroc,
        [0, 1, 2, 0, 1, 2],
        p,
        p[::-1],
        n=5,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="three-class y is not refused by bootstrap_auroc or ablation_control (paired_delta_auroc "
    "now refuses it); scikit-learn's \"multi_class must be in ('ovo', 'ovr')\" leaks, naming a "
    "parameter the caller cannot pass and not y",
)
@pytest.mark.parametrize("fn", [cc.bootstrap_auroc, cc.ablation_control], ids=lambda f: f.__name__)
def test_bootstrap_entry_points_refuse_more_than_two_classes_naming_y(fn):
    p = np.arange(6.0)
    scores = (p,) if fn is cc.bootstrap_auroc else (p, p[::-1])
    assert _raised(fn, [0, 0, 0], *(s[:3] for s in scores)).args == (
        "AUROC needs both classes present in y",
    )
    _refuses_naming((ValueError,), ["y"], fn, [0, 1, 2, 0, 1, 2], *scores, n=5)


# Fixed on master: a negative budget returned ShuffleResult(seq, False, -3),
# which require_changed() blamed on the sequence. Master keeps attempts=0 as
# a budget of none, reported as none (tests/test_sequence.py pins it).
@pytest.mark.parametrize("attempts", [-1, -3])
def test_dinucleotide_shuffle_refuses_a_negative_attempt_count(attempts):
    assert cc.dinucleotide_shuffle("ACGTTGCAAGCT", 0, attempts=2) == cc.ShuffleResult(
        "ACGCTGCAAGTT", True, 2
    )
    assert cc.dinucleotide_shuffle("ACGTTGCAAGCT", 0, attempts=0) == cc.ShuffleResult(
        "ACGTTGCAAGCT", False, 0
    )
    _refuses(
        ValueError,
        f"attempts must be 0 or more, got {attempts}",
        cc.dinucleotide_shuffle,
        "ACGTTGCAAGCT",
        0,
        attempts=attempts,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="sample_control_span accepts a negative attempts budget and silently makes one fallback "
    "draw, where dinucleotide_shuffle now refuses one ('attempts must be 0 or more')",
)
@pytest.mark.parametrize("attempts", [-1, -3])
def test_sample_control_span_refuses_a_negative_attempt_count(attempts):
    # Positive control: attempts=0 is master's "one fallback draw, reported as
    # it fell" (tests/test_audit_statemachine.py pins it), not a refusal.
    zero = cc.sample_control_span(30, 10, [(0, 10)], np.random.RandomState(0), attempts=0)
    assert zero == cc.ControlSpan(12, 10, True)
    _refuses_naming(
        (ValueError,),
        ["attempts", str(attempts)],
        cc.sample_control_span,
        30,
        10,
        [(0, 10)],
        np.random.RandomState(0),
        attempts=attempts,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="sample_control_span takes a reversed span (end < start) without a word and reports a "
    "control that lies inside it as disjoint",
)
def test_sample_control_span_refuses_a_reversed_span():
    # Forward, [0, 20) pushes the control to start 20.
    assert cc.sample_control_span(30, 10, [(0, 20)], np.random.RandomState(0)) == cc.ControlSpan(
        20, 10, True
    )
    # Reversed, the same seed returns start 12 -- inside [0, 20) -- as disjoint.
    _refuses_naming(
        (ValueError,),
        ["spans"],
        cc.sample_control_span,
        30,
        10,
        [(20, 0)],
        np.random.RandomState(0),
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="sample_control_span does not check `spans`: a bare (start, end) pair leaks "
    '"cannot unpack non-iterable int object" and None leaks "\'NoneType\' object is not '
    'iterable", neither naming spans',
)
@pytest.mark.parametrize("spans", [(10, 20), None], ids=["flat-pair", "none"])
def test_sample_control_span_refuses_malformed_spans_by_name(spans):
    assert cc.sample_control_span(30, 10, [(10, 20)], np.random.RandomState(0)).disjoint
    _refuses_naming(
        (TypeError, ValueError),
        ["spans"],
        cc.sample_control_span,
        30,
        10,
        spans,
        np.random.RandomState(0),
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="grouped_delta_ci does not refuse missing group labels: a NaN group leaks KeyError "
    "(np.float64(nan)) from its index lookup and a None beside str labels leaks numpy's sort "
    "TypeError",
)
@pytest.mark.parametrize(
    "groups",
    [
        np.array([0.0, 1.0, 2.0, 3.0, 4.0, np.nan]),
        np.array(["a", "b", "c", "d", "e", None], dtype=object),
    ],
    ids=["nan", "none"],
)
def test_grouped_delta_ci_refuses_missing_group_labels_by_name(groups):
    real, ko = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [0.0] * 6
    ok = cc.grouped_delta_ci(real, ko, [0, 1, 2, 3, 4, 5], n=50, seed=0)
    assert ok.mean == 3.5 and ok.n_groups == 6
    _refuses_naming(
        (ValueError, TypeError), ["groups"], cc.grouped_delta_ci, real, ko, groups, n=50, seed=0
    )


@pytest.mark.parametrize(
    "pos, neg",
    [
        (np.array([1.0, 2.0, 3.0]), np.array([4.0, 2.5, 6.0])),
        pytest.param(
            np.ones((3, 2)),
            np.ones((3, 3)),
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="propensity_logit refuses mismatched columns as 'confound count differs: "
                "positives have 2, negatives have 3', naming neither pos_vecs nor neg_vecs; "
                "test_propensity_logit.py and test_matching.py pin that exact wording",
            ),
        ),
        (np.arange(12.0).reshape(3, 2, 2), np.arange(16.0).reshape(4, 2, 2) % 5),
    ],
    ids=["1-D", "column-count", "3-D"],
)
def test_propensity_logit_refuses_a_bad_shape_by_argument_name(pos, neg):
    pos_logit, _ = cc.propensity_logit([[0.0], [1.0], [2.0]], [[0.5], [1.5], [2.5], [0.2], [1.2]])
    assert pos_logit.shape == (3,)
    _refuses_naming((ValueError,), ["pos_vecs"], cc.propensity_logit, pos, neg)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="balance's 2-D check says 'expected a 2-D ... array, got 3-D' without naming which of "
    "pos/neg/matched_pos/matched_neg/reference was 3-D, though its caller passes the name",
)
def test_balance_report_names_the_group_that_is_not_2d():
    good = np.array([[0.0], [1.0]])
    assert cc.balance_report(good, good, good, good).smd_after == [0.0]
    _refuses_naming(
        (ValueError,), ["matched: neg"], cc.balance_report, good, good, good, good.reshape(2, 1, 1)
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="standardized_mean_differences/balance_report accept NaN and inf confounds and return a "
    "NaN SMD, which require_balanced then reports as 'matching did not balance ... |SMD| = nan', "
    "while match_negatives refuses the same values by name",
)
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_standardized_mean_differences_refuses_non_finite_confounds_by_name(bad):
    assert cc.standardized_mean_differences([[1.0], [3.0]], [[0.0], [2.0]]) == [0.7071067811865475]
    _refuses_naming(
        (ValueError,), ["pos"], cc.standardized_mean_differences, [[1.0], [bad]], [[0.0], [2.0]]
    )


# Fixed in #45: a NaN max_smd made evaluate_confound report "matching did not
# balance 'gc': |SMD| = 0.000 ... exceeds nan", blaming a balanced match.
def test_evaluate_confound_refuses_a_nan_max_smd_by_name():
    _assert_frame_scores_robust()
    df, probs = _frame()
    _refuses(
        ValueError,
        "max_smd is NaN; every comparison with NaN is False, so it would decide every result the same way without saying so",
        _evaluate,
        df,
        probs,
        max_smd=float("nan"),
    )
    # And on the report itself, by its own parameter name.
    _refuses(
        ValueError,
        "threshold is NaN; every comparison with NaN is False, so it would decide every result the same way without saying so",
        _balanced_report().require_balanced,
        float("nan"),
    )


# Fixed in #45: every comparison with NaN is False, so a NaN recovery_threshold
# turned a robust verdict into "partial" and max_ci_width=nan behaved as None.
@pytest.mark.parametrize(
    "case", ["verdict-threshold", "verdict-width", "ablation-width", "paired-width"]
)
def test_nan_thresholds_are_refused_by_name(case):
    y, p = _two_class()
    ci = cc.AurocCI(0.9, 0.85, 0.95)
    calls = {
        "verdict-threshold": (
            cc.verdict,
            (ci, 0.9),
            {"recovery_threshold": 0.7},
            cc.ROBUST,
            "recovery_threshold",
        ),
        "verdict-width": (
            cc.verdict,
            (ci, 0.9),
            {"max_ci_width": 0.01},
            cc.INCONCLUSIVE,
            "max_ci_width",
        ),
        "ablation-width": (
            cc.ablation_control,
            (y, p, p[::-1]),
            {"n": 20, "seed": 0, "max_ci_width": 0.5},
            cc.PARTIAL,
            "max_ci_width",
        ),
        "paired-width": (
            cc.paired_delta_auroc,
            (y, p, p[::-1]),
            {"n": 20, "seed": 0, "max_ci_width": 0.5},
            cc.HARMS,
            "max_ci_width",
        ),
    }
    fn, args, kwargs, expected, param = calls[case]
    out = fn(*args, **kwargs)
    assert (out if isinstance(out, str) else out.verdict) == expected
    _refuses(
        ValueError,
        f"{param} is NaN; every comparison with NaN is False, so it would decide every result the same way without saying so",
        fn,
        *args,
        **{**kwargs, param: float("nan")},
    )


# Fixed on master: reshape(-1, 1) interleaved a (20, 2) feature into 40 rows
# and scored it without a word, and reported a (40, 2) one as "feature=80".
@pytest.mark.parametrize("shape", [(20, 2), (40, 2)])
def test_incremental_validity_refuses_a_multi_column_feature_by_name(shape):
    y = np.r_[np.zeros(20), np.ones(20)]
    conf = (np.arange(40.0) % 7).reshape(-1, 1)
    feat = y + np.arange(40) % 3
    assert cc.incremental_validity(conf, conf, feat, feat, y, y, n=20).verdict == cc.ADDS
    two_col = feat.reshape(20, 2) if shape == (20, 2) else np.column_stack([feat, feat])
    _refuses(
        ValueError,
        f"feature_train must hold one value per row (a 1-D array, a single column or a single "
        f"row); got shape {shape}",
        cc.incremental_validity,
        conf,
        conf,
        two_col,
        two_col,
        y,
        y,
        n=20,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="incremental_validity does not check y_train against the training rows; scikit-learn's "
    "'Found input variables with inconsistent numbers of samples: [20, 19]' leaks without naming "
    "y_train",
)
def test_incremental_validity_refuses_a_short_y_train_by_name():
    data = list(_incremental_data())
    assert cc.incremental_validity(*data, n=20).verdict == cc.ADDS
    data[4] = data[4][:19]
    _refuses_naming((ValueError,), ["y_train"], cc.incremental_validity, *data, n=20)


# Fixed in #45: rows labelled neither 0 nor 1 were dropped without a word.
@pytest.mark.parametrize("bad_label, shown", [(2, "2.0"), (np.nan, "nan")])
def test_evaluate_confound_refuses_labels_outside_0_1(bad_label, shown):
    _assert_frame_scores_robust()
    df, probs = _frame()
    df["label"] = df["label"].astype(float)
    df.loc[14, "label"] = bad_label
    _refuses(
        ValueError,
        f"confound: 1 row(s) of 'label' are neither 0 nor 1 (e.g. [{shown}]). Such a row is "
        f"neither a positive nor a negative and would be left out of the match and the "
        f"evaluation; drop or relabel it first.",
        _evaluate,
        df,
        probs,
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="evaluate_confound takes a str `columns` as a sequence of characters: columns='gc' "
    "matches on columns 'g' and 'c' when the frame has them, and otherwise reports "
    "\"columns not in frame: ['g', 'c']\"",
)
def test_evaluate_confound_does_not_split_a_str_column_name_into_characters():
    _assert_frame_scores_robust()
    df, probs = _frame()
    df["g"] = np.arange(15.0)
    df["c"] = np.arange(15.0) % 4
    # Either a refusal that names the str, or a match on the column 'gc'; never 'g' and 'c'.
    try:
        res = _evaluate(df, probs, columns="gc", max_smd=None)
    except (TypeError, ValueError) as exc:
        assert "'gc'" in str(exc), str(exc)
    else:
        assert res.balance.columns == ["gc"], res.balance.columns


# Fixed in #48: a NaN probability leaked scikit-learn's bare 'Input contains NaN.',
# naming neither prob_map nor the id, though a missing id is named.
def test_evaluate_confound_names_the_id_whose_probability_is_nan():
    _assert_frame_scores_robust()
    df, probs = _frame()
    probs["p3"] = float("nan")
    _refuses_naming((ValueError,), ["p3"], _evaluate, df, probs)


def test_no_package_module_emits_a_warning_on_the_valid_paths_above():
    # "Logged and ignored" check: the package has no logging or warnings calls,
    # so a valid run must be silent; a warning here would be a swallowed error.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _assert_frame_scores_robust()
        cc.match_negatives(_GOOD_POS, _GOOD_IDS, _GOOD_NEG, method="propensity")
        cc.grouped_delta_ci(_REAL, _KO, _GROUPS, n=50, seed=0)
        cc.sample_control_span(30, 10, [(0, 10)], np.random.default_rng(0))

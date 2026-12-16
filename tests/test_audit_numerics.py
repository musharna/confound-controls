"""Numerics audit: float range, rounding, overflow, division by zero, NaN.

Test-only. Every source module has open PRs against it, so nothing here edits
the package: each defect found is pinned by a test marked
`xfail(strict=True, raises=...)` that fails today FOR THE STATED REASON (the
`raises=` type is the failure that reproduces the bug; any other failure, or a
pass, turns the run red). Each test also carries a positive control that runs
BEFORE the failing assertion, so the control is exercised on every run.

Most of the defects are one class, already named in LESSONS.md (12-10, 12-14):
a quantity computed from the caller's raw units leaves the float range before
the inputs do. #33 fixed it in `match_negatives` and `propensity_logit` by
standardising in power-of-two units (`matching._spread`); the other copies are
below. Power-of-two rescaling (`np.ldexp`) is exact, so "the same data in other
units" must give the same bits wherever the answer is scale-free.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import confound_controls as cc
from confound_controls import (
    GroupedDelta,
    assert_ablation_changed_input,
    balance_report,
    dinucleotide_shuffle,
    evaluate_confound,
    grouped_delta_ci,
    incremental_validity,
    match_negatives,
    propensity_logit,
    standardized_mean_differences,
)

# Two groups whose SMD is exactly 1/sqrt(2) in any units: means 2 and 1, both
# sample variances 2 (ddof=1), pooled SD sqrt(2).
_POS = np.array([[1.0], [3.0]])
_NEG = np.array([[0.0], [2.0]])
_SMD = 0.7071067811865475  # float64 nearest to 1/sqrt(2)


def _scaled(x, k):
    """`x` in units 2**k smaller: exact, so every scale-free answer is unchanged."""
    return np.ldexp(np.asarray(x, dtype=float), k)


# --- balance.py: SMD and variance ratio square raw deviations ----------------


def test_smd_and_variance_ratio_are_bit_identical_in_power_of_two_units_while_squares_fit():
    # Guard for the scale-invariance the xfails below expect: inside the range
    # where the squared deviations stay normal floats, rescaling changes nothing.
    assert standardized_mean_differences(_POS, _NEG) == [_SMD]
    for k in (-500, -100, 100, 500):
        pos, neg = _scaled(_POS, k), _scaled(_NEG, k)
        assert standardized_mean_differences(pos, neg) == [_SMD]
        report = balance_report(pos, neg, pos, neg)
        assert report.smd_after == [_SMD]
        assert report.variance_ratio_after == [1.0]
        assert report.balanced() is False


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="balance._variance squares raw deviations: SMD is inf below ~1e-162 and 0.0 above ~1e154",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("k", [-600, 600], ids=["tiny-units", "huge-units"])
def test_smd_does_not_depend_on_the_units_the_confound_is_in(k):
    # Positive control: 2**500 (in range) gives the unit-scale answer.
    assert standardized_mean_differences(_scaled(_POS, 500), _scaled(_NEG, 500)) == [_SMD]
    # The bug: col.var(ddof=1) squares deviations of ~2**k. At 2**-600 the
    # squares underflow to 0, sd == 0 and the SMD is +inf; at 2**600 they
    # overflow, sd == inf and the SMD is 0.0 -- "perfectly balanced".
    assert standardized_mean_differences(_scaled(_POS, k), _scaled(_NEG, k)) == [_SMD]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="balance_report calls confounded groups balanced when the confound is in units above ~1e154",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_balance_report_does_not_call_huge_unit_confounded_groups_balanced():
    unit = balance_report(_POS, _NEG, _POS, _NEG)
    assert (unit.max_abs_smd_after, unit.balanced()) == (_SMD, False)  # positive control
    with pytest.raises(ValueError, match=r"\|SMD\| = 0\.707 after matching"):
        unit.require_balanced()
    pos, neg = _scaled(_POS, 600), _scaled(_NEG, 600)
    huge = balance_report(pos, neg, pos, neg)
    # Today: max |SMD| 0.0, balanced() True, require_balanced() passes.
    assert (huge.max_abs_smd_after, huge.balanced()) == (_SMD, False)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="balance_report's variance ratio is nan (inf/inf or 0/0) when deviations square out of range",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("k", [-600, 600], ids=["tiny-units", "huge-units"])
def test_variance_ratio_does_not_depend_on_units(k):
    wide_pos = np.array([[0.0], [4.0]])  # sample variance 8; _NEG's is 2
    unit = balance_report(wide_pos, _NEG, wide_pos, _NEG)
    assert unit.variance_ratio_after == [4.0]  # positive control
    assert balance_report(
        _scaled(wide_pos, 500), _scaled(_NEG, 500), _scaled(wide_pos, 500), _scaled(_NEG, 500)
    ).variance_ratio_after == [4.0]
    pos, neg = _scaled(wide_pos, k), _scaled(_NEG, k)
    assert balance_report(pos, neg, pos, neg).variance_ratio_after == [4.0]


def _confounded_frame(scale_exp=0, n_pos=300, n_neg=900, seed=0):
    # tests/test_balance.py's confounded_frame: the classifier IS the confound.
    rng = np.random.default_rng(seed)
    gc = np.r_[rng.normal(2.0, 1, n_pos), rng.normal(0, 1, n_neg)]
    df = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n_pos + n_neg)],
            "label": [1] * n_pos + [0] * n_neg,
            "gc": np.ldexp(gc, scale_exp),
        }
    )
    prob = dict(zip(df.id, 1 / (1 + np.exp(-gc))))
    return df, prob


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="evaluate_confound's balance gate passes a still-confounded match when the confound is in units above ~1e154",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_evaluate_confound_balance_gate_does_not_depend_on_units():
    # Positive control: in its own units the greedy match is refused as still
    # confounded -- the 0.3.2 "confound-robust for a classifier that is nothing
    # but the confound" failure the gate exists for.
    df, prob = _confounded_frame(0)
    with pytest.raises(ValueError, match=r"gc: matching did not balance 'gc'"):
        evaluate_confound(df, prob, ["gc"], 0.9, name="gc", bootstrap_n=50)
    # The same data in 2**600 units: the nearest-neighbour match is scale-free
    # (_spread), so the pairs are identical, but the balance check reads every
    # SMD as 0.0 and the gate lets the confounded match through.
    df_huge, prob_huge = _confounded_frame(600)
    with pytest.raises(ValueError, match=r"gc: matching did not balance 'gc'"):
        evaluate_confound(df_huge, prob_huge, ["gc"], 0.9, name="gc", bootstrap_n=50)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="standardized_mean_differences: column mean overflows to inf for finite values near 2**1023, SMD is nan",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_smd_of_finite_values_near_the_top_of_the_float_range_is_finite():
    top = 2.0**1022
    # Positive control: both groups are finite and the answer is exact at 2**1000.
    pos, neg = np.array([[2.0], [3.0]]), np.array([[2.0], [2.5]])
    assert standardized_mean_differences(_scaled(pos, 1000), _scaled(neg, 1000)) == [
        standardized_mean_differences(pos, neg)[0]
    ]
    assert np.isfinite(pos * top).all() and np.isfinite(neg * top).all()
    # 2*2**1022 + 3*2**1022 = 5*2**1022 > float max: the mean is inf and the
    # difference of two inf means is nan.
    assert standardized_mean_differences(pos * top, neg * top) == standardized_mean_differences(
        pos, neg
    )


# --- matching.py: _spread's mean overflows; the separation cutoff -----------

_PPOS = np.array([[1.0], [2.0], [3.0], [4.0]])
_PNEG = np.array([[0.0], [1.0], [2.0], [3.0], [0.5], [1.5], [2.5], [3.5]])


def test_propensity_logit_is_bit_identical_in_power_of_two_units_while_the_sum_fits():
    pos_logit, neg_logit = propensity_logit(_PPOS, _PNEG)
    for k in (-1000, 1000, 1019):
        got_pos, got_neg = propensity_logit(_scaled(_PPOS, k), _scaled(_PNEG, k))
        assert np.array_equal(got_pos, pos_logit) and np.array_equal(got_neg, neg_logit)
    # Not intercept-only: the confound carries signal.
    assert len(set(pos_logit.tolist())) == 4


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="matching._spread: x.mean(0) overflows for finite confounds near 2**1023; propensity_logit silently drops the column",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_propensity_logit_does_not_drop_a_finite_confound_whose_sum_overflows():
    pos_logit, neg_logit = propensity_logit(_PPOS, _PNEG)  # positive control
    assert len(set(pos_logit.tolist())) == 4
    pos, neg = _scaled(_PPOS, 1021), _scaled(_PNEG, 1021)
    assert np.isfinite(pos).all() and np.isfinite(neg).all()  # largest is 2**1023
    # Today: every logit is log(4/8) = -0.693, an intercept-only model, and
    # match_negatives(method="propensity") then pairs at distance 0.0.
    got_pos, got_neg = propensity_logit(pos, neg)
    assert np.array_equal(got_pos, pos_logit) and np.array_equal(got_neg, neg_logit)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="matching._spread: mean overflows for finite confounds near 2**1023; nearest leaks scipy's 'data must be finite'",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_nearest_match_of_finite_confounds_whose_sum_overflows():
    pos, neg = np.array([[1.0], [2.0]]), np.array([[1.1], [5.0], [2.1], [9.0]])
    unit = match_negatives(pos, list("abcd"), neg)
    assert unit.matched_ids == ["a", "c"]  # positive control
    assert match_negatives(_scaled(pos, 1000), list("abcd"), _scaled(neg, 1000)) == unit
    big_pos, big_neg = _scaled(pos, 1020), _scaled(neg, 1020)
    assert np.isfinite(big_neg).all()  # 9 * 2**1020 < float max
    assert match_negatives(big_pos, list("abcd"), big_neg) == unit


# Heavy overlap: 41 positives and 41 negatives on grids that share [-1.5, 2].
_OVERLAP_NEG = np.linspace(-2, 2, 41).reshape(-1, 1)
_OVERLAP_POS = np.linspace(-1.5, 2.5, 41).reshape(-1, 1)


def _unpenalised_logit(pos, neg):
    x = np.vstack([pos, neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    model = LogisticRegression(penalty=None, tol=1e-14, max_iter=100_000).fit(x, y)
    logit = model.decision_function(x)
    return logit[: len(pos)], logit[len(pos) :]


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="propensity_logit refuses an overlapping fit as 'separation' once one sample's logit exceeds _LOGIT_LIMIT=30",
)
def test_one_outlying_positive_is_not_called_separation():
    # Positive control: an outlier at 80 gives a fitted logit of ~28, and
    # the Newton fit agrees with scikit-learn's unpenalised one.
    pos = np.vstack([_OVERLAP_POS, [[80.0]]])
    got, want = propensity_logit(pos, _OVERLAP_NEG), _unpenalised_logit(pos, _OVERLAP_NEG)
    assert 25 < got[0].max() < 30
    np.testing.assert_allclose(got[0], want[0], atol=1e-6)
    np.testing.assert_allclose(got[1], want[1], atol=1e-6)
    # The same classes, the outlier at 120. The classes still overlap, so the
    # MLE exists (scikit-learn finds it, slope unchanged), but one fitted
    # logit is ~42 > 30 and the fit is refused as "the confounds separate
    # positives from negatives (almost) perfectly".
    pos = np.vstack([_OVERLAP_POS, [[120.0]]])
    want = _unpenalised_logit(pos, _OVERLAP_NEG)
    assert 40 < want[0].max()
    got = propensity_logit(pos, _OVERLAP_NEG)
    np.testing.assert_allclose(got[0], want[0], atol=1e-6)


# --- incremental.py: StandardScaler squares raw deviations -----------------


def _incremental_data():
    rng = np.random.RandomState(0)
    n = 200
    y = np.r_[np.ones(n // 2), np.zeros(n // 2)]
    conf_train, conf_test = rng.normal(size=(n, 1)), rng.normal(size=(n, 1))
    feat_train, feat_test = y + rng.normal(0, 0.5, n), y + rng.normal(0, 0.5, n)
    return conf_train, conf_test, feat_train, feat_test, y


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="incremental_validity: StandardScaler squares the feature's raw deviations; a predictive feature in tiny/huge units reads as no-added-signal",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("k", [-560, 520], ids=["tiny-units", "huge-units"])
def test_incremental_validity_does_not_depend_on_the_features_units(k):
    conf_train, conf_test, feat_train, feat_test, y = _incremental_data()
    unit = incremental_validity(conf_train, conf_test, feat_train, feat_test, y, y, n=200)
    # Positive control: the feature adds signal, and in 2**+-500 units the
    # result is the same to the last bit.
    assert unit.verdict == cc.ADDS and unit.auroc_augmented > 0.9
    for ok in (-500, 500):
        assert (
            incremental_validity(
                conf_train, conf_test, _scaled(feat_train, ok), _scaled(feat_test, ok), y, y, n=200
            )
            == unit
        )
    # Today: the scaler's variance underflows to 0 (left unscaled) or
    # overflows to inf (feature zeroed), and the verdict is no-added-signal.
    got = incremental_validity(
        conf_train, conf_test, _scaled(feat_train, k), _scaled(feat_test, k), y, y, n=200
    )
    assert got == unit


# --- ablation.py: allclose's absolute tolerance is in the caller's units ----


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason="assert_ablation_changed_input: np.allclose's atol=1e-8 refuses a real permutation of values below ~1e-8",
)
def test_a_permutation_is_a_change_at_any_scale():
    real = np.array([1.0, 2.0, 3.0])
    # Positive controls: in unit scale the permutation passes, and float noise
    # far inside the relative tolerance is still refused as no change.
    assert assert_ablation_changed_input(real, real[[2, 0, 1]]) is None
    with pytest.raises(ValueError, match="did nothing"):
        assert_ablation_changed_input(real, real * (1 + 1e-12))
    with pytest.raises(ValueError, match="did nothing"):
        assert_ablation_changed_input(real * 1e-9, real * 1e-9 * (1 + 1e-12))
    # The same permutation of the same values in units 1e9 smaller: every
    # element moved by >= 1e-9 absolute (33%-200% relative), and the guard
    # says "the ablated input is identical to the real input".
    small = real * 1e-9
    try:
        assert_ablation_changed_input(small, small[[2, 0, 1]])
    except ValueError as exc:
        pytest.fail(f"a permutation of 1e-9-scale values was refused: {exc}")


# --- sequence.py: grouped_delta_ci ----------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="grouped_delta_ci: d.mean() overflows for finite deltas near float max and the result is refused as non-finite",
)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_grouped_delta_of_finite_scores_near_float_max_is_finite():
    groups = np.arange(10)
    # Positive control: an all-equal delta's interval is that delta, exactly.
    assert grouped_delta_ci(np.full(10, 2.0**1000), np.zeros(10), groups, n=50) == GroupedDelta(
        2.0**1000, 2.0**1000, 2.0**1000, 10
    )
    # Every score and every delta is the finite 1e308; summing ten of them to
    # take the mean overflows, and GroupedDelta refuses (inf, nan, nan).
    assert grouped_delta_ci(np.full(10, 1e308), np.zeros(10), groups, n=50) == GroupedDelta(
        1e308, 1e308, 1e308, 10
    )


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="grouped_delta_ci: a NaN group label leaks KeyError (nan != nan in the index_of lookup)",
)
def test_a_nan_group_label_is_refused_or_resampled_not_a_key_error():
    real, ko = np.array([1.0, 1, 1, 1, 1, 3, 3]), np.zeros(7)
    # Positive control: the same rows with the missing label spelled 5.0.
    ok = grouped_delta_ci(real, ko, np.array([0, 1, 2, 3, 4, 5, 5.0]), n=200)
    assert (ok.n_groups, ok.mean) == (6, 11 / 7)
    # A float group column with a missing value (pandas' NaN). np.unique
    # collapses the NaNs into one group, but `groups == nan` matches no row and
    # the dict lookup of a resampled nan misses: Python's KeyError leaks.
    try:
        grouped_delta_ci(real, ko, np.array([0, 1, 2, 3, 4, np.nan, np.nan]), n=200)
    except ValueError as exc:  # a refusal by this package, naming the argument, is fine
        assert "group" in str(exc)


# --- sequence.py: dinucleotide_shuffle's float seed arithmetic --------------

# The last base occurs once, so each attempt succeeds only when that base's one
# in-edge is drawn as its predecessor's last edge: many seeds need a retry.
_RETRY_SEQ = "AGACACCCGCAACACCGAGCCGAGACAAAGGACGACGAGACCGACAGACCACGGAAGGCAT"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="dinucleotide_shuffle: retries reseed with base + 7919*k, which rounds back to base for float seeds above ~2**72",
)
def test_retries_of_a_large_float_seed_draw_fresh_states():
    # Positive control: integer seeds retry with fresh states and most of
    # them reach a changed shuffle within 50 attempts.
    int_results = [dinucleotide_shuffle(_RETRY_SEQ, s) for s in range(12)]
    assert sum(r.changed for r in int_results) >= 6
    assert all(r.changed or r.attempts == 50 for r in int_results)
    # A float seed of 1e25 has a spacing of 2**31 between neighbours, so
    # 1e25 + 7919*k == 1e25 for every retry: all 50 attempts replay attempt 1.
    assert 1e25 + 7919 * 50 == 1e25
    float_results = [dinucleotide_shuffle(_RETRY_SEQ, 1e25 * (1 + j * 2**-30)) for j in range(12)]
    assert sum(r.changed for r in float_results) >= 1


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="dinucleotide_shuffle: a NaN seed hashes by object identity (Python 3.10+), so the same seed value gives different shuffles",
)
def test_a_nan_seed_is_reproducible_or_refused():
    seq = "CCGTAATGCCTTTCCCTAACAGAGTTTTTCGAACTCGTGTTGTCGAGCGACGGAATTAGATCAG"
    # Positive control: equal float seeds held in distinct objects agree, and
    # distinct seeds give distinct shuffles of this sequence.
    floats = [float("1.5") for _ in range(20)]
    assert len({dinucleotide_shuffle(seq, f).sequence for f in floats}) == 1
    assert len({dinucleotide_shuffle(seq, s).sequence for s in range(20)}) > 1
    # Twenty NaNs, all alive at once so their ids (and so their hashes, which
    # is what random.Random seeds a float from) differ. Every one is the seed
    # float("nan"); they give several different shuffles (5-6 here, varying
    # with memory layout), and so does the same call in another process.
    nans = [float("nan") for _ in range(20)]
    try:
        outs = {dinucleotide_shuffle(seq, s).sequence for s in nans}
    except (TypeError, ValueError) as exc:  # a refusal naming the seed is a fix too
        assert "seed" in str(exc)
        return
    assert len(outs) == 1

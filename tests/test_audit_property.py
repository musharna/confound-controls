"""Cross-module properties: round trips, symmetries and conservation laws.

Each test here states a relation between two or more modules of the package
that must hold for every input in its table, and checks it with exact values
wherever the relation is exact:

- metrics / incremental / ablation draw their bootstrap resamples the same
  way, so on the same (y, n, seed) their intervals are the same numbers, and
  they refuse the same too-small runs at the same boundary;
- swapping the two score vectors negates the paired delta in both incremental
  and ablation;
- evaluate_confound is exactly the composition of match_negatives,
  balance_report, bootstrap_auroc, recovery and verdict, and conserves the
  number of positives across all of them;
- matching is invariant to the order of its inputs where its docstring says
  it is (propensity order; negative order), and to the units of a confound,
  so the balance check on the matched set must be too;
- a dinucleotide knockout conserves every dinucleotide count of the whole
  sequence, so a composition-only score is unchanged to the bit and
  confirm_knockout cannot confirm it, while assert_ablation_changed_input
  still sees the input change.

Table-driven rather than Hypothesis: Hypothesis is not a locked dependency
(see test_properties.py), and these tables run everywhere the suite runs.

Bugs found are kept as strict xfails, each naming the line it reproduces.
"""

from __future__ import annotations

import random
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from confound_controls import (
    ADDS,
    CONFIRMED,
    HARMS,
    NO_EFFECT,
    NOT_CONFIRMED,
    ROBUST,
    STRUCTURE_INDEPENDENT,
    AurocCI,
    ablation_control,
    assert_ablation_changed_input,
    balance_report,
    bootstrap_auroc,
    confirm_knockout,
    dinucleotide_counts,
    dinucleotide_shuffle,
    evaluate_confound,
    grouped_delta_ci,
    incremental_validity,
    knockout_span,
    match_negatives,
    paired_delta_auroc,
    propensity_logit,
    recovery,
    sample_control_span,
    standardized_mean_differences,
    verdict,
)
from confound_controls.battery import ConfoundResult

_ComplexWarning = getattr(np, "exceptions", np).ComplexWarning

# --- shared fixtures, all deterministic ------------------------------------


def _replayed_two_class_draws(y, n: int, seed: int) -> list:
    """The resamples that hold both classes, replayed independently.

    The three bootstraps each draw `rng.choice(idx, len(idx))` from a
    RandomState(seed) and skip single-class draws. This is that scheme written
    once more, outside the package, so each implementation is checked against
    something it does not share code with.
    """
    rng = np.random.RandomState(seed)
    idx = np.arange(len(y))
    y = np.asarray(y)
    draws = (rng.choice(idx, len(idx), replace=True) for _ in range(n))
    return [b for b in draws if len(np.unique(y[b])) >= 2]


def _replayed_two_class_count(y, n: int, seed: int) -> int:
    return len(_replayed_two_class_draws(y, n, seed))


def _scores(n_neg: int, n_pos: int, lift_a: float, lift_b: float, seed: int):
    rs = np.random.RandomState(seed)
    y = np.r_[np.zeros(n_neg, int), np.ones(n_pos, int)]
    a = rs.rand(len(y)) + lift_a * y
    b = rs.rand(len(y)) + lift_b * y
    return y, a, b


# (y, scores_a, scores_b, n, seed). Rows with few positives make the bootstrap
# skip single-class resamples, so the skip rule is exercised, not just the
# happy path.
_SCORE_TABLE = {
    "balanced-a-strong": (*_scores(20, 20, 0.6, 0.0, seed=0), 200, 3),
    "balanced-b-strong": (*_scores(20, 20, 0.0, 0.6, seed=1), 200, 11),
    "equal-strength": (*_scores(25, 15, 0.3, 0.3, seed=2), 150, 0),
    # b moves one negative above every positive and is otherwise a: every
    # resample that leaves that row out ties the two AUROCs exactly.
    "differ-in-one-row": (
        np.array([0, 0, 1, 1, 0, 1, 0, 1]),
        np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.4, 0.6]),
        np.array([0.1, 0.2, 0.8, 0.9, 0.95, 0.7, 0.4, 0.6]),
        60,
        2,
    ),
    "one-positive-in-eight": (
        np.array([0, 0, 0, 0, 0, 0, 0, 1]),
        np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.9]),
        np.array([0.9, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.1]),
        40,
        0,
    ),
}


# --- 1. the three bootstraps draw the same resamples ------------------------


@pytest.mark.parametrize("case", list(_SCORE_TABLE))
def test_ablation_interval_is_bootstrap_auroc_and_paired_delta_on_the_same_draws(case):
    y, a, b, n, seed = _SCORE_TABLE[case]
    abl = ablation_control(y, a, b, n=n, seed=seed)
    ci_b = bootstrap_auroc(y, b, n=n, seed=seed)
    ci_a = bootstrap_auroc(y, a, n=n, seed=seed)
    # incremental's delta is augmented - base; ablation's is real - ablated.
    pd_ = paired_delta_auroc(y, b, a, n=n, seed=seed)

    expected_used = _replayed_two_class_count(y, n, seed)
    assert abl.n_resamples_used == pd_.n_resamples_used == expected_used
    # Exact: the same draws, the same roc_auc_score calls, the same percentiles.
    assert (abl.ablated_lo, abl.ablated_hi) == (ci_b.lo, ci_b.hi)
    assert (abl.delta_lo, abl.delta_hi) == (pd_.lo, pd_.hi)
    assert (abl.auroc_real, abl.auroc_ablated) == (ci_a.point, ci_b.point)
    assert (pd_.auroc_augmented, pd_.auroc_base) == (ci_a.point, ci_b.point)
    assert abl.delta == pd_.delta == ci_a.point - ci_b.point

    # Positive control: the equalities are not vacuous -- another seed draws
    # other resamples, and every interval moves with it.
    other = ablation_control(y, a, b, n=n, seed=seed + 1)
    assert (other.ablated_lo, other.ablated_hi, other.delta_lo, other.delta_hi) != (
        abl.ablated_lo,
        abl.ablated_hi,
        abl.delta_lo,
        abl.delta_hi,
    )
    assert other.auroc_real == abl.auroc_real  # the point estimates do not resample


def test_the_score_table_skips_resamples_and_ties_deltas():
    # Guards the table above: without a row that skips, the skip rule's
    # agreement across modules would be untested; without a row whose deltas
    # tie at 0, the both-ways count in the swap test below would be.
    y, _, _, n, seed = _SCORE_TABLE["one-positive-in-eight"]
    assert n / 2 <= _replayed_two_class_count(y, n, seed) < n
    y, a, b, n, seed = _SCORE_TABLE["differ-in-one-row"]
    draws = _replayed_two_class_draws(y, n, seed)
    ties = sum(roc_auc_score(y[i], a[i]) == roc_auc_score(y[i], b[i]) for i in draws)
    assert 0 < ties < len(draws)


# (n, seed) on y = [0, 1]: exactly half the resamples hold both classes is
# accepted; one fewer than half is refused. Counts replayed in the test.
_BOUNDARY = [
    pytest.param(2, 5, True, id="1-of-2-accepted"),
    pytest.param(4, 0, True, id="2-of-4-accepted"),
    pytest.param(3, 4, False, id="1-of-3-refused"),
]


@pytest.mark.parametrize("n, seed, accepted", _BOUNDARY)
def test_the_three_bootstraps_refuse_the_same_runs_at_the_same_boundary(n, seed, accepted):
    y = np.array([0, 1])
    p, q = np.array([0.2, 0.8]), np.array([0.7, 0.3])
    used = _replayed_two_class_count(y, n, seed)
    assert (2 * used >= n) is accepted  # the table row is what it says it is

    calls = {
        "bootstrap_auroc": lambda: bootstrap_auroc(y, p, n=n, seed=seed),
        "paired_delta_auroc": lambda: paired_delta_auroc(y, q, p, n=n, seed=seed),
        "ablation_control": lambda: ablation_control(y, p, q, n=n, seed=seed),
    }
    for name, call in calls.items():
        if accepted:
            out = call()
            # Every two-class resample of [0, 1] is one copy of each row, so
            # each AUROC is exactly what it is on the full data.
            if name == "bootstrap_auroc":
                assert out == AurocCI(1.0, 1.0, 1.0)
            else:
                assert out.n_resamples_used == used
                paired = name == "paired_delta_auroc"
                lo, hi = (out.lo, out.hi) if paired else (out.delta_lo, out.delta_hi)
                assert (lo, hi) == (1.0, 1.0)  # AUROC 1 for p, 0 for q
        else:
            with pytest.raises(ValueError, match=rf"^only {used} of {n} "):
                call()


# --- 2. swapping the two scores negates the paired delta ---------------------


@pytest.mark.parametrize("case", list(_SCORE_TABLE))
def test_swapping_scores_negates_the_delta_in_incremental_and_ablation(case):
    y, a, b, n, seed = _SCORE_TABLE[case]
    fwd = paired_delta_auroc(y, b, a, n=n, seed=seed)  # a over b
    rev = paired_delta_auroc(y, a, b, n=n, seed=seed)  # b over a
    abl_rev = ablation_control(y, b, a, n=n, seed=seed)  # b real, a ablated

    assert rev.delta == -fwd.delta
    assert (rev.auroc_base, rev.auroc_augmented) == (fwd.auroc_augmented, fwd.auroc_base)
    # Percentiles of the negated sample are the negated mirrored percentiles,
    # up to interpolation rounding.
    assert rev.lo == pytest.approx(-fwd.hi, abs=1e-12)
    assert rev.hi == pytest.approx(-fwd.lo, abs=1e-12)
    # Ablation's delta is real - ablated: the same numbers as the reversed
    # incremental delta, exactly.
    assert (abl_rev.delta_lo, abl_rev.delta_hi, abl_rev.delta) == (rev.lo, rev.hi, rev.delta)
    # Conservation: every replicate is counted <= 0 one way or the other, and a
    # replicate at exactly 0 is counted both ways.
    draws = _replayed_two_class_draws(y, n, seed)
    at_zero = sum(roc_auc_score(y[i], a[i]) == roc_auc_score(y[i], b[i]) for i in draws)
    assert fwd.p_delta_le_0 + rev.p_delta_le_0 == pytest.approx(1.0 + at_zero / len(draws))
    # The verdicts mirror: a reliable gain one way is a reliable harm the other.
    mirror = {ADDS: HARMS, HARMS: ADDS, NO_EFFECT: NO_EFFECT}
    assert rev.verdict == mirror[fwd.verdict]


def test_the_score_table_reaches_every_paired_verdict():
    # Positive control for the mirror above: it is checked on ADDS, HARMS and
    # NO_EFFECT, not on one verdict three times.
    seen = set()
    for y, a, b, n, seed in _SCORE_TABLE.values():
        seen.add(paired_delta_auroc(y, b, a, n=n, seed=seed).verdict)
        seen.add(paired_delta_auroc(y, a, b, n=n, seed=seed).verdict)
    assert seen == {ADDS, HARMS, NO_EFFECT}


def test_identical_scores_give_a_zero_delta_and_identical_input_is_refused():
    # Identical scores are a finding (the model ignores the ablated structure);
    # identical inputs are a broken pipeline. ablation_control reports the
    # first, assert_ablation_changed_input refuses the second.
    y, a, _, n, seed = _SCORE_TABLE["balanced-a-strong"]
    abl = ablation_control(y, a, a.copy(), n=n, seed=seed)
    pd_ = paired_delta_auroc(y, a, a.copy(), n=n, seed=seed)
    assert (abl.delta, abl.delta_lo, abl.delta_hi) == (0.0, 0.0, 0.0)
    assert (pd_.delta, pd_.lo, pd_.hi, pd_.p_delta_le_0) == (0.0, 0.0, 0.0, 1.0)
    assert abl.verdict == STRUCTURE_INDEPENDENT and pd_.verdict == NO_EFFECT
    features = np.arange(12.0).reshape(4, 3)
    with pytest.raises(ValueError, match="^ablation: the ablated input is identical"):
        assert_ablation_changed_input(features, features.copy())
    # Positive control: one changed cell is an ablation.
    changed = features.copy()
    changed[2, 1] += 0.5
    assert assert_ablation_changed_input(features, changed) is None


# --- 3. evaluate_confound is the composition of its parts --------------------


def _confound_frame(seed: int, n_pos: int = 30, n_neg: int = 90, shift: float = 0.05):
    rs = np.random.RandomState(seed)
    gc = np.r_[rs.normal(0.5 + shift, 0.1, n_pos), rs.normal(0.5, 0.1, n_neg)]
    length = np.r_[rs.normal(1000, 200, n_pos), rs.normal(1000, 200, n_neg)]
    label = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    ids = [f"g{i:03d}" for i in range(n_pos + n_neg)]
    df = pd.DataFrame({"id": ids, "label": label, "gc": gc, "length": length})
    prob = dict(zip(ids, rs.rand(n_pos + n_neg) * 0.6 + 0.3 * label))
    return df, prob


def _by_hand(df, prob, columns, anchor, *, method, caliper, seed, n):
    """evaluate_confound rebuilt from the public parts it documents."""
    pos, neg = df[df.label == 1], df[df.label == 0]
    m = match_negatives(
        pos[columns].to_numpy(),
        neg.id.tolist(),
        neg[columns].to_numpy(),
        method=method,
        caliper=caliper,
    )
    mpos = pos.iloc[m.matched_positions]
    mneg = neg.set_index("id", drop=False).loc[m.matched_ids]
    bal = balance_report(
        pos[columns].to_numpy(),
        neg[columns].to_numpy(),
        mpos[columns].to_numpy(),
        mneg[columns].to_numpy(),
        columns=columns,
    )
    keep = set(mpos.id) | set(m.matched_ids)
    sub = df[df.id.isin(keep)]
    ci = bootstrap_auroc(sub.label.to_numpy(), sub.id.map(prob).to_numpy(), n=n, seed=seed)
    return m, ConfoundResult(
        name="confound",
        ci=ci,
        recovery=recovery(ci.point, anchor),
        verdict=verdict(ci, anchor),
        n_positives=len(m.matched_ids),
        n_matched_negatives=len(m.matched_ids),
        match_complete=m.complete,
        match_selective=m.selective,
        unmatched_positions=list(m.unmatched_positions),
        balance=bal,
    )


_COMPOSITION = [
    pytest.param("nearest", None, ["gc"], id="nearest-gc"),
    pytest.param("nearest", None, ["gc", "length"], id="nearest-gc+length"),
    pytest.param("propensity", None, ["gc", "length"], id="propensity"),
    pytest.param("nearest", 0.05, ["gc"], id="nearest-caliper"),
    pytest.param("propensity", 0.01, ["gc", "length"], id="propensity-caliper"),
]


@pytest.mark.parametrize("method, caliper, columns", _COMPOSITION)
def test_evaluate_confound_is_exactly_its_documented_composition(method, caliper, columns):
    df, prob = _confound_frame(seed=8, shift=0.15)
    kw = {"method": method, "caliper": caliper, "seed": 5}
    got = evaluate_confound(df, prob, columns, 0.85, max_smd=None, bootstrap_n=120, **kw)
    m, want = _by_hand(df, prob, columns, 0.85, n=120, **kw)
    assert got == want
    # Conservation of positives across every module the result passed through.
    n_pos = int((df.label == 1).sum())
    assert got.n_positives + len(got.unmatched_positions) == n_pos
    assert got.n_positives == got.n_matched_negatives == m.n_matched
    assert got.balance.n_positives_after == got.balance.n_negatives_after == m.n_matched
    assert got.match_complete is (caliper is None)  # every caliper row drops someone
    # The caliper the match reports is one no matched pair exceeds.
    if caliper is not None:
        assert m.caliper > 0 and max(m.distances) <= m.caliper
        # ...and it binds: some unmatched positive's nearest negative lies
        # outside it, so a looser caliper would have admitted more pairs.
        looser = match_negatives(
            df[df.label == 1][columns].to_numpy(),
            df[df.label == 0].id.tolist(),
            df[df.label == 0][columns].to_numpy(),
            method=method,
            caliper=2 * caliper,
        )
        assert looser.n_matched > m.n_matched
        assert max(looser.distances) > m.caliper
    # Positive control: the composition is sensitive to the seed it threads.
    moved = evaluate_confound(
        df, prob, columns, 0.85, max_smd=None, bootstrap_n=120, **{**kw, "seed": 6}
    )
    assert moved.ci.point == got.ci.point and (moved.ci.lo, moved.ci.hi) != (got.ci.lo, got.ci.hi)


# --- 4. exact twins balance to exactly zero, through every module ------------


@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_exact_twins_match_at_distance_zero_and_balance_to_zero(method):
    # Each positive has one negative with identical confounds; the rest of the
    # pool sits elsewhere. Every module downstream must see the twins as twins.
    # Two continuous confounds and one 0/1 confound (a CpG-island flag).
    pos_rows = [[0.31, 900.0, 1], [0.44, 1100.0, 0], [0.52, 1000.0, 1], [0.67, 1300.0, 1]]
    # The rest of the pool sits low on every confound, so before matching the
    # groups differ by ~0.8 SD on each continuous one.
    other = [
        [0.20, 700.0, 0],
        [0.25, 800.0, 0],
        [0.30, 750.0, 0],
        [0.22, 950.0, 1],
        [0.28, 850.0, 0],
    ]
    rows = pos_rows + pos_rows[::-1] + other
    cols = ["gc", "length", "island"]
    df = pd.DataFrame(rows, columns=cols)
    df["label"] = [1] * 4 + [0] * 9
    df["id"] = [f"s{i}" for i in range(13)]
    prob = dict(zip(df.id, np.r_[[0.9, 0.8, 0.7, 0.6], np.linspace(0.1, 0.5, 9)]))

    conf = df[cols]
    m = match_negatives(conf.iloc[:4], df.id[4:], conf.iloc[4:], method=method)
    assert m.matched_ids == ["s7", "s6", "s5", "s4"]  # the twins, in reversed order
    assert m.distances == [0.0, 0.0, 0.0, 0.0]

    r = evaluate_confound(df, prob, cols, 0.9, method=method, bootstrap_n=50)
    assert r.balance.smd_after == [0.0, 0.0, 0.0]
    ratios = r.balance.variance_ratio_after
    assert ratios[:2] == [1.0, 1.0] and np.isnan(ratios[2])  # nan for a 0/1 column
    assert (r.n_positives, r.n_matched_negatives) == (4, 4)
    assert r.ci.point == 1.0 and r.verdict == ROBUST
    # Positive control: the unmatched groups were not balanced to begin with.
    # The 0/1 column's SD is p(1-p) in each group, by hand: positives 3 of 4,
    # negatives 4 of 9 (the twins' 3 and one other).
    p_pos, p_neg = 3 / 4, 4 / 9
    island = (p_pos - p_neg) / np.sqrt((p_pos * (1 - p_pos) + p_neg * (1 - p_neg)) / 2)
    assert r.balance.smd_before == pytest.approx(
        [0.8480246163352052, 0.8214833137896559, island], rel=1e-12
    )


# --- 5. order invariance ------------------------------------------------------


def _pairs(result, pos_order):
    return {int(pos_order[i]): m for i, m in zip(result.matched_positions, result.matched_ids)}


@pytest.mark.parametrize("perm_seed", [0, 1, 2, 3, 4])
def test_propensity_pairing_does_not_depend_on_the_order_rows_arrive_in(perm_seed):
    rs = np.random.RandomState(7)
    pos, neg = rs.normal(0.5, 1, size=(15, 2)), rs.normal(0, 1, size=(60, 2))
    ids = [f"n{i}" for i in range(60)]
    base = match_negatives(pos, ids, neg, method="propensity")
    want = _pairs(base, np.arange(15))
    assert len(want) == 15

    pp = np.random.RandomState(perm_seed).permutation(15)
    pn = np.random.RandomState(100 + perm_seed).permutation(60)
    got = match_negatives(pos[pp], [ids[i] for i in pn], neg[pn], method="propensity")
    # Positives are taken in order of decreasing propensity, not input order.
    assert _pairs(got, pp) == want
    assert sorted(got.distances) == pytest.approx(sorted(base.distances), abs=1e-9)

    # Positive control: the same comparison DOES see order dependence where
    # the docstring says there is some -- greedy "nearest" over contended
    # negatives takes positives in input order.
    contended_pos = np.array([[0.0], [0.1]])
    contended_neg = np.array([[0.05], [4.0], [-6.0]])
    fwd = match_negatives(contended_pos, list("abc"), contended_neg)
    rev = match_negatives(contended_pos[::-1], list("abc"), contended_neg)
    assert _pairs(fwd, [0, 1]) == {0: "a", 1: "b"}
    assert _pairs(rev, [1, 0]) == {1: "a", 0: "b"}


@pytest.mark.parametrize("perm_seed", [0, 1, 2])
def test_nearest_pairing_does_not_depend_on_negative_order(perm_seed):
    rs = np.random.RandomState(7)
    pos, neg = rs.normal(0.5, 1, size=(15, 2)), rs.normal(0, 1, size=(60, 2))
    ids = [f"n{i}" for i in range(60)]
    base = match_negatives(pos, ids, neg)
    pn = np.random.RandomState(100 + perm_seed).permutation(60)
    got = match_negatives(pos, [ids[i] for i in pn], neg[pn])
    assert got.matched_ids == base.matched_ids
    assert got.matched_positions == base.matched_positions == list(range(15))
    assert got.distances == pytest.approx(base.distances, abs=1e-12)


@pytest.mark.parametrize("perm_seed", [0, 1, 2])
def test_shuffling_the_frame_keeps_the_matched_set_and_its_point_auroc(perm_seed):
    df, prob = _confound_frame(seed=3)
    kw = {"method": "propensity", "max_smd": None, "bootstrap_n": 100}
    r0 = evaluate_confound(df, prob, ["gc"], 0.9, **kw)
    shuffled = df.sample(frac=1, random_state=perm_seed).reset_index(drop=True)
    r1 = evaluate_confound(shuffled, prob, ["gc"], 0.9, **kw)
    assert r1.ci.point == r0.ci.point
    assert (r1.n_positives, r1.n_matched_negatives) == (r0.n_positives, r0.n_matched_negatives)
    assert r1.balance.smd_after == pytest.approx(r0.balance.smd_after, abs=1e-12)
    assert r1.balance.smd_before == pytest.approx(r0.balance.smd_before, abs=1e-12)
    # Positive control: the frame really was reordered, and the bootstrap,
    # which resamples rows by position, sees it.
    assert shuffled.id.tolist() != df.id.tolist()
    assert (r1.ci.lo, r1.ci.hi) != (r0.ci.lo, r0.ci.hi)


# --- 6. units: matching ignores them, so balance must too --------------------

# Six positives above most of the pool: any 1:1 match is left imbalanced.
_IMBALANCED = pd.DataFrame(
    {
        "id": [f"p{i}" for i in range(6)] + [f"n{i}" for i in range(12)],
        "label": [1] * 6 + [0] * 12,
        "gc": [0.60, 0.62, 0.64, 0.66, 0.68, 0.70]
        + [0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.61, 0.65, 0.69, 0.50],
    }
)
_IMBALANCED_PROB = dict(
    zip(_IMBALANCED.id, np.r_[np.linspace(0.55, 0.95, 6), np.linspace(0.05, 0.6, 12)])
)
# Five positives, each with a near twin: the match balances (|SMD| ~ 0.013).
_BALANCED = pd.DataFrame(
    {
        "id": [f"p{i}" for i in range(5)] + [f"n{i}" for i in range(10)],
        "label": [1] * 5 + [0] * 10,
        "gc": [0.40, 0.45, 0.50, 0.55, 0.60]
        + [0.41, 0.46, 0.49, 0.56, 0.59, 0.20, 0.25, 0.75, 0.80, 0.30],
    }
)
_BALANCED_PROB = dict(
    zip(_BALANCED.id, np.r_[np.linspace(0.6, 0.95, 5), np.linspace(0.05, 0.5, 10)])
)


def _evaluate_in_units(df, prob, scale, method, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # overflow in a square, below
        return evaluate_confound(
            df.assign(gc=df.gc * scale), prob, ["gc"], 0.9, method=method, bootstrap_n=50, **kw
        )


_UNIT_BUG = (
    "balance.py:77 col.var(ddof=1) squares raw deviations: SMDs read 0.0 when a confound's "
    "units are ~2**600 and inf at ~2**-600, though matching (_spread, #33) is unit-free"
)
_UNIT_XFAIL = pytest.mark.xfail(strict=True, raises=AssertionError, reason=_UNIT_BUG)


@pytest.mark.parametrize("method", ["nearest", "propensity"])
@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(2.0**-20, id="2**-20"),
        pytest.param(2.0**40, id="2**40"),
        pytest.param(2.0**600, id="2**600", marks=_UNIT_XFAIL),
        pytest.param(2.0**-600, id="2**-600", marks=_UNIT_XFAIL),
    ],
)
def test_balance_of_a_match_does_not_depend_on_the_confounds_units(scale, method):
    # Rescaling by a power of two is exact, so matching picks the same pairs
    # in any units (it standardises in units of a power of two, #33). The
    # balance report on those same pairs must then be the same report.
    for df, prob in ((_IMBALANCED, _IMBALANCED_PROB), (_BALANCED, _BALANCED_PROB)):
        ref = _evaluate_in_units(df, prob, 1.0, method, max_smd=None)
        got = _evaluate_in_units(df, prob, scale, method, max_smd=None)
        assert (got.ci, got.n_positives) == (ref.ci, ref.n_positives)  # same pairs
        assert got.balance.smd_before == pytest.approx(ref.balance.smd_before, rel=1e-12)
        assert got.balance.smd_after == pytest.approx(ref.balance.smd_after, rel=1e-12)
        assert got.balance.variance_ratio_after == pytest.approx(
            ref.balance.variance_ratio_after, rel=1e-12
        )


@pytest.mark.parametrize("method", ["nearest", "propensity"])
# pytest.fail.Exception: the refusal is missing ("DID NOT RAISE"), nothing else.
@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason=_UNIT_BUG)
def test_an_imbalanced_match_is_refused_in_any_units(method):
    # In natural units the match leaves |SMD| = 1.009 and is refused. The same
    # data in units 2**600 times larger is the same match -- and was returned
    # as "confound-robust", because every SMD came out 0.0.
    msg = r"^confound: matching did not balance 'gc': \|SMD\| = 1\.009 after matching"
    with pytest.raises(ValueError, match=msg):
        _evaluate_in_units(_IMBALANCED, _IMBALANCED_PROB, 1.0, method)
    # Positive control: the balanced frame passes the same gate.
    assert _evaluate_in_units(_BALANCED, _BALANCED_PROB, 1.0, method).verdict == ROBUST
    with pytest.raises(ValueError, match=r"^confound: matching did not balance 'gc'"):
        _evaluate_in_units(_IMBALANCED, _IMBALANCED_PROB, 2.0**600, method)


# --- 7. complex cells: one refusal, at every float cast ----------------------


def _complex_cells(values):
    """An object array of numpy complex scalars: a pandas object column's cells."""
    out = np.empty(np.shape(values), dtype=object)
    out.flat[:] = [np.complex128(v) for v in np.ravel(values)]
    out.flat[0] = np.complex128(out.flat[0] + 1j)
    return out


def _real_cells(values):
    out = np.empty(np.shape(values), dtype=object)
    out.flat[:] = [float(v) for v in np.ravel(values)]
    return out


_POS = np.array([[1.0, 0.2], [2.0, 0.4], [1.5, 0.9]])
_NEG = np.array([[0.0, 0.1], [1.4, 0.5], [3.0, 0.3], [2.1, 0.8], [0.7, 0.6]])
_IV_RS = np.random.RandomState(4)
_IV = {
    "X_train": _IV_RS.rand(40, 2),
    "X_test": _IV_RS.rand(30, 2),
    "f_train": _IV_RS.rand(40),
    "f_test": _IV_RS.rand(30),
    "y_train": np.arange(40) % 2,
    "y_test": np.arange(30) % 2,
}
_GD = (np.linspace(1.0, 2.0, 8), np.zeros(8), np.arange(8))


def _call(entry, holder):
    """Run `entry` with its first float-cast argument passed through `holder`."""
    if entry == "standardized_mean_differences":
        return standardized_mean_differences(holder(_POS), _NEG)
    if entry == "propensity_logit":
        return propensity_logit(holder(_POS), _NEG)
    if entry in ("match_negatives-nearest", "match_negatives-propensity"):
        method = entry.split("-")[1]
        return match_negatives(holder(_POS), list("abcde"), _NEG, method=method)
    if entry == "incremental_validity":
        iv = _IV
        return incremental_validity(
            holder(iv["X_train"]),
            iv["X_test"],
            iv["f_train"],
            iv["f_test"],
            iv["y_train"],
            iv["y_test"],
            n=30,
        )
    if entry == "grouped_delta_ci":
        return grouped_delta_ci(holder(_GD[0]), _GD[1], _GD[2], n=30)
    raise AssertionError(entry)


def _xfail(where):
    return pytest.mark.xfail(
        strict=True,
        raises=_ComplexWarning,
        reason=f"{where} checks np.iscomplexobj on the container only, then casts an "
        f"object array of numpy complex cells to its real part with only a ComplexWarning",
    )


_COMPLEX_ENTRIES = [
    pytest.param("standardized_mean_differences", "pos", id="balance"),
    pytest.param("propensity_logit", "pos_vecs", id="propensity_logit"),
    pytest.param(
        "match_negatives-nearest", "pos_vecs", id="match-nearest", marks=_xfail("matching.py:263")
    ),
    pytest.param(
        "match_negatives-propensity",
        "pos_vecs",
        id="match-propensity",
        marks=_xfail("matching.py:263 (before propensity_logit, which would refuse it)"),
    ),
    pytest.param(
        "incremental_validity",
        "X_train_confounds",
        id="incremental_validity",
        marks=_xfail("incremental.py:170"),
    ),
    pytest.param(
        "grouped_delta_ci", "real", id="grouped_delta_ci", marks=_xfail("sequence.py:335")
    ),
]


@pytest.mark.parametrize("entry, argname", _COMPLEX_ENTRIES)
def test_every_float_cast_refuses_complex_cells_as_balance_and_propensity_do(entry, argname):
    # balance and propensity_logit look into object arrays for complex cells
    # (#16), because that is how a pandas object column holds them. The same
    # cells reach the other float casts by the same route, and must be refused
    # in the same words rather than cut to their real part.
    # Positive control: the same values as real cells in an object array are
    # accepted, and give exactly what a float array gives.
    as_object = _call(entry, _real_cells)
    as_float = _call(entry, lambda v: np.asarray(v, dtype=float))
    if isinstance(as_object, tuple):  # propensity_logit
        assert all(np.array_equal(a, b) for a, b in zip(as_object, as_float))
    else:
        assert as_object == as_float
    with warnings.catch_warnings():
        warnings.simplefilter("error", _ComplexWarning)
        with pytest.raises(
            ValueError,
            match=rf"^{argname} is complex; casting it to float would drop the imaginary part$",
        ):
            _call(entry, _complex_cells)


# --- 8. knockouts conserve composition ----------------------------------------

# (seq, start, end, seed): spans at either edge, the whole sequence, a span too
# short to shuffle, a homopolymer, and ordinary interior spans.
_KNOCKOUTS = [
    ("ACGTTGCAACGTAGCTAGGATCCA", 3, 15, 0),
    ("ACGTTGCAACGTAGCTAGGATCCA", 0, 10, 1),
    ("ACGTTGCAACGTAGCTAGGATCCA", 12, 24, 2),
    ("ACGTTGCAACGTAGCTAGGATCCA", 0, 24, 3),
    ("GGGCGCGCGATATATCCC", 4, 14, 4),
    ("AAAAAAAAAAAA", 2, 10, 5),
    ("ACGTACGT", 2, 4, 6),
    ("TTAGGCTAAGCTTAGCAGGCTTAA", 5, 19, 7),
]


@pytest.mark.parametrize("seq, start, end, seed", _KNOCKOUTS)
def test_knockout_conserves_every_dinucleotide_of_the_whole_sequence(seq, start, end, seed):
    ko = knockout_span(seq, start, end, seed)
    out = ko.sequence
    # Altschul-Erikson keeps the span's first and last base, so the junction
    # dinucleotides survive and the WHOLE sequence keeps its counts.
    assert dinucleotide_counts(out) == dinucleotide_counts(seq)
    assert sorted(out) == sorted(seq)
    assert (out[:start], out[end:]) == (seq[:start], seq[end:])
    assert ko.changed is (out != seq)
    # Round trip: a knockout over the whole sequence IS the shuffle.
    assert knockout_span(seq, 0, len(seq), seed) == dinucleotide_shuffle(seq, seed)
    # The ablation guard agrees with ShuffleResult.changed, on the input as
    # characters and as a one-element array of strings.
    for real, abl in ((np.array(list(seq)), np.array(list(out))), (np.array([seq]), [out])):
        if ko.changed:
            assert_ablation_changed_input(real, abl, name="knockout")
        else:
            with pytest.raises(ValueError, match="^knockout: the ablated input is identical"):
                assert_ablation_changed_input(real, abl, name="knockout")


def test_the_knockout_table_has_changed_and_unchanged_rows():
    # Positive control for the table: both branches of the guard check run.
    changed = {knockout_span(s, a, b, sd).changed for s, a, b, sd in _KNOCKOUTS}
    assert changed == {True, False}


_RNGS = {
    "random.Random": lambda: random.Random(3),
    "RandomState": lambda: np.random.RandomState(3),
    "Generator": lambda: np.random.default_rng(3),
}
_MOTIF = "TATAAT"


def _motif_set(n_groups: int = 6, per_group: int = 2):
    """Sequences of G/C background with TATAAT at [20, 26); group per pair."""
    rnd = random.Random(0)
    seqs, groups = [], []
    for g in range(n_groups):
        for _ in range(per_group):
            bg = "".join(rnd.choice("GC") for _ in range(60))
            seqs.append(bg[:20] + _MOTIF + bg[26:])
            groups.append(g)
    return seqs, np.array(groups)


def _motif_score(s: str) -> float:  # reads ORDER
    return float(s.count(_MOTIF))


def _fragile_score(original: set):  # any change at all drops it
    return lambda s: float(s in original)


def _composition_score(s: str) -> float:  # reads dinucleotide composition only
    w = {"GC": 0.7, "CG": -1.3, "TA": 2.0, "AT": 0.4, "GG": 0.1}
    return sum(w.get(k, 0.0) * v for k, v in dinucleotide_counts(s).items())


@pytest.mark.parametrize("rng_name", list(_RNGS))
def test_knockout_pipeline_confirms_an_order_reader_and_never_a_composition_reader(rng_name):
    # sample_control_span -> knockout_span -> score -> grouped_delta_ci ->
    # confirm_knockout, with ablation's guard on the inputs. The real span is
    # [18, 28), around the motif. Exact values follow from conservation: the
    # shuffle keeps every dinucleotide count, so a composition score moves by
    # exactly 0; a disjoint control leaves the motif, so the motif score moves
    # by exactly 0 there and by exactly 1 where the motif was destroyed.
    seqs, groups = _motif_set()
    real_span = (18, 28)
    rng = _RNGS[rng_name]()
    real_ko, ctrl_ko = [], []
    for i, s in enumerate(seqs):
        # A shuffle of TATAAT's dinucleotides can rebuild TATAAT; take the
        # first seed whose knockout does not, so the expected delta is exact.
        seed = next(
            sd for sd in range(50) if _MOTIF not in knockout_span(s, *real_span, sd).sequence
        )
        ko = knockout_span(s, *real_span, seed).require_changed()
        real_ko.append(ko.sequence)
        span = sample_control_span(len(s), real_span[1] - real_span[0], [real_span], rng)
        span.require_disjoint()
        assert span.end <= real_span[0] or span.start >= real_span[1]
        span_ = (span.start, span.end)
        # A valid shuffle may return its input (changed=False); take the first
        # seed whose control knockout changed something.
        cseed = next(sd for sd in range(1000, 1050) if knockout_span(s, *span_, sd).changed)
        ctrl = knockout_span(s, *span_, cseed).require_changed()
        assert ctrl.sequence[real_span[0] : real_span[1]] == s[real_span[0] : real_span[1]]
        ctrl_ko.append(ctrl.sequence)
    assert_ablation_changed_input(np.array(seqs), np.array(real_ko), name="real knockout")

    def deltas(score, kos):
        real = np.array([score(s) for s in seqs])
        return grouped_delta_ci(real, np.array([score(s) for s in kos]), groups, n=200)

    motif_real, motif_ctrl = deltas(_motif_score, real_ko), deltas(_motif_score, ctrl_ko)
    assert (motif_real.mean, motif_real.lo, motif_real.hi, motif_real.n_groups) == (1, 1, 1, 6)
    assert (motif_ctrl.mean, motif_ctrl.lo, motif_ctrl.hi) == (0.0, 0.0, 0.0)
    assert confirm_knockout(motif_real, motif_ctrl) == CONFIRMED

    comp_real, comp_ctrl = deltas(_composition_score, real_ko), deltas(_composition_score, ctrl_ko)
    assert (comp_real.mean, comp_real.lo, comp_real.hi) == (0.0, 0.0, 0.0)
    assert (comp_ctrl.mean, comp_ctrl.lo, comp_ctrl.hi) == (0.0, 0.0, 0.0)
    assert confirm_knockout(comp_real, comp_ctrl) == NOT_CONFIRMED
    # "Any perturbation hurts" is not "this element matters": a reader that
    # drops on every change drops as much under the control knockout, and the
    # third clause of confirm_knockout is the only one that refuses it.
    fragile = _fragile_score(set(seqs))
    frag_real, frag_ctrl = deltas(fragile, real_ko), deltas(fragile, ctrl_ko)
    assert (frag_real.mean, frag_real.lo, frag_ctrl.mean, frag_ctrl.lo) == (1, 1, 1, 1)
    assert confirm_knockout(frag_real, frag_ctrl) == NOT_CONFIRMED
    # Swapping real and knocked-out scores negates the delta; never confirmed.
    flipped = grouped_delta_ci(
        np.array([_motif_score(s) for s in real_ko]),
        np.array([_motif_score(s) for s in seqs]),
        groups,
        n=200,
    )
    assert (flipped.mean, flipped.lo, flipped.hi) == (-1.0, -1.0, -1.0)
    assert confirm_knockout(flipped, motif_ctrl) == NOT_CONFIRMED


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="sequence.py:373 keys groups by NaN, which matches no row and no later draw: KeyError",
)
def test_grouped_delta_counts_and_resamples_the_same_groups():
    # n_groups counts np.unique(groups), which keeps one NaN group; the
    # resampling then looks each drawn group up by value. A NaN group (a
    # missing family label from a float pandas column) must either be refused
    # by name or resampled like any other group -- not leak a KeyError.
    real, ko = np.array([1.0, 1, 1, 1, 1, 9, 9]), np.zeros(7)
    labelled = np.array([0.0, 1, 2, 3, 4, 5, 5])
    # Positive control: with the missing label filled in, six groups resample.
    ok = grouped_delta_ci(real, ko, labelled, n=200)
    assert (ok.mean, ok.n_groups) == (pytest.approx(23 / 7), 6)
    with_nan = labelled.copy()
    with_nan[5:] = np.nan
    try:
        res = grouped_delta_ci(real, ko, with_nan, n=200)
    except ValueError as e:
        assert "group" in str(e)
    else:
        assert res == ok

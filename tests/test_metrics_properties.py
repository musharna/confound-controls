"""Table-driven invariants of metrics.py: bootstrap_auroc, recovery, verdict.

Hypothesis is not a declared dependency (tests/test_properties.py skips
without it), so these run everywhere from fixed tables: seeded datasets for
bootstrap_auroc, and an exhaustive grid of intervals, anchors, thresholds and
caps for verdict, built from values at and one float step either side of
every boundary the functions draw (0.5, the threshold, the cap).

Each invariant is a relation between two calls, or between a result and the
documented meaning of a verdict, so a wrong constant or a wrong comparison in
either function breaks a row here even where the per-function tests in
test_metrics.py pin only one value.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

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

_UP = np.nextafter
_HALF_UP = _UP(0.5, 1)
_HALF_DOWN = _UP(0.5, 0)
TOL = 1e-12


# --- bootstrap_auroc -----------------------------------------------------------


def _dataset(n_rows, n_pos, ties, seed):
    """`n_rows` labels with `n_pos` positives, scores with or without ties."""
    rng = np.random.RandomState(seed)
    y = np.zeros(n_rows, int)
    y[rng.choice(n_rows, n_pos, replace=False)] = 1
    p = rng.randint(0, 3, n_rows).astype(float) if ties else rng.permutation(n_rows) / n_rows
    return y, p


# (rows, positives, tied scores, data seed, resamples, bootstrap seed). Small
# sets reach the too-few refusal; larger ones return an interval.
_DATASETS = [
    (2, 1, False, 0, 9, 0),
    (2, 1, False, 0, 10, 0),
    (3, 1, False, 1, 4, 3),
    (3, 1, False, 1, 4, 0),
    (5, 2, True, 2, 1, 0),
    (5, 2, False, 3, 25, 7),
    (10, 3, True, 4, 50, 42),
    (10, 5, False, 5, 50, 1),
    (20, 4, False, 6, 40, 2),
    (40, 20, True, 7, 60, 3),
    (40, 10, False, 8, 60, 4),
]
_IDS = [
    f"rows{r}-pos{k}-{'ties' if t else 'distinct'}-n{n}-seed{s}" for r, k, t, _, n, s in _DATASETS
]


def _outcome(y, p, n, seed):
    """The AurocCI, or the refusal's (type, message)."""
    try:
        return bootstrap_auroc(y, p, n=n, seed=seed)
    except (ValueError, TypeError) as exc:
        return type(exc), str(exc)


@pytest.fixture(params=_DATASETS, ids=_IDS)
def case(request):
    rows, pos, ties, data_seed, n, seed = request.param
    y, p = _dataset(rows, pos, ties, data_seed)
    return y, p, n, seed


def test_an_interval_is_ordered_inside_0_1_deterministic_and_floats(case):
    y, p, n, seed = case
    ci = _outcome(y, p, n, seed)
    assert _outcome(y, p, n, seed) == ci  # same seed, same result or refusal
    if isinstance(ci, tuple):
        assert ci[0] is ValueError and ci[1].startswith("only ")
        return
    assert 0.0 <= ci.lo <= ci.hi <= 1.0
    assert 0.0 <= ci.point <= 1.0
    assert ci.point == pytest.approx(roc_auc_score(y, p), abs=TOL)
    assert all(type(v) is float for v in (ci.point, ci.lo, ci.hi))


def test_at_least_one_table_row_refuses_and_one_returns():
    # Positive control on the table itself: it exercises both outcomes, so the
    # relations below are checked on refusals and on intervals.
    kinds = {type(_outcome(*_dataset(*row[:4]), row[4], row[5])) for row in _DATASETS}
    assert kinds == {tuple, AurocCI}


@pytest.mark.parametrize(
    "relabel",
    [
        lambda y: y * 2 - 1,  # {-1, 1}
        lambda y: y + 1,  # {1, 2}
        lambda y: y.astype(bool),
        lambda y: y.astype(float),
    ],
    ids=["minus-one-one", "one-two", "bool", "float"],
)
def test_renaming_the_two_labels_in_order_changes_nothing(case, relabel):
    # The larger label is the positive one, whatever the labels are called; the
    # refusal's class counts included (they read y == 1 / y == 0 until 12-15).
    y, p, n, seed = case
    assert _outcome(relabel(y), p, n, seed) == _outcome(y, p, n, seed)


@pytest.mark.parametrize(
    "transform",
    [lambda p: 3 * p + 7, np.exp, lambda p: p**3, rankdata],
    ids=["affine", "exp", "cube", "rank"],
)
def test_a_strictly_increasing_transform_of_the_scores_changes_nothing(case, transform):
    # AUROC is a rank statistic and the resampled rows depend only on len(y).
    # rankdata averages ties, so it keeps them, as every row here must.
    y, p, n, seed = case
    got, want = _outcome(y, transform(p), n, seed), _outcome(y, p, n, seed)
    if isinstance(want, tuple):
        assert got == want
    else:
        assert (got.point, got.lo, got.hi) == pytest.approx((want.point, want.lo, want.hi), abs=TOL)


def test_reversing_the_scores_mirrors_the_interval_about_chance(case):
    y, p, n, seed = case
    got, want = _outcome(y, -p, n, seed), _outcome(y, p, n, seed)
    if isinstance(want, tuple):
        assert got == want
        return
    assert got.point == pytest.approx(1 - want.point, abs=TOL)
    assert (got.lo, got.hi) == pytest.approx((1 - want.hi, 1 - want.lo), abs=TOL)


def test_a_list_or_tuple_gives_the_same_result_as_an_array(case):
    y, p, n, seed = case
    want = _outcome(y, p, n, seed)
    assert _outcome(y.tolist(), p.tolist(), n, seed) == want
    assert _outcome(tuple(y), tuple(p), n, seed) == want


# --- recovery -------------------------------------------------------------------

_ANCHORS = [_HALF_UP, 0.6, 0.629, 0.75, 0.9, 1.0]
_AUROCS = [0.0, 0.25, _HALF_DOWN, 0.5, _HALF_UP, 0.6, 0.75, 0.9, 1.0]


@pytest.mark.parametrize("anchor", _ANCHORS)
def test_recovery_is_0_at_chance_1_at_the_anchor_and_signed_like_auroc_minus_chance(anchor):
    assert recovery(0.5, anchor) == 0.0
    assert recovery(anchor, anchor) == 1.0
    for auroc in _AUROCS:
        r = recovery(auroc, anchor)
        assert np.isfinite(r)
        assert np.sign(r) == np.sign(auroc - 0.5)
    # Strictly increasing in the AUROC.
    rs = [recovery(a, anchor) for a in _AUROCS]
    assert rs == sorted(rs) and len(set(rs)) == len(rs)


@pytest.mark.parametrize("anchor", [0.5, _HALF_DOWN, 0.0, -1.0, float("nan"), float("inf")])
def test_recovery_refuses_every_anchor_without_above_chance_signal(anchor):
    with pytest.raises(ValueError, match=r"^anchor must be (an AUROC|above chance)"):
        recovery(0.8, anchor)
    # Positive control: one float step above chance divides.
    assert recovery(0.8, _HALF_UP) > 0


# --- verdict ---------------------------------------------------------------------

# Every boundary verdict draws, and a float step either side of 0.5.
_BOUNDS = [0.0, 0.3, 0.45, _HALF_DOWN, 0.5, _HALF_UP, 0.55, 0.8, 1.0]
_POINTS = [0.0, 0.4, 0.5, 0.6, 0.85, 1.0]
_THRESHOLDS = [-float("inf"), -0.5, 0.0, 0.7, 1.0, float("inf")]
_CAPS = [None, 0.0, 0.1, 0.25, 0.5, float("inf")]
_INTERVALS = [
    AurocCI(pt, lo, hi)
    for lo, hi in itertools.combinations_with_replacement(_BOUNDS, 2)
    for pt in _POINTS
]
_ANCHORS_V = [_HALF_UP, 0.629, 0.9, 1.0]


def _meaning(ci, anchor, threshold, cap):
    """The verdict table in the README, written out once, independently."""
    if cap is not None and ci.hi - ci.lo > cap:
        return INCONCLUSIVE
    if ci.lo <= 0.5 <= ci.hi:
        return DRIVEN
    if ci.hi < 0.5:
        return INVERTED
    return ROBUST if (ci.point - 0.5) / (anchor - 0.5) >= threshold else PARTIAL


def test_the_grid_reaches_every_verdict():
    # Positive control on the grid: a table that never produced a verdict
    # could not check its row of the README.
    seen = {
        verdict(ci, a, t, c)
        for ci in _INTERVALS
        for a in _ANCHORS_V
        for t in (0.7,)
        for c in (None, 0.1)
    }
    assert seen == {ROBUST, DRIVEN, PARTIAL, INVERTED, INCONCLUSIVE}


@pytest.mark.parametrize("anchor", _ANCHORS_V)
def test_verdict_is_the_readme_table_on_every_interval_threshold_and_cap(anchor):
    for ci, threshold, cap in itertools.product(_INTERVALS, _THRESHOLDS, _CAPS):
        assert verdict(ci, anchor, threshold, cap) == _meaning(ci, anchor, threshold, cap), (
            ci,
            anchor,
            threshold,
            cap,
        )


@pytest.mark.parametrize("anchor", _ANCHORS_V)
def test_no_interval_below_or_across_chance_is_ever_robust(anchor):
    # Whatever the point and however low the bar: robust needs lo > 0.5.
    for ci in _INTERVALS:
        if ci.lo <= 0.5:
            for threshold in _THRESHOLDS:
                assert verdict(ci, anchor, threshold) != ROBUST, (ci, anchor, threshold)


@pytest.mark.parametrize("anchor", _ANCHORS_V)
def test_raising_the_threshold_never_makes_a_result_robust(anchor):
    for ci in _INTERVALS:
        labels = [verdict(ci, anchor, t) for t in _THRESHOLDS]
        robust = [label == ROBUST for label in labels]
        # Once a threshold is too high to be robust, every higher one is too.
        assert robust == sorted(robust, reverse=True), (ci, anchor, labels)
        # Only ROBUST and PARTIAL trade places as the threshold moves.
        assert len(set(labels) - {ROBUST, PARTIAL}) <= 1


@pytest.mark.parametrize("anchor", _ANCHORS_V)
def test_no_cap_and_an_infinite_cap_agree_and_a_cap_only_adds_inconclusive(anchor):
    for ci, threshold in itertools.product(_INTERVALS, (0.0, 0.7)):
        uncapped = verdict(ci, anchor, threshold)
        assert verdict(ci, anchor, threshold, float("inf")) == uncapped
        for cap in _CAPS[1:]:
            assert verdict(ci, anchor, threshold, cap) in {uncapped, INCONCLUSIVE}


@pytest.mark.parametrize("anchor", [float("nan"), float("inf"), -float("inf"), 0.5, 0.3], ids=str)
def test_a_bad_anchor_is_refused_on_every_branch(anchor):
    # Including the width cap's early return (it was accepted there until 12-15).
    for ci, cap in itertools.product(_INTERVALS, (None, 0.0)):
        with pytest.raises(ValueError, match=r"^anchor must be (an AUROC|above chance)"):
            verdict(ci, anchor, max_ci_width=cap)
    # Positive control: the same intervals on a valid anchor all classify.
    assert {verdict(ci, 0.9, max_ci_width=0.0) for ci in _INTERVALS} >= {INCONCLUSIVE}

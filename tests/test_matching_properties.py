"""Table-driven invariants of match_negatives, propensity_logit and MatchResult.

Hypothesis is not a declared dependency (tests/test_properties.py skips where
it is not installed, which includes CI), so these run a fixed table of seeded
inputs instead: every combination of group sizes, confound counts, scales,
methods and calipers below, each drawn from its own seed, so a failure names
the row that broke and reproduces on any host.

Each invariant is a fact about greedy 1:1 matching without replacement that
holds for every input, not an answer remembered from one run:

- every negative is used at most once, and the positions partition the
  positives;
- without a caliper, exactly min(n_pos, n_neg) positives are matched, and the
  ones left out are the last in matching order;
- each pair's distance is the real distance between the two samples in the
  space that was matched on, and is no larger than the distance from that
  positive to any negative nobody took;
- with a caliper, every pair is inside it, and every negative inside the
  caliper of an unmatched positive was taken by someone else;
- the match does not depend on the units, the origin, the column order or a
  constant extra column, nor on the order of the pool;
- the propensity fit satisfies its own score equations.
"""

from __future__ import annotations

import itertools
import math
import zlib

import numpy as np
import pytest
from scipy.special import expit

from confound_controls import MatchResult, match_negatives, matching, propensity_logit

SIZES = [(1, 1), (1, 5), (4, 4), (5, 3), (6, 15), (12, 40)]
CONFOUNDS = [1, 2, 4]
METHODS = ["nearest", "propensity"]
CALIPERS = [None, 0.25, 1.0, math.inf]

ROWS = [
    pytest.param(n_pos, n_neg, k, method, caliper, id=f"{n_pos}v{n_neg}-k{k}-{method}-{caliper}")
    for (n_pos, n_neg), k, method, caliper in itertools.product(SIZES, CONFOUNDS, METHODS, CALIPERS)
]


def _groups(n_pos, n_neg, k, seed):
    """Overlapping continuous groups: positives shifted by half an SD."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.5, 1.0, (n_pos, k)), rng.normal(0.0, 1.0, (n_neg, k))


def _seed(*row):
    """A seed fixed by the row itself (crc32, not hash(), which is salted per run)."""
    return zlib.crc32(repr(row).encode())


def _match(pos, neg, method, caliper):
    """match_negatives, or None if the propensity model refuses the data."""
    ids = [f"n{i}" for i in range(len(neg))]
    try:
        return match_negatives(pos, ids, neg, method=method, caliper=caliper)
    except ValueError as exc:
        # Small groups on several confounds can separate; that is a refusal
        # about the data, and the one refusal allowed here.
        assert method == "propensity" and "did not converge" in str(exc)
        return None


def _space(pos, neg, method):
    """Each sample's coordinates in the space matched on, computed independently.

    "nearest": the textbook standardisation over both groups (fine at these
    scales, where nothing over- or underflows). "propensity": the logit.
    """
    if method == "propensity":
        pos_logit, neg_logit = propensity_logit(pos, neg)
        return pos_logit[:, None], neg_logit[:, None]
    x = np.vstack([pos, neg])
    sd = x.std(0)
    z = (x - x.mean(0)) / np.where(sd > 0, sd, 1.0)
    return z[: len(pos)], z[len(pos) :]


def _distance(a, b):
    return float(np.sqrt(((a - b) ** 2).sum()))


def _index(ids):
    return [int(i[1:]) for i in ids]


@pytest.mark.parametrize(("n_pos", "n_neg", "k", "method", "caliper"), ROWS)
def test_greedy_matching_invariants(n_pos, n_neg, k, method, caliper):
    pos, neg = _groups(n_pos, n_neg, k, _seed(n_pos, n_neg, k, method, caliper))
    match = _match(pos, neg, method, caliper)
    if match is None:
        return

    # Bookkeeping: one negative per pair, positions partition the positives.
    taken = _index(match.matched_ids)
    assert len(set(taken)) == len(taken)
    assert all(0 <= i < n_neg for i in taken)
    assert match.matched_positions == sorted(match.matched_positions)
    assert sorted(match.matched_positions + match.unmatched_positions) == list(range(n_pos))
    assert len(match.distances) == match.n_matched == len(match.matched_positions)
    assert (match.n_positives, match.n_pool) == (n_pos, n_neg)
    assert match.complete == (not match.unmatched_positions)
    assert match.selective == (match.n_matched < n_neg)

    # Each reported distance is the real one, in the space matched on.
    pos_s, neg_s = _space(pos, neg, method)
    for position, i, d in zip(match.matched_positions, taken, match.distances):
        assert d == pytest.approx(_distance(pos_s[position], neg_s[i]), rel=1e-9, abs=1e-12)

    # Greedy: no pair is further apart than its positive is from a negative
    # that nobody took (that negative was free when the positive chose).
    free = sorted(set(range(n_neg)) - set(taken))
    for position, d in zip(match.matched_positions, match.distances):
        for i in free:
            assert d <= _distance(pos_s[position], neg_s[i]) * (1 + 1e-12) + 1e-12

    if method == "propensity":
        # Positives choose in order of decreasing propensity.
        rank = list(np.argsort(-pos_s[:, 0], kind="stable"))
    else:
        rank = list(range(n_pos))

    if caliper is None or caliper == math.inf:
        # Nothing is refused: the first min(n_pos, n_neg) positives in matching
        # order are matched, and the rest are left out because the pool ran out.
        assert match.n_matched == min(n_pos, n_neg)
        assert sorted(match.unmatched_positions) == sorted(int(r) for r in rank[n_neg:])
        assert match.caliper == caliper
    else:
        limit = match.caliper
        assert limit is not None and limit >= 0
        assert all(d <= limit for d in match.distances)
        # An unmatched positive had no free negative inside the caliper: every
        # negative inside it was taken by someone else.
        for position in match.unmatched_positions:
            for i in free:
                assert _distance(pos_s[position], neg_s[i]) > limit * (1 - 1e-12)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(6))
def test_an_infinite_caliper_is_no_caliper(method, seed):
    pos, neg = _groups(5, 9, 2, seed)
    plain = _match(pos, neg, method, None)
    wide = _match(pos, neg, method, math.inf)
    if plain is None:
        assert wide is None
        return
    assert wide.caliper == math.inf
    assert (wide.matched_ids, wide.matched_positions, wide.distances) == (
        plain.matched_ids,
        plain.matched_positions,
        plain.distances,
    )


# Exact transforms: a power-of-two scale, or a shift that keeps values on the
# grid with 32 samples (so every mean is exact), leaves every standardised
# value the same bits, so the match must be identical, out to the ends of the
# float range (at 2**1022 every column sum overflows in the confound's own
# units). Not into the subnormals, where a mean rounds to fewer bits.
EXACT = [(2.0**e, 0.0) for e in (-1000, -600, -20, 0, 20, 600, 1015, 1022)] + [
    (1.0, 2.0**30),
    (1.0, -(2.0**40)),
]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(("scale", "shift"), EXACT, ids=[f"{s:.3g}+{t:.3g}" for s, t in EXACT])
@pytest.mark.parametrize("seed", range(3))
def test_the_match_does_not_depend_on_units_or_origin(method, scale, shift, seed):
    rng = np.random.default_rng(seed)
    # A 2**-6 grid below 4 in magnitude: exact under every transform above.
    pos = np.round(np.clip(rng.normal(1.5, 1.0, (8, 2)), -3.9, 3.9) * 64) / 64
    neg = np.round(np.clip(rng.normal(1.0, 1.0, (24, 2)), -3.9, 3.9) * 64) / 64
    assert np.abs(np.r_[pos, neg]).max() < 4
    if scale == 2.0**1022:  # the input that row is about
        with np.errstate(over="ignore"):
            assert np.isinf((np.r_[pos, neg] * scale).sum(0)).all()
    want = _match(pos, neg, method, None)
    got = _match(pos * scale + shift, neg * scale + shift, method, None)
    assert got == want


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("value", [0.0, -0.0, 0.1, 0.7, 123.456, 1e300, -1.7e308, 5e-324])
def test_a_constant_extra_confound_changes_nothing(method, value):
    pos, neg = _groups(6, 15, 2, 7)
    want = _match(pos, neg, method, 0.5)
    got = _match(np.insert(pos, 1, value, axis=1), np.insert(neg, 1, value, axis=1), method, 0.5)
    assert want is not None and got == want


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(6))
def test_the_order_of_the_columns_and_of_the_pool_does_not_matter(method, seed):
    pos, neg = _groups(6, 15, 3, seed)
    want = _match(pos, neg, method, None)
    if want is None:
        return
    pairs = dict(zip(want.matched_positions, want.matched_ids))
    # Columns reversed: the same pairs (distances may differ in the last bit,
    # as a sum taken in another order may).
    flipped = _match(pos[:, ::-1], neg[:, ::-1], method, None)
    assert dict(zip(flipped.matched_positions, flipped.matched_ids)) == pairs
    assert flipped.distances == pytest.approx(want.distances, rel=1e-9, abs=1e-12)
    # Pool shuffled, ids carried along: the same pairs by id.
    order = np.random.default_rng(seed + 100).permutation(len(neg))
    ids = [f"n{i}" for i in order]
    shuffled = match_negatives(pos, ids, neg[order], method=method)
    assert dict(zip(shuffled.matched_positions, shuffled.matched_ids)) == pairs


@pytest.mark.parametrize(("n_pos", "n_neg"), [(5, 9), (12, 40), (30, 30)])
@pytest.mark.parametrize("k", [1, 2, 4])
def test_the_propensity_fit_solves_its_score_equations(n_pos, n_neg, k):
    # At the maximum of the logistic likelihood the score is 0: the fitted
    # probabilities sum to the number of positives (intercept), and the
    # residuals are orthogonal to every confound column.
    pos, neg = _groups(n_pos, n_neg, k, n_pos * 100 + n_neg * 10 + k)
    pos_logit, neg_logit = propensity_logit(pos, neg)
    p = expit(np.r_[pos_logit, neg_logit])
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
    x = np.vstack([pos, neg])
    assert p.sum() == pytest.approx(n_pos, rel=1e-9)
    residual_x = (y - p) @ ((x - x.mean(0)) / x.std(0))
    assert np.abs(residual_x).max() < 1e-8
    # Positive control: a logit shifted off the maximum breaks the first one.
    assert expit(np.r_[pos_logit, neg_logit] + 0.1).sum() != pytest.approx(n_pos, rel=1e-9)


def test_an_iteration_cap_without_convergence_is_refused_not_returned(monkeypatch):
    # The Newton loop returns only once a step is below 1e-10; running out of
    # iterations first must end in the refusal, never in a half-fitted logit.
    pos, neg = _groups(12, 40, 2, 3)
    assert propensity_logit(pos, neg)[0].shape == (12,)  # positive control: converges
    monkeypatch.setattr(matching, "_NEWTON_MAX_ITER", 1)
    with pytest.raises(ValueError, match="^the propensity model did not converge"):
        propensity_logit(pos, neg)


def test_a_three_d_input_is_fitted_with_its_trailing_axes_as_confounds():
    # Pins current behaviour, not an endorsement: propensity_logit does not
    # refuse a 3-D array (match_negatives does), and np.vstack/column_stack fit
    # it as if its trailing axes were flattened into confound columns. Whether
    # to refuse it is an open owner decision; this test makes a change visible.
    pos, neg = _groups(12, 40, 2, 5)
    want = propensity_logit(pos, neg)
    got = propensity_logit(pos[:, :, None], neg[:, :, None])
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])


@pytest.mark.parametrize("n_unmatched", [0, 1, 10, 11, 25])
def test_require_complete_raises_exactly_when_incomplete(n_unmatched):
    unmatched = list(range(3, 3 + n_unmatched))
    result = MatchResult(["a", "b", "c"], unmatched, 3 + n_unmatched, 50, [0, 1, 2], [0.0] * 3)
    if not n_unmatched:
        assert result.complete and result.require_complete() is result
        return
    assert not result.complete
    with pytest.raises(ValueError) as exc:
        result.require_complete()
    shown = unmatched[:10]
    assert str(exc.value) == (
        f"matched only 3 of {3 + n_unmatched} positives; the negative pool ran out. "
        f"Unmatched positive positions: {shown}{'...' if n_unmatched > 10 else ''}"
    )


@pytest.mark.parametrize(("n_matched", "n_pool"), [(0, 0), (3, 3), (3, 4), (0, 5), (5, 5)])
def test_require_selective_raises_exactly_when_the_whole_pool_was_used(n_matched, n_pool):
    ids = [f"n{i}" for i in range(n_matched)]
    result = MatchResult(ids, [], n_matched, n_pool, list(range(n_matched)), [0.0] * n_matched)
    assert result.selective == (n_matched < n_pool)
    if result.selective:
        assert result.require_selective() is result
        return
    with pytest.raises(ValueError) as exc:
        result.require_selective()
    assert str(exc.value) == (
        f"matching consumed the entire negative pool ({n_matched} matched from "
        f"{n_pool} available), so it selected nothing and the control is vacuous -- "
        f"the matched comparison equals the unmatched one and will report the "
        f"confound as ruled out. Supply more negatives than positives, or pass "
        f"require_selective_match=False if you intend this."
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("caliper", [0, 0.0, -0.5, -math.inf, math.nan])
def test_a_caliper_that_is_not_positive_is_refused_by_value(method, caliper):
    pos, neg = _groups(4, 9, 1, 11)
    with pytest.raises(ValueError) as exc:
        match_negatives(pos, list(range(9)), neg, method=method, caliper=caliper)
    assert str(exc.value) == f"caliper must be positive, got {caliper!r}"
    # Positive control: the smallest positive caliper is accepted.
    tiny = match_negatives(pos, list(range(9)), neg, method=method, caliper=5e-324)
    assert tiny.n_positives == 4

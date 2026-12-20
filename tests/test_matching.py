import warnings
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

from confound_controls import MatchResult, match_negatives, matching

# Far above what any test in this file needs (the busiest makes 39 queries).
_MAX_QUERIES = 1000


@pytest.fixture(autouse=True)
def tree_queries(monkeypatch):
    """The `k` of every neighbour query match_negatives makes, in order.

    It also stops a search that never ends: four #16 mutants (166, 167, 169 and
    171) looped forever once the pool ran out. Under them a test here now fails
    after `_MAX_QUERIES` queries instead of hanging the suite.
    """
    ks = []

    class RecordingTree(cKDTree):
        def query(self, x, k=1, **kwargs):
            ks.append(k)
            if len(ks) > _MAX_QUERIES:
                raise AssertionError(f"the neighbour search did not stop: {len(ks)} queries")
            return super().query(x, k=k, **kwargs)

    monkeypatch.setattr(matching, "cKDTree", RecordingTree)
    return ks


def test_one_to_one_match_when_the_pool_is_large_enough():
    rng = np.random.default_rng(0)
    pos = rng.normal(0, 1, (10, 2))
    neg = rng.normal(0, 1, (100, 2))
    res = match_negatives(pos, [f"n{i}" for i in range(100)], neg)
    assert res.complete
    assert res.n_matched == 10
    assert len(set(res.matched_ids)) == 10, "matching must be without replacement"


def test_an_exhausted_pool_is_reported_not_hidden():
    # The extracted original returned a short list and said nothing. A caller
    # comparing AUROC before and after matching could not tell a clean 1:1
    # design from one that quietly dropped a third of its positives.
    pos = np.arange(10, dtype=float).reshape(10, 1)
    neg = np.arange(3, dtype=float).reshape(3, 1)
    res = match_negatives(pos, ["a", "b", "c"], neg)
    assert not res.complete
    assert res.n_matched == 3
    assert len(res.unmatched_positions) == 7
    with pytest.raises(ValueError, match="matched only 3 of 10"):
        res.require_complete()


def test_require_complete_returns_self_when_complete():
    # Positive control for the raise above: the guard must also say YES, or a
    # harness that raised unconditionally would look identical.
    pos = np.zeros((2, 1))
    neg = np.zeros((5, 1))
    res = match_negatives(pos, list("abcde"), neg).require_complete()
    assert res.complete and res.n_matched == 2


@pytest.mark.parametrize("caliper", [None, 0.2])
@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_an_empty_negative_pool_matches_nothing_and_says_so(method, caliper):
    # Pinned whole: the counts are what a caller divides by, and #16 mutants that
    # set n_positives or n_pool to None, 0 or 1 here survived.
    res = match_negatives(np.zeros((3, 1)), [], np.zeros((0, 1)), method=method, caliper=caliper)
    assert res == MatchResult([], [0, 1, 2], n_positives=3, n_pool=0)
    assert not res.complete
    assert res.n_matched == 0


@pytest.mark.parametrize("caliper", [None, 0.2])
@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_no_positives_match_nothing_and_still_count_the_pool(method, caliper):
    res = match_negatives(
        np.zeros((0, 1)), list("abc"), np.zeros((3, 1)), method=method, caliper=caliper
    )
    assert res == MatchResult([], [], n_positives=0, n_pool=3)


def test_a_constant_confound_does_not_produce_nan_distances():
    # sd == 0 on a column would divide by zero, and nan distances match at
    # random -- which is indistinguishable from a successful match.
    pos = np.column_stack([np.arange(5.0), np.ones(5)])
    neg = np.column_stack([np.arange(20.0), np.ones(20)])
    res = match_negatives(pos, [f"n{i}" for i in range(20)], neg)
    assert res.complete
    assert not any(m is None for m in res.matched_ids)


def test_matching_picks_the_nearest_available_negative():
    # Behavioural, not just structural: a positive at 100 must take the
    # negative at 100, not an arbitrary one.
    pos = np.array([[100.0]])
    neg = np.array([[0.0], [100.0], [200.0]])
    res = match_negatives(pos, ["far_lo", "near", "far_hi"], neg)
    assert res.matched_ids == ["near"]


def test_shape_mismatches_raise():
    # Full messages, on arrays whose row and column counts differ: #16 mutant 33
    # reported neg_vecs.shape[1] as its row count and survived a square array.
    with pytest.raises(
        ValueError, match=r"^confound count differs: positives have 3, negatives have 2$"
    ):
        match_negatives(np.zeros((2, 3)), list("abcd"), np.zeros((4, 2)))
    with pytest.raises(ValueError, match=r"^neg_ids has 2 entries but neg_vecs has 4 rows$"):
        match_negatives(np.zeros((2, 3)), ["a", "b"], np.zeros((4, 3)))
    # Control: the same arrays with consistent shapes are matched.
    pos, neg = np.arange(6.0).reshape(2, 3), np.arange(12.0).reshape(4, 3)
    assert match_negatives(pos, list("abcd"), neg) == MatchResult(
        ["a", "b"], [], 2, 4, [0, 1], [0.0, 0.0]
    )


@pytest.mark.parametrize(
    ("pos_shape", "neg_shape"),
    [((3,), (4, 1)), ((3, 1), (4,)), ((3,), (4,)), ((3, 1, 1), (4, 1))],
)
def test_inputs_that_are_not_2d_are_refused_by_name(pos_shape, neg_shape):
    # One 1-D side is the case #16 mutant 15 (`or` -> `and`) let through, to
    # leak an IndexError from `.shape[1]`; the anchored, case-sensitive match
    # is what mutants 20-23 changed (a None message, a padded one, "2-d", and
    # the message in upper case).
    pos, neg = np.arange(3.0), np.arange(4.0)
    with pytest.raises(ValueError, match=r"^pos_vecs and neg_vecs must both be 2-D$"):
        match_negatives(pos.reshape(pos_shape), list("abcd"), neg.reshape(neg_shape))
    # Control: the same values as (n, 1) columns are matched.
    res = match_negatives(pos.reshape(-1, 1), list("abcd"), neg.reshape(-1, 1))
    assert res == MatchResult(["a", "b", "c"], [], 3, 4, [0, 1, 2], [0.0, 0.0, 0.0])


def test_an_unknown_method_is_refused_by_name():
    pos, neg = np.arange(3.0).reshape(-1, 1), np.arange(4.0).reshape(-1, 1)
    with pytest.raises(
        ValueError, match=r"^method must be one of \('nearest', 'propensity'\), got 'mahalanobis'$"
    ):
        match_negatives(pos, list("abcd"), neg, method="mahalanobis")
    # Control: both named methods run, and here agree pair for pair.
    for method in ("nearest", "propensity"):
        assert match_negatives(pos, list("abcd"), neg, method=method) == MatchResult(
            ["a", "b", "c"], [], 3, 4, [0, 1, 2], [0.0, 0.0, 0.0]
        )


def test_a_frame_mixing_bool_and_float_columns_is_matched_as_numbers():
    # pandas turns a frame that mixes bool and float columns into an OBJECT
    # array, and evaluate_confound passes exactly that (`df[columns].to_numpy()`).
    # match_negatives' float cast is what makes it numbers: #16 mutants 5, 7, 10
    # and 12 dropped the cast and survived because every other test passes floats.
    pos = pd.DataFrame({"gc": [0.375, 0.625], "coding": [True, False]}).to_numpy()
    neg = pd.DataFrame(
        {"gc": [0.375, 0.625, 0.375, 0.625], "coding": [False, False, True, True]}
    ).to_numpy()
    assert (pos.dtype, neg.dtype) == (object, object)  # the input this test exists for
    res = match_negatives(pos, list("wxyz"), neg)
    # "y" and "w" differ only in the bool column, so it is used, as 1.0 / 0.0.
    assert res == MatchResult(["y", "x"], [], 2, 4, [0, 1], [0.0, 0.0])
    assert res == match_negatives(pos.astype(float), list("wxyz"), neg.astype(float))


@pytest.mark.parametrize("method", ["nearest", "propensity"])
@pytest.mark.parametrize("which", ["pos_vecs", "neg_vecs"])
def test_complex_input_is_refused_not_cast_to_its_real_part(which, method):
    # Regression (#16): the float cast kept only the real part of complex input,
    # and numpy merely warns (ComplexWarning), so the pairs and distances came
    # from numbers the caller never passed, by either method. It is refused by
    # name, before the cast, as incremental_validity refuses it.
    arrays = {"pos_vecs": np.array([[2.0], [3.0]]), "neg_vecs": np.arange(4.0).reshape(-1, 1)}
    # Positive control: the same values, real, are matched.
    ok = match_negatives(arrays["pos_vecs"], list("abcd"), arrays["neg_vecs"], method=method)
    assert ok == MatchResult(["c", "d"], [], 2, 4, [0, 1], [0.0, 0.0])
    arrays[which] = arrays[which] + 3j
    msg = rf"^{which} is complex; casting it to float would drop the imaginary part$"
    with pytest.raises(ValueError, match=msg):
        match_negatives(arrays["pos_vecs"], list("abcd"), arrays["neg_vecs"], method=method)


def _object_array(rows, cell):
    """rows as an OBJECT array of cell(value): numpy keeps each cell as given."""
    out = np.empty(rows.shape, dtype=object)
    for index, value in np.ndenumerate(rows):
        out[index] = cell(value)
    return out


def _frame_with_a_bool_column(rows, cell):
    """A constant bool column beside an object column of cell(value)."""
    column = pd.Series([cell(value) for value in rows[:, 0]], dtype=object)
    return pd.DataFrame({"flag": np.ones(len(rows), dtype=bool), "x": column})


# Inputs whose dtype is object, so it says nothing about the cells: each with
# the cell type it holds for real values and for complex ones.
_OBJECT_HOLDERS = {
    "numpy-scalars": (_object_array, np.float64, np.complex128),
    "python-numbers": (_object_array, float, complex),
    "0-d-arrays": (_object_array, np.array, np.array),
    "frame-with-a-bool-column": (_frame_with_a_bool_column, np.float64, np.complex128),
}


@pytest.mark.parametrize("method", ["nearest", "propensity"])
@pytest.mark.parametrize("which", ["pos_vecs", "neg_vecs"])
@pytest.mark.parametrize("holder", list(_OBJECT_HOLDERS))
def test_complex_cells_of_an_object_array_are_refused_too(holder, which, method):
    # Regression (fail-loud audit): the check above asked np.iscomplexobj,
    # which reads only the dtype. Numpy complex scalars or 0-d arrays in an
    # object array -- what a DataFrame with a bool column beside a complex one
    # gives -- went on to the cast and were matched on their real parts with
    # only a ComplexWarning; Python's complex leaked the cast's bare TypeError.
    # propensity_logit has refused these since #31; match_negatives casts
    # before it calls propensity_logit, so it never saw them.
    build, real_cell, complex_cell = _OBJECT_HOLDERS[holder]
    rows = {"pos_vecs": np.array([[2.0], [3.0]]), "neg_vecs": np.arange(4.0).reshape(-1, 1)}
    args = {key: build(value, real_cell) for key, value in rows.items()}
    assert np.asarray(args[which]).dtype == object  # the input this test is about
    # Positive control: real cells in the same holder match exactly as floats do.
    as_float = {key: np.asarray(value, dtype=float) for key, value in args.items()}
    ok = match_negatives(args["pos_vecs"], list("abcd"), args["neg_vecs"], method=method)
    assert ok == match_negatives(
        as_float["pos_vecs"], list("abcd"), as_float["neg_vecs"], method=method
    )
    assert ok.matched_ids == ["c", "d"]
    args[which] = build(rows[which] + 3j, complex_cell)
    assert np.asarray(args[which]).dtype == object  # the dtype still shows nothing
    msg = rf"^{which} is complex; casting it to float would drop the imaginary part$"
    with pytest.raises(ValueError, match=msg):
        match_negatives(args["pos_vecs"], list("abcd"), args["neg_vecs"], method=method)


@pytest.mark.parametrize(
    "scale",
    [
        pytest.param([2.0**-30, 1.0], id="time/2**30"),
        pytest.param([1.0, 16.0], id="gc*16"),
        # Regression (#16): the SD squared each raw deviation. Time in units of
        # 2**600 ns deviates by ~1e-172 and its squares underflowed to 0, so the
        # column got sd == 0, was matched as if constant, and B came out at
        # distance 0.0. GC times 2**600 deviates by ~1e179 and its squares
        # overflowed, so sd == inf, the column dropped out, and A was picked.
        pytest.param([2.0**-600, 1.0], id="time/2**600-underflow"),
        pytest.param([1.0, 2.0**600], id="gc*2**600-overflow"),
    ],
)
def test_each_confound_is_centred_and_scaled_on_its_own_column(scale):
    # Two confounds on wildly different scales: when a sample was collected, in
    # epoch nanoseconds (~2**60), and its GC fraction. Each column is built so its
    # mean and SD are exact (2**60 and 2**30; 0.5 and 1/16), which makes every
    # standardised value below exact: z = (time - 2**60) / 2**30, (gc - 0.5) * 16.
    #   z (time, GC):  pos (1, 0) | A (1, -2)  B (0, 0)  C (0, 1)  D (0, 1)  E (-2, 0)
    # On per-column z-scores B is nearest, at exactly 1.0. Centring on one grand
    # mean (#16 mutant 107) rounds the GC column away next to 2**60, and one
    # grand SD (mutant 109) lets the nanoseconds drown it; both pick A instead.
    z = {"pos": (1, 0), "A": (1, -2), "B": (0, 0), "C": (0, 1), "D": (0, 1), "E": (-2, 0)}
    rows = {k: [2.0**60 + zt * 2.0**30, 0.5 + zg / 16] for k, (zt, zg) in z.items()}
    ids = list("ABCDE")
    pos, neg = np.array([rows["pos"]]), np.array([rows[k] for k in ids])
    res = match_negatives(pos, ids, neg)
    assert res == MatchResult(["B"], [], 1, 5, [0], [1.0])
    # The units of a confound do not matter: the same confounds in other units
    # give the identical result (power-of-two scales, so every value stays exact).
    assert match_negatives(pos * scale, ids, neg * scale) == res


@pytest.mark.parametrize(
    ("p", "n", "s"),
    [
        pytest.param(1.0, -1.0, 2.0**1023, id="deviation-2**1023"),
        pytest.param(1.5, -0.25, 2.0**1023, id="value+mean-overflows"),
        pytest.param(1.0, 0.0, 2.0**-1074, id="sd-below-the-smallest-float"),
    ],
)
def test_a_confound_at_either_end_of_the_float_range_is_still_standardised(p, n, s):
    # Regression (#16), out to the ends of the float range. One positive and one
    # negative standardise to exactly +1 and -1 (two values a, b: mean (a+b)/2,
    # SD |a-b|/2), so the pair is exactly 2.0 apart whatever power of two s
    # scales it by. In the column's own units the first two SDs overflowed
    # (sd == inf: 0.0 apart); the first also needs a scale that is not itself
    # inf, and in the second value + mean overflows though the mean does not.
    # The third SD, 2**-1075, is under the smallest float, so in the column's own
    # units it is 0 however it is computed and the column was matched as constant.
    expected = MatchResult(["n"], [], 1, 1, [0], [2.0])
    # Positive control: the same pair unscaled.
    assert match_negatives([[p]], ["n"], [[n]]) == expected
    assert match_negatives([[p * s]], ["n"], [[n * s]]) == expected


def test_a_pair_exactly_at_the_caliper_is_kept_and_one_ulp_outside_is_not():
    # Six positives at 0 and negatives at -2 and +2: mean 0 and SD exactly 1, so
    # every pair is exactly 2.0 apart. With the caliper at 2.0 the first positive
    # takes one negative; the second finds that one used, at exactly the caliper,
    # and must keep looking to find the other, also at exactly the caliper.
    # #16 mutant 179 (`<=` -> `<`) rejects both pairs; mutant 165 (`>` -> `>=`)
    # stops the second search at the used one. Which negative the first positive
    # takes is scipy's tie order, so the ids are compared as a set.
    pos, neg = np.zeros((6, 1)), np.array([[-2.0], [2.0]])
    for caliper in (2.0, np.nextafter(2.0, 3.0), None):
        res = match_negatives(pos, ["lo", "hi"], neg, caliper=caliper)
        assert sorted(res.matched_ids) == ["hi", "lo"], caliper
        assert (res.matched_positions, res.unmatched_positions) == ([0, 1], [2, 3, 4, 5])
        assert res.distances == [2.0, 2.0]
        assert (res.caliper, res.n_positives, res.n_pool) == (caliper, 6, 2)
    narrower = np.nextafter(2.0, 1.0)
    assert match_negatives(pos, ["lo", "hi"], neg, caliper=narrower) == MatchResult(
        [], [0, 1, 2, 3, 4, 5], 6, 2, caliper=narrower
    )


def test_the_neighbour_search_starts_at_one_neighbour_and_stops_as_soon_as_it_can(
    tree_queries,
):
    # The search's cost is part of its contract: one k=1 query when the nearest
    # negative is free; then k doubles, capped at the pool; and a caliper ends
    # the search once the furthest neighbour seen lies outside it, since no
    # unseen one can lie inside. #16 mutants that started at k=2 (133) or never
    # stopped at the caliper (160) returned the same pairs at a higher cost.
    #
    # Exhausted pool: positives 0..9, negatives 0..2. Positives 0-2 each take
    # their own negative with one query; 3-9 each ask for 1, 2, then all 3.
    res = match_negatives(
        np.arange(10.0).reshape(-1, 1), list("abc"), np.arange(3.0).reshape(-1, 1)
    )
    assert res == MatchResult(list("abc"), [3, 4, 5, 6, 7, 8, 9], 10, 3, [0, 1, 2], [0.0] * 3)
    assert tree_queries == [1, 1, 1] + [1, 2, 3] * 7
    # Caliper: the second positive's nearest negative is used and outside the
    # caliper, so one query settles that it has no match.
    tree_queries.clear()
    res = match_negatives([[0.0], [1.0]], ["near", "far"], [[0.0], [3.0]], caliper=0.5)
    assert res == MatchResult(["near"], [1], 2, 2, [0], [0.0], caliper=0.5)
    assert tree_queries == [1, 1]


@pytest.mark.parametrize("method", ["nearest", "propensity"])
@pytest.mark.parametrize("which", ["pos_vecs", "neg_vecs"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_a_non_finite_confound_is_refused_by_name(which, method, bad):
    # Regression (#39): one NaN or inf made the column's SD NaN, `sd > 0` is
    # False for NaN, so "propensity" dropped the confound as if constant and
    # matched every positive at distance 0 on an intercept-only model -- a
    # complete, selective match on nothing. "nearest" leaked scipy's KD-tree
    # error, which names no argument.
    arrays = {"pos_vecs": np.array([[2.0], [3.0]]), "neg_vecs": np.arange(4.0).reshape(-1, 1)}
    # Positive control: the same values, finite, are matched.
    ok = match_negatives(arrays["pos_vecs"], list("abcd"), arrays["neg_vecs"], method=method)
    assert ok == MatchResult(["c", "d"], [], 2, 4, [0, 1], [0.0, 0.0])
    arrays[which] = arrays[which].copy()
    arrays[which][1, 0] = bad
    msg = rf"^{which} has NaN or infinite values; a missing or infinite confound cannot be matched on$"
    with pytest.raises(ValueError, match=msg):
        match_negatives(arrays["pos_vecs"], list("abcd"), arrays["neg_vecs"], method=method)


# --- No confound columns. evaluate_confound refuses an empty column list (#36),
# but match_negatives itself took (n, 0) arrays: "nearest" handed them to the
# KD-tree, which leaked IndexError ("Out of bounds on buffer access"), and
# "propensity" fitted an intercept-only model and matched every positive at
# distance 0 -- complete and selective, on nothing.
_NO_CONFOUNDS = "pos_vecs and neg_vecs have no confound columns; there is nothing to match on"


@pytest.mark.parametrize("method", ["nearest", "propensity"])
@pytest.mark.parametrize(("n_pos", "n_neg"), [(4, 1), (2, 5), (3, 3), (0, 2)])
def test_no_confound_columns_is_refused_by_name(method, n_pos, n_neg):
    with pytest.raises(ValueError) as exc:
        match_negatives(
            np.zeros((n_pos, 0)), list(range(n_neg)), np.zeros((n_neg, 0)), method=method
        )
    assert str(exc.value) == _NO_CONFOUNDS
    # Positive control: the same rows with one confound match.
    pos, neg = np.arange(n_pos, dtype=float)[:, None], np.arange(n_neg, dtype=float)[:, None]
    result = match_negatives(pos + 0.1, list(range(n_neg)), neg, method="nearest")
    assert result.n_positives == n_pos and result.n_pool == n_neg


@pytest.mark.parametrize("value", [0.1, 0.7, 123.456])
def test_a_constant_confound_whose_mean_rounds_does_not_break_propensity_matching(value):
    # Regression: twelve copies of 0.1 do not average to exactly 0.1, so the
    # column's deviations were all one ulp rather than 0, its SD was not 0, and
    # the propensity model kept it as a constant beside the intercept and
    # refused the data as separated or collinear. "nearest" was unaffected: a
    # column that is the same constant in every row adds 0 to every distance.
    pos = np.array([[0.0], [1.0], [2.5], [1.5]])
    neg = np.array([[0.2], [1.1], [2.0], [3.0], [-1.0], [0.9], [1.4], [0.6]])
    ids = list("abcdefgh")
    assert np.full(12, value).mean() != value  # the input this test exists for
    for method in ("nearest", "propensity"):
        want = match_negatives(pos, ids, neg, method=method)  # positive control
        assert want.complete and want.selective
        got = match_negatives(
            np.insert(pos, 0, value, axis=1), ids, np.insert(neg, 0, value, axis=1), method=method
        )
        assert got == want, method


# Values on a 2**-2 grid, so the standardisation is exact at any power-of-two
# scale. In units of 2**1023 the first column's sum overflows (7.5 * 2**1023).
# The second's running sum stays inside (-2, 2) * 2**1023, so its mean is
# finite (-7/24 * 2**1023), but 1.75 * 2**1023 deviates from it by more than
# the largest float.
_SUM_OVERFLOWS = (
    np.array([[1.5], [1.0], [0.5], [1.25]]),
    np.array([[1.5], [0.25], [0.75], [-0.5], [0.5], [1.0], [-0.25], [0.0]]),
)
_DEVIATION_OVERFLOWS = (
    np.array([[1.75], [-1.0]]),
    np.array([[-1.0], [-1.0], [1.0], [-1.5]]),
)


@pytest.mark.parametrize("method", ["nearest", "propensity"])
@pytest.mark.parametrize(
    "groups", [_SUM_OVERFLOWS, _DEVIATION_OVERFLOWS], ids=["sum-overflows", "deviation-overflows"]
)
def test_a_confound_near_the_largest_float_is_still_standardised(groups, method):
    # Regression: the mean and the deviations from it were computed in the
    # confound's own units, where they overflow although every value is finite.
    # "nearest" then handed nan to the KD-tree, which leaked scipy's "data must
    # be finite"; "propensity" dropped the column as if constant and matched
    # every positive at distance 0 on an intercept-only model.
    pos, neg = groups
    ids = list("abcdefgh"[: len(neg)])
    scale = 2.0**1023
    with np.errstate(over="ignore"):  # the input this test is about
        stacked = np.r_[pos, neg] * scale
        assert np.isinf(stacked.sum()) or np.isinf(stacked - stacked.mean()).any()
    want = match_negatives(pos, ids, neg, method=method)  # positive control: unscaled
    assert want.complete and want.selective and max(want.distances) > 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an overflow on the way warns first
        got = match_negatives(pos * scale, ids, neg * scale, method=method)
    assert got == want


@pytest.mark.parametrize(("n_pos", "n_neg"), [(1, 1), (2, 2), (2, 6)])
def test_an_infinite_caliper_admits_every_pair_even_when_every_logit_is_equal(n_pos, n_neg):
    # Regression: the propensity caliper is caliper * SD(logit). With every
    # confound constant the model is intercept-only, every logit is the same,
    # and SD(logit) is 0, so an infinite caliper became inf * 0 = nan: every
    # comparison with nan is False, so no positive was matched and the caliper
    # applied was reported as nan. An infinite caliper excludes nothing.
    pos, neg = np.ones((n_pos, 1)), np.ones((n_neg, 1))
    ids = list(range(n_neg))
    want = match_negatives(pos, ids, neg, method="propensity")  # positive control: no caliper
    assert want.complete and want.distances == [0.0] * n_pos
    got = match_negatives(pos, ids, neg, method="propensity", caliper=float("inf"))
    assert got == MatchResult(
        want.matched_ids, [], n_pos, n_neg, want.matched_positions, want.distances, float("inf")
    )
    # A finite caliper is still a width of 0 on a logit with no spread, which
    # pairs at distance 0 pass.
    finite = match_negatives(pos, ids, neg, method="propensity", caliper=0.2)
    assert finite == MatchResult(
        want.matched_ids, [], n_pos, n_neg, want.matched_positions, want.distances, 0.0
    )


@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_a_caliper_of_any_real_number_type_gives_the_float_caliper_match(method):
    # A caliper is compared and multiplied, never cast, so any real number the
    # arithmetic takes is a caliper. The infinite-caliper check above was first
    # written with np.isinf, which refuses a Fraction, and "propensity" leaked
    # numpy's TypeError for a caliper it had always accepted.
    pos = [[0.0], [1.0], [2.5]]
    neg = [[0.2], [1.1], [2.0], [3.0], [-1.0], [0.9]]
    want = match_negatives(pos, list("abcdef"), neg, method=method, caliper=0.2)
    assert want.unmatched_positions  # positive control: this caliper excludes someone
    for caliper in (Fraction(1, 5), np.float32(0.2), np.array(0.2)):
        got = match_negatives(pos, list("abcdef"), neg, method=method, caliper=caliper)
        assert (got.matched_ids, got.unmatched_positions) == (
            want.matched_ids,
            want.unmatched_positions,
        ), type(caliper)


@pytest.mark.parametrize("caliper", ["0.2", b"0.2", [0.2], np.array([0.2]), 0.2j], ids=repr)
def test_a_caliper_that_is_not_a_real_number_is_refused_by_type(caliper):
    # A str leaked "'>' not supported between instances of 'str' and 'int'"; a
    # complex number the same; a one-element array or list matched with an
    # array for a caliper. Every real type above is still a caliper.
    with pytest.raises(TypeError) as exc:
        match_negatives([[0.0]], ["a", "b"], [[0.0], [1.0]], caliper=caliper)
    assert str(exc.value) == (
        f"caliper must be a real number or None, got {type(caliper).__name__} {caliper!r}"
    )
    # Positive control: the same caliper as a float matches.
    assert match_negatives([[0.0]], ["a", "b"], [[0.0], [1.0]], caliper=0.2).matched_ids == ["a"]


def test_negative_ids_that_are_unordered_or_unhashable_are_refused_by_name():
    pos, neg = [[0.0]], [[0.0], [1.0]]
    # Positive controls: every ordered container of distinct hashable ids,
    # dict keys (insertion-ordered) among them, pairs ids with rows by position.
    for ids in (["a", "b"], ("a", "b"), np.array(["a", "b"]), {"a": 0, "b": 1}.keys()):
        assert match_negatives(pos, ids, neg).matched_ids == ["a"], type(ids)
    unordered = "neg_ids must be ordered like neg_vecs' rows (a list, tuple or array), got an "
    for ids in ({"a", "b"}, frozenset({"a", "b"})):
        with pytest.raises(TypeError) as exc:
            match_negatives(pos, ids, neg)
        assert str(exc.value) == unordered + f"unordered {type(ids).__name__}"
    with pytest.raises(TypeError) as exc:
        match_negatives(pos, ["a", ["b"]], neg)
    assert str(exc.value) == (
        "neg_ids must be hashable, got list ['b']; a matched id is looked up by its hash"
    )
    with pytest.raises(ValueError) as exc:
        match_negatives([[0.0], [1.0]], ["a", 1, "a", 1.0], [[0.0], [1.0], [2.0], [3.0]])
    assert str(exc.value) == (
        "neg_ids has duplicate ids ['a', 1.0]; each negative needs an id of its own, "
        "or a matched id cannot say which it is"
    )


@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_equal_negatives_are_taken_in_the_order_they_are_listed(method):
    # Four positives at 0 and four negatives at 0 among others: the four are
    # one point to the search, with four copies, taken in the order listed.
    pos = np.array([[0.0], [0.0], [0.0], [0.0], [9.0]])
    neg = np.array([[0.0], [9.0], [0.0], [0.0], [0.0], [8.0]])
    res = match_negatives(pos, list("axbcdy"), neg, method=method)
    assert res.matched_ids[:4] == list("abcd")
    assert res.distances[:4] == [0.0] * 4
    # Positive control: the positive at 9 takes the negative at 9.
    assert (res.matched_ids[4], res.distances[4], res.complete) == ("x", 0.0, True)


def _greedy(pos_d, neg_d, order, limit):
    """Greedy 1:1 matching by brute force on precomputed 1-D distances:
    each positive, in `order`, takes the nearest free negative, the first
    listed of equals; one with none within `limit` is left unmatched."""
    free, picks = list(range(len(neg_d))), {}
    for i in order:
        if not free:
            break
        j = min(free, key=lambda j: (abs(pos_d[i] - neg_d[j]), j))
        if limit is None or abs(pos_d[i] - neg_d[j]) <= limit:
            picks[int(i)] = j
            free.remove(j)
    return picks


@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_a_pool_full_of_copies_matches_as_brute_force_greedy_does(tree_queries, method):
    # The search holds equal negatives as one point with a count of free copies.
    # Against brute force on pools built from a few continuous values, each
    # repeated (no two distinct values are equally far from a positive, so the
    # answer is unique), it gives the same pairs, in pools smaller and larger
    # than the positive set, and with ties among the positives too.
    rng = np.random.RandomState(4)
    n_ok = 0
    for trial in range(60):
        tree_queries.clear()
        values = rng.normal(size=rng.randint(1, 6))
        neg = values[rng.randint(len(values), size=rng.randint(1, 25))].reshape(-1, 1)
        pos = rng.normal(size=rng.randint(1, 12))
        pos = pos[rng.randint(len(pos), size=rng.randint(1, 15))].reshape(-1, 1)
        if method == "nearest":
            pos_d, neg_d, order, limit, caliper = pos[:, 0], neg[:, 0], range(len(pos)), None, None
        else:
            try:
                pos_d, neg_d = matching.propensity_logit(pos, neg)
            except ValueError:  # separated: no propensity score exists
                continue
            order = np.argsort(-pos_d, kind="stable")
            caliper = [None, 0.3][trial % 2]
            limit = None if caliper is None else caliper * np.r_[pos_d, neg_d].std(ddof=1)
        want = _greedy(pos_d, neg_d, order, limit)
        res = match_negatives(pos, list(range(len(neg))), neg, method=method, caliper=caliper)
        assert dict(zip(res.matched_positions, res.matched_ids)) == want, trial
        assert res.unmatched_positions == [i for i in range(len(pos)) if i not in want]
        n_ok += 1
    assert n_ok >= 30  # positive control: most pools were fitted and compared

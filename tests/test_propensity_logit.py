"""propensity_logit against answers known exactly, not to within a tolerance.

24 of its mutants survived the nightly run (#16). The MatchIt comparison in
test_balance.py allows 1e-6, and on that data an uncentred or mis-scaled
design matrix changes only rounding. No test passed a constant column, an
object array, an empty group or a singular Hessian, and refusals were matched
on a substring. So these tests use inputs whose answer is known in closed
form, or transforms that are exact in floating point; they compare bit for
bit where the arithmetic allows, and match each refusal's whole message.
"""

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linprog

from confound_controls import matching, propensity_logit

NEEDS_BOTH = "a propensity model needs both positives and negatives"
NO_PROPENSITY_SCORE = (
    "the propensity model did not converge: the confounds separate positives "
    "from negatives (almost) perfectly, or are collinear. With no overlap "
    "there is no negative that resembles a positive on these confounds, so "
    "matching cannot control for them."
)


def _whole(message):
    return "^" + re.escape(message) + "$"


# One binary confound. Positives are 3:1 at x=1 and 1:3 at x=0, negatives the
# reverse. Two levels and two parameters make the fit saturated, so each
# sample's logit is its level's log-odds: +log 3 at x=1, -log 3 at x=0.
BIN_POS = np.array([[1.0], [1.0], [1.0], [0.0]])
BIN_NEG = np.array([[1.0], [0.0], [0.0], [0.0]])
LOG3 = float(np.log(3.0))


def _assert_binary_fit(pos_logit, neg_logit):
    assert pos_logit == pytest.approx([LOG3, LOG3, LOG3, -LOG3], rel=0, abs=1e-12)
    assert neg_logit == pytest.approx([LOG3, -LOG3, -LOG3, -LOG3], rel=0, abs=1e-12)


def _assert_identical(got, want):
    np.testing.assert_array_equal(got[0], want[0], strict=True)
    np.testing.assert_array_equal(got[1], want[1], strict=True)


def _dyadic_groups():
    """64 positives and 192 negatives on two overlapping confounds.

    Every value sits on a 2**-10 grid below 8 in magnitude, and n = 256 is a
    power of two. So every sum, mean and centred value the fit computes is
    exact, and stays exact after scaling by a power of two or shifting by
    2**30: the standardised design matrix is then the same bits, and so is
    every logit computed from it.
    """
    rs = np.random.RandomState(0)  # a frozen stream; any draw keeps the property
    pos = np.round(rs.normal(0.5, 1.0, (64, 2)) * 1024) / 1024
    neg = np.round(rs.normal(0.0, 1.0, (192, 2)) * 1024) / 1024
    assert np.abs(np.r_[pos, neg]).max() < 8
    return pos, neg


def test_a_binary_confound_gets_the_log_odds_of_each_level():
    pos_logit, neg_logit = propensity_logit(BIN_POS, BIN_NEG)
    assert (pos_logit.dtype, neg_logit.dtype) == (np.float64, np.float64)
    _assert_binary_fit(pos_logit, neg_logit)


@pytest.mark.parametrize(
    "scale, shift",
    [
        (2.0**-20, 0.0),
        (2.0**20, 0.0),
        (1.0, 2.0**30),
        (1.0, -(2.0**30)),
        # Regression: the SD squared each raw deviation, as match_negatives'
        # did before #33. Deviations of ~2**-1000 square to 0, so both
        # confounds were dropped as constant and every sample got the same
        # logit; deviations of ~2**1000 square to inf, so both standardised to
        # 0, the Hessian was singular, and the fit was refused as separated.
        (2.0**-1000, 0.0),
        (2.0**1000, 0.0),
    ],
    ids=[
        "micro-units",
        "mega-units",
        "far-origin",
        "far-negative-origin",
        "squares-underflow",
        "squares-overflow",
    ],
)
def test_the_logit_does_not_depend_on_the_units_or_origin_of_the_confounds(scale, shift):
    # The design is standardised, so rescaling or shifting a confound cannot
    # change a fitted logit. Here the transform is exact, so neither can its
    # rounding: equal bits. A design that skipped centring (`x + mu`) is all
    # but collinear with the intercept at a distant origin. One that multiplied
    # by the spread (`* sd`) puts each coefficient in units of 1/sd**2, so in
    # micro-units Newton's step never gets below its 1e-10 tolerance.
    pos, neg = _dyadic_groups()
    want = propensity_logit(pos, neg)
    assert want[0].mean() > want[1].mean()  # a real fit, not a constant
    _assert_identical(propensity_logit(pos * scale + shift, neg * scale + shift), want)


def test_a_constant_confound_is_dropped_not_divided_by_its_zero_spread():
    # It carries no information and is collinear with the intercept. Kept, it
    # standardises to 0/0 = nan, and the fit refuses data it should accept.
    pos, neg = _dyadic_groups()
    want = propensity_logit(pos, neg)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 0/0 warns before it makes a nan
        got = propensity_logit(np.insert(pos, 1, 7.0, axis=1), np.insert(neg, 1, 7.0, axis=1))
    _assert_identical(got, want)


def test_a_frame_with_a_boolean_column_gives_the_float64_logits():
    # pandas has no common numeric dtype for a bool and a float column, so the
    # frame converts to an OBJECT array. Only the float cast makes numbers of
    # it: uncast, numpy cannot take the square root of an object array, and a
    # cast dropped on either side leaves the stacked matrix object.
    pos, neg = _dyadic_groups()

    def frame(a):
        return pd.DataFrame({"flag": a[:, 0] > 0, "x": a[:, 1]})

    assert np.asarray(frame(pos)).dtype == object  # the input the cast exists for
    want = propensity_logit(frame(pos).to_numpy(dtype=float), frame(neg).to_numpy(dtype=float))
    _assert_identical(propensity_logit(frame(pos), frame(neg)), want)


@pytest.mark.parametrize("empty", ["positives", "negatives", "both"])
def test_an_empty_group_is_refused_with_the_whole_message(empty):
    _assert_binary_fit(*propensity_logit(BIN_POS, BIN_NEG))  # positive control
    none = np.empty((0, 1))
    pos = none if empty in ("positives", "both") else BIN_POS
    neg = none if empty in ("negatives", "both") else BIN_NEG
    # One empty group is the case that matters: a one-class fit never
    # converges either, so it would still raise, with the wrong reason.
    with pytest.raises(ValueError, match=_whole(NEEDS_BOTH)):
        propensity_logit(pos, neg)


# The binary data above, each with one defect that leaves no propensity score.
NO_SCORE = {
    # Every positive above every negative: the likelihood has no maximum.
    "separated": (np.ones((4, 1)), np.zeros((4, 1))),
    # The confound twice: the Hessian is singular and np.linalg.solve raises
    # LinAlgError (exactly: x is 0/1, so every sum in it is exact).
    "collinear": (np.hstack([BIN_POS, BIN_POS]), np.hstack([BIN_NEG, BIN_NEG])),
    # Separated except for a tie at 1: no maximum either, but the gradient
    # underflows to 0 and Newton converges, on a largest logit of 71.
    "separated-but-for-ties": (
        np.array([[1.0], [1.0], [2.0], [2.0], [2.0]]),
        np.array([[1.0], [1.0], [0.0], [0.0], [0.0], [0.0]]),
    ),
}


@pytest.mark.parametrize("case", list(NO_SCORE))
def test_no_propensity_score_is_refused_with_the_whole_message(case):
    _assert_binary_fit(*propensity_logit(BIN_POS, BIN_NEG))  # the data without the defect
    pos, neg = NO_SCORE[case]
    with pytest.raises(ValueError, match=_whole(NO_PROPENSITY_SCORE)):
        propensity_logit(pos, neg)


def test_one_positive_far_beyond_every_negative_is_fitted():
    # The classes overlap at 0 and 1, so the maximum exists, and one logit past
    # _LOGIT_LIMIT is no reason to refuse it. This was pinned as a refusal.
    pos, neg = np.vstack([BIN_POS, [[64.0]]]), BIN_NEG
    pos_logit, neg_logit = propensity_logit(pos, neg)
    assert pos_logit.max() == pos_logit[-1] > matching._LOGIT_LIMIT
    # It is the maximum: the score equations hold, on logits linear in x.
    x, logit = np.vstack([pos, neg])[:, 0], np.r_[pos_logit, neg_logit]
    residual = np.r_[np.ones(len(pos)), np.zeros(len(neg))] - 1 / (1 + np.exp(-logit))
    assert residual.sum() == pytest.approx(0, abs=1e-9)
    assert (residual * x).sum() == pytest.approx(0, abs=1e-9)
    slope = pos_logit[0] - pos_logit[3]
    np.testing.assert_allclose(logit, pos_logit[3] + slope * x, rtol=1e-12)


def _has_no_maximum(pos, neg):
    """Exact: some direction puts no sample on the wrong side and one on the right."""
    x = np.vstack([pos, neg])
    x = (x - x.mean(0)) / x.std(0)
    signed = np.c_[np.ones(len(x)), x] * np.r_[np.ones(len(pos)), -np.ones(len(neg))][:, None]
    best = linprog(-signed.sum(0), A_ub=-signed, b_ub=np.zeros(len(x)), bounds=(-1, 1))
    assert best.status == 0
    return -best.fun > 1e-7


def test_a_fit_is_refused_exactly_when_no_maximum_exists():
    # Against a linear program that knows nothing of Newton or of logits. Half
    # the sets are separated with ties on the boundary, half overlap with one
    # extreme positive: what a bare limit on the logit cannot tell apart.
    refused, extreme = [], 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        size, d = (int(rng.integers(6, 25)), int(rng.integers(6, 40))), int(rng.integers(1, 4))
        if seed % 2:
            pos, neg = (rng.integers(0, 4, (n, d)).astype(float) for n in size)
            pos[:, 0], neg[:, 0] = np.maximum(pos[:, 0], 2), np.minimum(neg[:, 0], 2)
        else:
            pos, neg = rng.normal(0.5, 1, (size[0], d)), rng.normal(0, 1, (size[1], d))
            pos[0, 0] = rng.choice([5.0, 20.0, 80.0, 300.0])
        try:
            extreme += np.abs(np.concatenate(propensity_logit(pos, neg))).max() > 30
            refused.append(False)
        except ValueError as e:
            assert str(e) == NO_PROPENSITY_SCORE
            refused.append(True)
        assert refused[-1] == _has_no_maximum(pos, neg), seed
    # Positive control: both answers occur, and fits past the limit among them.
    assert 90 < sum(refused) < 110 and extreme > 20


def test_a_logit_exactly_at_the_limit_holds_the_fit_and_one_ulp_past_it_does_not(monkeypatch):
    # Past the limit a sample no longer holds the coefficients in place. No fit
    # lands on a logit of exactly 30.0, so move the limit to where one
    # does. With identical groups the first Newton step is exactly zero (x is
    # 0/1, so every sum is exact), so every logit is exactly 0.0, the start.
    same = np.array([[0.0], [1.0]])
    zeros = (np.zeros(2), np.zeros(2))
    _assert_identical(propensity_logit(same, same), zeros)
    monkeypatch.setattr(matching, "_LOGIT_LIMIT", 0.0)
    _assert_identical(propensity_logit(same, same), zeros)
    monkeypatch.setattr(matching, "_LOGIT_LIMIT", np.nextafter(0.0, -1.0))
    with pytest.raises(ValueError, match=_whole(NO_PROPENSITY_SCORE)):
        propensity_logit(same, same)


@pytest.mark.parametrize("name", ["pos_vecs", "neg_vecs"])
def test_complex_input_is_refused_not_cast_to_its_real_part(name):
    # Regression (#16): np.asarray(..., dtype=float) kept only the real part of
    # complex input, with nothing but a numpy ComplexWarning. Confounds whose
    # imaginary part alone separated the classes got the moderate fit of their
    # real part, where the same numbers as two real columns are refused.
    args = {"pos_vecs": BIN_POS, "neg_vecs": BIN_NEG}
    _assert_binary_fit(*propensity_logit(**args))  # positive control: the real values
    args[name] = args[name] + 1j
    message = f"{name} is complex; casting it to float would drop the imaginary part"
    with pytest.raises(ValueError, match=_whole(message)):
        propensity_logit(**args)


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
OBJECT_HOLDERS = {
    "numpy-scalars": (_object_array, np.float64, np.complex128),
    "python-numbers": (_object_array, float, complex),
    "0-d-arrays": (_object_array, np.array, np.array),
    "frame-with-a-bool-column": (_frame_with_a_bool_column, np.float64, np.complex128),
}


@pytest.mark.parametrize("name", ["pos_vecs", "neg_vecs"])
@pytest.mark.parametrize("holder", list(OBJECT_HOLDERS))
def test_complex_cells_of_an_object_array_are_refused_too(holder, name):
    # Regression (review of #31): the check above asked np.iscomplexobj, which
    # reads only the dtype. Numpy's complex scalars and 0-d arrays in an object
    # array went on to the cast and were truncated with only a ComplexWarning,
    # as before the fix; Python's complex leaked the cast's bare TypeError.
    build, real_cell, complex_cell = OBJECT_HOLDERS[holder]
    rows = {"pos_vecs": BIN_POS, "neg_vecs": BIN_NEG}
    args = {key: build(value, real_cell) for key, value in rows.items()}
    assert np.asarray(args[name]).dtype == object  # the input this test is about
    _assert_binary_fit(*propensity_logit(**args))  # positive control: real cells
    args[name] = build(rows[name] + 1j, complex_cell)
    assert np.asarray(args[name]).dtype == object  # the dtype still shows nothing
    message = f"{name} is complex; casting it to float would drop the imaginary part"
    with pytest.raises(ValueError, match=_whole(message)):
        propensity_logit(**args)


@pytest.mark.parametrize("name", ["pos_vecs", "neg_vecs"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_a_non_finite_confound_is_refused_not_dropped_as_constant(name, bad):
    # Regression (#39): one NaN or inf made the column's SD NaN, `sd > 0` is
    # False for NaN, and the column was dropped as if constant: every sample got
    # the same intercept-only logit and nothing said so.
    args = {"pos_vecs": BIN_POS, "neg_vecs": BIN_NEG}
    _assert_binary_fit(*propensity_logit(**args))  # positive control: the finite values
    args[name] = args[name].copy()
    args[name][0, 0] = bad
    message = (
        f"{name} has NaN or infinite values; a missing or infinite confound cannot be matched on"
    )
    with pytest.raises(ValueError, match=_whole(message)):
        propensity_logit(**args)


def test_no_confound_columns_is_refused_by_name():
    # Regression: (n, 0) groups fitted an intercept-only model and returned one
    # logit for every sample, which match_negatives then matched at distance 0.
    with pytest.raises(ValueError) as exc:
        propensity_logit(np.zeros((2, 0)), np.zeros((3, 0)))
    assert str(exc.value) == (
        "pos_vecs and neg_vecs have no confound columns; there is nothing to match on"
    )
    # Positive control: one overlapping confound fits.
    pos_logit, neg_logit = propensity_logit([[0.0], [1.0], [2.0]], [[0.5], [1.5], [-1.0]])
    assert pos_logit.shape == (3,) and neg_logit.shape == (3,)


@pytest.mark.parametrize("value", [0.1, 0.7, 123.456])
def test_a_constant_confound_whose_mean_rounds_is_still_dropped(value):
    # Regression: a column was judged constant by `sd == 0`, computed from its
    # floating-point mean. 256 copies of 0.1 do not sum to exactly 256 * 0.1, so
    # the mean was off by an ulp, every deviation was that ulp, and the column
    # standardised to a nonzero constant collinear with the intercept: the fit
    # refused the data as "separate ... or collinear". 7.0 (the test above) has
    # an exact mean, so it never showed.
    pos, neg = _dyadic_groups()
    stacked = np.full(len(pos) + len(neg), value)
    assert stacked.mean() != value  # the input this test exists for
    want = propensity_logit(pos, neg)
    got = propensity_logit(np.insert(pos, 1, value, axis=1), np.insert(neg, 1, value, axis=1))
    _assert_identical(got, want)
    # Positive control: the column with one positive and one negative moved off
    # the constant is kept (each level holds both classes, so nothing
    # separates), and it moves the fit.
    varied_pos, varied_neg = np.insert(pos, 1, value, axis=1), np.insert(neg, 1, value, axis=1)
    varied_pos[0, 1] = varied_neg[0, 1] = 2 * value
    assert not np.array_equal(propensity_logit(varied_pos, varied_neg)[0], want[0])


def test_a_confound_whose_sum_overflows_is_still_fitted():
    # Regression: the column mean was taken in the confound's own units, and
    # 256 values out at 2**1020 sum past the largest float, so the mean was
    # inf, every standardised value nan, `sd > 0` False, and the confound was
    # dropped: every sample got the intercept-only logit and nothing said so.
    # Scaling by 2**1020 is exact, so the logits must be the same bits.
    pos, neg = _dyadic_groups()
    want = propensity_logit(pos, neg)
    scale = 2.0**1020
    with np.errstate(over="ignore"):
        assert np.isinf((np.r_[pos, neg] * scale).sum(0)).any()  # the input this test is about
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an overflow on the way warns first
        got = propensity_logit(pos * scale, neg * scale)
    _assert_identical(got, want)


@pytest.mark.parametrize(("n_pos_cols", "n_neg_cols"), [(2, 1), (1, 3)])
def test_groups_with_different_confound_counts_are_refused_by_name(n_pos_cols, n_neg_cols):
    # Regression: match_negatives refuses this by name, but propensity_logit
    # handed the arrays to np.vstack, which leaked numpy's "all the input array
    # dimensions except for the concatenation axis must match exactly".
    pos = np.column_stack([BIN_POS] * n_pos_cols)
    neg = np.column_stack([BIN_NEG] * n_neg_cols)
    message = f"confound count differs: pos_vecs has {n_pos_cols}, neg_vecs has {n_neg_cols}"
    with pytest.raises(ValueError, match=_whole(message)):
        propensity_logit(pos, neg)
    # Positive control: the same groups with matching confound counts fit.
    _assert_binary_fit(*propensity_logit(pos[:, :1], neg[:, :1]))

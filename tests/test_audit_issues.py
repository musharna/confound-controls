"""Audit of the open GitHub issues that describe bugs: one reproduction each.

Open issues read on 2026-12-15:

- #39 "fuzz: 1 crash(es) found 2026-12-12" describes three defects:
  knockout_span crashing on float start/end, sample_control_span leaking
  AttributeError for an unsupported rng, and NaN confounds/scores reaching
  scipy/scikit-learn instead of the library's own checks. All three are fixed
  on master (447e3f0). The first block below pins the issue's own repros, run
  as the issue wrote them. Each was seen to fail on 447e3f0^ for the reason
  the issue gives, except the NaN-score case: the issue judged scikit-learn's
  own refusal there adequate, so that test guards it and passes on both.
- #16 "nightly: N surviving mutants" lists untested lines, not wrong
  behaviour, so it has no reproduction here.

The second block is the issue's crash class: a plausible argument at a public
entry point raising an error the library did not raise and that does not
name the argument. Fuzzing every public entry point the way the issue
describes found five such defects on master. #46 (on master since) fixed
two: a NaN/NaT group label and a negative shuffle `attempts`, whose tests are
now ordinary. Each one still open is a strict xfail whose `raises=` is the
exception the defect throws today, so a different exception is reported as a
failure, not as the expected one. Every test runs its positive control before
the failing call.
"""

import random
import re

import numpy as np
import pytest

from confound_controls import (
    GroupedDelta,
    ShuffleResult,
    ablation_control,
    bootstrap_auroc,
    dinucleotide_shuffle,
    grouped_delta_ci,
    incremental_validity,
    knockout_span,
    match_negatives,
    paired_delta_auroc,
    propensity_logit,
    sample_control_span,
)

# Twenty alternating labels and evenly spaced scores: AUROC is exactly 0.55
# (110 of the 200 positive/negative pairs are ordered correctly).
Y = np.array([0, 1] * 10)
P = np.arange(20) / 20.0
P_OTHER = P[::-1].copy()

# Ten observations in ten groups for the cluster bootstrap; the mean delta is 4.5.
REAL = np.arange(10.0)
KO = np.zeros(10)
GROUPS = np.arange(10.0)

# The shuffle's input: seed 0 shuffles it on the second attempt.
SHUFFLEABLE = "ACGTTGCAACGTAGGCTA"


# --------------------------------------------------------------------------
# #39, as reported: each repro now gets the library's own named refusal.
# --------------------------------------------------------------------------


def test_issue_39_crash_1_knockout_span_float_bounds_are_refused_by_name():
    # The issue's repro, verbatim. Before 447e3f0 the 0 <= start < end check
    # passed 2.0 and the slice then raised "slice indices must be integers or
    # None or have an __index__ method".
    with pytest.raises(
        TypeError,
        match="^"
        + re.escape(
            "start must be an integer, got float 2.0; "
            "positions and counts are not rounded or truncated"
        )
        + "$",
    ):
        knockout_span("ABCDEFGHIJ", 2.0, 5.0, 0)
    # Positive control: the same span as integers is a valid knockout. "CDE"
    # has one Eulerian path, so the result is unchanged after one attempt.
    assert knockout_span("ABCDEFGHIJ", 2, 5, 0) == ShuffleResult("ABCDEFGHIJ", False, 1)
    # The issue's example caller: a bound from np.searchsorted is a numpy
    # integer, which is a position, and knocks out exactly what an int does.
    start = np.searchsorted([0, 1, 2, 3], 2)
    assert isinstance(start, np.integer)
    assert start == 2
    expected = ShuffleResult("ACGCAACGGTTGTAGCTA", True, 3)
    assert knockout_span(SHUFFLEABLE, 2, 16, 0) == expected
    assert knockout_span(SHUFFLEABLE, start, np.int64(16), 0) == expected


def test_issue_39_observation_1_an_rng_with_no_known_protocol_names_the_three_kinds():
    # Before 447e3f0: "AttributeError: 'X' object has no attribute 'randint'".
    class X:
        pass

    with pytest.raises(
        TypeError,
        match="^"
        + re.escape(
            "rng must be a numpy.random.Generator, numpy.random.RandomState or random.Random, got X"
        )
        + "$",
    ):
        sample_control_span(100, 10, [(0, 50)], X())
    # Positive control: each of the three named kinds places a span clear of
    # the real one. The stdlib draw is pinned exactly.
    assert sample_control_span(100, 10, [(0, 50)], random.Random(0)) == (
        sample_control_span(100, 10, [(0, 50)], random.Random(0))
    )
    assert sample_control_span(100, 10, [(0, 50)], random.Random(0)).start == 53
    for rng in (np.random.default_rng(0), np.random.RandomState(0), random.Random(0)):
        span = sample_control_span(100, 10, [(0, 50)], rng)
        assert span.disjoint
        assert 50 <= span.start <= 90


@pytest.mark.parametrize("method", ["nearest", "propensity"])
@pytest.mark.parametrize("bad", [np.nan, np.inf], ids=["nan", "inf"])
def test_issue_39_observation_2_a_non_finite_confound_is_refused_by_name(method, bad):
    # The issue thought scipy's own "data must be finite" was fine. It was
    # not: under "propensity" a NaN made the column's SD NaN, `sd > 0`
    # dropped the column as constant, and every positive matched at distance
    # 0, silently (fixed in 447e3f0).
    pos = np.array([[0.0], [1.0], [2.0]])
    neg = np.array([[0.1], [5.0], [1.1], [9.0], [2.2]])
    ids = list("abcde")
    # Positive control: finite confounds match each positive to its nearest negative.
    good = match_negatives(pos, ids, neg, method=method)
    assert good.matched_ids == ["a", "c", "e"]
    assert good.complete
    assert good.selective
    poisoned = pos.copy()
    poisoned[1, 0] = bad
    with pytest.raises(
        ValueError,
        match="^"
        + re.escape(
            "pos_vecs has NaN or infinite values; a missing or infinite confound cannot be "
            "matched on"
        )
        + "$",
    ):
        match_negatives(poisoned, ids, neg, method=method)


def test_issue_39_observation_2_a_nan_score_never_becomes_an_interval():
    # The issue's other half: bootstrap_auroc leaves a NaN score to
    # scikit-learn, whose message the issue judged clear enough. What
    # matters is that a NaN raises at all. An interval built from it
    # would be no measurement.
    p = P.copy()
    p[3] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        bootstrap_auroc(Y, p, n=200, seed=3)
    # Positive control: the finite scores give the exact AUROC, inside its interval.
    ci = bootstrap_auroc(Y, P, n=200, seed=3)
    assert ci.point == 0.55
    assert ci.lo < 0.55 < ci.hi


# --------------------------------------------------------------------------
# #39's crash class: strict xfails while open, ordinary tests once fixed.
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("missing", "labelled"),
    [
        pytest.param(np.r_[np.arange(9.0), np.nan], np.arange(10.0), id="float-nan"),
        pytest.param(
            np.array(["NaT"] + [f"2020-01-0{i}" for i in range(1, 10)], dtype="datetime64[D]"),
            np.array(
                ["2020-01-10"] + [f"2020-01-0{i}" for i in range(1, 10)], dtype="datetime64[D]"
            ),
            id="datetime-nat",
        ),
    ],
)
def test_grouped_delta_ci_refuses_or_counts_a_missing_group_label(missing, labelled):
    # Before #46, np.unique kept one NaN, `groups == nan` matched nothing, and
    # the dict keyed by that NaN could not be looked up again with the fresh
    # NaN scalar rng.choice drew, so KeyError: np.float64(nan). A pandas float
    # column with one missing family was enough to hit it. #46 decided that
    # every NaN label is one family (the docstring says so), as
    # test_audit_apimisuse and test_audit_numerics accept. Either fix ends the
    # crash class: refuse by name, or count the missing family as one family,
    # in which case the interval is exactly that of the same rows with the
    # missing label spelled as a real one that sorts where NaN/NaT sort (last).
    # Positive control: the same rows with every group labelled give the
    # exact mean.
    good = grouped_delta_ci(REAL, KO, GROUPS, n=200)
    assert isinstance(good, GroupedDelta)
    assert good.mean == 4.5
    assert good.n_groups == 10
    try:
        got = grouped_delta_ci(REAL, KO, missing, n=200)
    except ValueError as err:
        assert re.search(r"\bgroups\b", str(err)), str(err)
        return
    assert got == grouped_delta_ci(REAL, KO, labelled, n=200)
    assert (got.mean, got.n_groups) == (4.5, 10)


def _int_seed_and_float_seed_cases():
    # call(seed) for every public entry point that seeds numpy or scikit-learn.
    conf = np.c_[P]
    return [
        pytest.param(lambda s: bootstrap_auroc(Y, P, n=50, seed=s), id="bootstrap_auroc"),
        pytest.param(
            lambda s: ablation_control(Y, P, P_OTHER, n=50, seed=s), id="ablation_control"
        ),
        pytest.param(
            lambda s: paired_delta_auroc(Y, P, P_OTHER, n=50, seed=s), id="paired_delta_auroc"
        ),
        pytest.param(lambda s: grouped_delta_ci(REAL, KO, GROUPS, n=50, seed=s), id="grouped"),
        pytest.param(
            lambda s: incremental_validity(conf, conf, P_OTHER, P_OTHER, Y, Y, n=50, seed=s),
            id="incremental_validity",
        ),
    ]


@pytest.mark.parametrize("call", _int_seed_and_float_seed_cases())
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="a float seed leaks numpy's/sklearn's cast error, which never names `seed`",
)
def test_a_float_seed_is_refused_by_name(call):
    # metrics.py:79, ablation.py:146, incremental.py:87, sequence.py:372
    # pass `seed` straight to np.random.RandomState, which says "Cannot cast
    # scalar from dtype('float64') to dtype('int64') according to the rule
    # 'safe'". incremental.py:136 passes it to LogisticRegression, whose
    # error names `random_state`, a parameter the caller never passed. #39
    # put `int` on positions and counts through as_index. `seed: int` is the
    # same unchecked hint. A seed read back from JSON or a numpy array is
    # a float64.
    # Positive control: an int and a numpy integer seed give the same result.
    assert call(3) == call(np.int64(3))
    with pytest.raises(TypeError) as exc:
        call(np.float64(3.0))
    assert re.search(r"\bseed\b", str(exc.value)), str(exc.value)


def test_dinucleotide_shuffle_refuses_a_negative_attempt_count():
    # Fixed by #46. Before it, sequence.py:129's as_index (#39) checked that
    # attempts was an integer but not its sign. range(-1) is empty, so the
    # input came back as ShuffleResult(seq, changed=False, attempts=-1), and
    # require_changed() blamed the sequence: "returned the input unchanged
    # after -1 attempts".
    # Positive control: a positive count shuffles, pinned exactly.
    assert dinucleotide_shuffle(SHUFFLEABLE, 0, attempts=50) == ShuffleResult(
        "AGGTACGCGTTGCAACTA", True, 2
    )
    with pytest.raises(ValueError, match=r"\battempts\b"):
        dinucleotide_shuffle(SHUFFLEABLE, 0, attempts=-1)


@pytest.mark.parametrize(
    ("call", "named"),
    [
        pytest.param(
            lambda p: bootstrap_auroc(Y, p, n=50).point,
            "p",
            marks=pytest.mark.xfail(
                strict=True,
                raises=IndexError,
                reason="bootstrap_auroc: a scalar p leaks 'IndexError: tuple index out of range'",
            ),
            id="bootstrap_auroc",
        ),
        pytest.param(
            lambda p: ablation_control(Y, p, P_OTHER, n=50).auroc_real,
            "p_real",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="ablation_control: a scalar p_real leaks 'len() of unsized object'",
            ),
            id="ablation_control",
        ),
        pytest.param(
            lambda p: paired_delta_auroc(Y, p, P_OTHER, n=50).auroc_base,
            "p_base",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="paired_delta_auroc: a scalar p_base leaks 'len() of unsized object'",
            ),
            id="paired_delta_auroc",
        ),
    ],
)
def test_a_scalar_score_is_refused_by_name(call, named):
    # metrics.py:70 reads y.shape[0] and p.shape[0], so a 0-d p raises
    # IndexError. ablation.py:133 and incremental.py:74 call len(), which
    # raises Python's own TypeError naming neither the argument nor the
    # function. A scalar is what `.mean()` or a single model output gives.
    # Positive control: the vector of scores gives the exact AUROC.
    assert call(P) == 0.55
    with pytest.raises((ValueError, TypeError)) as exc:
        call(0.5)
    assert re.search(rf"\b{named}\b", str(exc.value)), str(exc.value)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="propensity_logit: 1-D confounds leak numpy's broadcast ValueError",
)
def test_propensity_logit_refuses_1d_confounds_by_name():
    # matching.py:192-196 never checks ndim. Two 1-D arrays of one confound
    # are stacked into a (2, n) matrix with 2n labels, and numpy raises
    # "operands could not be broadcast together with shapes (12,) (2,)".
    # match_negatives, its caller, refuses the same input by name (line 272).
    pos = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    neg = np.array([1.5, 2.5, -1.0, 0.5, 4.0, 5.5])
    # Positive controls: as (n, 1) columns the model fits, and the sibling
    # entry point refuses the 1-D form with its own message.
    pos_logit, neg_logit = propensity_logit(pos[:, None], neg[:, None])
    assert pos_logit.shape == (6,)
    assert neg_logit.shape == (6,)
    with pytest.raises(ValueError, match="^pos_vecs and neg_vecs must both be 2-D$"):
        match_negatives(pos, list("abcdef"), neg)
    with pytest.raises(ValueError) as exc:
        propensity_logit(pos, neg)
    assert "2-D" in str(exc.value), str(exc.value)

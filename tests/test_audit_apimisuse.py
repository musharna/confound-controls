"""API-misuse audit: wrong order, twice, wrong types; is the error clear?

Each test drives one public entry point with an argument a caller can easily
get wrong -- a predict_proba matrix where a score vector belongs, a reversed
span, a duplicate id, a single array where a pair belongs -- and asserts that
the answer is either a refusal that names what was wrong or the right result.
A positive control in the same test shows the legitimate call still works.

A test marked `xfail(strict=True)` reproduces a defect live on `master` when
it was written. Its `raises=` names how the defect shows today: either
`MisuseNotCaught` (the call was not refused, or was refused with a message
that does not name the argument) or the exact exception it leaks. Positive
controls fail with a plain AssertionError, which no `raises=` here names, so a
broken positive control is reported as a failure, never as the expected one.
When a defect is fixed its test XPASSes, strict turns that into a failure, and
the marker comes off.
"""

import random
import re

import numpy as np
import pandas as pd
import pytest

from confound_controls import (
    ROBUST,
    AurocCI,
    ConfoundResult,
    GroupedDelta,
    MatchResult,
    ShuffleResult,
    ablation_control,
    bootstrap_auroc,
    dinucleotide_shuffle,
    evaluate_confound,
    format_battery,
    grouped_delta_ci,
    incremental_validity,
    knockout_span,
    match_negatives,
    paired_delta_auroc,
    propensity_logit,
    recovery,
    run_battery,
    sample_control_span,
    standardized_mean_differences,
    verdict,
)


class MisuseNotCaught(Exception):
    """The misused call was neither refused clearly nor handled correctly."""


def _refused(exc_types, pattern, call, *args, **kwargs):
    """The exception `call` raises, if it is one of `exc_types` and its message
    matches `pattern`; otherwise MisuseNotCaught, saying what happened instead.

    An exception of any other type propagates as itself: that is the leaked
    error a defect's `raises=` names.
    """
    try:
        result = call(*args, **kwargs)
    except exc_types as err:
        if re.search(pattern, str(err)):
            return err
        raise MisuseNotCaught(
            f"refused, but the message does not match {pattern!r}: {type(err).__name__}: {err}"
        ) from err
    raise MisuseNotCaught(f"not refused; returned {result!r}")


def _require(condition, message):
    """A check on what a misused call returned; fails as MisuseNotCaught."""
    if not condition:
        raise MisuseNotCaught(message)


SEQ = "ACGTACGTTGCAACGTTTGCAGGCATACG"


def _mann_whitney(y, p):
    """AUROC by counting pairs, independent of scikit-learn and the code under test."""
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    wins = sum(float(a > b) + 0.5 * float(a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


# ---------------------------------------------------------------------------
# The three AUROC entry points: bootstrap_auroc, paired_delta_auroc and
# ablation_control check lengths and "both classes present" and hand the rest
# to scikit-learn.

_Y = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0])
_P = np.array([0.1, 0.8, 0.35, 0.4, 0.9, 0.2, 0.55, 0.7, 0.6, 0.3, 0.45, 0.05])
_AUROC = 11 / 12  # 33 of the 36 (positive, negative) pairs are ranked right


def _call_bootstrap(y, s):
    return bootstrap_auroc(y, s, n=20).point


def _call_paired(y, s):
    return paired_delta_auroc(y, s, s if np.ndim(s) > 1 else _P[::-1], n=20).auroc_base


def _call_ablation(y, s):
    return ablation_control(y, s, s if np.ndim(s) > 1 else _P[::-1], n=20).auroc_real


# (entry point, the name of its first score argument)
_AUROC_ENTRIES = {
    "bootstrap_auroc": (_call_bootstrap, "p"),
    "paired_delta_auroc": (_call_paired, "p_base"),
    "ablation_control": (_call_ablation, "p_real"),
}


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="a 3-class y reaches scikit-learn, whose refusal names `multi_class`, "
    "an argument these functions do not take",
)
@pytest.mark.parametrize("entry", list(_AUROC_ENTRIES))
def test_three_label_values_are_refused_naming_y(entry):
    call, _ = _AUROC_ENTRIES[entry]
    # Positive control: two label values are scored, as the pair count says
    # (scikit-learn's trapezoid can differ from it in the last bit).
    assert _mann_whitney(_Y, _P) == _AUROC
    assert call(_Y, _P) == pytest.approx(_AUROC, abs=1e-15)
    # Misuse: a third label value (a "maybe" class left in). AUROC is binary;
    # the refusal is scikit-learn's "multi_class must be in ('ovo', 'ovr')".
    y3 = np.where(np.arange(len(_Y)) % 4 == 3, 2, _Y)
    assert sorted(set(y3.tolist())) == [0, 1, 2]
    _refused(ValueError, r"\by\b", call, y3, _P)


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="an unsliced predict_proba matrix reaches scikit-learn, whose refusal "
    "blames `y` ('y should be a 1d array') for the score argument's shape",
)
@pytest.mark.parametrize("entry", list(_AUROC_ENTRIES))
def test_a_two_column_score_matrix_is_refused_naming_the_score_argument(entry):
    call, score_name = _AUROC_ENTRIES[entry]
    proba = np.column_stack([1.0 - _P, _P])  # what model.predict_proba(X) returns
    # Positive control: the positive-class column alone is scored.
    assert call(_Y, proba[:, 1]) == pytest.approx(_AUROC, abs=1e-15)
    # Misuse: the whole (n, 2) matrix. Its length is n, so the length check
    # passes; scikit-learn then says "y should be a 1d array, got an array of
    # shape (12, 2)", pointing at the labels, which are fine.
    _refused(ValueError, rf"\b{score_name}\b", call, _Y, proba)


@pytest.mark.parametrize(
    "entry",
    [
        # Reads `.shape[0]` of the 0-d object array np.asarray makes of an
        # iterator: IndexError "tuple index out of range".
        pytest.param(
            "bootstrap_auroc",
            marks=pytest.mark.xfail(
                strict=True,
                raises=IndexError,
                reason="labels given as a one-shot iterator leak IndexError "
                "'tuple index out of range', naming no argument",
            ),
        ),
        # Call len() on it: TypeError "len() of unsized object".
        *[
            pytest.param(
                name,
                marks=pytest.mark.xfail(
                    strict=True,
                    raises=MisuseNotCaught,
                    reason="labels given as a one-shot iterator leak TypeError "
                    "'len() of unsized object', naming no argument",
                ),
            )
            for name in ("paired_delta_auroc", "ablation_control")
        ],
    ],
)
def test_labels_given_as_an_iterator_are_refused_naming_y(entry):
    call, _ = _AUROC_ENTRIES[entry]
    # Positive control: the same labels as a list.
    assert call(_Y.tolist(), _P) == pytest.approx(_AUROC, abs=1e-15)
    # Misuse: a generator, `(row.label for row in rows)`.
    _refused((TypeError, ValueError), r"\by\b", call, (int(v) for v in _Y), _P)


# ---------------------------------------------------------------------------
# AurocCI


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="AurocCI accepts an interval outside [0, 1] (an AUROC in percent), "
    "which recovery() refuses",
)
def test_an_auroc_interval_in_percent_is_refused_at_construction():
    # Positive control: the ends of the AUROC range are AUROCs.
    assert AurocCI(1.0, 0.95, 1.0).excludes_chance is True
    assert AurocCI(0.0, 0.0, 0.05).excludes_chance is True
    # Sibling contrast: recovery refuses the same number by name.
    with pytest.raises(ValueError, match=r"^auroc must be an AUROC, a finite number in \[0, 1\]"):
        recovery(62.9, 0.629)
    # Misuse: an interval copied from a report in percent. It constructs, says
    # it excludes chance, and gets a verdict whenever a width cap decides before
    # recovery is consulted: verdict(AurocCI(62.9, 60.1, 65.3), 0.629,
    # max_ci_width=1.0) is "inconclusive".
    _refused(ValueError, r"62\.9", AurocCI, 62.9, 60.1, 65.3)


# ---------------------------------------------------------------------------
# match_negatives / propensity_logit


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="match_negatives accepts duplicate neg_ids and reports one id matched "
    "twice, so a lookup by id cannot tell the two negatives apart",
)
def test_duplicate_negative_ids_are_refused():
    pos = [[0.0], [1.0]]
    neg = [[0.0], [1.0], [5.0]]
    # Positive control: unique ids, each positive takes its own twin.
    assert match_negatives(pos, ["a", "b", "c"], neg) == MatchResult(
        ["a", "b"], [], 2, 3, [0, 1], [0.0, 0.0]
    )
    # Misuse: two different negatives share id "a". Today the result is
    # matched_ids ["a", "a"], and rebuilding the matched set by id -- as
    # evaluate_confound does, which refuses duplicate ids for this reason --
    # takes 4 rows for 2 positives.
    _refused(ValueError, "duplicate", match_negatives, pos, ["a", "a", "b"], neg)


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="propensity_logit takes 1-D confounds and leaks numpy's "
    "'operands could not be broadcast' from inside the Newton loop",
)
def test_propensity_logit_refuses_one_dimensional_confounds_by_shape():
    pos, neg = [0.1, 0.5, 0.9], [0.2, 0.4, 0.6]
    # Positive control: the same values as (n, 1) columns are fitted.
    pos_logit, neg_logit = propensity_logit(np.c_[pos], np.c_[neg])
    assert (pos_logit.shape, neg_logit.shape) == ((3,), (3,))
    assert np.isfinite(np.r_[pos_logit, neg_logit]).all()
    # Sibling contrast: match_negatives refuses the 1-D form by shape.
    with pytest.raises(ValueError, match=r"^pos_vecs and neg_vecs must both be 2-D$"):
        match_negatives(pos, list("abc"), neg, method="propensity")
    # Misuse: propensity_logit, public too, stacks the two vectors as ROWS and
    # fails later on mismatched lengths: "operands could not be broadcast
    # together with shapes (6,) (2,)".
    _refused(ValueError, "2-D", propensity_logit, pos, neg)


# ---------------------------------------------------------------------------
# standardized_mean_differences(reference=...)

_POS = np.arange(5.0).reshape(-1, 1)  # 0..4
_NEG = np.arange(1.0, 6.0).reshape(-1, 1)  # 1..5


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="an array passed as `reference` is unpacked by rows: two rows give a "
    "silent SMD of -inf, any other count leaks '_as_groups() takes 2 positional "
    "arguments'",
)
@pytest.mark.parametrize(
    "reference",
    [np.array([[0.0], [1.0]]), _POS],
    ids=["two-row-array", "unmatched-positives-only"],
)
def test_a_reference_that_is_not_a_pair_is_refused_naming_reference(reference):
    # Positive control: the (pos, neg) pair. Mean difference -1 and both
    # variances 2.5, so the SMD is -1 / sqrt(2.5).
    assert -1 / np.sqrt(2.5) == -0.6324555320336759
    assert standardized_mean_differences(_POS, _NEG, reference=(_POS, _NEG)) == [
        -0.6324555320336759
    ]
    # Misuse: one array where the (pos, neg) pair belongs.
    _refused(
        (TypeError, ValueError),
        "reference",
        standardized_mean_differences,
        _POS,
        _NEG,
        reference=reference,
    )


# ---------------------------------------------------------------------------
# format_battery


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="format_battery prints whatever anchor it is given above recoveries "
    "computed against another one",
)
def test_format_battery_refuses_an_anchor_its_results_were_not_scored_against():
    anchor = 0.629
    ci = AurocCI(0.62, 0.58, 0.66)
    result = ConfoundResult(
        name="gc",
        ci=ci,
        recovery=recovery(ci.point, anchor),
        verdict=verdict(ci, anchor),
        n_positives=12,
        n_matched_negatives=12,
        match_complete=True,
        match_selective=True,
    )
    assert (result.recovery, result.verdict) == (0.9302325581395349, ROBUST)
    # Positive control: the anchor the results were scored against.
    assert format_battery({"gc": result}, anchor).splitlines() == [
        "confound battery (anchor AUROC=0.6290)",
        "",
        (
            "  gc                 AUROC=0.6200 CI[0.5800,0.6600] recovery=0.93 npos=12 "
            "-> confound-robust"
        ),
        "",
        "BATTERY PASS: True",
    ]
    # Misuse: another anchor (the next run's baseline, say). The header then
    # reads "anchor AUROC=0.7000" over "recovery=0.93", which against 0.7 is
    # 0.60 -- and against 0.7 this result is not robust at all.
    assert round(recovery(ci.point, 0.7), 2) == 0.6
    assert verdict(ci, 0.7) != ROBUST
    _refused(ValueError, "anchor", format_battery, {"gc": result}, 0.7)


# ---------------------------------------------------------------------------
# sequence: grouped_delta_ci, sample_control_span, dinucleotide_shuffle

_REAL = np.r_[np.zeros(10), [10.0, 10.0]]
_KO = np.zeros(12)
_LABELLED = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 99, 99], dtype=object)


@pytest.mark.parametrize(
    "missing",
    [
        pytest.param(
            np.nan,
            id="nan",
            marks=pytest.mark.xfail(
                strict=True,
                raises=KeyError,
                reason="a NaN group label leaks a bare KeyError: nan from the first "
                "resample that draws it",
            ),
        ),
        pytest.param(
            None,
            id="None",
            marks=pytest.mark.xfail(
                strict=True,
                raises=TypeError,
                reason="a None group label leaks np.unique's \"'<' not supported "
                "between instances of 'NoneType' and 'int'\"",
            ),
        ),
    ],
)
def test_a_missing_group_label_is_refused_or_counted_as_one_group(missing):
    # Positive control: the last family labelled 99 is a family like any other.
    expected = grouped_delta_ci(_REAL, _KO, _LABELLED, n=200)
    assert expected == GroupedDelta(mean=1.6666666666666667, lo=0.0, hi=5.0, n_groups=6)
    # Misuse: the same family with its label missing, as pandas reads an
    # unassigned paralog family. Either fix is acceptable: refuse it by name,
    # or count the missing label as one family (the mean and family count are
    # then the labelled data's).
    groups = _LABELLED.copy()
    groups[-2:] = missing
    if missing is not None:
        groups = groups.astype(float)
    try:
        got = grouped_delta_ci(_REAL, _KO, groups, n=200)
    except ValueError as err:
        _require("groups" in str(err), f"refused without naming groups: {err}")
        return
    _require(
        (got.mean, got.n_groups) == (expected.mean, expected.n_groups),
        f"returned {got}, not the labelled data's mean and family count",
    )


def _overlapping_but_disjoint(placed, start, end):
    return [c for c in placed if c.disjoint and c.start < end and start < c.end]


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="sample_control_span takes a span written (end, start) as clear of "
    "everything inside it and reports an overlapping control as disjoint",
)
def test_a_reversed_real_span_cannot_yield_an_overlapping_disjoint_control():
    # Positive control: the motif written (start, end). Over 100 seeds every
    # control is placed clear of it and none that says so overlaps it.
    placed = [sample_control_span(30, 5, [(10, 20)], random.Random(s)) for s in range(100)]
    assert sum(c.disjoint for c in placed) == 100
    assert _overlapping_but_disjoint(placed, 10, 20) == []
    # Sibling contrast: knockout_span refuses the reversed span outright.
    with pytest.raises(
        ValueError, match=r"^span \[20, 10\) is not inside a sequence of length 30$"
    ):
        knockout_span(SEQ + "A", 20, 10, 0)
    # Misuse: the same motif written (end, start), as BLAST reports a
    # reverse-strand hit. `_clear` asks `st + total <= s or st >= e`, which for
    # s > e holds for almost every start: 60 of these 100 controls sit inside
    # [10, 20) and say disjoint=True. Either refuse the span or read it as
    # [10, 20).
    try:
        placed = [sample_control_span(30, 5, [(20, 10)], random.Random(s)) for s in range(100)]
    except ValueError as err:
        _require("span" in str(err), f"refused without naming the span: {err}")
        return
    bad = _overlapping_but_disjoint(placed, 10, 20)
    _require(bad == [], f"{len(bad)} of 100 controls overlap [10, 20) but say disjoint")


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="a single (start, end) tuple passed as `spans` leaks 'cannot unpack "
    "non-iterable int object', naming no argument",
)
def test_a_single_span_not_wrapped_in_a_list_is_refused_naming_spans():
    # Positive control: a list holding the one span.
    assert sample_control_span(30, 5, [(10, 20)], random.Random(0)) == sample_control_span(
        30, 5, [(10, 20)], random.Random(0)
    )
    assert sample_control_span(30, 5, [(10, 20)], random.Random(0)).disjoint is True
    # Misuse: the span itself where a list of spans belongs.
    _refused(
        (TypeError, ValueError), "spans", sample_control_span, 30, 5, (10, 20), random.Random(0)
    )


@pytest.mark.xfail(
    strict=True,
    raises=MisuseNotCaught,
    reason="dinucleotide_shuffle(attempts=-1) tries nothing and returns "
    "ShuffleResult(seq, changed=False, attempts=-1)",
)
def test_a_negative_shuffle_budget_is_refused_by_name():
    # Positive control: one attempt is enough for this sequence and seed.
    assert dinucleotide_shuffle(SEQ, 0, attempts=1) == ShuffleResult(
        "ATAACACGGTTTTGTGTACAGCGCGCACG", True, 1
    )
    # Misuse: a negative budget. require_changed() on the result then blames
    # the SEQUENCE ("Short, low-complexity or homopolymeric sequences often
    # cannot be reshuffled") for a shuffle that was never attempted.
    _refused(ValueError, "attempts", dinucleotide_shuffle, SEQ, 0, attempts=-1)


# ---------------------------------------------------------------------------
# Calling twice, in another order, and side effects on shared state. These
# pass on master; each was seen to fail on a hand-made mutant (PR body).


def _frame():
    """10 positives, each with a negative twin 0.01 away on both confounds, and
    10 far decoys, so 1:1 nearest matching is selective and balanced."""
    rng = np.random.default_rng(7)
    rows = []
    for k in range(10):
        rows.append((f"p{k}", 1, float(k), float(2 * k), 0.4 + 0.5 * rng.random()))
        rows.append((f"t{k}", 0, k + 0.01, 2 * k + 0.01, 0.1 + 0.6 * rng.random()))
        rows.append((f"d{k}", 0, 1000.0 + k, 3000.0 + k, 0.99))
    df = pd.DataFrame(rows, columns=["id", "label", "gc", "len", "prob"])
    return df, dict(zip(df["id"], df["prob"]))


def test_evaluate_confound_twice_gives_one_answer_and_leaves_its_inputs_alone():
    df, probs = _frame()
    df_before, probs_before = df.copy(deep=True), dict(probs)
    first = evaluate_confound(df, probs, ["gc", "len"], 0.9, bootstrap_n=200)
    # The control does what it says on this frame: every twin, no decoy.
    twins = df[~df["id"].str.startswith("d")]
    assert (first.n_positives, first.n_matched_negatives) == (10, 10)
    assert (first.match_complete, first.match_selective) == (True, True)
    assert first.ci.point == pytest.approx(_mann_whitney(twins["label"], twins["prob"]), abs=1e-15)
    second = evaluate_confound(df, probs, ["gc", "len"], 0.9, bootstrap_n=200)
    assert second == first
    # Nothing the caller passed was reordered, reindexed or edited.
    pd.testing.assert_frame_equal(df, df_before)
    assert probs == probs_before
    # Positive control for the frame check: it does see a reorder.
    with pytest.raises(AssertionError, match="values are different"):
        pd.testing.assert_frame_equal(df.sort_values("gc"), df_before)


def test_run_battery_gives_each_confound_the_same_result_in_any_order():
    df, probs = _frame()
    spec = {"gc": ["gc"], "len": ["len"], "both": ["gc", "len"]}
    forward = run_battery(df, probs, spec, 0.9, bootstrap_n=200)
    backward = run_battery(df, probs, dict(reversed(list(spec.items()))), 0.9, bootstrap_n=200)
    assert list(forward) == ["gc", "len", "both"]
    assert list(backward) == ["both", "len", "gc"]
    for name, columns in spec.items():
        assert backward[name] == forward[name]
        # Each entry is the single-confound call: no confound's bootstrap
        # draws from a stream another confound has advanced.
        alone = evaluate_confound(df, probs, columns, 0.9, name=name, bootstrap_n=200)
        assert forward[name] == alone
    # Positive control: the comparison tells results apart (another seed).
    other = evaluate_confound(df, probs, ["gc"], 0.9, name="gc", bootstrap_n=200, seed=1)
    assert other.ci != forward["gc"].ci


def _iv_args():
    rng = np.random.RandomState(5)
    y = np.r_[np.zeros(20), np.ones(20)]
    conf = rng.normal(size=(40, 2)) + y[:, None] * 0.5
    feat = rng.normal(size=40) + y
    return conf[::2], conf[1::2], feat[::2], feat[1::2], y[::2], y[1::2]


_SEEDED_CALLS = {
    "bootstrap_auroc": lambda: bootstrap_auroc(_Y, _P, n=50),
    "paired_delta_auroc": lambda: paired_delta_auroc(_Y, _P, _P[::-1], n=50),
    "ablation_control": lambda: ablation_control(_Y, _P, _P[::-1], n=50),
    "grouped_delta_ci": lambda: grouped_delta_ci(_REAL, _KO, _LABELLED, n=50),
    "incremental_validity": lambda: incremental_validity(*_iv_args(), n=50),
    "dinucleotide_shuffle": lambda: dinucleotide_shuffle(SEQ, 3),
    "knockout_span": lambda: knockout_span(SEQ, 2, 20, 3),
    "match_negatives": lambda: match_negatives(_POS, list("abcde"), _NEG),
}


def _np_state_equal(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and tuple(a[2:]) == tuple(b[2:])


@pytest.mark.parametrize("entry", list(_SEEDED_CALLS))
def test_seeded_entry_points_repeat_and_leave_the_global_rngs_alone(entry):
    call = _SEEDED_CALLS[entry]
    np.random.seed(123)
    random.seed(123)
    np_before, py_before = np.random.get_state(), random.getstate()
    first, second = call(), call()
    # The same call twice is the same answer: every PRNG is the call's own...
    assert first == second
    # ...and it neither reseeded nor drew from the caller's global streams.
    assert _np_state_equal(np.random.get_state(), np_before)
    assert random.getstate() == py_before
    # Positive control: both state comparisons see a single global draw.
    np.random.random()
    random.random()
    assert not _np_state_equal(np.random.get_state(), np_before)
    assert random.getstate() != py_before

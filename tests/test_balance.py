"""Balance diagnostics, calipers and propensity matching.

The defect these exist for: 0.3.2 reported a match as `complete` and
`selective` and never asked whether it had BALANCED anything. Greedy 1:1
matching without replacement runs out of nearby negatives; the remaining
positives are paired with whatever is left. The matched set is still confounded,
the classifier still separates it, and the battery reads that as the signal
having survived the control -- "confound-robust" -- for a classifier that is
nothing but the confound.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from confound_controls import (
    DRIVEN,
    balance_report,
    evaluate_confound,
    format_battery,
    match_negatives,
    propensity_logit,
    run_battery,
    standardized_mean_differences,
)

DATA = Path(__file__).parent / "data"
COVARIATES = ["age", "educ", "married", "nodegree", "re74", "re75"]

# summary(matchit(...)) from MatchIt 4.5.5, copied from the R console.
MATCHIT_SMD_ALL = [-0.309445, 0.054965, -0.826309, 0.244970, -0.721084, -0.290263]
MATCHIT_SMD_MATCHED = [0.037219, -0.116229, 0.000000, 0.095634, -0.070019, -0.003952]
MATCHIT_VARRATIO_ALL = {"age": 0.439995, "educ": 0.495893, "re74": 0.518128, "re75": 0.956293}
MATCHIT_CALIPER = 0.2015685002


@pytest.fixture(scope="module")
def lalonde():
    df = pd.read_csv(DATA / "lalonde.csv")
    return df[df.treat == 1], df[df.treat == 0], df


def confounded_frame(n_pos=300, n_neg=900, shift=2.0, seed=0):
    rng = np.random.default_rng(seed)
    gc = np.r_[rng.normal(shift, 1, n_pos), rng.normal(0, 1, n_neg)]
    df = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n_pos + n_neg)],
            "label": [1] * n_pos + [0] * n_neg,
            "gc": gc,
        }
    )
    prob = dict(zip(df.id, 1 / (1 + np.exp(-gc))))  # the classifier IS the confound
    y = df.label.to_numpy()
    p = np.array([prob[i] for i in df.id])
    from sklearn.metrics import roc_auc_score

    return df, prob, float(roc_auc_score(y, p))


def test_smd_and_variance_ratio_agree_with_matchit(lalonde):
    pos, neg, _ = lalonde
    smd = standardized_mean_differences(pos[COVARIATES], neg[COVARIATES], denominator="positives")
    assert smd == pytest.approx(MATCHIT_SMD_ALL, abs=5e-6)
    report = balance_report(pos[COVARIATES], neg[COVARIATES], pos[COVARIATES], neg[COVARIATES])
    for col, want in MATCHIT_VARRATIO_ALL.items():
        assert report.variance_ratio_after[COVARIATES.index(col)] == pytest.approx(want, abs=5e-6)
    # A variance ratio is not defined for a 0/1 column; reporting one invites reading it.
    assert np.isnan(report.variance_ratio_after[COVARIATES.index("married")])


def test_pooled_denominator_is_the_mean_of_the_two_variances():
    pos = np.array([[0.0], [2.0], [4.0]])  # var 4
    neg = np.array([[0.0], [1.0], [2.0]])  # var 1, mean diff 1
    assert standardized_mean_differences(pos, neg) == pytest.approx([1 / np.sqrt(2.5)])
    assert standardized_mean_differences(pos, neg, denominator="positives") == pytest.approx([0.5])


def test_constant_column_is_zero_when_equal_and_infinite_when_not():
    same = standardized_mean_differences(np.ones((3, 1)), np.ones((4, 1)))
    apart = standardized_mean_differences(np.ones((3, 1)), np.zeros((4, 1)))
    assert same == [0.0]
    assert apart == [np.inf]


def test_propensity_logit_agrees_with_matchit_glm(lalonde):
    pos, neg, _ = lalonde
    ref = pd.read_csv(DATA / "lalonde_matchit_logit.csv").set_index("id").logit
    pos_logit, neg_logit = propensity_logit(pos[COVARIATES], neg[COVARIATES])
    assert np.max(np.abs(pos_logit - ref.loc[pos.id].to_numpy())) < 1e-6
    assert np.max(np.abs(neg_logit - ref.loc[neg.id].to_numpy())) < 1e-6


def test_perfectly_separated_confound_has_no_propensity_score():
    with pytest.raises(ValueError, match="did not converge: the confounds separate"):
        propensity_logit(np.array([[5.0], [6.0], [7.0]]), np.array([[0.0], [1.0], [2.0]]))
    # Control: overlapping groups fit, and positives score higher on average.
    rng = np.random.default_rng(1)
    pos_logit, neg_logit = propensity_logit(rng.normal(1, 1, (60, 2)), rng.normal(0, 1, (90, 2)))
    assert pos_logit.mean() > neg_logit.mean()


def test_propensity_caliper_match_reproduces_matchit_pairs(lalonde):
    pos, neg, _ = lalonde
    ref = pd.read_csv(DATA / "lalonde_matchit_pairs.csv").dropna()
    _, neg_logit = propensity_logit(pos[COVARIATES], neg[COVARIATES])
    result = match_negatives(
        pos[COVARIATES].to_numpy(), neg.id.tolist(), neg[COVARIATES].to_numpy(),
        method="propensity", caliper=0.2,
    )  # fmt: skip
    assert result.caliper == pytest.approx(MATCHIT_CALIPER, rel=1e-7)
    assert (result.n_matched, len(result.unmatched_positions)) == (184, 1)
    ours = {pos.id.iloc[i]: c for i, c in zip(result.matched_positions, result.matched_ids)}
    theirs = dict(zip(ref.treated, ref.control))
    assert set(ours) == set(theirs)
    # lalonde has duplicated rows, so several controls share a logit exactly and
    # either is "the nearest". Every pair is MatchIt's, or a tie with MatchIt's.
    # How many differ is tie order: 12 with equal controls taken first-listed
    # first; under the KD-tree's own tie order it was 10 for these values as a
    # DataFrame gives them and 6 for the same values in row-major order.
    logit_of = dict(zip(neg.id, neg_logit))
    differing = [t for t in theirs if ours[t] != theirs[t]]
    assert len(differing) <= 12
    for t in differing:
        assert logit_of[ours[t]] == pytest.approx(logit_of[theirs[t]], abs=1e-9), t
    matched_pos = pos.iloc[result.matched_positions][COVARIATES]
    matched_neg = neg.set_index("id").loc[result.matched_ids][COVARIATES]
    smd = standardized_mean_differences(
        matched_pos, matched_neg, denominator="positives", reference=(pos[COVARIATES], neg[COVARIATES])
    )  # fmt: skip
    assert smd == pytest.approx(MATCHIT_SMD_MATCHED, abs=5e-6)


def test_caliper_leaves_far_positives_unmatched_and_reports_them():
    pos = np.array([[0.0], [0.1], [9.0]])
    neg = np.array([[0.05], [0.2], [0.3], [0.4]])
    loose = match_negatives(pos, list("abcd"), neg)
    assert (loose.complete, loose.matched_positions) == (True, [0, 1, 2])
    tight = match_negatives(pos, list("abcd"), neg, caliper=0.5)
    assert (tight.matched_positions, tight.unmatched_positions) == ([0, 1], [2])
    assert tight.matched_ids == ["a", "b"]
    assert max(tight.distances) <= 0.5
    with pytest.raises(ValueError, match="caliper must be positive"):
        match_negatives(pos, list("abcd"), neg, caliper=0)


def test_classifier_that_is_the_confound_is_not_called_robust():
    df, prob, anchor = confounded_frame()
    with pytest.raises(ValueError, match=r"gc: .*\|SMD\| = 0\.\d+ .*exceeds 0\.1") as err:
        evaluate_confound(df, prob, ["gc"], anchor, name="gc", bootstrap_n=200)
    assert "caliper" in str(err.value)
    # Positive control: the same data, matched within a caliper, IS evaluable --
    # and the verdict is the true one.
    result = evaluate_confound(df, prob, ["gc"], anchor, name="gc", caliper=0.1, bootstrap_n=200)
    assert result.balance.max_abs_smd_after < 0.1
    assert result.verdict == DRIVEN
    assert 0 < result.n_positives < 300
    assert result.n_positives == result.n_matched_negatives
    assert result.n_positives + len(result.unmatched_positions) == 300


def test_imbalance_can_be_inspected_instead_of_raised():
    df, prob, anchor = confounded_frame()
    results = run_battery(df, prob, {"gc": ["gc"]}, anchor, max_smd=None, bootstrap_n=200)
    assert results["gc"].balance.max_abs_smd_after > 0.1
    text = format_battery(results, anchor)
    assert "[IMBALANCED: max |SMD| = 0." in text
    # Control: a balanced battery carries no such flag.
    balanced = run_battery(df, prob, {"gc": ["gc"]}, anchor, caliper=0.1, bootstrap_n=200)
    text = format_battery(balanced, anchor)
    assert "IMBALANCED" not in text
    dropped = len(balanced["gc"].unmatched_positions)
    assert dropped > 0 and f"[INCOMPLETE MATCH: {dropped} positives left out]" in text


def test_a_nan_balance_threshold_is_refused_not_read_as_imbalance():
    # Regression (fail-loud audit): `smd <= nan` is False, so balanced(nan)
    # called a balanced match imbalanced, and require_balanced raised "the
    # matched set is still confounded" over |SMD| = 0.000.
    report = balance_report([[0.0], [2.0]], [[0.0], [2.0]], [[0.0], [2.0]], [[0.0], [2.0]])
    assert report.smd_after == [0.0]
    # Positive control: a real threshold passes it, at the boundary too.
    assert report.balanced() and report.balanced(0.0)
    assert report.require_balanced(0.0) is report
    message = (
        "threshold is NaN; every comparison with NaN is False, so it would "
        "decide every result the same way without saying so"
    )
    for call in (lambda: report.balanced(np.nan), lambda: report.require_balanced(np.nan)):
        with pytest.raises(ValueError) as exc:
            call()
        assert str(exc.value) == message


def test_incomplete_match_is_scored_as_the_one_to_one_design_it_claims():
    # 0.3.2 scored ALL positives against the fewer matched negatives.
    df, prob, anchor = confounded_frame(n_pos=40, n_neg=30, shift=1.0, seed=3)
    result = evaluate_confound(
        df, prob, ["gc"], anchor, require_complete_match=False,
        require_selective_match=False, max_smd=None, bootstrap_n=100,
    )  # fmt: skip
    assert (result.n_positives, result.n_matched_negatives) == (30, 30)
    assert len(result.unmatched_positions) == 10


@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_no_positives_means_no_caliper_was_applied(method):
    # `caliper` reports the width APPLIED, in distance units. With nothing to
    # match there is no propensity model to scale it by, so both methods say None
    # rather than one echoing the argument and the other not.
    neg = np.array([[0.0], [1.0], [2.0]])
    empty = match_negatives(np.empty((0, 1)), list("abc"), neg, method=method, caliper=0.2)
    assert (empty.matched_ids, empty.unmatched_positions, empty.n_pool) == ([], [], 3)
    assert empty.caliper is None
    # Control: with positives present the applied caliper is reported.
    some = match_negatives(np.array([[0.1], [1.2]]), list("abc"), neg, method=method, caliper=0.2)
    assert some.caliper is not None and some.caliper > 0


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        # Issue #18: one positive confound too many, in both the unmatched and
        # matched pairs. 0.4.0 indexed column 1 of the negatives: IndexError.
        (
            ([[1.0, 2.0]], [[3.0]], [[1.0, 2.0]], [[3.0]]),
            r"unmatched: confound count differs: 2 vs 1",
        ),
        # Empty groups: `[]` standardises to (0, 1), so this was also an IndexError
        # and, checked in the old order, would be misreported as one confound.
        (
            ([[0.0, 0.0]], [], [], []),
            r"unmatched: need both groups; got 1 positives and 0 negatives",
        ),
        # Already a ValueError in 0.4.0 (raised late, by the SMD); pins that the
        # message now says WHICH pair was empty.
        (([[0.0, 1.0]], [[1.0, 0.0]], [], []), r"matched: need both groups; got 0 positives"),
        # Matched sample narrower than the unmatched one: the variance-ratio loop
        # indexed the matched groups by the unmatched width.
        (
            ([[0.0, 1.0], [2.0, 3.0]], [[1.0, 0.0], [3.0, 2.0]], [[0.5], [2.5]], [[1.5], [3.5]]),
            r"confound count differs: 1 compared, 2 in the reference",
        ),
        # Matched sample wider: the SMD indexed the reference by the matched width.
        (
            ([[0.5], [2.5]], [[1.5], [3.5]], [[0.0, 1.0], [2.0, 3.0]], [[1.0, 0.0], [3.0, 2.0]]),
            r"confound count differs: 2 compared, 1 in the reference",
        ),
    ],
)
def test_balance_report_rejects_mismatched_shapes_with_a_value_error(groups, message):
    with pytest.raises(ValueError, match=message):
        balance_report(*groups)
    # Control: the same shapes made consistent produce a report.
    pos = np.array([[0.0, 1.0], [2.0, 4.0], [1.0, 3.0]])
    neg = np.array([[1.0, 0.0], [3.0, 2.0], [2.0, 2.0]])
    report = balance_report(pos, neg, pos[:2], neg[:2], columns=["a", "b"])
    assert report.columns == ["a", "b"]
    assert report.smd_before == pytest.approx(standardized_mean_differences(pos, neg))
    assert report.smd_after == pytest.approx(
        standardized_mean_differences(pos[:2], neg[:2], reference=(pos, neg))
    )
    assert (report.n_positives_after, report.n_negatives_after) == (2, 2)


def test_smd_reference_must_match_the_compared_groups():
    pos = np.array([[1.0], [2.0]])
    neg = np.array([[1.0], [0.0]])
    # 0.4.0: a wider reference silently used its first column; a narrower one
    # raised IndexError; an empty one divided by a nan SD and returned inf.
    with pytest.raises(ValueError, match=r"1 compared, 2 in the reference"):
        standardized_mean_differences(pos, neg, reference=([[1.0, 2.0]], [[2.0, 3.0]]))
    with pytest.raises(ValueError, match=r"2 compared, 1 in the reference"):
        standardized_mean_differences(
            np.hstack([pos, pos]), np.hstack([neg, neg]), reference=(pos, neg)
        )
    with pytest.raises(ValueError, match=r"reference: need both groups; got 0 positives"):
        standardized_mean_differences(pos, neg, reference=([], [[2.0]]))
    # Control: a reference of the right shape is used as the yardstick.
    ref_pos, ref_neg = np.array([[0.0], [4.0]]), np.array([[0.0], [4.0]])  # var 8 each
    assert standardized_mean_differences(pos, neg, reference=(ref_pos, ref_neg)) == pytest.approx(
        [1.0 / np.sqrt(8.0)]
    )


# --- balance_report, pinned field by field (#16: 21 surviving mutants) ------


def test_balance_report_names_columns_from_a_frame_or_else_by_position():
    pos = np.array([[0.0, 1.0], [2.0, 4.0], [1.0, 3.0]])
    neg = np.array([[1.0, 0.0], [3.0, 2.0], [2.0, 2.0]])
    frame_pos = pd.DataFrame(pos, columns=["gc", "length"])
    frame_neg = pd.DataFrame(neg, columns=["gc", "length"])
    # A frame's own labels name the report when `columns` is not given.
    named = balance_report(frame_pos, frame_neg, frame_pos[:2], frame_neg[:2])
    assert named.columns == ["gc", "length"]
    # A plain array has no labels: the report numbers the confounds.
    numbered = balance_report(pos, neg, pos[:2], neg[:2])
    assert numbered.columns == ["x0", "x1"]
    # `columns` wins over a frame's labels.
    renamed = balance_report(frame_pos, frame_neg, frame_pos, frame_neg, columns=("a", "b"))
    assert renamed.columns == ["a", "b"]
    # The names are labels only: every number is the same however they are given.
    for report in (named, renamed):
        assert report.smd_before == numbered.smd_before
    assert named.smd_after == numbered.smd_after
    assert named.variance_ratio_after == numbered.variance_ratio_after


def test_balance_report_refuses_a_column_name_count_that_does_not_fit():
    pos = np.array([[0.0, 1.0], [2.0, 4.0], [1.0, 3.0]])
    neg = np.array([[1.0, 0.0], [3.0, 2.0], [2.0, 2.0]])
    with pytest.raises(ValueError, match=r"^1 column names for 2 confounds$"):
        balance_report(pos, neg, pos, neg, columns=["gc"])
    with pytest.raises(ValueError, match=r"^3 column names for 2 confounds$"):
        balance_report(pos, neg, pos, neg, columns=["gc", "length", "extra"])
    # Control: the right count is accepted and used.
    assert balance_report(pos, neg, pos, neg, columns=["gc", "length"]).columns == ["gc", "length"]


def test_balance_report_uses_the_denominator_it_is_given_before_and_after(lalonde):
    # pos variance 4, neg variance 1, unmatched mean difference 1; the matched
    # halves differ by 0.5. Both SMDs divide by the UNMATCHED spread.
    pos = np.array([[0.0], [2.0], [4.0]])
    neg = np.array([[0.0], [1.0], [2.0]])
    pooled = balance_report(pos, neg, pos[:2], neg[:2])
    assert pooled.denominator == "pooled"
    assert pooled.smd_before == [1.0 / np.sqrt(2.5)]
    assert pooled.smd_after == [0.5 / np.sqrt(2.5)]
    positives = balance_report(pos, neg, pos[:2], neg[:2], denominator="positives")
    assert positives.denominator == "positives"
    assert positives.smd_before == [0.5]
    assert positives.smd_after == [0.25]
    # And against MatchIt's summary(), which divides by the treated SD.
    t, c, _ = lalonde
    report = balance_report(
        t[COVARIATES], c[COVARIATES], t[COVARIATES], c[COVARIATES], denominator="positives"
    )
    assert report.smd_before == pytest.approx(MATCHIT_SMD_ALL, abs=5e-6)
    assert report.smd_after == pytest.approx(MATCHIT_SMD_ALL, abs=5e-6)


def test_variance_ratio_is_skipped_only_when_both_unmatched_groups_are_0_1():
    # Column 0: positives continuous, negatives 0/1. Column 1: the reverse.
    # Column 2: 0/1 in both, the only one a ratio would restate the means of.
    pos = np.array([[0.5, 0.0, 0.0], [1.5, 1.0, 1.0], [2.5, 1.0, 1.0]])
    neg = np.array([[0.0, 0.5, 1.0], [1.0, 2.5, 0.0]])
    ratios = balance_report(pos, neg, pos, neg).variance_ratio_after
    assert ratios[0] == 2.0  # var(0.5, 1.5, 2.5) = 1 over var(0, 1) = 0.5
    assert ratios[1] == pytest.approx(1 / 6, rel=1e-12)  # var(0, 1, 1) = 1/3 over 2
    assert np.isnan(ratios[2])


def test_variance_ratio_when_the_matched_negatives_do_not_vary():
    # Unmatched columns are continuous, so every column gets a ratio. The matched
    # negatives vary by 0.5 in column 0 (a ratio below 1 and above 0 in the
    # denominator), and not at all in columns 1 and 2.
    pos = np.array([[0.5, 0.5, 0.5], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    neg = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])
    matched_pos = np.array([[0.0, 0.0, 2.0], [1.0, 1.0, 2.0]])  # var 0.5, 0.5, 0
    matched_neg = np.array([[0.0, 3.0, 3.0], [1.0, 3.0, 3.0]])  # var 0.5, 0, 0
    ratios = balance_report(pos, neg, matched_pos, matched_neg).variance_ratio_after
    assert ratios[0] == 1.0
    assert ratios[1] == np.inf  # positives spread, negatives do not
    assert np.isnan(ratios[2])  # neither spreads: no ratio, not inf
    # One matched pair has no sample variance at all: nan, not inf or a crash.
    single = balance_report(pos, neg, matched_pos[:1], matched_neg[:1]).variance_ratio_after
    assert all(np.isnan(single))


def test_balance_report_refuses_frames_whose_column_labels_disagree():
    # 0.4.0 took the names from `pos` and the values from every group by
    # POSITION: negatives with their columns in another order were compared
    # against the wrong confound under the positives' label. On this data the
    # gc SMD read 5.04 instead of 0.17, with nothing to say why.
    rng = np.random.default_rng(0)
    pos = pd.DataFrame({"gc": rng.normal(5, 1, 50), "length": rng.normal(0, 1, 50)})
    neg = pd.DataFrame({"gc": rng.normal(5, 1, 80), "length": rng.normal(0, 1, 80)})
    # Control: the same labels in the same order in all four groups is a report,
    # equal to the one on the bare arrays.
    report = balance_report(pos, neg, pos[:30], neg[:30])
    bare = balance_report(pos.to_numpy(), neg.to_numpy(), pos[:30].to_numpy(), neg[:30].to_numpy())
    assert report.columns == ["gc", "length"]
    assert report.smd_before == bare.smd_before
    assert report.smd_after == bare.smd_after
    assert report.smd_before == pytest.approx([0.16888, 0.07898], abs=5e-6)
    # A frame mixed with plain arrays has only its own labels to go by: accepted.
    assert balance_report(pos, neg.to_numpy(), pos, neg.to_numpy()).smd_before == bare.smd_before
    swapped = neg[["length", "gc"]]
    msg = "column labels differ: pos has ['gc', 'length'], {} has {}"
    with pytest.raises(ValueError) as err:
        balance_report(pos, swapped, pos, neg)
    assert str(err.value) == (
        "column labels differ: pos has ['gc', 'length'], neg has ['length', 'gc']. Groups are "
        "compared column by column by position; use the same columns in the same order in each."
    )
    with pytest.raises(ValueError, match=re.escape(msg.format("matched_neg", "['length', 'gc']"))):
        balance_report(pos, neg, pos, swapped)
    with pytest.raises(ValueError, match=re.escape(msg.format("matched_pos", "['gc', 'len']"))):
        balance_report(pos, neg, pos.rename(columns={"length": "len"}), neg)
    # Naming the columns does not make a reordered frame line up.
    with pytest.raises(ValueError, match=re.escape(msg.format("neg", "['length', 'gc']"))):
        balance_report(pos, swapped, pos, neg, columns=["gc", "length"])
    # The first labelled group is the yardstick when `pos` is a bare array.
    with pytest.raises(ValueError, match=re.escape("neg has ['gc', 'length'], matched_neg has")):
        balance_report(pos.to_numpy(), neg, pos.to_numpy(), swapped)


# --- complex confounds are refused, not cut to their real part (#16) --------

_REAL_POS = np.array([[0.0], [1.0], [2.0]])
_REAL_NEG = np.array([[0.0], [0.5], [1.0]])


def _complex_holders():
    """Each container a complex confound can arrive in, built from real rows + 5j."""

    def object_array(rows, cell):
        out = np.empty(rows.shape, dtype=object)
        for index, value in np.ndenumerate(rows):
            out[index] = cell(value + 5j)
        return out

    return {
        "complex-ndarray": lambda rows: rows + 5j,
        "list-of-python-complex": lambda rows: [[complex(v + 5j)] for v in rows[:, 0]],
        "object-numpy-complex": lambda rows: object_array(rows, np.complex128),
        "object-python-complex": lambda rows: object_array(rows, complex),
        "object-0d-arrays": lambda rows: object_array(rows, np.array),
        "frame-object-column": lambda rows: pd.DataFrame(
            {"gc": pd.Series([np.complex128(v + 5j) for v in rows[:, 0]], dtype=object)}
        ),
    }


_COMPLEX_CALLS = {
    # (call with the four real groups, which argument gets the complex one, prefix)
    "smd-pos": (lambda g: standardized_mean_differences(g[0], g[1]), 0, "pos"),
    "smd-neg": (lambda g: standardized_mean_differences(g[0], g[1]), 1, "neg"),
    "smd-ref-pos": (
        lambda g: standardized_mean_differences(g[2], g[3], reference=(g[0], g[1])),
        0,
        "reference: pos",
    ),
    "smd-ref-neg": (
        lambda g: standardized_mean_differences(g[2], g[3], reference=(g[0], g[1])),
        1,
        "reference: neg",
    ),
    "report-pos": (lambda g: balance_report(*g), 0, "unmatched: pos"),
    "report-neg": (lambda g: balance_report(*g), 1, "unmatched: neg"),
    "report-matched-pos": (lambda g: balance_report(*g), 2, "matched: pos"),
    "report-matched-neg": (lambda g: balance_report(*g), 3, "matched: neg"),
}


@pytest.mark.parametrize("holder", list(_complex_holders()))
@pytest.mark.parametrize("call", list(_COMPLEX_CALLS))
def test_complex_confounds_are_refused_not_cast_to_their_real_part(call, holder):
    # Regression: np.asarray(..., dtype=float) kept only the real part, with at
    # most a numpy ComplexWarning, so positives that differed from the
    # negatives only in their imaginary part were reported as balanced
    # (SMD 0.0). The same defect #16 fixed in propensity_logit,
    # incremental_validity and grouped_delta_ci.
    run, slot, who = _COMPLEX_CALLS[call]
    real = [_REAL_POS, _REAL_NEG, _REAL_POS[:2], _REAL_NEG[:2]]
    if holder == "frame-object-column":
        # Frames passed beside a frame must carry the same labels.
        real = [pd.DataFrame({"gc": g[:, 0]}) for g in real]
    # Positive control: the real values give a finite, non-zero answer.
    ok = run(real)
    first = ok[0] if isinstance(ok, list) else ok.smd_before[0]
    assert np.isfinite(first) and first != 0.0
    groups = list(real)
    groups[slot] = _complex_holders()[holder](_REAL_POS if slot % 2 == 0 else _REAL_NEG)
    with pytest.raises(ValueError) as e:
        run(groups)
    assert str(e.value) == (f"{who} is complex; casting it to float would drop the imaginary part")


def test_evaluate_confound_refuses_an_object_column_of_complex_confounds():
    # match_negatives refuses a complex column by its dtype but casts an object
    # column of complex values to its real part, so evaluate_confound used to
    # score a match made, and balanced, on numbers the caller never passed.
    df, prob, _ = confounded_frame(n_pos=40, n_neg=120, shift=0.0, seed=4)
    real = pd.Series(df["gc"].to_numpy(), dtype=object)
    kw = {"max_smd": None, "bootstrap_n": 100}
    # Positive control: the same real values in an object column evaluate,
    # exactly as the float column does.
    as_object = evaluate_confound(df.assign(gc=real), prob, ["gc"], 0.9, **kw)
    assert as_object == evaluate_confound(df, prob, ["gc"], 0.9, **kw)
    cplx = pd.Series([np.complex128(v + 1j) for v in df["gc"]], dtype=object)
    # The balance check refuses it; if match_negatives comes to refuse object
    # arrays itself, its own message (naming `pos_vecs`) is the right answer too.
    whole = (
        r"^(unmatched: pos|pos_vecs) is complex; casting it to float would drop the imaginary part$"
    )
    with pytest.raises(ValueError, match=whole):
        evaluate_confound(df.assign(gc=cplx), prob, ["gc"], 0.9, **kw)


# --- the helpers under standardized_mean_differences, pinned by value (#16) --
#
# Each input below has an SMD that can be written down by hand, chosen so that
# the line it pins changes the number: a 1-D input whose length could be read
# as two columns, a pooled SD of exactly 1, a 0/1 column whose p(1-p) differs
# from its sample variance, groups of one and two rows.


def test_a_1d_group_is_one_confound_with_a_hand_computed_smd():
    # pos var 5/3, neg var 1/3 (0/1 values, but pos is not 0/1, so sample
    # variances): pooled SD exactly 1, mean difference 1.5 - 0.5 = 1.
    assert standardized_mean_differences([0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 1.0, 1.0]) == [1.0]
    # The same values as one explicit column: the same answer.
    col = np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([[0.0], [0.0], [1.0], [1.0]])
    assert standardized_mean_differences(*col) == [1.0]
    # Read as two columns it would be two SMDs: the pin can tell.
    two = standardized_mean_differences([[0.0, 1.0], [2.0, 3.0]], [[0.0, 0.0], [1.0, 1.0]])
    assert len(two) == 2


def test_a_group_that_is_not_1d_or_2d_is_refused_by_its_whole_message():
    with pytest.raises(ValueError) as e:
        standardized_mean_differences(np.zeros((2, 1, 1)), np.zeros((2, 1)))
    assert str(e.value) == "pos: expected a 2-D (n_samples, n_confounds) array, got 3-D"
    with pytest.raises(ValueError) as e:
        standardized_mean_differences(np.zeros((2, 1)), 5.0)
    assert str(e.value) == "neg: expected a 2-D (n_samples, n_confounds) array, got 0-D"
    # Positive control: 2-D groups of the same values compare.
    assert standardized_mean_differences(np.zeros((2, 1)), np.zeros((2, 1))) == [0.0]


def test_low_precision_input_is_compared_in_float64():
    # float16 arithmetic would give -0.49827...; the float64 cast gives the
    # same answer as the float64 copy of the very same values, bit for bit.
    pos = np.array([[0.1], [0.2], [0.7]], dtype=np.float16)
    neg = np.array([[0.3], [0.3], [0.9]], dtype=np.float16)
    want = standardized_mean_differences(pos.astype(np.float64), neg.astype(np.float64))
    assert standardized_mean_differences(pos, neg) == want
    assert want == [pytest.approx(-0.4986047130668939, abs=1e-15)]
    # The pin can tell: the same SMD computed in float16 differs.
    d16 = float(pos.mean() - neg.mean())
    v16 = (float(pos.var(ddof=1)) + float(neg.var(ddof=1))) / 2
    assert d16 / np.sqrt(v16) != want[0]


def test_integer_and_bool_input_give_the_float_answer():
    pos, neg = [[0], [2], [4]], [[0], [1], [2]]
    assert standardized_mean_differences(pos, neg) == [1 / np.sqrt(2.5)]
    flags = standardized_mean_differences([[True], [True], [False], [True]], [[False], [True]])
    assert flags == standardized_mean_differences([[1.0], [1.0], [0.0], [1.0]], [[0.0], [1.0]])


def test_smd_refuses_an_empty_or_mismatched_group_without_a_prefix():
    # Called directly, the groups are the caller's own `pos` and `neg`: the
    # message names no pair (balance_report's say "unmatched: " / "matched: ").
    cases = [
        (([], [[1.0]]), "need both groups; got 0 positives and 1 negatives"),
        (([[1.0], [2.0]], []), "need both groups; got 2 positives and 0 negatives"),
        (([], []), "need both groups; got 0 positives and 0 negatives"),
        (([[1.0, 2.0]], [[3.0]]), "confound count differs: 2 vs 1"),
        (([[1.0]], [[2.0, 3.0]]), "confound count differs: 1 vs 2"),
    ]
    for (pos, neg), message in cases:
        with pytest.raises(ValueError) as e:
            standardized_mean_differences(pos, neg)
        assert str(e.value) == message
    # Positive control: one row each is enough to compare.
    assert standardized_mean_differences([[1.0]], [[3.0]]) == [-np.inf]


def test_an_unknown_denominator_is_refused_by_its_whole_message():
    for bad in ("POOLED", "treated", None):
        with pytest.raises(ValueError) as e:
            standardized_mean_differences([[0.0], [1.0]], [[1.0], [2.0]], denominator=bad)
        assert str(e.value) == (f"denominator must be one of ('pooled', 'positives'), got {bad!r}")
    with pytest.raises(ValueError) as e:
        balance_report([[0.0], [1.0]], [[1.0], [2.0]], [[0.0]], [[1.0]], denominator="POOLED")
    assert str(e.value) == "denominator must be one of ('pooled', 'positives'), got 'POOLED'"
    # Positive control: both documented names, and the default, are accepted.
    pos, neg = [[0.0], [2.0], [4.0]], [[0.0], [1.0], [2.0]]
    assert standardized_mean_differences(pos, neg, denominator="pooled") == [1 / np.sqrt(2.5)]
    assert standardized_mean_differences(pos, neg) == [1 / np.sqrt(2.5)]
    assert standardized_mean_differences(pos, neg, denominator="positives") == [0.5]


def test_a_0_1_confound_uses_p_one_minus_p_in_both_groups():
    # pos: p = 3/4, p(1-p) = 3/16 (sample variance would be 1/4); neg: p = 1/4,
    # 3/16 too. Pooled SD sqrt(3/16), positives' SD the same; diff 1/2.
    pos = [[1.0], [1.0], [1.0], [0.0]]
    neg = [[0.0], [0.0], [0.0], [1.0]]
    want = [0.5 / np.sqrt(3 / 16)]
    assert standardized_mean_differences(pos, neg) == want
    assert standardized_mean_differences(pos, neg, denominator="positives") == want
    # Unequal p: pos p = 1/2 (1/4), neg p = 1/4 (3/16). Pooled sqrt(7/32).
    pos = [[1.0], [0.0], [1.0], [0.0]]
    assert standardized_mean_differences(pos, neg) == [0.25 / np.sqrt(7 / 32)]
    assert standardized_mean_differences(pos, neg, denominator="positives") == [0.25 / 0.5]


def test_a_column_is_0_1_only_if_it_is_0_1_in_both_groups():
    # Column 0: positives continuous, negatives 0/1. Column 1: the reverse.
    # Neither is 0/1 as a whole, so both groups use sample variances.
    pos = [[0.5, 1.0], [1.5, 0.0], [2.5, 1.0]]  # col 0 var 1, col 1 var 1/3
    neg = [[0.0, 0.5], [1.0, 2.5]]  # col 0 var 1/2, col 1 var 2
    smd = standardized_mean_differences(pos, neg)
    assert smd == [1.0 / np.sqrt(0.75), (2 / 3 - 1.5) / np.sqrt(7 / 6)]
    # Read as 0/1 (p(1-p) on its 0/1 group) column 0 would divide by
    # sqrt((1 + 1/4) / 2) instead: the pin can tell.
    assert smd[0] != 1.0 / np.sqrt(0.625)


def test_sample_variances_need_two_rows_and_use_ddof_1():
    # Two rows each: ddof=1 variances 2 and 8, pooled SD sqrt(5); diff -2.
    assert standardized_mean_differences([[0.0], [2.0]], [[1.0], [5.0]]) == [-2 / np.sqrt(5)]
    # Three rows: var(ddof=1) of (0, 3, 6) is 9, of (0, 0, 3) is 3.
    assert standardized_mean_differences([[0.0], [3.0], [6.0]], [[0.0], [0.0], [3.0]]) == [
        2 / np.sqrt(6)
    ]
    # One row each: no spread to standardise by, so the sign of the
    # difference, as inf (not nan, not a difference over a made-up SD of 1).
    assert standardized_mean_differences([[2.0]], [[3.0]]) == [-np.inf]
    assert standardized_mean_differences([[3.0]], [[2.0]]) == [np.inf]
    assert standardized_mean_differences([[2.0]], [[2.0]]) == [0.0]
    # One row against several: the lone row contributes variance 0, the other
    # its own (2), so the pooled SD is exactly 1 and the SMD is the difference.
    assert standardized_mean_differences([[2.0]], [[0.0], [2.0]]) == [1.0]


def test_no_spread_gives_signed_infinity_or_zero():
    # Constant and equal: 0.0. Constant and apart: inf with the difference's
    # sign, in either direction.
    assert standardized_mean_differences(np.ones((3, 1)), np.ones((4, 1))) == [0.0]
    assert standardized_mean_differences(np.zeros((3, 1)), np.ones((4, 1))) == [-np.inf]
    assert standardized_mean_differences(np.full((3, 1), 7.0), np.full((2, 1), 5.0)) == [np.inf]
    # Spread in the reference makes the same means finite again.
    ref = (np.array([[0.0], [2.0]]), np.array([[0.0], [0.0]]))  # pooled SD 1
    assert standardized_mean_differences(
        np.full((3, 1), 7.0), np.full((2, 1), 5.0), reference=ref
    ) == [2.0]


# --- No confound columns. (n, 0) groups passed every shape check: the SMDs
# came back [] and balance_report built a BalanceReport whose every summary
# leaked numpy's own ValueError ("zero-size array to reduction operation
# maximum which has no identity" from .balanced(), "max() iterable argument is
# empty" from .format()), naming neither the report nor the empty input.
def test_no_confound_columns_is_refused_where_the_groups_are_read():
    none = np.zeros((2, 0)), np.zeros((3, 0))
    with pytest.raises(ValueError) as exc:
        standardized_mean_differences(*none)
    assert str(exc.value) == "no confound columns; there is nothing to balance"
    with pytest.raises(ValueError) as exc:
        balance_report(*none, *none)
    assert str(exc.value) == "unmatched: no confound columns; there is nothing to balance"
    with pytest.raises(ValueError) as exc:
        standardized_mean_differences(np.ones((2, 1)), np.ones((3, 1)), reference=none)
    assert str(exc.value) == "reference: no confound columns; there is nothing to balance"
    # Positive control: one confound gives a report every summary can read.
    one = np.array([[0.0], [1.0]]), np.array([[0.0], [2.0], [4.0]])
    report = balance_report(*one, *one)
    assert report.columns == ["x0"]
    assert report.balanced(threshold=10.0) is True
    assert "x0" in report.format()


# --- the confound's units. An SMD and a variance ratio are ratios of the data
# to itself, so a confound measured in other units gives the same numbers.
# 0.4.0 squared the raw values to take a variance: above ~1e154 the squares
# overflowed to inf, the SD was inf and every SMD read 0.0 (balanced); below
# ~1e-162 they underflowed to 0, and every SMD read +-inf.

_UNITS_POS = np.array([[0.5, 1.0], [2.0, 4.0], [1.0, 3.0], [3.5, 2.0]])
_UNITS_NEG = np.array([[1.0, 0.0], [3.0, 2.0], [2.0, 2.5], [2.5, 1.0], [4.0, 3.0]])


@pytest.mark.parametrize("exponent", [-1000, -560, -540, -300, -1, 0, 1, 300, 540, 1000])
@pytest.mark.parametrize("denominator", ["pooled", "positives"])
def test_balance_does_not_depend_on_the_confounds_units(exponent, denominator):
    # A power of two rescales a float exactly, so the right answer is the
    # unscaled one bit for bit, not merely approximately.
    pos, neg = _UNITS_POS, _UNITS_NEG
    want = balance_report(pos, neg, pos[:3], neg[:3], denominator=denominator)
    # Positive control: the unscaled report is the hand-checkable ordinary one.
    assert all(np.isfinite(want.smd_before)) and all(v != 0.0 for v in want.smd_before)
    assert all(np.isfinite(want.variance_ratio_after))
    scaled = [np.ldexp(g, exponent) for g in (pos, neg, pos[:3], neg[:3])]
    got = balance_report(*scaled, denominator=denominator)
    assert got.smd_before == want.smd_before
    assert got.smd_after == want.smd_after
    assert got.variance_ratio_after == want.variance_ratio_after
    direct = standardized_mean_differences(
        scaled[2], scaled[3], denominator=denominator, reference=(scaled[0], scaled[1])
    )
    assert direct == want.smd_after


def test_a_0_1_confound_beside_a_confound_in_huge_units_is_unchanged():
    # Units are a property of a column: a 0/1 column keeps its p(1-p) SD even
    # when the column next to it is in units of 2**1000.
    flags_pos = np.array([[1.0], [1.0], [1.0], [0.0]])
    flags_neg = np.array([[0.0], [0.0], [0.0], [1.0]])
    pos = np.hstack([flags_pos, np.ldexp(_UNITS_POS[:, :1], 1000)])
    neg = np.hstack([flags_neg, np.ldexp(_UNITS_NEG[:4, :1], 1000)])
    smd = standardized_mean_differences(pos, neg)
    assert smd[0] == 0.5 / np.sqrt(3 / 16)  # as in test_a_0_1_confound_uses_p_one_minus_p
    assert smd[1] == standardized_mean_differences(_UNITS_POS[:, :1], _UNITS_NEG[:4, :1])[0]


def test_groups_of_one_huge_constant_are_balanced_not_nan():
    # 0.4.0 summed 1.5e308 + 1.5e308 to inf for the mean: inf - inf is nan.
    big = np.full((2, 1), 1.5e308)
    assert standardized_mean_differences(big, big) == [0.0]
    assert standardized_mean_differences(big, -big) == [np.inf]
    assert standardized_mean_differences(-big, big) == [-np.inf]
    # Positive control: the same shapes at an ordinary scale.
    assert standardized_mean_differences(np.ones((2, 1)), np.ones((2, 1))) == [0.0]


def test_a_confound_in_huge_units_is_refused_when_matching_did_not_balance_it():
    # The README's case: a classifier that is NOTHING BUT the confound. With gc
    # in units of 2**540, 0.4.0 read |SMD| 0.0 before and after matching and
    # returned "confound-robust", the verdict the balance check exists to stop.
    df, prob, anchor = confounded_frame()
    huge = df.assign(gc=np.ldexp(df["gc"].to_numpy(), 540))
    message = r"gc: matching did not balance 'gc': \|SMD\| = 0\.987 after matching \(was 2\.010\)"
    with pytest.raises(ValueError, match=message):
        evaluate_confound(huge, prob, ["gc"], anchor, name="gc", bootstrap_n=200)
    # Positive control: the same units with a caliper balance and are scored,
    # with the verdict and the balance of the ordinary units.
    kw = {"name": "gc", "caliper": 0.1, "bootstrap_n": 200}
    result = evaluate_confound(huge, prob, ["gc"], anchor, **kw)
    plain = evaluate_confound(df, prob, ["gc"], anchor, **kw)
    assert result.verdict == plain.verdict == DRIVEN
    assert result.balance == plain.balance


# --- a NaN is not a difference. Called directly (match_negatives refuses NaN,
# so evaluate_confound never gets here), a group holding NaN has no mean or
# variance; 0.4.0 reported a definite infinity for it in two places, because
# copysign(inf, nan) is +-inf and `nan > 0` is False.


def test_a_nan_mean_against_a_reference_with_no_spread_is_nan_not_infinite():
    flat = (np.ones((2, 1)), np.ones((3, 1)))  # SD 0
    for pos, neg in (([[np.nan], [1.0]], [[1.0], [1.0]]), ([[1.0], [1.0]], [[1.0], [-np.nan]])):
        assert np.isnan(standardized_mean_differences(pos, neg, reference=flat)[0])
    # Positive control: the same reference with real means apart is a signed
    # infinity, and with equal means 0.0.
    assert standardized_mean_differences([[2.0]], [[1.0]], reference=flat) == [np.inf]
    assert standardized_mean_differences([[1.0]], [[2.0]], reference=flat) == [-np.inf]
    assert standardized_mean_differences([[1.0]], [[1.0]], reference=flat) == [0.0]


def test_a_variance_ratio_over_a_nan_variance_is_nan_not_infinite():
    pos = np.array([[0.5], [1.0], [2.0]])
    neg = np.array([[1.0], [1.5], [3.0]])
    ratio = balance_report(pos, neg, pos[:2], [[0.5], [np.nan]]).variance_ratio_after
    assert np.isnan(ratio[0])
    ratio = balance_report(pos, neg, [[0.5], [np.nan]], [[1.0], [1.0]]).variance_ratio_after
    assert np.isnan(ratio[0])
    # Positive control: matched negatives with no spread, beside positives that
    # have some, are the one case read as infinite.
    assert balance_report(pos, neg, pos[:2], [[1.0], [1.0]]).variance_ratio_after == [np.inf]


def test_the_unit_covers_the_compared_groups_not_only_the_reference():
    # Ten rows of 1.5e308 sum past the float range. Measured against an
    # ordinary reference (pooled SD 1), the means must still be taken in a unit
    # that fits the compared groups: 1.5e308 - 1.4e308 over SD 1 is 1e307.
    ref = (np.array([[0.0], [2.0]]), np.array([[0.0], [0.0]]))
    pos, neg = np.full((10, 1), 1.5e308), np.full((10, 1), 1.4e308)
    got = standardized_mean_differences(pos, neg, reference=ref)
    assert got == [pytest.approx(1e307, rel=1e-12)]
    # Positive control: the same reference with ordinary groups.
    assert standardized_mean_differences(pos / 1e308, neg / 1e308, reference=ref) == [
        pytest.approx(0.1, rel=1e-12)
    ]
    # An infinite value does not set the unit (it has no exponent): beside
    # negatives whose plain sum overflows, the difference is still +inf, not
    # inf - inf = nan.
    assert standardized_mean_differences([[np.inf]], neg, reference=ref) == [np.inf]
    assert standardized_mean_differences(neg, [[np.inf]], reference=ref) == [-np.inf]

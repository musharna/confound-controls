"""Golden outputs: rendered tables and refusal messages pinned character for character.

Every expected string here was worked out by hand from the code (each format
spec counted column by column) and the numbers from closed forms, not copied
from a run. Each test also carries a positive control: a contrasting input that
renders differently, or the legitimate path that still succeeds.

The tests marked xfail(strict=True) reproduce defects in what a caller is shown;
each reason names the defect. They are left failing on purpose: this audit adds
tests only, and a fix belongs in the module's own PR.
"""

from __future__ import annotations

import math
import random
import re

import numpy as np
import pandas as pd
import pytest

from confound_controls import (
    ROBUST,
    AurocCI,
    BalanceReport,
    ConfoundResult,
    ControlSpan,
    balance_report,
    bootstrap_auroc,
    dinucleotide_shuffle,
    evaluate_confound,
    format_battery,
    match_negatives,
    paired_delta_auroc,
    sample_control_span,
)

# --- helpers -----------------------------------------------------------------


def _report(columns, before, after, ratios):
    return BalanceReport(
        columns=list(columns),
        smd_before=list(before),
        smd_after=list(after),
        variance_ratio_after=list(ratios),
        n_positives_after=10,
        n_negatives_after=10,
    )


def _result(balance=None):
    return ConfoundResult(
        name="gc",
        ci=AurocCI(point=0.71234, lo=0.61234, hi=0.81234),
        recovery=0.6789,
        verdict=ROBUST,
        n_positives=12,
        n_matched_negatives=12,
        match_complete=True,
        match_selective=True,
        balance=balance,
    )


def _right_edge(line: str, text: str) -> int:
    """Index one past the end of `text` in `line` (the column's right edge)."""
    return line.index(text) + len(text)


_ROW = "AUROC=0.7123 CI[0.6123,0.8123] recovery=0.68 npos=12 -> confound-robust"


# --- BalanceReport.format ------------------------------------------------------


def test_balance_table_is_pinned_whole_for_names_wider_than_the_header():
    # width = len("log_basemean") = 12. Rows are f"  {c:12s}  {b:10.3f}  {a:9.3f}  {ratio}",
    # ratio f"{v:7.3f}" or "      -" for nan.
    report = _report(
        ["log_basemean", "is_cpg", 7],
        [2.0104, -0.5, math.inf],
        [-0.0049, 0.0, -math.inf],
        [1.0173, math.nan, math.inf],
    )
    assert report.format().splitlines() == [
        "  confound      SMD before  SMD after  var ratio",
        "  log_basemean       2.010     -0.005    1.017",
        "  is_cpg            -0.500      0.000        -",
        "  7                    inf       -inf      inf",
    ]
    assert not report.format().endswith("\n")
    # Positive control: a finite ratio where the nan was renders as a number,
    # and the dash is gone; nothing else on the table moves.
    finite = _report(["log_basemean", "is_cpg"], [2.0104, -0.5], [-0.0049, 0.0], [1.0173, 0.25])
    assert finite.format().splitlines()[2] == "  is_cpg            -0.500      0.000    0.250"


def test_balance_report_table_from_hand_computed_groups():
    # pos = 0, 2, 4 (mean 2, var 4); neg = 2, 4, 6, 8 (mean 5, var 20/3).
    # Pooled reference SD = sqrt((4 + 20/3) / 2) = sqrt(16/3) = 4/sqrt(3).
    # before = (2 - 5) / (4/sqrt(3)) = -3*sqrt(3)/4; after, against matched
    # neg = 2, 4, 6 (mean 4, var 4): (2 - 4) / (4/sqrt(3)) = -sqrt(3)/2;
    # variance ratio after = 4 / 4 = 1.
    pos, neg = [0.0, 2.0, 4.0], [2.0, 4.0, 6.0, 8.0]
    mneg = [2.0, 4.0, 6.0]
    report = balance_report(pos, neg, pos, mneg, columns=["gc_content"])
    assert report.smd_before == [pytest.approx(-3 * math.sqrt(3) / 4, rel=1e-12)]
    assert report.smd_after == [pytest.approx(-math.sqrt(3) / 2, rel=1e-12)]
    assert report.variance_ratio_after == [1.0]
    assert (report.n_positives_after, report.n_negatives_after) == (3, 3)
    assert report.format() == (
        "  confound    SMD before  SMD after  var ratio\n"
        "  gc_content      -1.299     -0.866    1.000"
    )
    # Positive control: the positives' SD (2) as the yardstick moves both SMDs
    # to -3/2 and -2/2, and only those two cells change.
    by_pos = balance_report(pos, neg, pos, mneg, columns=["gc_content"], denominator="positives")
    assert by_pos.format().splitlines()[1] == "  gc_content      -1.500     -1.000    1.000"
    # ...and a 0/1 confound renders its variance ratio as a dash.
    binary = balance_report([1, 1, 0], [0, 0, 0, 1], [1, 1, 0], [0, 1, 0], columns=["has_tata"])
    assert binary.format().splitlines()[1].endswith("        -")


@pytest.mark.xfail(
    strict=True,
    reason="BalanceReport.format sizes the name column to the names only, so with every "
    "name shorter than 'confound' the header labels sit 6+ columns right of their numbers",
)
def test_balance_table_header_lines_up_when_every_name_is_shorter_than_confound():
    wide = _report(["log_basemean"], [2.01], [0.005], [1.017]).format().splitlines()
    # Positive control: with a name wider than the header word, each number
    # ends exactly under the end of its label.
    assert _right_edge(wide[1], "2.010") == _right_edge(wide[0], "SMD before")
    assert _right_edge(wide[1], "0.005") == _right_edge(wide[0], "SMD after")
    # The README's own confound, "gc": width = 2, the header pads "confound"
    # to 2 (i.e. not at all) and the rows pad "gc" to 2, so every number ends
    # 6 columns left of its label: "  gc       2.010" under "  confound  SMD before".
    header, row = _report(["gc"], [2.01], [0.005], [1.017]).format().splitlines()
    assert _right_edge(row, "2.010") == _right_edge(header, "SMD before")
    assert _right_edge(row, "0.005") == _right_edge(header, "SMD after")


@pytest.mark.xfail(
    strict=True,
    reason="BalanceReport.format prints the variance ratio 7 wide under the 9-wide "
    "'var ratio' label, so that column alone ends 2 characters short of its header",
)
def test_balance_table_variance_ratio_ends_under_its_label():
    header, row = _report(["log_basemean"], [2.01], [0.005], [1.017]).format().splitlines()
    # Positive control: both SMD columns are right-aligned to their labels.
    assert _right_edge(row, "2.010") == _right_edge(header, "SMD before")
    assert _right_edge(row, "0.005") == _right_edge(header, "SMD after")
    assert _right_edge(row, "1.017") == _right_edge(header, "var ratio")


# --- BalanceReport.require_balanced ---------------------------------------------


def test_require_balanced_message_is_pinned_whole():
    report = _report(["gc", "len"], [1.5, 0.2], [0.05, -0.3], [1.0, 1.0])
    with pytest.raises(ValueError) as e:
        report.require_balanced(0.25, name="joint")
    assert str(e.value) == (
        "joint: matching did not balance 'len': |SMD| = 0.300 after matching "
        "(was 1.500) exceeds 0.25. The matched set is still confounded, so a "
        "classifier that separates it has not been shown to be robust to this "
        "confound. Pass caliper=... to drop positives with no close negative "
        "(try 0.2), supply a larger negative pool, or pass max_smd=None to "
        "inspect the result anyway."
    )
    # Positive control: at the threshold exactly (|-0.3| <= 0.3) it passes and
    # returns the report itself.
    assert report.require_balanced(0.3) is report


@pytest.mark.xfail(
    strict=True,
    reason="require_balanced rounds |SMD| to 3 places, so 0.1004 is refused as "
    "'|SMD| = 0.100 ... exceeds 0.1', a message that contradicts itself",
)
def test_require_balanced_never_prints_a_value_that_reads_as_within_the_threshold():
    def printed_smd(smd_after):
        with pytest.raises(ValueError) as e:
            _report(["gc"], [0.5], [smd_after], [1.0]).require_balanced(0.1)
        return float(re.search(r"\|SMD\| = (\S+) after", str(e.value)).group(1))

    # Positive control: a clear miss prints a number that visibly exceeds 0.1.
    assert printed_smd(0.3) == 0.3
    # 0.1004 > 0.1, so the gate rightly refuses it ...
    assert not _report(["gc"], [0.5], [0.1004], [1.0]).balanced(0.1)
    # ... but the caller is told the SMD is 0.100, which does not exceed 0.1.
    assert printed_smd(0.1004) > 0.1


# --- format_battery ---------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="format_battery's IMBALANCED flag rounds |SMD| to 3 places, so a result "
    "flagged for 0.1004 reads '[IMBALANCED: max |SMD| = 0.100]', i.e. at the line",
)
def test_imbalanced_flag_never_prints_a_value_that_reads_as_balanced():
    def flagged(smd_after):
        text = format_battery({"gc": _result(_report(["gc"], [0.5], [smd_after], [1.0]))}, 0.9)
        return float(re.search(r"max \|SMD\| = (\S+)\]", text).group(1))

    # Positive control: the flag on a clear imbalance, pinned whole.
    text = format_battery({"gc": _result(_report(["gc"], [0.5], [0.2], [1.0]))}, 0.9)
    assert text.splitlines()[2] == f"  gc                 {_ROW}  [IMBALANCED: max |SMD| = 0.200]"
    assert flagged(0.1004) > 0.1


def _caliper_free_frame():
    """Two positives (gc 0, 1) and four negatives (gc 0.3, 1.3, 5, 6).

    Nearest matching pairs 0 with 0.3 and 1 with 1.3. Reference SD, pooled
    over the UNMATCHED groups: var(0, 1) = 1/2; the negatives' mean is 3.15,
    squared deviations 8.1225, 3.4225, 3.4225, 8.1225, var = 23.09/3; so
    sd = sqrt((1/2 + 23.09/3) / 2). SMD after = (0.5 - 0.8) / sd = -0.148...,
    before = (0.5 - 3.15) / sd = -1.309....
    """
    df = pd.DataFrame(
        {
            "id": ["p0", "p1", "n0", "n1", "n2", "n3"],
            "label": [1, 1, 0, 0, 0, 0],
            "gc": [0.0, 1.0, 0.3, 1.3, 5.0, 6.0],
        }
    )
    probs = {"p0": 0.9, "p1": 0.8, "n0": 0.2, "n1": 0.85, "n2": 0.1, "n3": 0.3}
    sd = math.sqrt((0.5 + 23.09 / 3) / 2)
    return df, probs, -0.3 / sd, -2.65 / sd


@pytest.mark.xfail(
    strict=True,
    reason="format_battery flags IMBALANCED at a fixed 0.1, ignoring the max_smd the "
    "caller passed, so a result evaluate_confound accepted at max_smd=0.2 prints as imbalanced",
)
def test_imbalanced_flag_follows_the_max_smd_the_result_was_accepted_at():
    df, probs, smd_after, smd_before = _caliper_free_frame()
    # Positive control: at the default max_smd=0.1 the gate refuses this match,
    # by the hand-computed SMDs.
    with pytest.raises(ValueError) as e:
        evaluate_confound(df, probs, ["gc"], 0.9, name="gc", bootstrap_n=200)
    assert str(e.value).startswith(
        f"gc: matching did not balance 'gc': |SMD| = {abs(smd_after):.3f} after matching "
        f"(was {abs(smd_before):.3f}) exceeds 0.1."
    )
    assert f"{abs(smd_after):.3f}" == "0.148"
    # At max_smd=0.2 the caller declared 0.148 balanced and the gate agreed.
    res = evaluate_confound(df, probs, ["gc"], 0.9, name="gc", max_smd=0.2, bootstrap_n=200)
    assert res.balance.smd_after == [pytest.approx(smd_after, rel=1e-12)]
    assert res.balance.smd_before == [pytest.approx(smd_before, rel=1e-12)]
    assert res.balance.balanced(0.2)
    # The printed battery then contradicts the gate the result passed.
    assert "[IMBALANCED" not in format_battery({"gc": res}, 0.9)


@pytest.mark.xfail(
    strict=True,
    reason="format_battery formats each key with ':18s', so a non-str key that "
    "run_battery accepts (an int) crashes with \"Unknown format code 's'\"",
)
def test_format_battery_prints_a_non_str_key_like_its_str():
    res = _result()
    # Positive control: the str key "1", pinned whole.
    expected = "\n".join(
        [
            "confound battery (anchor AUROC=0.9000)",
            "",
            f"  1                  {_ROW}",
            "",
            "BATTERY PASS: True",
        ]
    )
    assert format_battery({"1": res}, 0.9) == expected
    assert format_battery({1: res}, 0.9) == expected


# --- MatchResult refusals ----------------------------------------------------------


def test_require_complete_message_is_pinned_at_and_past_ten_unmatched():
    # 12 positives on 2 negatives: positions 2..11 unmatched, exactly 10, no "...".
    m = match_negatives(np.zeros((12, 1)), ["a", "b"], np.zeros((2, 1)))
    with pytest.raises(ValueError) as e:
        m.require_complete()
    assert str(e.value) == (
        "matched only 2 of 12 positives; the negative pool ran out. Unmatched "
        "positive positions: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]"
    )
    # One more positive: 11 unmatched, the first 10 shown and "..." after.
    m = match_negatives(np.zeros((13, 1)), ["a", "b"], np.zeros((2, 1)))
    with pytest.raises(ValueError) as e:
        m.require_complete()
    assert str(e.value) == (
        "matched only 2 of 13 positives; the negative pool ran out. Unmatched "
        "positive positions: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]..."
    )
    # Positive control: two positives on that pool match completely.
    m = match_negatives(np.zeros((2, 1)), ["a", "b"], np.zeros((2, 1)))
    assert m.require_complete() is m


def test_require_selective_message_is_pinned_whole():
    m = match_negatives([[0.0], [1.0]], ["a", "b"], [[0.0], [1.0]])
    with pytest.raises(ValueError) as e:
        m.require_selective()
    assert str(e.value) == (
        "matching consumed the entire negative pool (2 matched from 2 available), "
        "so it selected nothing and the control is vacuous -- the matched "
        "comparison equals the unmatched one and will report the confound as "
        "ruled out. Supply more negatives than positives, or pass "
        "require_selective_match=False if you intend this."
    )
    # Positive control: one negative to spare and matching chose.
    m = match_negatives([[0.0], [1.0]], ["a", "b", "c"], [[0.0], [1.0], [9.0]])
    assert m.matched_ids == ["a", "b"]
    assert m.require_selective() is m


@pytest.mark.xfail(
    strict=True,
    reason="MatchResult.require_complete always blames 'the negative pool ran out', "
    "also when a caliper left positives unmatched with unused negatives still in the pool",
)
def test_require_complete_does_not_blame_the_pool_when_the_caliper_refused():
    # Positive control: no caliper, 3 positives on 2 negatives, the pool really ran out.
    m = match_negatives([[0.0], [1.0], [2.0]], ["a", "b"], [[0.0], [1.0]])
    with pytest.raises(ValueError) as e:
        m.require_complete()
    assert str(e.value) == (
        "matched only 2 of 3 positives; the negative pool ran out. "
        "Unmatched positive positions: [2]"
    )
    # Caliper 0.5: the positive at 10 has no negative within it, and three of
    # the four negatives are still unused when it is refused.
    m = match_negatives([[0.0], [10.0]], list("abcd"), [[0.1], [0.2], [0.3], [0.4]], caliper=0.5)
    assert (m.matched_ids, m.unmatched_positions, m.n_pool) == (["a"], [1], 4)
    with pytest.raises(ValueError) as e:
        m.require_complete()
    assert "ran out" not in str(e.value)


# --- evaluate_confound refusals ------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="evaluate_confound's duplicate-id refusal lists numpy scalars, so integer "
    "ids print as '(e.g. [np.int64(3)])' instead of the ids the caller used",
)
def test_duplicate_id_refusal_prints_integer_ids_as_the_caller_wrote_them():
    tail = (
        "An id must name exactly one row: probabilities are looked up by id and "
        "the evaluated set is rebuilt by id, so a duplicate silently drags its "
        "twin into the evaluation and the reported 1:1 design is not 1:1."
    )

    def refusal(ids):
        df = pd.DataFrame({"id": ids, "label": [1, 0, 0, 0, 0], "gc": [0.0, 1, 2, 3, 4]})
        with pytest.raises(ValueError) as e:
            evaluate_confound(df, {}, ["gc"], 0.9)
        return str(e.value)

    # Positive control: string ids print as written.
    assert refusal(["p0", "n1", "n2", "n3", "n3"]) == (
        f"confound: 1 duplicate id(s) in column 'id' (e.g. ['n3']). {tail}"
    )
    assert refusal([0, 1, 2, 3, 3]) == (
        f"confound: 1 duplicate id(s) in column 'id' (e.g. [3]). {tail}"
    )


# --- bootstrap refusals: the class counts they print ------------------------------------


def test_bootstrap_refusal_is_pinned_whole_on_0_1_labels():
    # Two rows: a single resample (seed 1) draws one class only, 0 of 1 < 1/2.
    with pytest.raises(ValueError) as e:
        bootstrap_auroc([0, 1], [0.2, 0.8], n=1, seed=1)
    assert str(e.value) == (
        "only 0 of 1 bootstrap resamples contained both classes; the interval "
        "would be built from too few replicates to mean anything (n_pos=1, n_neg=1)"
    )
    # Positive control: four rows, enough resamples, and the interval is built.
    assert bootstrap_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n=50, seed=1).point == 1.0


@pytest.mark.xfail(
    strict=True,
    reason="bootstrap_auroc counts negatives as y == 0, but roc_auc_score also takes "
    "-1/1 labels, so the refusal reports n_neg=0 for data holding negatives",
)
def test_bootstrap_refusal_counts_negatives_on_minus_one_one_labels():
    # Positive control: -1/1 labels are accepted, the AUROC is the 0/1 one.
    assert bootstrap_auroc([-1, -1, 1, 1], [0.1, 0.2, 0.8, 0.9], n=50, seed=1).point == 1.0
    with pytest.raises(ValueError) as e:
        bootstrap_auroc([-1, 1], [0.2, 0.8], n=1, seed=1)
    assert str(e.value).endswith("(n_pos=1, n_neg=1)")


@pytest.mark.xfail(
    strict=True,
    reason="paired_delta_auroc counts negatives as y == 0, but roc_auc_score also "
    "takes -1/1 labels, so the refusal reports n_neg=0 for data holding negatives",
)
def test_paired_delta_refusal_counts_negatives_on_minus_one_one_labels():
    p = [0.2, 0.8]
    # Positive control: on 0/1 labels the same refusal is pinned whole.
    with pytest.raises(ValueError) as e:
        paired_delta_auroc([0, 1], p, p, n=1, seed=1)
    assert str(e.value) == (
        "only 0 of 1 resamples contained both classes; the interval would rest "
        "on too few replicates to mean anything (n_pos=1, n_neg=1)"
    )
    with pytest.raises(ValueError) as e:
        paired_delta_auroc([-1, 1], p, p, n=1, seed=1)
    assert str(e.value).endswith("(n_pos=1, n_neg=1)")


# --- sequence refusals ---------------------------------------------------------------


def test_require_changed_message_is_pinned_for_a_sequence_too_short_to_shuffle():
    short = dinucleotide_shuffle("AC", seed=0)
    assert (short.sequence, short.changed, short.attempts) == ("AC", False, 0)
    with pytest.raises(ValueError) as e:
        short.require_changed()
    assert str(e.value) == (
        "dinucleotide shuffle returned the input unchanged after 0 attempts, so "
        "any ablation built on it is inert and will report the model as surviving "
        "an ablation that never happened. Short, low-complexity or homopolymeric "
        "sequences often cannot be reshuffled at all."
    )
    # Positive control: a shuffle that changed the sequence passes the guard
    # and keeps every dinucleotide count.
    seq = "ACGTTGCAACGGTACCATGA"
    shuffled = dinucleotide_shuffle(seq, seed=0)
    assert shuffled.require_changed() is shuffled
    assert shuffled.sequence != seq and sorted(shuffled.sequence) == sorted(seq)


def test_require_disjoint_message_is_pinned_from_a_real_placement():
    # One real span covers the whole sequence, so no placement can be clear of
    # it; random.Random(0).randint(0, 7) draws the fallback start.
    span = sample_control_span(10, 3, [(0, 10)], random.Random(0), attempts=2)
    rng = random.Random(0)
    expected_start = [rng.randint(0, 7) for _ in range(3)][-1]
    assert span == ControlSpan(expected_start, 3, False)
    with pytest.raises(ValueError) as e:
        span.require_disjoint()
    assert str(e.value) == (
        f"could not place a length-3 control span clear of the real spans; the "
        f"returned start {expected_start} OVERLAPS them, so the 'random control' is "
        f"a partial real knockout and will be compared against itself. Use a "
        f"longer sequence, a shorter total, or accept it explicitly."
    )
    # Positive control: with no real spans the first draw is clear, and kept.
    clear = sample_control_span(10, 3, [], random.Random(0))
    assert clear == ControlSpan(random.Random(0).randint(0, 7), 3, True)
    assert clear.require_disjoint() is clear

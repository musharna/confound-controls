"""Audit: what the package reports on success and on failure.

This package has no `logging` calls and writes nothing to stdout or stderr.
Its observability surface is (a) the text of the errors it raises, which is
all a caller sees when a control refuses to run, and (b) the two text reports,
`format_battery` and `BalanceReport.format`. The tests here check that:

- a refusal names the failing confound and states the cause that actually
  applies, with enough context to act on;
- the reports render every input the API accepts, with values under their
  headings;
- a refusal quotes at most a few identifiers and never echoes a probability or
  a confound value (an id can be a patient or sample identifier);
- the success path is silent on stdout, stderr, `logging` and `warnings`, and
  its only output is the report it returns.

Tests marked `xfail(strict=True)` reproduce a bug in the current code; each
carries a positive control that passes today, ahead of the assertion that
fails.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc
from confound_controls import (
    ROBUST,
    AurocCI,
    ConfoundResult,
    ablation_control,
    balance_report,
    bootstrap_auroc,
    evaluate_confound,
    format_battery,
    match_negatives,
    paired_delta_auroc,
    run_battery,
)

ANCHOR = 0.9


def _two_confound_frame(at_neg: list[float] | None = None) -> tuple[pd.DataFrame, dict]:
    """5 positives, 20 negatives, two confounds.

    On "gc" every positive has a negative at exactly its own value, so a
    caliper match on it is complete. On "at" the positives sit at 10..14 and
    the negatives at 0..19 by default; `at_neg` replaces the negatives' "at".
    """
    pos_gc = [0.0, 1.0, 2.0, 3.0, 4.0]
    neg_gc = [float(i % 5) + (0.0 if i < 5 else 0.5 + i) for i in range(20)]
    pos_at = [10.0, 11.0, 12.0, 13.0, 14.0]
    neg_at = at_neg if at_neg is not None else [float(i) for i in range(20)]
    ids = [f"p{i}" for i in range(5)] + [f"n{i}" for i in range(20)]
    df = pd.DataFrame(
        {
            "id": ids,
            "label": [1] * 5 + [0] * 20,
            "gc": pos_gc + neg_gc,
            "at": pos_at + neg_at,
        }
    )
    # Positives score high, negatives low, with a little overlap.
    prob = {k: (0.8 + 0.02 * i if k.startswith("p") else 0.1 + 0.01 * i) for i, k in enumerate(ids)}
    return df, prob


# --- the cause stated in a refusal is the cause that applies ---------------


@pytest.mark.xfail(
    strict=True,
    reason="require_complete() says 'the negative pool ran out' when a caliper, "
    "not the pool, left positives unmatched",
)
def test_an_incomplete_caliper_match_is_not_blamed_on_an_exhausted_pool():
    # Positive control: without a caliper, 3 positives and 2 negatives really do
    # exhaust the pool, and the message says so, in full.
    exhausted = match_negatives([[0.0], [1.0], [2.0]], ["a", "b"], [[0.0], [1.0]])
    assert exhausted.n_pool - exhausted.n_matched == 0
    with pytest.raises(ValueError) as info:
        exhausted.require_complete()
    assert str(info.value) == (
        "matched only 2 of 3 positives; the negative pool ran out. "
        "Unmatched positive positions: [2]"
    )

    # Here the caliper refused positive 1; two of the three negatives are unused.
    caliper = match_negatives([[0.0], [10.0]], ["a", "b", "c"], [[0.0], [0.1], [0.2]], caliper=0.5)
    assert caliper.matched_ids == ["a"]
    assert caliper.unmatched_positions == [1]
    assert caliper.n_pool - caliper.n_matched == 2
    assert caliper.caliper == 0.5
    with pytest.raises(ValueError) as info:
        caliper.require_complete()
    message = str(info.value)
    assert message.startswith("matched only 1 of 2 positives")
    # The pool did not run out: the caller is sent to "supply more negatives"
    # when the fix is a wider caliper or require_complete_match=False.
    assert "the negative pool ran out" not in message
    assert "caliper" in message


# --- a failure inside run_battery names the confound that failed ------------


def _incomplete_on_at():
    # One negative at 10 on "at": the caliper matches 1 of 5 positives there.
    df, prob = _two_confound_frame(at_neg=[0.0] * 19 + [10.0])
    return df, prob, {"caliper": 0.2, "require_complete_match": True}, "at"


def _nan_on_at():
    df, prob = _two_confound_frame()
    df.loc[df["id"] == "n7", "at"] = np.nan
    return df, prob, {}, "at"


def _vacuous_on_gc():
    # As many negatives as positives: every confound's match takes the whole
    # pool, so the FIRST confound in the spec is the one that raises.
    df, prob = _two_confound_frame()
    keep = [f"p{i}" for i in range(5)] + [f"n{i}" for i in range(5)]
    df = df[df["id"].isin(keep)].reset_index(drop=True)
    return df, prob, {}, "gc"


@pytest.mark.xfail(
    strict=True,
    reason="evaluate_confound re-raises MatchResult.require_complete() without the confound name",
)
def test_run_battery_incomplete_match_refusal_is_prefixed_with_the_confound_name():
    _assert_named_refusal(*_incomplete_on_at())


@pytest.mark.xfail(
    strict=True,
    reason="evaluate_confound re-raises MatchResult.require_selective() without the confound name",
)
def test_run_battery_vacuous_match_refusal_is_prefixed_with_the_confound_name():
    _assert_named_refusal(*_vacuous_on_gc())


@pytest.mark.xfail(
    strict=True,
    reason="a NaN confound is refused as 'neg_vecs has NaN...', naming neither confound nor column",
)
def test_run_battery_nan_confound_refusal_is_prefixed_with_the_confound_name():
    _assert_named_refusal(*_nan_on_at())


def _assert_named_refusal(df, prob, kwargs, failing):
    # Positive control 1: evaluate_confound's own refusals are prefixed with
    # the confound's name, so the caller can tell which spec entry failed.
    with pytest.raises(ValueError) as info:
        run_battery(df, prob, {"at": ["no_such_column"]}, ANCHOR, max_smd=None)
    assert str(info.value) == (
        "at: columns not in frame: ['no_such_column']. Present: ['id', 'label', 'gc', 'at']"
    )
    # Positive control 2: the confound that is not at fault runs on the same
    # frame and options. (In the vacuous case every entry fails, so there is
    # none; test_the_vacuous_and_nan_refusals_carry_their_cause_today pins the
    # message itself.)
    if failing == "at":
        ok = run_battery(df, prob, {"gc": ["gc"]}, ANCHOR, max_smd=None, bootstrap_n=200, **kwargs)
        assert ok["gc"].match_complete is True
        assert ok["gc"].n_positives == 5
    with pytest.raises(ValueError) as info:
        run_battery(
            df, prob, {"gc": ["gc"], "at": ["at"]}, ANCHOR, max_smd=None, bootstrap_n=200, **kwargs
        )
    message = str(info.value)
    assert message.startswith(f"{failing}: "), message


def test_the_vacuous_and_nan_refusals_carry_their_cause_today():
    # Not a bug test: pins what IS said, so that a fix adding the name keeps
    # the cause. Positive control in the same test: a selective, finite match
    # on the same layout succeeds.
    df, prob, _, _ = _nan_on_at()
    ok = run_battery(df, prob, {"gc": ["gc"]}, ANCHOR, max_smd=None, bootstrap_n=200)
    assert ok["gc"].match_selective is True

    with pytest.raises(ValueError) as info:
        run_battery(df, prob, {"at": ["at"]}, ANCHOR, max_smd=None)
    assert str(info.value).endswith(
        "neg_vecs has NaN or infinite values; a missing or infinite confound cannot be matched on"
    )

    df, prob, _, _ = _vacuous_on_gc()
    with pytest.raises(ValueError) as info:
        run_battery(df, prob, {"gc": ["gc"]}, ANCHOR, max_smd=None)
    assert str(info.value).endswith(
        "matching consumed the entire negative pool (5 matched from 5 available), so it "
        "selected nothing and the control is vacuous -- the matched comparison equals the "
        "unmatched one and will report the confound as ruled out. Supply more negatives "
        "than positives, or pass require_selective_match=False if you intend this."
    )


def test_a_caliper_that_matches_nobody_is_refused_by_name_with_the_caliper():
    df, prob = _two_confound_frame(at_neg=[0.0] * 20)
    # Positive control: the same frame matches completely on "gc".
    ok = evaluate_confound(
        df, prob, ["gc"], ANCHOR, name="gc", caliper=0.2, max_smd=None, bootstrap_n=200
    )
    assert ok.match_complete is True
    assert ok.n_positives == 5

    with pytest.raises(ValueError) as info:
        evaluate_confound(df, prob, ["at"], ANCHOR, name="at", caliper=0.2, max_smd=None)
    assert str(info.value) == (
        "at: no positive found a negative within caliper 0.2; there is nothing to evaluate"
    )


# --- failure context is complete, and the same across siblings -------------


@pytest.mark.xfail(
    strict=True,
    reason="ablation_control's too-few-resamples refusal omits the n_pos/n_neg its two "
    "sibling functions report",
)
def test_too_few_resamples_reports_class_counts_in_every_bootstrap():
    y, p_real, p_ablated = [0, 1], [0.1, 0.9], [0.2, 0.8]
    # Positive control: the two siblings, on the same y, n and seed (so the
    # same resamples), report the class counts that explain the refusal.
    with pytest.raises(ValueError) as info:
        bootstrap_auroc(y, p_real, n=9, seed=0)
    assert str(info.value) == (
        "only 4 of 9 bootstrap resamples contained both classes; the interval would be "
        "built from too few replicates to mean anything (n_pos=1, n_neg=1)"
    )
    with pytest.raises(ValueError) as info:
        paired_delta_auroc(y, p_real, p_ablated, n=9, seed=0)
    assert str(info.value) == (
        "only 4 of 9 resamples contained both classes; the interval would rest on too "
        "few replicates to mean anything (n_pos=1, n_neg=1)"
    )

    with pytest.raises(ValueError) as info:
        ablation_control(y, p_real, p_ablated, n=9, seed=0)
    message = str(info.value)
    assert message.startswith("only 4 of 9 resamples contained both classes; ")
    assert message.endswith("(n_pos=1, n_neg=1)"), message


def test_an_incomplete_match_lists_ten_positions_then_marks_the_rest():
    # Positive control: a complete match returns itself and raises nothing.
    full = match_negatives([[float(i)] for i in range(3)], list("abcd"), [[0.0]] * 4)
    assert full.require_complete() is full

    ten = match_negatives([[float(i)] for i in range(11)], ["a"], [[0.0]])
    assert len(ten.unmatched_positions) == 10
    with pytest.raises(ValueError) as info:
        ten.require_complete()
    assert str(info.value) == (
        "matched only 1 of 11 positives; the negative pool ran out. "
        "Unmatched positive positions: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]"
    )

    eleven = match_negatives([[float(i)] for i in range(12)], ["a"], [[0.0]])
    assert len(eleven.unmatched_positions) == 11
    with pytest.raises(ValueError) as info:
        eleven.require_complete()
    assert str(info.value) == (
        "matched only 1 of 12 positives; the negative pool ran out. "
        "Unmatched positive positions: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]..."
    )


# --- identifiers and data values in refusals --------------------------------


def test_a_missing_probability_refusal_quotes_three_ids_and_no_scores():
    df, prob = _two_confound_frame()
    # Positive control: with every id scored, the same call succeeds.
    ok = evaluate_confound(df, prob, ["gc"], ANCHOR, name="gc", max_smd=None, bootstrap_n=200)
    assert ok.n_positives == 5

    matched = set(df["id"][df["label"] == 1]) | {
        df["id"][df["label"] == 0].iloc[i] for i in range(5)
    }
    # Leave out every evaluated id but one. Scores of the ids that remain carry
    # a sentinel that must not reach the message.
    partial = {k: 0.123456789 for k in prob if k not in matched}
    partial["p0"] = 0.987654321
    with pytest.raises(ValueError) as info:
        evaluate_confound(df, partial, ["gc"], ANCHOR, name="gc", max_smd=None)
    message = str(info.value)
    assert message == (
        "gc: 9 evaluated ids have no probability (e.g. ['p1', 'p2', 'p3']). "
        "Scoring them as anything would invent data."
    )
    assert "0.123456789" not in message
    assert "0.987654321" not in message


def test_a_duplicate_id_refusal_quotes_three_ids_and_no_values():
    rows = 8
    df = pd.DataFrame(
        {
            "id": ["dup0", "dup0", "dup1", "dup1", "dup2", "dup2", "dup3", "dup3"],
            "label": [1, 0] * (rows // 2),
            "gc": [31.4159265 + i for i in range(rows)],
        }
    )
    prob = {f"dup{i}": 0.5 for i in range(4)}
    # Positive control: the same frame with unique ids passes the id check
    # (and then fails later, for a different, stated reason).
    unique = df.assign(id=[f"u{i}" for i in range(rows)])
    with pytest.raises(ValueError) as info:
        evaluate_confound(unique, prob, ["gc"], ANCHOR, name="gc")
    assert "duplicate" not in str(info.value)

    with pytest.raises(ValueError) as info:
        evaluate_confound(df, prob, ["gc"], ANCHOR, name="gc")
    message = str(info.value)
    assert message == (
        "gc: 4 duplicate id(s) in column 'id' (e.g. ['dup0', 'dup1', 'dup2']). An id must "
        "name exactly one row: probabilities are looked up by id and the evaluated set is "
        "rebuilt by id, so a duplicate silently drags its twin into the evaluation and the "
        "reported 1:1 design is not 1:1."
    )
    assert "dup3" not in message
    assert "31.41" not in message


def test_a_non_finite_confound_refusal_does_not_echo_the_values():
    pos = [[123456.789], [234567.891]]
    neg = [[345678.912], [np.inf], [456789.123]]
    # Positive control: finite values match.
    ok = match_negatives(pos, ["a", "b", "c"], [[345678.912], [1.0], [456789.123]])
    assert ok.complete is True

    with pytest.raises(ValueError) as info:
        match_negatives(pos, ["a", "b", "c"], neg)
    message = str(info.value)
    assert message == (
        "neg_vecs has NaN or infinite values; a missing or infinite confound cannot be matched on"
    )
    for value in ("123456", "234567", "345678", "456789"):
        assert value not in message


# --- the reports render what the API accepts -------------------------------


def _hand_result(name) -> ConfoundResult:
    return ConfoundResult(
        name=name,
        ci=AurocCI(0.8, 0.7, 0.9),
        recovery=0.75,
        verdict=ROBUST,
        n_positives=5,
        n_matched_negatives=5,
        match_complete=True,
        match_selective=True,
    )


@pytest.mark.xfail(
    strict=True,
    reason="format_battery formats the confound name with ':18s', so a non-str spec key "
    "(accepted by run_battery) crashes the report",
)
def test_format_battery_renders_a_battery_keyed_by_a_non_string_name():
    line = "AUROC=0.8000 CI[0.7000,0.9000] recovery=0.75 npos=5 -> confound-robust"
    # Positive control: a str key renders, character for character.
    assert format_battery({"gc": _hand_result("gc")}, ANCHOR).splitlines() == [
        "confound battery (anchor AUROC=0.9000)",
        "",
        f"  {'gc':18s} {line}",
        "",
        "BATTERY PASS: True",
    ]

    # run_battery accepts any Mapping key, so an int-keyed battery is reachable
    # through the real entry point...
    df, prob = _two_confound_frame()
    real = run_battery(df, prob, {1: ["gc"]}, ANCHOR, max_smd=None, bootstrap_n=200)
    assert list(real) == [1]
    assert real[1].name == 1

    # ...and its report is the one thing that cannot be produced.
    assert format_battery({1: _hand_result(1)}, ANCHOR).splitlines()[2] == f"  {'1':18s} {line}"


@pytest.mark.xfail(
    strict=True,
    reason="BalanceReport.format pads names to the longest name, not to the 8-char "
    "'confound' heading, so with short names every value sits left of its heading",
)
def test_balance_report_format_puts_each_value_under_its_heading():
    pos, neg = [[0.0], [1.0], [2.0]], [[0.0], [1.5], [3.0]]
    mpos, mneg = [[0.0], [1.0]], [[0.0], [1.5]]
    # Closed form: pooled SD sqrt((1 + 2.25) / 2); mean differences -0.5 and
    # -0.25; variance ratio 0.5 / 1.125.
    sd = np.sqrt(1.625)

    # Positive control: a name at least as wide as "confound" lines up.
    long = balance_report(pos, neg, mpos, mneg, columns=["log_basemean"])
    assert long.smd_before == pytest.approx([-0.5 / sd], abs=0, rel=1e-15)
    assert long.smd_after == pytest.approx([-0.25 / sd], abs=0, rel=1e-15)
    assert long.format().splitlines() == [
        "  confound      SMD before  SMD after  var ratio",
        "  log_basemean      -0.392     -0.196    0.444",
    ]

    short = balance_report(pos, neg, mpos, mneg, columns=["gc"])
    header, row = short.format().splitlines()
    assert header == "  confound  SMD before  SMD after  var ratio"
    # Each right-aligned value must end where its heading ends, as above.
    assert row == "  gc            -0.392     -0.196    0.444", row


# --- the success path is silent apart from what it returns ------------------


def test_the_success_path_writes_nothing_and_returns_the_report(capsys, caplog):
    df, prob = _two_confound_frame()
    caplog.set_level(logging.DEBUG)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        results = run_battery(
            df, prob, {"gc": ["gc"], "at": ["at"]}, ANCHOR, max_smd=None, bootstrap_n=200
        )
        prop = run_battery(
            df, prob, {"gc": ["gc"]}, ANCHOR, max_smd=None, bootstrap_n=200, method="propensity"
        )
        text = format_battery(results, ANCHOR)
        results["gc"].balance.format()
        prop["gc"].balance.format()
        cc.ablation_control(
            df["label"], [prob[k] for k in df["id"]], np.linspace(0, 1, len(df)), n=200
        )
        cc.dinucleotide_shuffle("ACGTTGCAACGT", seed=1)

    # Positive control: the report -- the one sanctioned output -- is there.
    lines = text.splitlines()
    assert lines[0] == "confound battery (anchor AUROC=0.9000)"
    assert lines[2].startswith(f"  {'gc':18s} AUROC=")
    assert lines[3].startswith(f"  {'at':18s} AUROC=")
    assert lines[-1] == f"BATTERY PASS: {cc.battery_passes(results)}"

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert [r for r in caplog.records if r.name.startswith("confound_controls")] == []
    assert [(w.category.__name__, str(w.message)) for w in caught] == []

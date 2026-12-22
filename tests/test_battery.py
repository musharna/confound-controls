"""Behavioural tests against synthetic data where the truth is known.

A confound battery is only worth anything if it reaches the RIGHT verdict, so
these build two datasets: one where the classifier's signal is genuinely the
label, and one where the signal is entirely a confound. The battery must
separate them.
"""

import numpy as np
import pandas as pd
import pytest

from confound_controls import (
    DRIVEN,
    INCONCLUSIVE,
    ROBUST,
    battery_passes,
    bootstrap_auroc,
    evaluate_confound,
    format_battery,
    recovery,
    run_battery,
    verdict,
)


def _frame(n_pos=150, n_neg=600, seed=0, confound_drives=False, twin_frac=0.35):
    """Synthetic data with a KNOWN answer, so the battery can be checked.

    The negative pool is built in two parts, and both are load-bearing:

      * a bulk at LOW gc, which makes gc separate the classes -- so a purely
        gc-driven score has a high UNMATCHED auroc, the thing a control has to
        knock down;
      * a `twin_frac` subset drawn from the positives' own gc distribution, so
        a near-exact gc twin exists for each positive and matching can actually
        neutralise gc.

    Get either wrong and the fixture stops testing what it claims. An all-low
    pool leaves residual gc after matching (measured: 0.99 -> 0.76, reads as
    "partial"); a pool sharing the positives' gc mean makes gc non-separating,
    so the unmatched auroc is already 0.5 and there is nothing to collapse.

    confound_drives=False -> probability tracks the LABEL (real signal)
    confound_drives=True  -> probability tracks GC only (confounded)
    """
    rng = np.random.default_rng(seed)
    n_twin = round(n_neg * twin_frac)
    gc = np.concatenate(
        [
            rng.normal(0.55, 0.05, n_pos),  # positives
            rng.normal(0.55, 0.05, n_twin),  # gc-matched negatives
            rng.normal(0.40, 0.04, n_neg - n_twin),  # bulk low-gc negatives
        ]
    )
    label = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    n = n_pos + n_neg
    other = rng.normal(0, 1, n)
    ids = [f"g{i:04d}" for i in range(n)]
    df = pd.DataFrame({"id": ids, "label": label, "gc": gc, "other": other})
    if confound_drives:
        score = gc + rng.normal(0, 0.01, n)
    else:
        score = label + rng.normal(0, 0.35, n)
    return df, dict(zip(ids, score))


def test_real_signal_survives_matching_on_an_irrelevant_confound():
    df, probs = _frame()
    anchor = bootstrap_auroc(df["label"], [probs[i] for i in df["id"]]).point
    res = evaluate_confound(df, probs, ["other"], anchor, name="other")
    assert res.verdict == ROBUST, res
    assert res.match_complete


def test_a_confound_driven_signal_dies_when_matched_on_that_confound():
    # The whole point of the battery. Probability is GC and nothing else, so
    # matching negatives to positives on GC must collapse it to chance.
    df, probs = _frame(confound_drives=True)
    anchor = bootstrap_auroc(df["label"], [probs[i] for i in df["id"]]).point
    res = evaluate_confound(df, probs, ["gc"], anchor, name="gc")
    assert res.verdict == DRIVEN, res
    assert res.ci.lo <= 0.5 <= res.ci.hi


def test_the_two_datasets_are_actually_different():
    # Positive control for the pair above: if _frame ignored confound_drives,
    # both tests could pass for the wrong reason.
    df_a, pa = _frame()
    df_b, pb = _frame(confound_drives=True)
    auc_a = bootstrap_auroc(df_a["label"], [pa[i] for i in df_a["id"]]).point
    auc_b = bootstrap_auroc(df_b["label"], [pb[i] for i in df_b["id"]]).point
    # Both must carry a strong UNMATCHED signal -- that is the precondition for
    # the battery tests to mean anything, since a control can only be shown to
    # knock something down if there was something there. The confounded set
    # tops out below the real-signal set because a third of its negatives are
    # gc twins by construction, which is the same overlap that lets matching
    # neutralise gc later.
    assert auc_a > 0.9, auc_a
    assert auc_b > 0.8, auc_b
    assert auc_a > auc_b


def test_battery_counts_every_declared_confound():
    # The source computed its pass flag over a hardcoded subset of confound
    # names, so a confound added to the spec was scored, printed, and then left
    # out of the decision it existed to inform.
    df, probs = _frame(confound_drives=True)
    anchor = bootstrap_auroc(df["label"], [probs[i] for i in df["id"]]).point
    results = run_battery(df, probs, {"other": ["other"], "gc": ["gc"]}, anchor)
    assert set(results) == {"other", "gc"}
    assert results["gc"].verdict == DRIVEN
    assert not battery_passes(results), "a failing confound must sink the battery"


def test_an_empty_spec_or_result_set_raises_rather_than_passing():
    df, probs = _frame()
    with pytest.raises(ValueError, match="nothing to control for"):
        run_battery(df, probs, {}, 0.9)
    with pytest.raises(ValueError, match="empty battery cannot pass"):
        battery_passes({})


def test_missing_columns_and_missing_probabilities_raise():
    df, probs = _frame()
    with pytest.raises(ValueError, match="columns not in frame"):
        evaluate_confound(df, probs, ["nope"], 0.9)
    partial = {k: v for k, v in list(probs.items())[:10]}
    with pytest.raises(ValueError, match="have no probability"):
        evaluate_confound(df, partial, ["other"], 0.9)


def test_incomplete_match_raises_by_default_and_is_reported_when_allowed():
    # Only 5 negatives for 150 positives.
    df, probs = _frame()
    small = pd.concat([df[df["label"] == 1], df[df["label"] == 0].head(5)])
    anchor = 0.9
    with pytest.raises(ValueError, match="matched only"):
        evaluate_confound(small, probs, ["other"], anchor)
    res = evaluate_confound(
        small,
        probs,
        ["other"],
        anchor,
        require_complete_match=False,
        require_selective_match=False,
        max_smd=None,
    )
    assert not res.match_complete
    # Only the matched positives are scored: the design reported is the 1:1 one.
    assert (res.n_positives, res.n_matched_negatives) == (5, 5)


def test_format_battery_flags_an_incomplete_match_in_its_text():
    df, probs = _frame()
    small = pd.concat([df[df["label"] == 1], df[df["label"] == 0].head(5)])
    results = {
        "other": evaluate_confound(
            small,
            probs,
            ["other"],
            0.9,
            name="other",
            require_complete_match=False,
            require_selective_match=False,
            max_smd=None,
        )
    }
    assert "INCOMPLETE MATCH" in format_battery(results, 0.9)


def test_anchor_at_or_below_chance_is_refused():
    # (auroc - 0.5) / (anchor - 0.5) with anchor <= 0.5 is a non-quantity, not
    # a large number -- the denominator has no above-chance signal in it.
    with pytest.raises(ValueError, match="anchor must be above chance"):
        recovery(0.8, 0.5)
    with pytest.raises(ValueError, match="anchor must be above chance"):
        recovery(0.8, 0.3)
    assert recovery(0.8, 0.7) == pytest.approx(1.5)


def test_bootstrap_refuses_a_single_class_and_reports_a_real_interval():
    with pytest.raises(ValueError, match="both classes"):
        bootstrap_auroc(np.ones(10), np.arange(10.0))
    ci = bootstrap_auroc(np.r_[np.ones(50), np.zeros(50)], np.r_[np.ones(50), np.zeros(50)])
    assert ci.point == 1.0 and ci.lo <= ci.hi and ci.excludes_chance


def test_a_wide_interval_is_inconclusive_rather_than_confound_driven():
    # The source had no way to say "too wide to decide" and folded such cases
    # into confound-driven -- reporting an absent measurement as a finding.
    from confound_controls import AurocCI

    wide = AurocCI(point=0.75, lo=0.30, hi=0.98)
    assert verdict(wide, anchor=0.9) == DRIVEN  # opt-in is off by default
    assert verdict(wide, anchor=0.9, max_ci_width=0.3) == INCONCLUSIVE


def test_an_equal_sized_pool_is_refused_as_a_vacuous_control():
    """The failure this library exists to prevent.

    With as many negatives as positives, 1:1 matching without replacement takes
    the WHOLE pool whatever the confound values are. The matched comparison is
    then identical to the unmatched one, so a confound-driven signal comes back
    `confound-robust` -- the control reports the confound ruled out precisely
    when it did no work. Found by this suite: the first version of the
    confound-driven test used 150 vs 150 and returned AUROC 0.9312.
    """
    df, probs = _frame(n_pos=150, n_neg=150, confound_drives=True)
    anchor = bootstrap_auroc(df["label"], [probs[i] for i in df["id"]]).point
    with pytest.raises(ValueError, match="vacuous"):
        evaluate_confound(df, probs, ["gc"], anchor, name="gc")

    # Opting out reproduces the original silent behaviour, and it is WRONG in
    # exactly the way described: a pure-GC signal survives GC matching.
    # Opting out of the selectivity check alone no longer gets there: a match that
    # selected nothing balanced nothing, and the balance check says so.
    with pytest.raises(ValueError, match="did not balance 'gc'"):
        evaluate_confound(df, probs, ["gc"], anchor, name="gc", require_selective_match=False)
    res = evaluate_confound(
        df, probs, ["gc"], anchor, name="gc", require_selective_match=False, max_smd=None
    )
    assert not res.match_selective
    assert res.verdict == ROBUST, (
        "if this is no longer ROBUST the vacuity demonstration has changed"
    )
    assert "VACUOUS CONTROL" in format_battery({"gc": res}, anchor)

    # Positive control: the SAME confound with a pool that permits selection
    # reaches the opposite, correct verdict.
    big_df, big_probs = _frame(n_pos=150, n_neg=600, confound_drives=True)
    big_anchor = bootstrap_auroc(big_df["label"], [big_probs[i] for i in big_df["id"]]).point
    good = evaluate_confound(big_df, big_probs, ["gc"], big_anchor, name="gc")
    assert good.match_selective and good.verdict == DRIVEN


def test_evaluate_confound_rejects_duplicate_ids():
    # Both `prob_map[id]` and the matched-id set assume an id names ONE row.
    # With a duplicate, `isin(eval_ids)` pulls the twin in too, so a 1:1 design
    # silently evaluates two negatives for one matched positive.
    df, probs = _frame()
    neg = df.index[df["label"] == 0]
    df.loc[neg[1], "id"] = df.loc[neg[0], "id"]
    anchor = bootstrap_auroc(df["label"], [probs[i] for i in df["id"]]).point
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_confound(df, probs, ["gc"], anchor, name="gc")


def test_verdict_flags_a_reliably_inverted_interval():
    # An interval entirely BELOW chance excludes chance, so it fell through to
    # PARTIAL -- documented as "signal is real but diminished". A control that
    # reliably reversed the ranking is not diminished signal, it is an anomaly.
    from confound_controls.metrics import INVERTED, PARTIAL, AurocCI
    from confound_controls.metrics import verdict as _verdict

    assert _verdict(AurocCI(point=0.42, lo=0.36, hi=0.48), anchor=0.9) == INVERTED
    # positive control: an interval ABOVE chance with the same width is PARTIAL
    assert _verdict(AurocCI(point=0.58, lo=0.52, hi=0.64), anchor=0.9) == PARTIAL


# --- run_battery / battery_passes / format_battery, pinned whole (#16) ------
#
# The tests above check verdicts on data whose truth is known. These pin the
# glue: every argument run_battery forwards, battery_passes on each mix of
# verdicts, and format_battery's text character for character, on results
# built by hand so that each flag is on or off by construction.


def test_run_battery_is_evaluate_confound_per_entry_with_every_keyword_forwarded():
    df, probs = _frame()
    anchor = 0.93
    spec = {"other": ["other"], "both": ("other", "gc")}
    kw = {"bootstrap_n": 150, "seed": 7, "recovery_threshold": 0.9, "max_smd": None}
    got = run_battery(df, probs, spec, anchor, **kw)
    assert list(got) == ["other", "both"]
    for name, cols in spec.items():
        assert got[name] == evaluate_confound(df, probs, list(cols), anchor, name=name, **kw)
        assert got[name].name == name
    # The pin can tell: the defaults give another interval for the same entry.
    assert got["other"].ci != evaluate_confound(df, probs, ["other"], anchor, max_smd=None).ci


def test_run_battery_refuses_an_empty_spec_by_its_whole_message():
    df, probs = _frame()
    with pytest.raises(ValueError) as e:
        run_battery(df, probs, {}, 0.9)
    assert str(e.value) == "spec is empty; there is nothing to control for"
    # Positive control: a one-entry spec runs.
    assert set(run_battery(df, probs, {"other": ["other"]}, 0.9, bootstrap_n=100)) == {"other"}


def _hand_result(name, verdict_, *, complete=True, selective=True, unmatched=(), balance=None):
    from confound_controls import AurocCI, ConfoundResult

    return ConfoundResult(
        name=name,
        ci=AurocCI(point=0.71234, lo=0.61234, hi=0.81234),
        recovery=0.6789,  # (0.71234 - 0.5) / (0.81277 - 0.5), the anchor printed below
        verdict=verdict_,
        n_positives=12,
        n_matched_negatives=12,
        match_complete=complete,
        match_selective=selective,
        unmatched_positions=list(unmatched),
        balance=balance,
    )


def _hand_balance(smd_after):
    from confound_controls import BalanceReport

    return BalanceReport(
        columns=["gc"],
        smd_before=[0.9],
        smd_after=[smd_after],
        variance_ratio_after=[1.0],
        n_positives_after=12,
        n_negatives_after=12,
    )


def test_battery_passes_only_when_every_verdict_is_robust():
    robust = _hand_result("a", ROBUST)
    driven = _hand_result("b", DRIVEN)
    assert battery_passes({"a": robust}) is True
    assert battery_passes({"a": robust, "c": _hand_result("c", ROBUST)}) is True
    assert battery_passes({"b": driven}) is False
    assert battery_passes({"a": robust, "b": driven}) is False
    assert battery_passes({"b": driven, "a": robust}) is False
    assert battery_passes({"i": _hand_result("i", INCONCLUSIVE)}) is False


def test_battery_passes_refuses_no_results_by_its_whole_message():
    with pytest.raises(ValueError) as e:
        battery_passes({})
    assert str(e.value) == "no results; an empty battery cannot pass"
    assert battery_passes({"a": _hand_result("a", ROBUST)}) is True


def test_format_battery_text_is_pinned_character_for_character():
    results = {
        # Complete, selective, balanced: no flag at all.
        "gc": _hand_result("gc", ROBUST, balance=_hand_balance(0.05)),
        # Every flag, in order, each appended to the one before it.
        "length": _hand_result(
            "length",
            DRIVEN,
            complete=False,
            selective=False,
            unmatched=[3, 5, 8],
            balance=_hand_balance(-0.12345),
        ),
        # A hand-built result with no balance report gets no balance flag.
        "other": _hand_result("other", ROBUST),
        # Imbalance alone, and a vacuous control alone.
        "imb": _hand_result("imb", ROBUST, balance=_hand_balance(0.2)),
        "vac": _hand_result("vac", ROBUST, selective=False),
    }
    row = "AUROC=0.7123 CI[0.6123,0.8123] recovery=0.68 npos=12 -> "
    assert format_battery(results, 0.81277) == "\n".join(
        [
            "confound battery (anchor AUROC=0.8128)",
            "",
            f"  gc                 {row}confound-robust",
            (
                f"  length             {row}confound-driven"
                "  [INCOMPLETE MATCH: 3 positives left out]"
                "  [VACUOUS CONTROL: whole pool used]"
                "  [IMBALANCED: max |SMD| = 0.123]"
            ),
            f"  other              {row}confound-robust",
            f"  imb                {row}confound-robust  [IMBALANCED: max |SMD| = 0.200]",
            f"  vac                {row}confound-robust  [VACUOUS CONTROL: whole pool used]",
            "",
            "BATTERY PASS: False",
        ]
    )
    # A battery of one clean robust result passes, and says so.
    assert format_battery({"gc": results["gc"]}, 0.81277) == "\n".join(
        [
            "confound battery (anchor AUROC=0.8128)",
            "",
            f"  gc                 {row}confound-robust",
            "",
            "BATTERY PASS: True",
        ]
    )


# --- review of battery.py: each test below was seen to fail on the old code --


@pytest.mark.parametrize(
    "key", [7, None, ("gc", "length"), 2.5], ids=["int", "None", "tuple", "float"]
)
def test_format_battery_prints_names_that_are_not_strings(key):
    # run_battery takes any Mapping key and evaluate_confound only ever puts the
    # name in an f-string, so an int or tuple key ran the whole battery; then
    # `{name:18s}` raised ValueError/TypeError ("Unknown format code 's'") and
    # the one non-str key cost the printout of every confound in it.
    row = "AUROC=0.7123 CI[0.6123,0.8123] recovery=0.68 npos=12 -> "
    results = {
        "gc": _hand_result("gc", ROBUST, balance=_hand_balance(0.05)),
        key: _hand_result(key, DRIVEN, balance=_hand_balance(0.05)),
    }
    assert format_battery(results, 0.81277) == "\n".join(
        [
            "confound battery (anchor AUROC=0.8128)",
            "",
            # Positive control: the str row is byte-identical to the pinned one.
            f"  gc                 {row}confound-robust",
            f"  {key!s:18s} {row}confound-driven",
            "",
            "BATTERY PASS: False",
        ]
    )


def test_a_battery_keyed_by_int_runs_and_prints_end_to_end():
    df, probs = _frame(n_pos=40, n_neg=160)
    results = run_battery(df, probs, {1: ["other"], "gc": ["other"]}, 0.9, bootstrap_n=100)
    assert results[1].name == 1
    lines = format_battery(results, 0.9).splitlines()
    assert lines[2].startswith("  1                  AUROC=")
    assert lines[3].startswith("  gc                 AUROC=")
    # Same columns on the same data: everything after the name agrees.
    assert lines[2].split("AUROC=")[1] == lines[3].split("AUROC=")[1]


@pytest.mark.parametrize("dup", ["id", "label", "other"])
def test_a_duplicated_column_label_the_evaluation_reads_is_refused_by_name(dup):
    # pd.concat(axis=1) of two frames that both carry an "id" gives a frame
    # with two columns labelled "id". df["id"] is then a DataFrame, and the old
    # code leaked pandas' AttributeError ('DataFrame' object has no attribute
    # 'unique'); a doubled label column leaked "cannot reindex on an axis with
    # duplicate labels"; a doubled confound was matched on twice and refused
    # only afterwards, as "1 column names for 2 confounds".
    df, probs = _frame(n_pos=40, n_neg=160)
    twice = pd.concat([df, df[[dup]]], axis=1)
    with pytest.raises(ValueError) as e:
        evaluate_confound(twice, probs, ["other"], 0.9, name="other", bootstrap_n=100)
    assert str(e.value) == (
        f"other: column(s) ['{dup}'] appear more than once in the frame. "
        f"Each confound, id and label column must be one column: which of the "
        f"copies is the real one cannot be guessed."
    )
    # Positive control, and the refusal is scoped to the columns read: a
    # doubled column the evaluation does not read changes nothing.
    clean = evaluate_confound(df, probs, ["other"], 0.9, name="other", bootstrap_n=100)
    spare = pd.concat([df, df[["gc"]]], axis=1)
    assert evaluate_confound(spare, probs, ["other"], 0.9, name="other", bootstrap_n=100) == clean


def _evaluated_and_unused(df, columns):
    """(a positive the match scores, a negative it leaves out), for _frame data."""
    from confound_controls import match_negatives

    pos, neg = df[df["label"] == 1], df[df["label"] == 0]
    m = match_negatives(pos[columns].to_numpy(), neg["id"].tolist(), neg[columns].to_numpy())
    assert m.complete
    unused = sorted(set(neg["id"]) - set(m.matched_ids))
    return pos["id"].iloc[0], unused[0]


_MISSING_SCORES = [
    float("nan"),
    np.float32("nan"),
    float("inf"),
    -np.inf,
    None,
    pd.NA,
    pd.NaT,
    np.datetime64("NaT", "ns"),
]


@pytest.mark.parametrize(
    "bad", _MISSING_SCORES, ids=["nan", "f32nan", "inf", "-inf", "None", "NA", "NaT", "dt64NaT"]
)
def test_a_missing_or_infinite_probability_is_refused_by_its_id(bad):
    # A probability that is not there was handed to scikit-learn, which said
    # "Input contains NaN." without saying which id (None read as NaN too),
    # pd.NA and pd.NaT leaked a bare float() TypeError, and np.datetime64('NaT')
    # among float scores was RANKED, giving a confident AUROC of 0.7675 for a
    # set whose true AUROC is 0.795.
    df, probs = _frame(n_pos=40, n_neg=160)
    scored, unused = _evaluated_and_unused(df, ["other"])
    with pytest.raises(ValueError) as e:
        evaluate_confound(df, {**probs, scored: bad}, ["other"], 0.9, name="o", bootstrap_n=100)
    shown = {scored: bad}
    assert str(e.value) == (
        f"o: 1 evaluated ids have a missing or infinite probability "
        f"(NaN, None, NA, NaT or inf; e.g. {shown!r}). "
        f"An AUROC cannot rank a value that is not there."
    )
    # Positive control, and the refusal is scoped to the scored ids: the same
    # value on a negative the match left out changes nothing.
    clean = evaluate_confound(df, probs, ["other"], 0.9, name="o", bootstrap_n=100)
    assert (
        evaluate_confound(df, {**probs, unused: bad}, ["other"], 0.9, name="o", bootstrap_n=100)
        == clean
    )


def test_the_missing_probability_refusal_counts_all_and_names_three():
    df, probs = _frame(n_pos=40, n_neg=160)
    pos_ids = df.loc[df["label"] == 1, "id"].tolist()
    broken = {**probs, **{i: float("nan") for i in pos_ids[:5]}}
    with pytest.raises(ValueError) as e:
        evaluate_confound(df, broken, ["other"], 0.9, name="o", bootstrap_n=100)
    shown = {i: float("nan") for i in pos_ids[:3]}
    assert str(e.value) == (
        f"o: 5 evaluated ids have a missing or infinite probability "
        f"(NaN, None, NA, NaT or inf; e.g. {shown!r}). "
        f"An AUROC cannot rank a value that is not there."
    )

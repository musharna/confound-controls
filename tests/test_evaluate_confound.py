"""Exact-value pins for `evaluate_confound` (nightly mutmut survivors, #16).

`test_battery.py` checks that the battery reaches the right VERDICT on data
whose truth is known. A verdict is a coarse summary: the wrong bootstrap seed,
a dropped `method=`, the default name or a truncated message all leave it
unchanged, and 31 of this function's 147 mutants survived on that alone.

Here every result is compared WHOLE against a `ConfoundResult` built from a
matched set known by construction (each positive has one planted twin), so the
expected rows, labels and probabilities are written down by hand rather than
recovered by re-running the code under test. Refusals are compared on the full
message, and each sits beside a valid call that succeeds.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from confound_controls import (
    DRIVEN,
    INCONCLUSIVE,
    PARTIAL,
    ROBUST,
    ConfoundResult,
    balance_report,
    battery_passes,
    bootstrap_auroc,
    evaluate_confound,
    match_negatives,
    recovery,
    run_battery,
    verdict,
)

N_PAIRS = 20


def _twins(offset=0.01, spacing=1.0, n_untwinned=0, shuffle=True):
    """N positives at gc = 0, s, 2s, ..., each with a negative twin at gc + `offset`.

    N decoy negatives sit at gc >= 1000, far from every positive, so the twins
    are the only negatives 1:1 nearest matching can take -- whichever positive
    each twin ends up paired with -- and the pool is still twice the positive
    set (the match is selective). `n_untwinned` extra ("lone") positives
    further up the gc axis get no twin: their nearest unused negative is a
    decoy.

    Probabilities are planted so that the matched AUROC is well above chance
    but not perfect (~0.88), and decoys carry extreme scores, so a decoy
    dragged into the evaluated set moves the AUROC.
    """
    rng_pos, rng_neg = np.random.default_rng(3), np.random.default_rng(4)
    rows = []
    for k in range(N_PAIRS + n_untwinned):
        kind = "pos" if k < N_PAIRS else "lone"
        rows.append((kind, f"p{k:02d}", 1, k * spacing, 0.45 + 0.45 * rng_pos.random()))
    for k in range(N_PAIRS):
        rows.append(("twin", f"t{k:02d}", 0, k * spacing + offset, 0.1 + 0.6 * rng_neg.random()))
    for k in range(N_PAIRS):
        rows.append(("decoy", f"d{k:02d}", 0, 1000.0 + k, 0.99))
    df = pd.DataFrame(rows, columns=["kind", "id", "label", "gc", "prob"])
    if shuffle:
        # The evaluated rows are taken in FRAME order, and the bootstrap
        # resamples by position, so the pin must not depend on a sorted frame.
        df = df.iloc[np.random.default_rng(12).permutation(len(df))].reset_index(drop=True)
    return df, dict(zip(df["id"], df["prob"]))


def _mann_whitney(y, p):
    """AUROC by counting pairs, independent of sklearn and of the code under test."""
    pos, neg = p[y == 1], p[y == 0]
    wins = sum(float(a > b) + 0.5 * float(a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def _expected(df, *, anchor, name, n, seed, threshold=0.70, denominator="pooled"):
    """The result evaluate_confound must return when the twins are the match."""
    ev = df[df["kind"].isin(["pos", "twin"])]  # frame order, as evaluated
    y = ev["label"].to_numpy()
    p = ev["prob"].to_numpy()
    ci = bootstrap_auroc(y, p, n=n, seed=seed)
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]
    # Twins are 0.01 from their own positive and >= spacing - 0.01 from any
    # other, so each positive takes its own twin, reported in positive order.
    matched_pos = pos[pos["kind"] == "pos"]
    matched_neg = neg.set_index("id").loc[["t" + i[1:] for i in matched_pos["id"]]]
    balance = balance_report(
        pos[["gc"]].to_numpy(),
        neg[["gc"]].to_numpy(),
        matched_pos[["gc"]].to_numpy(),
        matched_neg[["gc"]].to_numpy(),
        columns=["gc"],
        denominator=denominator,
    )
    unmatched = [i for i, kind in enumerate(pos["kind"]) if kind == "lone"]
    return (
        ConfoundResult(
            name=name,
            ci=ci,
            recovery=recovery(ci.point, anchor),
            verdict=verdict(ci, anchor, threshold),
            n_positives=N_PAIRS,
            n_matched_negatives=N_PAIRS,
            match_complete=not unmatched,
            match_selective=True,
            unmatched_positions=unmatched,
            balance=balance,
        ),
        y,
        p,
    )


def test_defaults_are_pinned_field_by_field():
    # Kills: the default bootstrap n (2000) and seed (42), the default
    # recovery threshold (0.70), every result field, and every evaluated row.
    df, probs = _twins()
    anchor = 0.88
    res = evaluate_confound(df, probs, ["gc"], anchor)
    want, y, p = _expected(df, anchor=anchor, name="confound", n=2000, seed=42)
    assert res == want
    # Literal values a reader can check without running anything.
    # 318 of the 400 positive-negative pairs are ranked correctly.
    assert res.ci.point == pytest.approx(318 / 400, abs=1e-12)
    assert _mann_whitney(y, p) == 318 / 400
    assert (res.n_positives, res.n_matched_negatives) == (N_PAIRS, N_PAIRS)
    assert res.unmatched_positions == []
    assert res.balance.columns == ["gc"] and res.balance.denominator == "pooled"
    # recovery is between the default threshold (0.70) and 1, and the interval
    # clears chance: ROBUST at the default threshold, PARTIAL at any above 0.78.
    assert 0.70 <= res.recovery < 1.0 and res.ci.lo > 0.5
    assert res.verdict == ROBUST
    # The pin can tell: a different n or seed gives a different interval.
    assert bootstrap_auroc(y, p, n=2001, seed=42) != res.ci
    assert bootstrap_auroc(y, p, n=2000, seed=43) != res.ci


def test_every_keyword_reaches_its_callee():
    # Kills: bootstrap_n / seed / recovery_threshold / smd_denominator dropped
    # or replaced on the way to bootstrap_auroc, verdict and balance_report.
    df, probs = _twins()
    anchor = 0.88
    res = evaluate_confound(
        df,
        probs,
        ["gc"],
        anchor,
        name="gc",
        bootstrap_n=300,
        seed=7,
        recovery_threshold=0.95,
        smd_denominator="positives",
    )
    want, y, p = _expected(
        df, anchor=anchor, name="gc", n=300, seed=7, threshold=0.95, denominator="positives"
    )
    assert res == want
    assert res.balance.denominator == "positives"
    # The same data under the default threshold is ROBUST; at 0.95 it is not.
    assert res.verdict == PARTIAL
    assert verdict(res.ci, anchor) == ROBUST
    # n and seed reached the bootstrap: the defaults give another interval.
    assert bootstrap_auroc(y, p) != res.ci
    assert bootstrap_auroc(y, p, n=300, seed=42) != res.ci


def test_the_anchor_reaches_recovery_and_verdict():
    # Kills: verdict called without the anchor (the threshold slides into its
    # place). Against 0.99, 0.795 keeps (0.795 - 0.5) / 0.49 = 0.602 of the
    # signal: PARTIAL at the default 0.70. Against 0.70 it would be ROBUST.
    df, probs = _twins()
    res = evaluate_confound(df, probs, ["gc"], 0.99, bootstrap_n=300)
    assert res.recovery == pytest.approx((318 / 400 - 0.5) / 0.49, abs=1e-12)
    assert res.verdict == PARTIAL
    assert verdict(res.ci, 0.70) == ROBUST  # the pin can tell


def test_the_counts_are_one_to_one_by_construction():
    # n_positives and n_matched_negatives count the two classes of the
    # evaluated rows, which are the matched positives and their own negatives:
    # equal on every input that gets this far. Three mutants that swap one
    # count for the other are equivalent for this reason (listed in the PR for #16).
    df, probs = _twins(n_untwinned=4, shuffle=False)
    for caliper in (None, 0.5):
        res = evaluate_confound(df, probs, ["gc"], 0.88, caliper=caliper, max_smd=None)
        b = res.balance
        assert res.n_positives == res.n_matched_negatives == b.n_positives_after
        assert b.n_positives_after == b.n_negatives_after
        assert res.n_positives == N_PAIRS + (4 if caliper is None else 0)


def test_a_caliper_reaches_the_match_and_its_dropouts_are_reported():
    # Kills: `caliper=` dropped on the way to match_negatives, and
    # unmatched_positions / match_complete not carried into the result.
    df, probs = _twins(n_untwinned=4, shuffle=False)  # lone positives choose last
    anchor = 0.88
    res = evaluate_confound(df, probs, ["gc"], anchor, name="gc", caliper=0.5)
    want, _, _ = _expected(df, anchor=anchor, name="gc", n=2000, seed=42)
    assert res == want
    assert len(res.unmatched_positions) == 4 and not res.match_complete
    pos_ids = df.loc[df["label"] == 1, "id"].tolist()
    assert sorted(pos_ids[i] for i in res.unmatched_positions) == ["p20", "p21", "p22", "p23"]

    # Without the caliper the untwinned positives take decoys (scored 0.99),
    # and the match is complete: the caliper is what made the difference.
    full = evaluate_confound(df, probs, ["gc"], anchor, name="gc", max_smd=None)
    assert full.match_complete and full.n_positives == N_PAIRS + 4
    assert full.ci != res.ci


def test_method_reaches_the_match():
    # Kills: `method=` dropped on the way to match_negatives. On two confounds
    # nearest-neighbour and propensity matching pick different negatives, so
    # the result is compared with the propensity match's own pairs.
    rng = np.random.default_rng(5)
    n_pos, n_neg = 30, 90
    df = pd.DataFrame(
        {
            "id": [f"s{i:03d}" for i in range(n_pos + n_neg)],
            "label": [1] * n_pos + [0] * n_neg,
            "a": np.r_[rng.normal(0.5, 1, n_pos), rng.normal(0, 1, n_neg)],
            "b": rng.normal(0, 1, n_pos + n_neg),
        }
    )
    probs = dict(zip(df["id"], rng.random(len(df))))
    pos, neg = df[df["label"] == 1], df[df["label"] == 0]
    cols = ["a", "b"]

    def built(method):
        m = match_negatives(
            pos[cols].to_numpy(), neg["id"].tolist(), neg[cols].to_numpy(), method=method
        )
        return set(m.matched_ids)

    assert built("propensity") != built("nearest"), "the two methods must disagree here"
    res = evaluate_confound(
        df, probs, cols, 0.9, method="propensity", max_smd=None, bootstrap_n=200
    )
    ev = df[df["id"].isin(set(pos["id"]) | built("propensity"))]
    assert res.ci == bootstrap_auroc(
        ev["label"].to_numpy(), np.array([probs[i] for i in ev["id"]]), n=200
    )


def test_the_id_column_can_also_be_a_confound():
    # Integer ids (a genomic coordinate, say) may be matched on themselves.
    # Kills: `set_index(id_column, drop=True)`, which moves the id out of the
    # matched negatives' columns before their confound values are read.
    df, probs = _twins(shuffle=False)
    df["id"] = (df["gc"] * 100).round().astype(int)
    probs = dict(zip(df["id"], df["prob"]))
    res = evaluate_confound(df, probs, ["id"], 0.95, max_smd=None, bootstrap_n=200)
    assert res.balance.columns == ["id"]
    assert (res.n_positives, res.n_matched_negatives) == (N_PAIRS, N_PAIRS)


def test_missing_columns_refusal_lists_the_first_twelve_present():
    df, probs = _twins()
    wide = df.assign(**{f"c{j:02d}": 0.0 for j in range(10)})  # 15 columns
    present = list(wide.columns)
    assert len(present) == 15
    with pytest.raises(ValueError) as e:
        evaluate_confound(wide, probs, ["gc", "nope"], 0.95)
    assert str(e.value) == (f"confound: columns not in frame: ['nope']. Present: {present[:12]}")
    # Positive control: the same wide frame with real columns evaluates.
    assert evaluate_confound(wide, probs, ["gc"], 0.95).n_positives == N_PAIRS


@pytest.mark.parametrize("label, n_pos, n_neg", [(1, N_PAIRS, 0), (0, 0, 2 * N_PAIRS)])
def test_a_single_class_frame_is_refused_by_name(label, n_pos, n_neg):
    df, probs = _twins()
    one = df[df["label"] == label]
    with pytest.raises(ValueError) as e:
        evaluate_confound(one, probs, ["gc"], 0.95, name="gc")
    assert str(e.value) == (
        f"gc: need both classes; got {n_pos} positive and {n_neg} negative rows"
    )
    assert evaluate_confound(df, probs, ["gc"], 0.95, name="gc").n_positives == N_PAIRS


def _with_stray_labels(label):
    """The twins frame plus three rows labelled `label`, near the positives."""
    df, probs = _twins()
    extra = pd.DataFrame(
        {
            "kind": "stray",
            "id": ["x0", "x1", "x2"],
            "label": [label] * 3,
            "gc": [0.5, 1.5, 2.5],
            "prob": [0.99, 0.01, 0.99],
        }
    )
    return pd.concat([df, extra], ignore_index=True), {**probs, "x0": 0.99, "x1": 0.01, "x2": 0.99}


@pytest.mark.parametrize(
    ("label", "shown"),
    [(2, "[2]"), (np.nan, "[nan]"), (-1, "[-1]"), ("1", "['1']")],
    ids=["two", "nan", "minus-one", "string-one"],
)
def test_a_row_labelled_neither_0_nor_1_is_refused_not_dropped(label, shown):
    # Regression (fail-loud audit): positives were `label == 1` and negatives
    # `label == 0`, so a row labelled anything else was in neither group and
    # left out of the match and the evaluation alike: the int and float frames
    # here came back with the 20 positives of the frame without the strays,
    # and no word of the three rows that were not looked at. ("1" made the
    # column object, which scikit-learn then refused as "unknown format".)
    df, probs = _twins()
    clean = evaluate_confound(df, probs, ["gc"], 0.95, name="gc")
    assert clean.n_positives == N_PAIRS  # positive control
    stray, stray_probs = _with_stray_labels(label)
    with pytest.raises(ValueError) as e:
        evaluate_confound(stray, stray_probs, ["gc"], 0.95, name="gc")
    assert str(e.value) == (
        f"gc: 3 row(s) of 'label' are neither 0 nor 1 (e.g. {shown}). Such a row "
        f"is neither a positive nor a negative and would be left out of the match "
        f"and the evaluation; drop or relabel it first."
    )


@pytest.mark.parametrize(
    "cast",
    [bool, float, np.int8, lambda v: pd.Series(v, dtype="Int64")],
    ids=["bool", "float", "int8", "nullable-int"],
)
def test_0_1_labels_of_any_numeric_or_bool_type_are_accepted(cast):
    # Positive control for the refusal above: what counts is the value.
    df, probs = _twins()
    labels = df["label"].to_numpy()
    as_type = cast(labels) if not isinstance(cast, type) else labels.astype(cast)
    assert evaluate_confound(df.assign(label=as_type), probs, ["gc"], 0.95) == (
        evaluate_confound(df, probs, ["gc"], 0.95)
    )


def test_a_nan_max_smd_is_refused_by_name():
    # Regression (fail-loud audit): a NaN max_smd reached balanced() as its
    # threshold, `smd <= nan` is False, and the call raised "matching did not
    # balance 'gc' ... exceeds nan. The matched set is still confounded" over
    # a match that was balanced.
    df, probs = _twins()
    assert evaluate_confound(df, probs, ["gc"], 0.95, max_smd=0.1).n_positives == N_PAIRS
    with pytest.raises(ValueError) as e:
        evaluate_confound(df, probs, ["gc"], 0.95, max_smd=np.nan)
    assert str(e.value) == (
        "max_smd is NaN; every comparison with NaN is False, so it would "
        "decide every result the same way without saying so"
    )


def test_duplicate_id_refusal_names_three_examples():
    df, probs = _twins(shuffle=False)
    dup = df.copy()
    twins = dup.index[dup["kind"] == "twin"]
    for k in range(4):  # four ids duplicated; the message shows three
        dup.loc[twins[k], "id"] = f"p{k:02d}"
    with pytest.raises(ValueError) as e:
        evaluate_confound(dup, probs, ["gc"], 0.95, name="gc")
    assert str(e.value) == (
        "gc: 4 duplicate id(s) in column 'id' (e.g. ['p00', 'p01', 'p02']). An id "
        "must name exactly one row: probabilities are looked up by id and the "
        "evaluated set is rebuilt by id, so a duplicate silently drags its twin "
        "into the evaluation and the reported 1:1 design is not 1:1."
    )
    assert evaluate_confound(df, probs, ["gc"], 0.95, name="gc").n_positives == N_PAIRS


def test_unknown_probability_refusal_names_three_examples():
    df, probs = _twins(shuffle=False)
    partial = {k: v for k, v in probs.items() if k not in {"p00", "p01", "p02", "p03"}}
    with pytest.raises(ValueError) as e:
        evaluate_confound(df, partial, ["gc"], 0.95, name="gc")
    assert str(e.value) == (
        "gc: 4 evaluated ids have no probability (e.g. ['p00', 'p01', 'p02']). "
        "Scoring them as anything would invent data."
    )
    assert evaluate_confound(df, probs, ["gc"], 0.95, name="gc").n_positives == N_PAIRS


def test_an_empty_caliper_match_is_refused_with_the_caliper_named():
    # Every twin is 0.4 raw units away; the caliper is far narrower.
    df, probs = _twins(offset=0.4)
    with pytest.raises(ValueError) as e:
        evaluate_confound(df, probs, ["gc"], 0.95, name="gc", caliper=1e-6)
    assert str(e.value) == (
        "gc: no positive found a negative within caliper 1e-06; there is nothing to evaluate"
    )
    ok = evaluate_confound(df, probs, ["gc"], 0.95, name="gc", caliper=0.5, max_smd=None)
    assert ok.match_complete and ok.n_positives == N_PAIRS


def test_the_default_balance_bar_is_0_1_and_max_smd_reaches_it():
    # Every twin sits 0.4 above its positive on positives 0.1 apart, so the
    # matched |SMD| (in the positives' SD, ~0.59) lands between the default bar
    # (0.1) and the 1.1 a mutant swapped in.
    df, probs = _twins(offset=0.4, spacing=0.1)
    smd = evaluate_confound(df, probs, ["gc"], 0.95, max_smd=None, smd_denominator="positives")
    after = smd.balance.max_abs_smd_after
    assert 0.2 < after < 1.0, after
    msg = (
        "{name}: matching did not balance 'gc': |SMD| = {a:.3f} after matching "
        "(was {b:.3f}) exceeds {t}. The matched set is still confounded, so a "
        "classifier that separates it has not been shown to be robust to this "
        "confound. Pass caliper=... to drop positives with no close negative "
        "(try 0.2), supply a larger negative pool, or pass max_smd=None to "
        "inspect the result anyway."
    )
    b = smd.balance.max_abs_smd_before
    # Default bar, default name.
    with pytest.raises(ValueError) as e:
        evaluate_confound(df, probs, ["gc"], 0.95, smd_denominator="positives")
    assert str(e.value) == msg.format(name="confound", a=after, b=b, t=0.1)
    # An explicit bar below the imbalance, under a given name.
    with pytest.raises(ValueError) as e:
        evaluate_confound(
            df, probs, ["gc"], 0.95, name="gc", max_smd=0.2, smd_denominator="positives"
        )
    assert str(e.value) == msg.format(name="gc", a=after, b=b, t=0.2)
    # Positive control: an explicit bar above it passes, with the same report.
    ok = evaluate_confound(df, probs, ["gc"], 0.95, max_smd=1.0, smd_denominator="positives")
    assert ok.balance == smd.balance


def test_a_confound_driven_score_is_pinned_too():
    # Same glue, opposite verdict: scores that track gc alone collapse to
    # chance on the twins, and the whole result still matches the pin.
    df, _ = _twins()
    probs = dict(zip(df["id"], df["gc"]))  # score IS the confound
    res = evaluate_confound(df, probs, ["gc"], 0.95, bootstrap_n=400)
    ev = df[df["kind"].isin(["pos", "twin"])]
    y, p = ev["label"].to_numpy(), ev["gc"].to_numpy()
    assert res.ci == bootstrap_auroc(y, p, n=400)
    assert res.verdict == DRIVEN


@pytest.mark.parametrize("columns", [[], (), iter([])], ids=["list", "tuple", "iterator"])
def test_no_columns_to_match_on_is_refused_by_name(columns):
    # An empty column list reached the KD-tree with zero confounds and leaked
    # a bare IndexError ("Out of bounds on buffer access"). Matching on
    # nothing controls for nothing.
    df, probs = _twins()
    with pytest.raises(ValueError) as e:
        evaluate_confound(df, probs, columns, 0.88, name="gc")
    assert str(e.value) == "gc: no columns to match on; there is nothing to control for"
    # Positive control: the same frame with a real column evaluates.
    assert evaluate_confound(df, probs, ["gc"], 0.88, name="gc").n_positives == N_PAIRS


def test_columns_given_as_a_generator_are_read_once():
    # The missing-column check used to exhaust a generator with its own
    # list(columns), so the match read zero columns and leaked the same bare
    # IndexError. The generator now gives exactly the list's result.
    df, probs = _twins()
    from_gen = evaluate_confound(df, probs, (c for c in ["gc"]), 0.88, bootstrap_n=200)
    assert from_gen == evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=200)
    assert from_gen.balance.columns == ["gc"]


def test_run_battery_refuses_a_confound_with_no_columns():
    df, probs = _twins()
    with pytest.raises(ValueError) as e:
        run_battery(df, probs, {"gc": ["gc"], "none": []}, 0.88)
    assert str(e.value) == "none: no columns to match on; there is nothing to control for"
    assert set(run_battery(df, probs, {"gc": ["gc"]}, 0.88, bootstrap_n=200)) == {"gc"}


@pytest.mark.parametrize("kind", [set, frozenset])
def test_a_set_of_columns_is_refused_by_name(kind):
    df, probs = _twins()
    df["at"] = df["gc"]
    # Positive control: the same two names, in an order, are matched on.
    ok = run_battery(df, probs, {"joint": ["gc", "at"]}, 0.88, bootstrap_n=50)
    assert ok["joint"].balance.columns == ["gc", "at"]
    with pytest.raises(TypeError) as refused:
        run_battery(df, probs, {"joint": kind(["gc", "at"])}, 0.88, bootstrap_n=50)
    assert str(refused.value) == (
        "joint: columns is a set, whose order changes from one process to the next; "
        "pass the names as a list"
    )


def test_a_str_names_one_column_and_a_missing_one_is_named_whole():
    df, probs = _twins()
    assert run_battery(df, probs, {"gc": "gc"}, 0.88, bootstrap_n=50) == run_battery(
        df, probs, {"gc": ["gc"]}, 0.88, bootstrap_n=50
    )
    with pytest.raises(ValueError, match=r"^gc: columns not in frame: \['GC'\]\. Present: "):
        run_battery(df, probs, {"gc": "GC"}, 0.88, bootstrap_n=50)


def test_bootstrap_n_is_refused_by_the_callers_name_for_it_whatever_is_wrong_with_it():
    df, probs = _twins()
    assert evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=np.int64(50)).ci == (
        evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=50).ci
    )
    with pytest.raises(ValueError, match=r"^bootstrap_n must be at least 1 resample, got -1$"):
        evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=-1)
    with pytest.raises(TypeError, match=r"^bootstrap_n must be an integer, got float 50\.0; "):
        evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=50.0)
    # bootstrap_auroc, called directly, still says n: there that is its name.
    with pytest.raises(ValueError, match=r"^n must be at least 1 resample, got 0$"):
        bootstrap_auroc([0, 1], [0.1, 0.9], n=0)


def test_run_battery_names_the_confound_once_whoever_refused_it():
    df, probs = _twins()
    df["months"] = pd.Series([np.timedelta64(k, "M") for k in range(len(df))], dtype=object)
    df["text"] = "high"
    spec = {"gc": ["gc"]}
    assert set(run_battery(df, probs, spec, 0.88, bootstrap_n=50)) == {"gc"}
    # The matcher's refusal, which knows its arrays only: a TypeError stays one.
    with pytest.raises(TypeError, match=r"^age: pos_vecs holds durations in months, "):
        run_battery(df, probs, {**spec, "age": ["months"]}, 0.88, bootstrap_n=50)
    with pytest.raises(ValueError, match=r"^level: could not convert string to float: 'high'"):
        run_battery(df, probs, {**spec, "level": ["text"]}, 0.88, bootstrap_n=50)
    # evaluate_confound's own refusal already has the name: not prefixed twice.
    with pytest.raises(ValueError, match=r"^none: no columns to match on; "):
        run_battery(df, probs, {**spec, "none": []}, 0.88, bootstrap_n=50)


def test_run_battery_passes_on_the_callers_own_exception_unchanged():
    class Lookup(ValueError):
        pass

    class Store(dict):
        def __getitem__(self, key):
            raise mine

    df, probs = _twins()
    mine = Lookup("the caller's own")
    # Positive control: the same lookups through a plain dict are scored.
    assert set(run_battery(df, dict(probs), {"gc": ["gc"]}, 0.88, bootstrap_n=50)) == {"gc"}
    with pytest.raises(Lookup) as raised:
        run_battery(df, Store(probs), {"gc": ["gc"]}, 0.88, bootstrap_n=50)
    assert raised.value is mine and str(mine) == "the caller's own"


def test_duplicate_date_ids_are_shown_as_dates():
    df, _ = _twins()
    df["id"] = pd.date_range("2020-01-01", periods=len(df))
    probs = dict.fromkeys(df["id"], 0.5)
    assert evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=50).n_positives == N_PAIRS
    df.loc[1, "id"] = df.loc[0, "id"]
    with pytest.raises(ValueError) as refused:
        evaluate_confound(df, probs, ["gc"], 0.88)
    assert "(e.g. [Timestamp('2020-01-01 00:00:00')])" in str(refused.value)


def test_max_ci_width_reaches_the_verdict_and_changes_nothing_else():
    df, probs = _twins()
    plain = evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=200)
    width = plain.ci.hi - plain.ci.lo
    at = evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=200, max_ci_width=width)
    assert at == plain and plain.verdict != INCONCLUSIVE
    over = evaluate_confound(
        df, probs, ["gc"], 0.88, bootstrap_n=200, max_ci_width=np.nextafter(width, 0)
    )
    assert over == dataclasses.replace(plain, verdict=INCONCLUSIVE)
    assert battery_passes({"gc": plain}) and not battery_passes({"gc": over})
    with pytest.raises(ValueError, match=r"^max_ci_width is NaN; "):
        evaluate_confound(df, probs, ["gc"], 0.88, bootstrap_n=50, max_ci_width=float("nan"))

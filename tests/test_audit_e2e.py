"""End-to-end audit: whole flows through the public API, checked across module boundaries.

The package has no CLI, server or MCP surface; its entry point is the top-level
`confound_controls` namespace. Each test here drives a complete study the way
the README tells a user to -- frame and scores in, verdict out -- and checks the
answer against something computed independently of the code under test (a
hand-written Mann-Whitney AUROC, an independent `match_negatives` call, an
independent scikit-learn pipeline, motif counts known by construction).

Every test carries its own positive control. Tests marked `xfail(strict=True)`
reproduce a real defect on the current code; each names the exception or failed
assertion it fails with (`raises=`), so it cannot pass for an unrelated reason,
and turns red (XPASS) the moment the defect is fixed, so the mark gets removed.

Self-contained on purpose: other test modules' fixtures are being edited by
open PRs, so nothing here imports from them.
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import confound_controls as cc
from confound_controls import (
    ADDS,
    CONFIRMED,
    DRIVEN,
    INCONCLUSIVE,
    NO_EFFECT,
    NOT_CONFIRMED,
    PARTIAL,
    ROBUST,
    STRUCTURE_DEPENDENT,
    STRUCTURE_INDEPENDENT,
    GroupedDelta,
    ablation_control,
    assert_ablation_changed_input,
    balance_report,
    battery_passes,
    bootstrap_auroc,
    confirm_knockout,
    dinucleotide_counts,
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
    verdict,
)

BOOT = 300  # resamples: enough for a stable interval, cheap enough for CI

# --------------------------------------------------------------------------
# fixtures built here, with known answers
# --------------------------------------------------------------------------


def _study(seed=0, n_pos=80, n_neg=320):
    """A frame whose answer is known by construction.

    gc separates the classes (a low-gc bulk of negatives) but half the pool is
    drawn from the positives' own gc distribution, so matching on gc can
    neutralise it. `noise` is unrelated to everything. Two classifiers score it:
    `real` tracks the label, `conf` is nothing but gc.
    """
    rng = np.random.default_rng(seed)
    n_twin = n_neg // 2
    gc = np.r_[
        rng.normal(0.55, 0.05, n_pos),
        rng.normal(0.55, 0.05, n_twin),
        rng.normal(0.40, 0.04, n_neg - n_twin),
    ]
    label = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    n = n_pos + n_neg
    noise = rng.normal(0, 1, n)
    ids = [f"r{i:04d}" for i in range(n)]
    df = pd.DataFrame({"id": ids, "label": label, "gc": gc, "noise": noise})
    real = dict(zip(ids, label + rng.normal(0, 0.35, n)))
    conf = dict(zip(ids, gc + rng.normal(0, 0.01, n)))
    return df, real, conf


def _anchor(df, prob):
    """The README's uncontrolled baseline."""
    return bootstrap_auroc(df["label"], [prob[i] for i in df["id"]], n=BOOT).point


def _mann_whitney(y, p):
    """AUROC as P(score_pos > score_neg) + 0.5 P(tie), by brute force."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    pos, neg = p[y == 1][:, None], p[y == 0][None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def _shifted(seed=0, n_pos=300, n_neg=900, shift=2.0):
    """A classifier that IS the confound, with the classes `shift` SDs apart."""
    rng = np.random.default_rng(seed)
    gc = np.r_[rng.normal(shift, 1, n_pos), rng.normal(0, 1, n_neg)]
    ids = [f"s{i}" for i in range(n_pos + n_neg)]
    df = pd.DataFrame({"id": ids, "label": [1] * n_pos + [0] * n_neg, "gc": gc})
    return df, dict(zip(ids, 1 / (1 + np.exp(-gc))))


MOTIF = "TATAAT"


def _background(rng, n, alphabet="ACG"):
    # No T in the background, so MOTIF can occur only where it was planted and
    # no shuffle of background alone can create it.
    return "".join(rng.choice(list(alphabet), n))


def _motif_count(seq):
    return seq.count(MOTIF)


# --------------------------------------------------------------------------
# the confound battery: run_battery -> match -> balance -> bootstrap -> verdict
# --------------------------------------------------------------------------


def test_the_battery_tells_a_real_signal_from_a_confound_driven_one():
    df, real, conf = _study()
    spec = {"gc": ["gc"], "noise": ["noise"], "joint": ["gc", "noise"]}

    # Positive control: a classifier that tracks the label survives every
    # control, and the battery passes.
    anchor_real = _anchor(df, real)
    passed = run_battery(df, real, spec, anchor_real, bootstrap_n=BOOT)
    assert {k: r.verdict for k, r in passed.items()} == {
        "gc": ROBUST,
        "noise": ROBUST,
        "joint": ROBUST,
    }
    assert battery_passes(passed) is True

    # A classifier that is nothing but gc: still "robust" to the irrelevant
    # confound, collapses to chance wherever gc is matched on, and the battery
    # fails.
    anchor_conf = _anchor(df, conf)
    failed = run_battery(df, conf, spec, anchor_conf, bootstrap_n=BOOT)
    assert {k: r.verdict for k, r in failed.items()} == {
        "gc": DRIVEN,
        "noise": ROBUST,
        "joint": DRIVEN,
    }
    assert battery_passes(failed) is False

    for r in [*passed.values(), *failed.values()]:
        # Complete, selective, 1:1 and balanced at the default bar.
        assert (r.n_positives, r.n_matched_negatives) == (80, 80)
        assert r.match_complete and r.match_selective and r.unmatched_positions == []
        assert r.balance.balanced(0.1)

    # Half-way: a classifier that is 30% label, 70% gc keeps about half of the
    # anchor's above-chance signal once gc is matched away. The interval still
    # clears chance, so it is PARTIAL, not robust and not driven.
    mix = {k: 0.3 * real[k] + 0.7 * 10 * conf[k] for k in real}
    anchor_mix = _anchor(df, mix)
    (partial,) = run_battery(df, mix, {"gc": ["gc"]}, anchor_mix, bootstrap_n=BOOT).values()
    assert partial.recovery == (partial.ci.point - 0.5) / (anchor_mix - 0.5)
    assert 0.4 < partial.recovery < 0.6 and partial.ci.lo > 0.5
    assert partial.verdict == PARTIAL
    # Positive control: the threshold is the caller's. Below the recovery
    # it reached, the same result is robust.
    lowered = run_battery(
        df, mix, {"gc": ["gc"]}, anchor_mix, bootstrap_n=BOOT, recovery_threshold=0.4
    )
    assert lowered["gc"].verdict == ROBUST

    lines = format_battery(failed, anchor_conf).splitlines()
    assert lines[0] == f"confound battery (anchor AUROC={anchor_conf:.4f})"
    assert [ln.split()[0] for ln in lines[2:5]] == ["gc", "noise", "joint"]
    assert [ln.rsplit("-> ", 1)[1] for ln in lines[2:5]] == [DRIVEN, ROBUST, DRIVEN]
    assert lines[-1] == "BATTERY PASS: False"
    assert format_battery(passed, anchor_real).splitlines()[-1] == "BATTERY PASS: True"


def test_the_scored_auroc_is_the_auroc_of_the_pairs_an_independent_match_makes():
    df, _, conf = _study()
    anchor = _anchor(df, conf)
    res = evaluate_confound(df, conf, ["gc"], anchor, name="gc", bootstrap_n=BOOT)

    # Rebuild the matched set from the matching module alone.
    pos, neg = df[df.label == 1], df[df.label == 0]
    match = match_negatives(pos[["gc"]].to_numpy(), neg["id"].tolist(), neg[["gc"]].to_numpy())
    assert match.complete and match.selective
    ids = set(pos["id"].iloc[match.matched_positions]) | set(match.matched_ids)
    sub = df[df["id"].isin(ids)]
    y, p = sub["label"].to_numpy(), np.array([conf[i] for i in sub["id"]])

    assert res.ci.point == pytest.approx(_mann_whitney(y, p), abs=1e-12)
    assert res.ci == bootstrap_auroc(y, p, n=BOOT, seed=42)
    assert res.recovery == recovery(res.ci.point, anchor)
    assert res.verdict == verdict(res.ci, anchor, 0.70) == DRIVEN
    # The balance the battery reports is the balance of exactly those pairs.
    assert res.balance == balance_report(
        pos[["gc"]].to_numpy(),
        neg[["gc"]].to_numpy(),
        pos[["gc"]].to_numpy()[match.matched_positions],
        neg.set_index("id").loc[match.matched_ids, ["gc"]].to_numpy(),
        columns=["gc"],
    )
    # Positive control: the unmatched AUROC was well above what survived.
    assert anchor == pytest.approx(
        _mann_whitney(df["label"], [conf[i] for i in df["id"]]), abs=1e-12
    )
    assert anchor - res.ci.point > 0.25


def test_a_caliper_drops_positives_and_only_matched_ones_are_scored():
    df, prob = _shifted()
    anchor = _mann_whitney(df["label"], [prob[i] for i in df["id"]])
    res = evaluate_confound(df, prob, ["gc"], anchor, name="gc", caliper=0.1, bootstrap_n=BOOT)

    pos, neg = df[df.label == 1], df[df.label == 0]
    match = match_negatives(
        pos[["gc"]].to_numpy(), neg["id"].tolist(), neg[["gc"]].to_numpy(), caliper=0.1
    )
    assert not match.complete
    # Every pair is within 0.1 SD of gc, measured here from the raw column.
    gc_all = df["gc"].to_numpy()
    gc_neg = neg.set_index("id")["gc"]
    for position, neg_id in zip(match.matched_positions, match.matched_ids):
        gap = abs(pos["gc"].iloc[position] - gc_neg[neg_id]) / gc_all.std()
        assert gap <= 0.1 + 1e-12, (position, neg_id, gap)
    assert res.unmatched_positions == match.unmatched_positions
    assert res.n_positives == res.n_matched_negatives == 300 - len(match.unmatched_positions)
    assert res.match_complete is False and res.verdict == DRIVEN
    assert "[INCOMPLETE MATCH: " in format_battery({"gc": res}, anchor)
    assert res.balance.max_abs_smd_after < 0.1 < res.balance.max_abs_smd_before
    # Positive control: without a caliper the same pool is matched completely,
    # and the default refuses it as still confounded.
    with pytest.raises(ValueError, match=r"^gc: matching did not balance 'gc'"):
        evaluate_confound(df, prob, ["gc"], anchor, name="gc", bootstrap_n=BOOT)


def test_the_result_does_not_depend_on_how_the_same_study_is_spelled():
    df, real, _ = _study(seed=3)
    anchor = _anchor(df, real)
    kw = {"bootstrap_n": BOOT}
    base = evaluate_confound(df, real, ["gc", "noise"], anchor, **kw)

    as_int = {f"r{i:04d}": i for i in range(len(df))}
    spellings = {
        "integer ids": (
            df.assign(id=df["id"].map(as_int)),
            {as_int[k]: v for k, v in real.items()},
        ),
        "probabilities as a Series": (df, pd.Series(real)),
        "bool labels": (df.assign(label=df["label"].astype(bool)), real),
        "nullable Int64 labels": (df.assign(label=df["label"].astype("Int64")), real),
        "an unread extra column": (df.assign(extra="x"), real),
        "columns reordered": (df[["noise", "gc", "label", "id"]], real),
        "a duplicated index": (df.set_index(pd.Index([0] * len(df))), real),
    }
    for what, (frame, prob) in spellings.items():
        assert evaluate_confound(frame, prob, ["gc", "noise"], anchor, **kw) == base, what

    # Not a respelling: a row labelled neither 0 nor 1 is in neither group, so
    # it is refused by name rather than dropped from the study in silence (#45).
    stray = pd.DataFrame({"id": ["zz1"], "label": [2], "gc": [0.5], "noise": [0.0]})
    with pytest.raises(ValueError) as e:
        evaluate_confound(
            pd.concat([df, stray], ignore_index=True), real, ["gc", "noise"], anchor, **kw
        )
    assert str(e.value) == (
        "confound: 1 row(s) of 'label' are neither 0 nor 1 (e.g. [2]). Such a row is "
        "neither a positive nor a negative and would be left out of the match and the "
        "evaluation; drop or relabel it first."
    )

    # Positive control: the comparison can fail. Moving one matched positive's
    # score changes the result (the match is complete, so every positive is).
    assert base.match_complete
    pos_id = df[df.label == 1]["id"].iloc[0]
    moved = dict(real, **{pos_id: -10.0})
    assert evaluate_confound(df, moved, ["gc", "noise"], anchor, **kw) != base


def test_propensity_and_nearest_agree_on_the_verdict_and_both_balance():
    df, real, conf = _study()
    for prob, want in ((real, ROBUST), (conf, DRIVEN)):
        anchor = _anchor(df, prob)
        got = {
            m: evaluate_confound(df, prob, ["gc", "noise"], anchor, method=m, bootstrap_n=BOOT)
            for m in ("nearest", "propensity")
        }
        assert {m: r.verdict for m, r in got.items()} == {"nearest": want, "propensity": want}
        for r in got.values():
            assert (r.n_positives, r.n_matched_negatives) == (80, 80)
            assert r.balance.max_abs_smd_after < 0.1
            assert r.balance.max_abs_smd_before > 1.0  # gc separated before matching
    # Positive control: a method that is not one of the two is refused by name.
    with pytest.raises(ValueError, match=r"^method must be one of \('nearest', 'propensity'\)"):
        evaluate_confound(df, real, ["gc"], 0.9, method="optimal", bootstrap_n=BOOT)


def test_the_propensity_match_is_greedy_on_the_logit_hardest_positive_first():
    df, real, _ = _study()
    cols = ["gc", "noise"]
    anchor = _anchor(df, real)
    res = evaluate_confound(df, real, cols, anchor, method="propensity", bootstrap_n=BOOT)

    # The matching rule, written out: positives in decreasing propensity each
    # take the nearest unused negative on the logit.
    pos, neg = df[df.label == 1], df[df.label == 0]
    pos_logit, neg_logit = propensity_logit(pos[cols].to_numpy(), neg[cols].to_numpy())
    free = set(range(len(neg)))
    pairs = {}
    for i in sorted(range(len(pos)), key=lambda i: -pos_logit[i]):
        j = min(free, key=lambda j: abs(pos_logit[i] - neg_logit[j]))
        free.remove(j)
        pairs[i] = j
    order = sorted(pairs)
    expected = balance_report(
        pos[cols].to_numpy(),
        neg[cols].to_numpy(),
        pos[cols].to_numpy()[order],
        neg[cols].to_numpy()[[pairs[i] for i in order]],
        columns=cols,
    )
    assert res.balance == expected
    # Positive control: the opposite order (easiest positive first) makes a
    # different match on these data, so the comparison above can tell.
    free = set(range(len(neg)))
    easy_first = {}
    for i in sorted(range(len(pos)), key=lambda i: pos_logit[i]):
        j = min(free, key=lambda j: abs(pos_logit[i] - neg_logit[j]))
        free.remove(j)
        easy_first[i] = j
    assert easy_first != pairs


def test_a_missing_confound_value_is_refused_whatever_pandas_dtype_holds_it():
    df, real, _ = _study()
    anchor = _anchor(df, real)
    want = (
        r"^pos_vecs has NaN or infinite values; "
        r"a missing or infinite confound cannot be matched on$"
    )
    as_float = df.copy()
    as_float.loc[0, "gc"] = np.nan
    as_nullable = df.assign(gc=df["gc"].astype("Float64"))
    as_nullable.loc[0, "gc"] = pd.NA
    for frame in (as_float, as_nullable):
        with pytest.raises(ValueError, match=want):
            evaluate_confound(frame, real, ["gc"], anchor, bootstrap_n=BOOT)
    # Positive control: the nullable dtype with nothing missing is the float result.
    nullable_full = df.assign(gc=df["gc"].astype("Float64"))
    assert evaluate_confound(nullable_full, real, ["gc"], anchor, bootstrap_n=BOOT) == (
        evaluate_confound(df, real, ["gc"], anchor, bootstrap_n=BOOT)
    )


# --------------------------------------------------------------------------
# sequence knockouts: knockout_span -> sample_control_span -> grouped_delta_ci
# -> confirm_knockout
# --------------------------------------------------------------------------


def _promoters():
    rng = np.random.default_rng(7)
    seqs, families = [], []
    for f in range(8):
        for _ in range(3):
            seqs.append(_background(rng, 15) + MOTIF + _background(rng, 39))
            families.append(f"fam{f}")
    return seqs, families


def test_a_motif_knockout_is_confirmed_against_a_length_matched_control():
    seqs, families = _promoters()
    span = (12, 24)  # covers MOTIF at [15, 21) and 3 bases either side
    kos = [knockout_span(s, *span, seed=i) for i, s in enumerate(seqs)]
    controls = [
        sample_control_span(len(s), span[1] - span[0], [span], random.Random(i))
        for i, s in enumerate(seqs)
    ]
    ctrl_kos = [
        knockout_span(s, c.start, c.end, seed=i) for i, (s, c) in enumerate(zip(seqs, controls))
    ]

    for s, ko, c, cko in zip(seqs, kos, controls, ctrl_kos):
        ko.require_changed()
        cko.require_changed()
        c.require_disjoint()
        assert c.end <= span[0] or c.start >= span[1]
        # Flanks byte-identical; composition and dinucleotides preserved.
        assert ko.sequence[: span[0]] == s[: span[0]] and ko.sequence[span[1] :] == s[span[1] :]
        assert dinucleotide_counts(ko.sequence) == dinucleotide_counts(s)
        assert cko.sequence[: c.start] == s[: c.start] and cko.sequence[c.end :] == s[c.end :]
    assert_ablation_changed_input(seqs, [k.sequence for k in kos])

    real = np.array([_motif_count(s) for s in seqs], dtype=float)
    ko_scores = np.array([_motif_count(k.sequence) for k in kos], dtype=float)
    ctrl_scores = np.array([_motif_count(k.sequence) for k in ctrl_kos], dtype=float)
    assert real.tolist() == [1.0] * 24
    # The control spans hold no T, so no control knockout can touch the motif.
    assert ctrl_scores.tolist() == [1.0] * 24
    # Three knockouts happen to re-form the motif from its own dinucleotides.
    # Pinned per seed: same (sequence, seed) -> same shuffle is the contract a
    # published ablation rests on.
    assert [i for i, d in enumerate(real - ko_scores) if d == 0.0] == [5, 9, 16]
    assert [k.attempts for k in kos] == [
        4, 2, 6, 1, 3, 13, 4, 1, 3, 1, 13, 1, 14, 29, 11, 2, 7, 17, 2, 1, 1, 2, 8, 2
    ]  # fmt: skip
    assert kos[0].sequence[12:24] == "GAGATACTAATG" != seqs[0][12:24]

    pooled = grouped_delta_ci(real, ko_scores, families, n=BOOT)
    control = grouped_delta_ci(real, ctrl_scores, families, n=BOOT)
    assert pooled.mean == 21 / 24 and pooled.n_groups == 8
    assert pooled.lo > 0
    assert control == GroupedDelta(0.0, 0.0, 0.0, 8)
    assert confirm_knockout(pooled, control) == CONFIRMED
    # Positive control: the control knockout, judged against itself, is not
    # confirmed; and an inert "knockout" is refused before it can be scored.
    assert confirm_knockout(control, control) == NOT_CONFIRMED
    with pytest.raises(ValueError, match=r"^ablation: the ablated input is identical"):
        assert_ablation_changed_input(seqs, list(seqs))


# --------------------------------------------------------------------------
# ablation: dinucleotide_shuffle -> assert_ablation_changed_input -> ablation_control
# --------------------------------------------------------------------------


def _gc_fraction(seq):
    return (seq.count("G") + seq.count("C")) / len(seq)


def test_a_composition_model_survives_a_shuffle_and_an_order_model_does_not():
    rng = np.random.default_rng(11)
    y = np.r_[np.ones(30, int), np.zeros(30, int)]

    # Composition: positives GC-rich, negatives AT-rich; the model reads GC.
    comp = [_background(rng, 60, "GGGCCCAT") for _ in range(30)]
    comp += [_background(rng, 60, "AAATTTGC") for _ in range(30)]
    comp_shuf = [
        dinucleotide_shuffle(s, seed=i).require_changed().sequence for i, s in enumerate(comp)
    ]
    assert_ablation_changed_input(comp, comp_shuf)  # the INPUT changed
    p_real = np.array([_gc_fraction(s) for s in comp])
    p_abl = np.array([_gc_fraction(s) for s in comp_shuf])
    assert np.array_equal(p_real, p_abl)  # ... and the scores did not, exactly
    res = ablation_control(y, p_real, p_abl, n=BOOT)
    # Perfect separation; scikit-learn's trapezoid sums it to 1 - 1 ulp.
    assert res.auroc_real == res.auroc_ablated == pytest.approx(1.0, abs=1e-15)
    assert res.delta == 0.0
    assert (res.delta_lo, res.delta_hi) == (0.0, 0.0)
    assert res.verdict == STRUCTURE_INDEPENDENT
    # The guard is for inputs, not scores: on these scores it would refuse a
    # finding as a broken pipeline.
    with pytest.raises(ValueError, match="the ablated input is identical"):
        assert_ablation_changed_input(p_real, p_abl)

    # Order: positives carry MOTIF; negatives are shuffles of the same kind of
    # sequence with the motif destroyed, so composition cannot separate them.
    pos = [_background(rng, 20) + MOTIF + _background(rng, 20) for _ in range(30)]
    neg, k = [], 0
    while len(neg) < 30:
        r = dinucleotide_shuffle(_background(rng, 20) + MOTIF + _background(rng, 20), seed=1000 + k)
        k += 1
        if r.changed and MOTIF not in r.sequence:
            neg.append(r.sequence)
    order = pos + neg
    order_shuf = [
        dinucleotide_shuffle(s, seed=i).require_changed().sequence for i, s in enumerate(order)
    ]
    p_real = np.array([_motif_count(s) for s in order], dtype=float)
    p_abl = np.array([_motif_count(s) for s in order_shuf], dtype=float)
    res = ablation_control(y, p_real, p_abl, n=BOOT)
    assert res.auroc_real == 1.0
    assert res.ablated_lo <= 0.5 <= res.ablated_hi and res.delta_lo > 0
    assert res.verdict == STRUCTURE_DEPENDENT


# --------------------------------------------------------------------------
# incremental validity: incremental_validity -> sklearn -> paired_delta_auroc
# --------------------------------------------------------------------------


def _split(seed=5, n=240):
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)])
    confounds = np.c_[y * 0.8 + rng.normal(0, 1, n), rng.normal(0, 1, n)]
    signal = y + rng.normal(0, 0.6, n)
    noise = rng.normal(0, 1, n)
    tr, te = np.arange(n) < n // 2, np.arange(n) >= n // 2
    return y, confounds, signal, noise, tr, te


def _independent_probs(X_train, y_train, X_test, seed=42):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
    )
    return model.fit(X_train, y_train).predict_proba(X_test)[:, 1]


def test_incremental_validity_is_the_paired_delta_of_two_independently_fitted_models():
    y, X, signal, noise, tr, te = _split()
    for feature, want in ((signal, ADDS), (noise, NO_EFFECT)):
        got = incremental_validity(X[tr], X[te], feature[tr], feature[te], y[tr], y[te], n=BOOT)
        p_base = _independent_probs(X[tr], y[tr], X[te])
        p_aug = _independent_probs(np.c_[X[tr], feature[tr]], y[tr], np.c_[X[te], feature[te]])
        assert got == paired_delta_auroc(y[te], p_base, p_aug, n=BOOT, seed=42)
        assert got.auroc_base == pytest.approx(_mann_whitney(y[te], p_base), abs=1e-12)
        assert got.auroc_augmented == pytest.approx(_mann_whitney(y[te], p_aug), abs=1e-12)
        assert got.verdict == want
    # Positive control for "can this fail": a feature computed on the wrong
    # rows is refused rather than fitted.
    with pytest.raises(ValueError, match=r"^train rows differ: confounds=120, feature=119$"):
        incremental_validity(X[tr], X[te], signal[tr][:-1], signal[te], y[tr], y[te], n=BOOT)


# --------------------------------------------------------------------------
# the installed surface
# --------------------------------------------------------------------------


def test_every_exported_name_resolves_and_the_version_is_the_declared_one():
    pyproject = (Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    (declared,) = re.findall(r'^version = "([^"]+)"$', pyproject, flags=re.MULTILINE)
    assert cc.__version__ == declared
    missing = [name for name in cc.__all__ if not hasattr(cc, name)]
    assert missing == []
    assert len(cc.__all__) == len(set(cc.__all__)) == 44
    # Positive control: a name that is not exported is not there.
    assert not hasattr(cc, "as_index")


# --------------------------------------------------------------------------
# defects reproduced on the current code (strict xfail)
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="require_balanced quotes the max before-SMD of ANY column as the worst column's own",
)
def test_the_balance_refusal_quotes_the_named_columns_own_smd_before_matching():
    df, _, conf = _study()
    anchor = _anchor(df, conf)
    kw = {"method": "propensity", "bootstrap_n": BOOT}
    rep = evaluate_confound(df, conf, ["gc", "noise"], anchor, max_smd=None, **kw).balance
    worst = rep.columns.index(rep.worst_column)
    before = abs(rep.smd_before[worst])
    # The column named in the refusal is not the one with the largest SMD
    # before matching, so the two numbers differ and the test can tell.
    assert rep.worst_column == "noise"
    assert round(before, 3) != round(rep.max_abs_smd_before, 3)
    threshold = rep.max_abs_smd_after / 2

    # Positive control: with one column, the two coincide and the message is right.
    single = evaluate_confound(df, conf, ["noise"], anchor, max_smd=None, **kw).balance
    with pytest.raises(ValueError) as one:
        evaluate_confound(df, conf, ["noise"], anchor, max_smd=single.max_abs_smd_after / 2, **kw)
    assert f"(was {abs(single.smd_before[0]):.3f})" in str(one.value)

    with pytest.raises(ValueError, match=r"did not balance 'noise'") as e:
        evaluate_confound(df, conf, ["gc", "noise"], anchor, max_smd=threshold, **kw)
    assert f"(was {before:.3f})" in str(e.value), str(e.value)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="format_battery formats names with :18s, so a non-str spec key crashes after the run",
)
def test_format_battery_prints_a_battery_whose_spec_keys_are_not_strings():
    df, real, _ = _study()
    anchor = _anchor(df, real)
    # Positive control: a str key formats.
    text = format_battery(run_battery(df, real, {"7": ["gc"]}, anchor, bootstrap_n=BOOT), anchor)
    assert text.splitlines()[2].startswith("  7                  AUROC=")
    # run_battery accepts any Mapping key and scores it...
    results = run_battery(df, real, {7: ["gc"]}, anchor, bootstrap_n=BOOT)
    assert results[7].verdict == ROBUST
    # ... and the report of it is lost to `Unknown format code 's' for int`.
    assert format_battery(results, anchor) == text


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="format_battery flags [IMBALANCED] at a fixed 0.1, not at the max_smd that accepted it",
)
def test_format_battery_does_not_flag_a_match_its_own_max_smd_accepted():
    df, prob = _shifted()
    anchor = _mann_whitney(df["label"], [prob[i] for i in df["id"]])
    kw = {"name": "gc", "caliper": 0.5, "bootstrap_n": BOOT}
    reported = evaluate_confound(df, prob, ["gc"], anchor, max_smd=None, **kw)
    smd = reported.balance.max_abs_smd_after
    assert 0.1 < smd < 0.2
    # Positive control: with max_smd=None the imbalance is reported, as the
    # README says.
    assert f"[IMBALANCED: max |SMD| = {smd:.3f}]" in format_battery({"gc": reported}, anchor)
    # max_smd=0.2 accepts the same match: by the caller's bar it is balanced.
    accepted = evaluate_confound(df, prob, ["gc"], anchor, max_smd=0.2, **kw)
    assert accepted == reported
    assert "[IMBALANCED" not in format_battery({"gc": accepted}, anchor)


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="run_battery/evaluate_confound take no max_ci_width; README's 'inconclusive' is unreachable",
)
def test_the_battery_can_report_an_interval_too_wide_to_decide():
    df, _, conf = _study(n_pos=12, n_neg=48)
    anchor = _anchor(df, conf)
    res = evaluate_confound(df, conf, ["gc"], anchor, name="gc", bootstrap_n=BOOT)
    width = res.ci.hi - res.ci.lo
    # Positive control: the metrics layer calls this interval inconclusive at
    # a bar below its width, and not at one above it.
    assert verdict(res.ci, anchor, 0.70, max_ci_width=width / 2) == INCONCLUSIVE
    assert verdict(res.ci, anchor, 0.70, max_ci_width=width * 2) == res.verdict != INCONCLUSIVE
    # The README's verdict table: "inconclusive ... (opt in via max_ci_width)".
    out = run_battery(df, conf, {"gc": ["gc"]}, anchor, bootstrap_n=BOOT, max_ci_width=width / 2)
    assert out["gc"].verdict == INCONCLUSIVE


def test_a_missing_family_label_is_one_family_not_a_key_error():
    # Was a strict xfail: the NaN family leaked `KeyError: nan` from the first
    # resample that drew it. Fixed on master (#46); pinned here end to end.
    rng = np.random.default_rng(0)
    real, ko = rng.normal(1, 1, 60), rng.normal(0, 1, 60)
    groups = np.repeat(np.arange(10.0), 6)
    # Positive control: the same data with every family labelled.
    ok = grouped_delta_ci(real, ko, groups, n=BOOT)
    assert ok.n_groups == 10 and ok.mean == float((real - ko).mean())
    groups[:6] = np.nan  # family 0 unlabelled, as a pandas float column holds it
    res = grouped_delta_ci(real, ko, groups, n=BOOT)
    # The NaN rows are one family, resampled exactly as any other label that
    # sorts last would be.
    relabelled = np.repeat(np.arange(10.0), 6)
    relabelled[:6] = 99.0
    assert res == grouped_delta_ci(real, ko, relabelled, n=BOOT)
    assert res.n_groups == 10 and res.mean == ok.mean


def test_a_two_column_feature_is_not_flattened_into_rows():
    y, X, signal, _, tr, te = _split()
    # Positive control: one feature as (n,) or (n, 1) is the same fit.
    flat = incremental_validity(X[tr], X[te], signal[tr], signal[te], y[tr], y[te], n=BOOT)
    col = incremental_validity(
        X[tr], X[te], signal[tr, None], signal[te, None], y[tr], y[te], n=BOOT
    )
    assert flat == col
    # Was a strict xfail: two columns holding half as many rows reshaped to
    # exactly n rows, passed the row check and were fitted interleaved across
    # rows. Fixed on master (#50): refused by shape, by name.
    two_cols_tr = signal[tr].reshape(-1, 2)
    two_cols_te = signal[te].reshape(-1, 2)
    assert two_cols_tr.shape == (60, 2)
    with pytest.raises(ValueError) as e:
        incremental_validity(X[tr], X[te], two_cols_tr, two_cols_te, y[tr], y[te], n=BOOT)
    assert str(e.value) == (
        "feature_train must hold one value per row (a 1-D array, a single column "
        "or a single row); got shape (60, 2)"
    )

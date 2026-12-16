"""Reproducibility audit: the same inputs give byte-identical outputs.

Across repeated calls, across processes, and across hash seeds
(PYTHONHASHSEED), with every seed, set and dict order and global PRNG held
under control. A hash-seed dependence cannot be seen from inside one
interpreter -- its hash seed is fixed for life -- so the cross-process checks
run real child interpreters with PYTHONHASHSEED set, and each such test
carries a control that MUST differ between the children, which shows the
hash seed really reached them.

Every public entry point runs in one shared scenario (`_scenario`), executed
both in this process and in each child (which imports this module), so the
in-process pins and the cross-process comparison are about the same code on
the same inputs.

The strict xfails each reproduce one bug found by this audit; see their
`reason=`.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXACT = 1e-12
SEQ = "ACGTTGCAAGCTTACGGATCCATGCATGCAAGGCTTAACG"

# 0 switches hash randomisation off; the others are fixed so that a failure
# here is the same failure on every run and every host.
HASH_SEEDS = ("0", "1", "2", "4294967295")

SCENARIO_LABELS = [
    "bootstrap_auroc", "ablation_control", "paired_delta_auroc", "incremental_validity",
    "grouped_delta_ci", "shuffle_int", "shuffle_str", "shuffle_bytes", "knockout_span",
    "span_generator", "span_randomstate", "span_random", "match_nearest",
    "match_propensity", "propensity_logit", "balance_report", "run_battery",
    "format_battery", "balance_format",
]  # fmt: skip


def _scenario() -> list:
    """Every public entry point, as `label=repr(result)` lines.

    Strings wherever a caller's inputs carry them (ids, column names, group
    labels, str and bytes seeds), and the shuffle's retry path (`shuffle_bytes`
    and `knockout_span` need more than one attempt).
    """
    out = []

    def emit(label, value):
        out.append(f"{label}={value!r}")

    rng = np.random.RandomState(20261215)
    y = np.r_[np.ones(30, int), np.zeros(30, int)]
    p_real = rng.uniform(size=60) + 0.3 * y
    p_abl = rng.uniform(size=60) + 0.05 * y
    emit("bootstrap_auroc", cc.bootstrap_auroc(y, p_real, n=300, seed=5))
    emit("ablation_control", cc.ablation_control(y, p_real, p_abl, n=300, seed=5))
    emit("paired_delta_auroc", cc.paired_delta_auroc(y, p_abl, p_real, n=300, seed=5))
    X = rng.normal(size=(80, 3))
    yy = (X[:, 0] + rng.normal(size=80) > 0).astype(int)
    f = X[:, 1] + yy + rng.normal(size=80)
    emit(
        "incremental_validity",
        cc.incremental_validity(X[:50], X[50:], f[:50], f[50:], yy[:50], yy[50:], n=300, seed=5),
    )
    fam = np.array([f"family_{i % 7}" for i in range(42)], dtype=object)
    real, ko = rng.normal(1, 1, 42), rng.normal(0, 1, 42)
    emit("grouped_delta_ci", cc.grouped_delta_ci(real, ko, fam, n=300, seed=5))
    emit("shuffle_int", cc.dinucleotide_shuffle(SEQ, 7))
    emit("shuffle_str", cc.dinucleotide_shuffle(SEQ, "promoter-17"))
    emit("shuffle_bytes", cc.dinucleotide_shuffle(SEQ, b"promoter-17"))
    emit("knockout_span", cc.knockout_span(SEQ, 8, 32, "motif-3"))
    spans = {(10, 40), (90, 130)}
    emit("span_generator", cc.sample_control_span(200, 20, spans, np.random.default_rng(3)))
    emit("span_randomstate", cc.sample_control_span(200, 20, spans, np.random.RandomState(3)))
    emit("span_random", cc.sample_control_span(200, 20, spans, random.Random("seed-3")))

    n_pos, n_neg = 20, 60
    df = pd.DataFrame(
        {
            "gc": np.r_[rng.normal(0.5, 1, n_pos), rng.normal(0, 1, n_neg)],
            "length": np.r_[rng.normal(0.3, 1, n_pos), rng.normal(0, 1, n_neg)],
            "label": [1] * n_pos + [0] * n_neg,
            "id": [f"gene_{i:03d}" for i in range(n_pos + n_neg)],
        }
    )
    prob_map = dict(zip(df["id"], np.round(rng.uniform(size=len(df)) + 0.2 * df["label"], 6)))
    pos = df[df.label == 1][["gc", "length"]].to_numpy()
    neg = df[df.label == 0][["gc", "length"]].to_numpy()
    neg_ids = df[df.label == 0]["id"].tolist()
    emit("match_nearest", cc.match_negatives(pos, neg_ids, neg))
    emit(
        "match_propensity",
        cc.match_negatives(pos, neg_ids, neg, method="propensity", caliper=0.2),
    )
    emit("propensity_logit", [a.tolist() for a in cc.propensity_logit(pos, neg)])
    emit(
        "balance_report",
        cc.balance_report(pos, neg, pos[:12], neg[:12], columns=["gc", "length"]),
    )
    battery = cc.run_battery(
        df,
        prob_map,
        {"gc": ["gc"], "joint": ["gc", "length"]},
        0.75,
        bootstrap_n=300,
        seed=5,
        max_smd=None,
        require_complete_match=False,
    )
    emit("run_battery", battery)
    emit("format_battery", cc.format_battery(battery, 0.75))
    emit("balance_format", battery["joint"].balance.format())
    return out


# Six confound names, so a set of them has 720 orders and the four fixed hash
# seeds cannot all land on one by chance.
NAMES = ["gc", "length", "expression", "cpg", "repeat", "mappability"]
POOL_IDS = [f"neg_{i}" for i in range(8)]


@lru_cache(maxsize=1)
def _probe_inputs():
    rng = np.random.RandomState(7)
    n_pos, n_neg = 30, 90
    shift = np.array([0.6, 0.2, -0.4, 0.9, 0.0, -0.1])
    vals = np.r_[rng.normal(size=(n_pos, 6)) + shift, rng.normal(size=(n_neg, 6))]
    df = pd.DataFrame(vals, columns=NAMES)
    df["label"] = [1] * n_pos + [0] * n_neg
    df["id"] = [f"g{i}" for i in range(n_pos + n_neg)]
    prob = dict(zip(df["id"], np.round(rng.uniform(size=n_pos + n_neg), 6)))
    return df, prob, vals[:n_pos], vals[n_pos:]


def _labelled_smds(columns):
    _, _, pos, neg = _probe_inputs()
    report = cc.balance_report(pos, neg, pos[:10], neg[:10], columns=columns)
    return list(zip(report.columns, report.smd_before))


def _evaluate(columns):
    df, prob, _, _ = _probe_inputs()
    return cc.evaluate_confound(df, prob, columns, 0.75, max_smd=None, bootstrap_n=200)


def _matched_ids(ids):
    _, _, pos, neg = _probe_inputs()
    return cc.match_negatives(pos[:4], ids, neg[:8]).matched_ids


_PROBES = {
    # The control: a set of strings in iteration order. MUST differ between
    # hash seeds, or the children did not get the hash seed and every
    # "identical across seeds" verdict below is vacuous.
    "control_set_order": lambda: list(set(NAMES)),
    "balance_columns_list": lambda: _labelled_smds(NAMES),
    "balance_columns_set": lambda: _labelled_smds(set(NAMES)),
    "evaluate_columns_list": lambda: _evaluate(NAMES),
    "evaluate_columns_set": lambda: _evaluate(set(NAMES)),
    "match_ids_list": lambda: _matched_ids(POOL_IDS),
    "match_ids_set": lambda: _matched_ids(set(POOL_IDS)),
    "shuffle_str_seed": lambda: cc.dinucleotide_shuffle(SEQ, "promoter-17"),
    "shuffle_tuple_seed": lambda: cc.dinucleotide_shuffle(SEQ, ("promoter", "17")),
}


def _attempt(probe) -> str:
    # A refusal records only its type: its message may quote a set in hash order.
    try:
        return repr(probe())
    except (TypeError, ValueError) as e:
        return f"refused {type(e).__name__}"


def _child_report() -> dict:
    """What each child interpreter prints, as JSON."""
    return {
        "scenario": _scenario(),
        "probes": {name: _attempt(probe) for name, probe in _PROBES.items()},
    }


_CHILD = (
    "import json, sys, warnings\n"
    "warnings.simplefilter('ignore')\n"
    "sys.path[:0] = [{root!r}, {here!r}]\n"
    "import test_audit_repro\n"
    "print(json.dumps(test_audit_repro._child_report()))\n"
)


def _run_child(hash_seed: str) -> dict:
    done = subprocess.run(
        [sys.executable, "-c", _CHILD.format(root=str(ROOT), here=str(HERE))],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
        cwd=ROOT,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, f"child (PYTHONHASHSEED={hash_seed}) failed:\n{done.stderr}"
    return json.loads(done.stdout)


@lru_cache(maxsize=1)
def _children() -> dict:
    """One real child interpreter per hash seed, run concurrently, run once."""
    with ThreadPoolExecutor(len(HASH_SEEDS)) as pool:
        return dict(zip(HASH_SEEDS, pool.map(_run_child, HASH_SEEDS)))


def _probe(name: str) -> dict:
    return {seed: child["probes"][name] for seed, child in _children().items()}


def _scenario_lines() -> dict:
    return dict(line.split("=", 1) for line in _scenario())


# --- Across processes and hash seeds ------------------------------------------


def test_every_entry_point_is_byte_identical_across_hash_seeds_and_processes():
    children = _children()
    # Control: the children really ran under different hash seeds (a set of
    # strings iterates in a different order), so the harness CAN see a
    # hash-seed dependence and the identity below is not vacuous.
    assert len(set(_probe("control_set_order").values())) > 1
    # And the identity is checked on something: every entry point reported.
    scenarios = {seed: child["scenario"] for seed, child in children.items()}
    assert [line.split("=", 1)[0] for line in scenarios["0"]] == SCENARIO_LABELS
    for seed, lines in scenarios.items():
        assert lines == scenarios["0"], f"PYTHONHASHSEED={seed} differs from PYTHONHASHSEED=0"
    # This interpreter has yet another hash seed (pytest does not fix it).
    assert _scenario() == scenarios["0"]


def test_str_and_bytes_seeds_reproduce_across_hash_seeds_on_the_retry_path():
    lines = _scenario_lines()
    # The retry path reseeds from `base + 7919 * k`, where a str or bytes
    # seed's base comes from random.Random(seed) -- sha512, not hash() -- so it
    # must not move with the hash seed. These two need more than one attempt.
    assert lines["shuffle_bytes"] == (
        "ShuffleResult(sequence='ATCTACTTACAGCCGCGAATTTGCACGCAAAGGTGCATGG', "
        "changed=True, attempts=12)"
    )
    assert lines["knockout_span"] == (
        "ShuffleResult(sequence='ACGTTGCAACCATCTGCAGATGCGCAATTAGGGCTTAACG', "
        "changed=True, attempts=3)"
    )
    assert set(_probe("shuffle_str_seed").values()) == {lines["shuffle_str"]}
    # random.Random seeds a str by its UTF-8 bytes, so both spellings agree.
    assert lines["shuffle_str"] == lines["shuffle_bytes"]
    # Positive control: the seed is read -- the next str seed, another shuffle.
    other = cc.dinucleotide_shuffle(SEQ, "promoter-18").sequence
    assert other != "ATCTACTTACAGCCGCGAATTTGCACGCAAAGGTGCATGG"


# --- Within one process: repeated calls, exact pins, seeds honoured ----------


def test_repeated_runs_in_one_process_are_identical_and_pinned():
    first = _scenario()
    assert _scenario() == first
    lines = dict(line.split("=", 1) for line in first)
    assert lines["shuffle_int"] == (
        "ShuffleResult(sequence='ACAATAGGCGCACCTTATTGCAGCGAAACGCATTGGTCTG', "
        "changed=True, attempts=1)"
    )
    assert lines["span_generator"] == "ControlSpan(start=146, length=20, disjoint=True)"
    assert lines["span_randomstate"] == "ControlSpan(start=152, length=20, disjoint=True)"
    assert lines["span_random"] == "ControlSpan(start=63, length=20, disjoint=True)"
    assert lines["format_battery"] == repr(
        "confound battery (anchor AUROC=0.7500)\n\n"
        "  gc                 AUROC=0.5800 CI[0.3772,0.7266] recovery=0.32 npos=20"
        " -> confound-driven\n"
        "  joint              AUROC=0.6875 CI[0.5147,0.8695] recovery=0.75 npos=20"
        " -> confound-robust  [IMBALANCED: max |SMD| = 0.106]\n\n"
        "BATTERY PASS: False"
    )
    assert lines["match_nearest"].startswith(
        "MatchResult(matched_ids=['gene_023', 'gene_056', 'gene_028', 'gene_069', "
    )


def test_seeded_statistics_are_pinned_and_move_with_the_seed():
    rng = np.random.RandomState(20261215)
    y = np.r_[np.ones(30, int), np.zeros(30, int)]
    p = rng.uniform(size=60) + 0.3 * y
    ci = cc.bootstrap_auroc(y, p, n=300, seed=5)
    assert ci.point == pytest.approx(25 / 36, abs=EXACT)
    assert ci.lo == pytest.approx(0.5571455815596441, abs=EXACT)
    assert ci.hi == pytest.approx(0.8079570267000744, abs=EXACT)
    assert cc.bootstrap_auroc(y, p, n=300, seed=5) == ci
    # Positive control: the seed is wired in -- another seed, another interval
    # on the same point. Without this, "identical" could mean "constant".
    other = cc.bootstrap_auroc(y, p, n=300, seed=6)
    assert other.point == ci.point
    assert (other.lo, other.hi) != (ci.lo, ci.hi)

    assert cc.dinucleotide_shuffle(SEQ, 7) == cc.dinucleotide_shuffle(SEQ, 7)
    assert cc.dinucleotide_shuffle(SEQ, 8).sequence != cc.dinucleotide_shuffle(SEQ, 7).sequence
    spans = [(10, 40), (90, 130)]
    span = cc.sample_control_span(200, 20, spans, np.random.default_rng(3))
    assert span.start == 146
    assert cc.sample_control_span(200, 20, spans, np.random.default_rng(4)) != span


def test_global_prng_state_is_neither_read_nor_written():
    def states():
        return np.random.get_state(), random.getstate()

    def same(a, b):
        (np_a, py_a), (np_b, py_b) = a, b
        return py_a == py_b and all(np.array_equal(u, v) for u, v in zip(np_a, np_b))

    np.random.seed(1)
    random.seed(1)
    before = states()
    run_a = _scenario()
    # Not written: every entry point uses its own PRNG.
    assert same(states(), before)
    np.random.seed(2)
    random.seed(2)
    # Not read: a different global state gives the same bytes.
    assert _scenario() == run_a
    # Positive control: the state comparison sees a consumer of either PRNG.
    snap = states()
    np.random.random_sample()
    assert not same(states(), snap)
    snap = states()
    random.random()
    assert not same(states(), snap)


def _ordering_frame():
    rng = np.random.RandomState(11)
    n_pos, n_neg = 20, 60
    df = pd.DataFrame(
        {
            "gc": np.r_[rng.normal(0.5, 1, n_pos), rng.normal(0, 1, n_neg)],
            "length": np.r_[rng.normal(0.3, 1, n_pos), rng.normal(0, 1, n_neg)],
            "label": [1] * n_pos + [0] * n_neg,
            "id": [f"gene_{i:03d}" for i in range(n_pos + n_neg)],
        }
    )
    prob = dict(zip(df["id"], np.round(rng.uniform(size=len(df)) + 0.2 * df["label"], 6)))
    return df, prob


def test_mapping_order_and_frame_column_order_do_not_change_results():
    df, prob = _ordering_frame()
    kw = {"bootstrap_n": 300, "seed": 5, "max_smd": None}
    cols = ["gc", "length"]
    base = cc.evaluate_confound(df, prob, cols, 0.75, name="joint", **kw)
    # The probability map's insertion order, and the frame's column order with
    # an unrelated column added, are not inputs to the result.
    reversed_prob = dict(reversed(list(prob.items())))
    shuffled_df = df[["id", "label", "length", "gc"]].assign(unused=np.arange(len(df)))
    assert cc.evaluate_confound(shuffled_df, reversed_prob, cols, 0.75, name="joint", **kw) == base

    spec = {"gc": ["gc"], "joint": cols}
    forward = cc.run_battery(df, prob, spec, 0.75, **kw)
    backward = cc.run_battery(df, prob, dict(reversed(list(spec.items()))), 0.75, **kw)
    # Each confound is scored on its own: its position in the spec is not.
    assert forward == backward
    assert forward["joint"] == base
    # Results are reported in the caller's spec order, so the text differs
    # only by the order of its lines.
    assert list(backward) == ["joint", "gc"]
    text_f, text_b = cc.format_battery(forward, 0.75), cc.format_battery(backward, 0.75)
    assert text_f != text_b
    assert sorted(text_f.splitlines()) == sorted(text_b.splitlines())

    # Positive control: the map IS read -- move one evaluated id's probability
    # and the interval moves.
    matched_id = cc.match_negatives(
        df[df.label == 1][cols].to_numpy(),
        df[df.label == 0]["id"].tolist(),
        df[df.label == 0][cols].to_numpy(),
    ).matched_ids[0]
    moved = {**prob, matched_id: 1.0}
    assert cc.evaluate_confound(df, moved, cols, 0.75, name="joint", **kw).ci != base.ci


# --- Bugs: strict xfails ------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason=(
        "dinucleotide_shuffle/knockout_span accept a NaN seed; random.Random "
        "seeds it by hash(nan), which is identity-based, so each call shuffles differently"
    ),
)
def test_a_nan_seed_is_refused_or_reproducible():
    # Every base but the last (T) is always followed by T, so the first
    # attempt's last-edge tree is always connected and the shuffle never
    # retries (pinned below). It must not: a retry reseeds from `nan + 7919*k`,
    # a temporary whose address -- so whose hash -- is usually reused, so every
    # NaN seed whose first attempt failed collapsed onto one result. With SEQ,
    # which fails its first attempt on ~3 seeds in 4, all 20 NaNs collapsed
    # about one run in 400 and this strict xfail XPASSed on CI (Python 3.14).
    seq = "GCTTTATGTATTTTTCTATTATTTTTATTGTCTT"
    attempts = {cc.dinucleotide_shuffle(seq, s).attempts for s in range(200)}
    assert attempts == {1}
    # Positive control: a finite float seed is reproducible, and shuffles
    # exactly as the equal int (random.Random seeds both by the value 7).
    assert cc.dinucleotide_shuffle(seq, 7.0) == cc.dinucleotide_shuffle(seq, 7)
    assert cc.dinucleotide_shuffle(seq, 7.0) == cc.ShuffleResult(
        "GTTATTATATTTTTCTTCTTGCTGTTATTATTTT", True, 1
    )
    # The same input, NaN, held in distinct float objects as a caller reading a
    # column with missing values would: either a refusal, or one answer.
    nans = [float("nan") for _ in range(20)]
    try:
        results = {cc.dinucleotide_shuffle(seq, s) for s in nans}
    except (TypeError, ValueError):
        return
    assert len(results) == 1, f"one NaN seed gave {len(results)} different shuffles"


@pytest.mark.xfail(
    sys.version_info < (3, 11),
    strict=True,
    reason=(
        "on Python 3.10 dinucleotide_shuffle accepts a hashable non-number seed "
        "(tuple, frozenset), which random.Random seeds by hash(): output follows PYTHONHASHSEED"
    ),
)
def test_a_tuple_seed_is_refused_or_reproducible_across_hash_seeds():
    # Positive control, in the same children: a str seed is reproducible.
    strs = set(_probe("shuffle_str_seed").values())
    assert len(strs) == 1 and next(iter(strs)).startswith("ShuffleResult(")
    # Python 3.11+ refuses the tuple in random.Random; 3.10 takes it.
    outcomes = _probe("shuffle_tuple_seed")
    assert len(set(outcomes.values())) == 1, outcomes


@pytest.mark.xfail(
    strict=True,
    reason=(
        "balance_report(columns=<set>) pins names in hash order onto columns read by "
        "position, so which confound gets which SMD follows PYTHONHASHSEED"
    ),
)
def test_balance_report_column_names_are_refused_or_reproducible_across_hash_seeds():
    # Positive control: with a list, every child labels every column with its
    # own SMD, the one computed on that column alone.
    _, _, pos, neg = _probe_inputs()
    expected = [
        (name, cc.standardized_mean_differences(pos[:, [j]], neg[:, [j]])[0])
        for j, name in enumerate(NAMES)
    ]
    assert set(_probe("balance_columns_list").values()) == {repr(expected)}
    as_set = _probe("balance_columns_set")
    assert len(set(as_set.values())) == 1, as_set


@pytest.mark.xfail(
    strict=True,
    reason=(
        "evaluate_confound(columns=<set>) materialises the set in hash order, so "
        "the ConfoundResult (its balance report) differs between processes"
    ),
)
def test_evaluate_confound_column_set_is_refused_or_reproducible_across_hash_seeds():
    # Positive control: the same columns as a list reproduce in every child,
    # and match this process.
    assert set(_probe("evaluate_columns_list").values()) == {repr(_evaluate(NAMES))}
    as_set = _probe("evaluate_columns_set")
    assert len(set(as_set.values())) == 1, as_set


@pytest.mark.xfail(
    strict=True,
    reason=(
        "match_negatives(neg_ids=<set>) pairs ids with neg_vecs rows in hash order, "
        "so matched_ids name different negatives in each process"
    ),
)
def test_match_negatives_id_set_is_refused_or_reproducible_across_hash_seeds():
    # Positive control: the same ids as a list reproduce in every child, and
    # match this process.
    assert set(_probe("match_ids_list").values()) == {repr(_matched_ids(POOL_IDS))}
    as_set = _probe("match_ids_set")
    assert len(set(as_set.values())) == 1, as_set

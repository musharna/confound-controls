"""Concurrency and re-entrancy audit: threads, processes, shared inputs, retries.

The library keeps no module-level state, cache or file: every PRNG is built
from the `seed` argument inside the call. These tests hold it to that from the
outside, where a regression would show -- the same call made from eight
threads, from spawned processes with a different hash seed, on read-only
memory-mapped inputs, re-entrantly from inside a caller's Mapping, and again
after an interrupted run -- and compare every result exactly with the serial,
in-process one.

Each test carries its own positive control: the results it compares differ
between seeds (so a crossed wire between threads would be seen), the
read-only input really is read-only, the re-entrant Mapping really re-entered,
the interrupt really propagated, the caller's PRNG really advances on a
successful call.

Bugs found are kept as strict xfails. Each raises `Reproduced` at the point
the bug shows, and the xfail accepts only that exception, so a positive
control that breaks is reported as a failure and not as the expected bug.
"""

from __future__ import annotations

import copy
import importlib.util
import multiprocessing
import os
import random
import signal
import sys
import threading
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

ROOT = Path(__file__).resolve().parent.parent


class Reproduced(AssertionError):
    """The audited bug showed. Raised only at the assertion that states it."""


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise Reproduced(message)


# --------------------------------------------------------------------- inputs


def _scores(seed: int, n: int = 80):
    """Labels, a real score and an ablated/base score, all fixed by `seed`."""
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2, dtype=int), np.zeros(n - n // 2, dtype=int)]
    p_real = y * 1.0 + rng.normal(0.0, 1.0, n)
    p_other = y * 0.3 + rng.normal(0.0, 1.0, n)
    return y, p_real, p_other


def _frame(seed: int, n_pos: int = 30, n_neg: int = 120):
    """A frame with two continuous confounds and a score that carries the label."""
    rng = np.random.default_rng(seed)
    n = n_pos + n_neg
    label = np.r_[np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)]
    df = pd.DataFrame(
        {
            "id": [f"g{seed}_{i}" for i in range(n)],
            "label": label,
            "gc": rng.normal(0.0, 1.0, n) + 0.4 * label,
            "length": rng.normal(5.0, 2.0, n),
        }
    )
    score = label + rng.normal(0.0, 0.8, n)
    return df, dict(zip(df["id"], score))


def _incremental_inputs(seed: int):
    rng = np.random.default_rng(seed)
    n = 60
    y = np.r_[np.ones(n // 2, dtype=int), np.zeros(n - n // 2, dtype=int)]
    conf = rng.normal(0.0, 1.0, (2 * n, 2))
    feat = np.r_[y, y] * 0.8 + rng.normal(0.0, 1.0, 2 * n)
    return (conf[:n], conf[n:], feat[:n], feat[n:], y, y), {"seed": seed, "n": 150}


SEQ = "CACGAAGACGAGAAACCAAAGCAGAAGGGAGGCAAAGACCT"  # last base occurs once: retries happen


def _jobs():
    """(label, fn, args, kwargs) for every public entry point that computes, two variants each.

    Variants differ in seed (or, for the matchers, in data), and the test that
    uses them checks the two variants' results differ, so a result delivered
    to the wrong caller would not compare equal by accident.
    """
    jobs = []
    for seed in (1, 2):
        y, p_real, p_other = _scores(seed)
        df, probs = _frame(seed)
        pos = df[df.label == 1]
        neg = df[df.label == 0]
        groups = np.repeat(np.arange(8), 10)
        jobs += [
            ("bootstrap_auroc", cc.bootstrap_auroc, (y, p_real), {"n": 150, "seed": seed}),
            (
                "ablation_control",
                cc.ablation_control,
                (y, p_real, p_other),
                {"n": 150, "seed": seed},
            ),
            (
                "paired_delta_auroc",
                cc.paired_delta_auroc,
                (y, p_other, p_real),
                {"n": 150, "seed": seed},
            ),
            (
                "grouped_delta_ci",
                cc.grouped_delta_ci,
                (p_real, p_other, groups),
                {"n": 150, "seed": seed},
            ),
            (
                "match_negatives:nearest",
                cc.match_negatives,
                (pos[["gc", "length"]].to_numpy(), neg["id"].tolist(), neg[["gc", "length"]]),
                {},
            ),
            (
                "match_negatives:propensity",
                cc.match_negatives,
                (pos[["gc", "length"]].to_numpy(), neg["id"].tolist(), neg[["gc", "length"]]),
                {"method": "propensity", "caliper": 0.2},
            ),
            (
                "evaluate_confound",
                cc.evaluate_confound,
                (df, probs, ["gc", "length"], 0.8),
                {"bootstrap_n": 150, "seed": seed, "max_smd": None},
            ),
            (
                "run_battery",
                cc.run_battery,
                (df, probs, {"gc": ["gc"], "both": ["gc", "length"]}, 0.8),
                {"bootstrap_n": 150, "seed": seed, "max_smd": None},
            ),
            ("incremental_validity", cc.incremental_validity, *_incremental_inputs(seed)),
            ("dinucleotide_shuffle", cc.dinucleotide_shuffle, (SEQ, seed), {}),
            ("knockout_span", cc.knockout_span, (SEQ, 5, 30, seed), {}),
        ]
    return jobs


def _call(job):
    _, fn, args, kwargs = job
    return fn(*args, **kwargs)


def _assert_variants_differ(jobs, results):
    """Positive control: for every entry point, its two variants give different results."""
    by_label: dict[str, list] = {}
    for job, result in zip(jobs, results):
        by_label.setdefault(job[0], []).append(result)
    assert len(by_label) == 11
    for label, (first, second) in by_label.items():
        assert first != second, f"{label}: both variants gave {first!r}"


# ---------------------------------------------------------------- threads


def test_eight_threads_reproduce_the_serial_results_exactly():
    jobs = _jobs()
    serial = [_call(j) for j in jobs]
    _assert_variants_differ(jobs, serial)

    # Every job three times, interleaved, on eight threads: a shared PRNG or
    # cache would hand one caller another's draws, or another's result.
    order = [i for _ in range(3) for i in range(len(jobs))]
    random.Random(0).shuffle(order)
    barrier = threading.Barrier(8)

    def run(i):
        try:
            barrier.wait(timeout=0.5)  # start the first eight together
        except threading.BrokenBarrierError:
            pass
        return i, _call(jobs[i])

    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = list(pool.map(run, order))

    assert len(concurrent) == 3 * len(jobs)
    for i, result in concurrent:
        assert result == serial[i], jobs[i][0]


def test_a_caller_shared_generator_across_threads_hands_out_each_draw_once():
    # sample_control_span consumes the caller's PRNG; shared between threads,
    # the draws interleave (that is the caller's choice) but none may be lost
    # or repeated: the set of placements equals the serial one exactly.
    def placements(rng, k):
        return [cc.sample_control_span(1000, 1, [], rng).start for _ in range(k)]

    serial = sorted(placements(np.random.default_rng(5), 400))
    assert serial != sorted(placements(np.random.default_rng(6), 400))  # seed matters

    shared = np.random.default_rng(5)
    with ThreadPoolExecutor(max_workers=8) as pool:
        chunks = list(pool.map(lambda _: placements(shared, 50), range(8)))
    assert sorted(s for chunk in chunks for s in chunk) == serial


# -------------------------------------------------------------- processes


def test_spawned_processes_with_another_hash_seed_reproduce_in_process_results(monkeypatch):
    jobs = _jobs()
    local = [_call(j) for j in jobs]
    _assert_variants_differ(jobs, local)

    # A fixed hash seed for the children that differs from this process's, so
    # any result that depended on set or str-hash order would differ.
    child_seed = "4242" if os.environ.get("PYTHONHASHSEED") != "4242" else "4243"
    monkeypatch.setenv("PYTHONHASHSEED", child_seed)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        child_hash = pool.submit(hash, "ACGT-probe").result()
        remote = list(pool.map(_call, jobs))

    assert child_hash != hash("ACGT-probe")  # the children really hash differently
    for job, here, there in zip(jobs, local, remote):
        assert there == here, job[0]


# ---------------------------------------------------- shared, read-only inputs


def _snapshot(obj):
    return copy.deepcopy(obj)


def _same(a, b) -> bool:
    if isinstance(a, pd.DataFrame):
        return a.equals(b) and list(a.columns) == list(b.columns) and a.index.equals(b.index)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def test_no_entry_point_writes_to_the_inputs_it_shares_with_other_callers():
    jobs = _jobs()
    before = [_snapshot((args, kwargs)) for _, _, args, kwargs in jobs]
    for job in jobs:
        _call(job)
    for job, snap in zip(jobs, before):
        assert _same((job[2], job[3]), snap), job[0]

    # Positive control: the same comparison sees a one-cell write.
    args = jobs[0][2]
    snap = _snapshot(args)
    args[1][0] += 1.0
    assert not _same(args, snap)


def test_read_only_memory_mapped_inputs_give_the_same_results(tmp_path):
    # np.load(mmap_mode="r") is how worker processes share one copy of a large
    # array. An entry point that wrote into its input, even scratch, would
    # raise here; one that copied it would still agree exactly.
    y, p_real, p_other = _scores(3)
    groups = np.repeat(np.arange(8), 10)
    df, _ = _frame(3)
    pos = df[df.label == 1][["gc", "length"]].to_numpy()
    neg = df[df.label == 0][["gc", "length"]].to_numpy()
    neg_ids = df[df.label == 0]["id"].tolist()
    arrays = {"y": y, "p_real": p_real, "p_other": p_other, "g": groups, "pos": pos, "neg": neg}
    ro = {}
    for name, arr in arrays.items():
        np.save(tmp_path / f"{name}.npy", arr)
        ro[name] = np.load(tmp_path / f"{name}.npy", mmap_mode="r")

    with pytest.raises(ValueError, match="read-only"):
        ro["p_real"][0] = 0.0  # positive control: the mapping really is read-only
    assert np.array_equal(ro["p_real"], p_real)

    def run(a):
        return [
            cc.bootstrap_auroc(a["y"], a["p_real"], n=150, seed=3),
            cc.ablation_control(a["y"], a["p_real"], a["p_other"], n=150, seed=3),
            cc.paired_delta_auroc(a["y"], a["p_other"], a["p_real"], n=150, seed=3),
            cc.grouped_delta_ci(a["p_real"], a["p_other"], a["g"], n=150, seed=3),
            cc.match_negatives(a["pos"], neg_ids, a["neg"]),
            cc.match_negatives(a["pos"], neg_ids, a["neg"], method="propensity", caliper=0.2),
            cc.propensity_logit(a["pos"], a["neg"])[0].tolist(),
            cc.standardized_mean_differences(a["pos"], a["neg"]),
            cc.balance_report(a["pos"], a["neg"], a["pos"][:10], a["neg"][:10]),
            cc.incremental_validity(
                a["neg"][:60],
                a["neg"][60:],
                a["p_real"][:60],
                a["p_real"][20:80],
                a["y"][:60],
                a["y"][20:80],
                n=150,
            ),
        ]

    writable = run({k: np.array(v) for k, v in ro.items()})
    assert run(ro) == writable
    # And the shared file is unchanged on disk afterwards.
    for name, arr in arrays.items():
        assert np.array_equal(np.load(tmp_path / f"{name}.npy"), arr), name


# ------------------------------------------------------------ re-entrancy


class _ReentrantScores(Mapping):
    """A caller's lazy score table that calls back into the library on every lookup."""

    def __init__(self, base, inner):
        self._base = base
        self._inner = inner
        self.inner_results = []

    def __getitem__(self, key):
        self.inner_results.append(self._inner())
        return self._base[key]

    def __iter__(self):
        return iter(self._base)

    def __len__(self):
        return len(self._base)

    def __contains__(self, key):
        return key in self._base


def test_a_reentrant_call_from_inside_the_score_mapping_changes_nothing():
    df, probs = _frame(4)
    other_df, other_probs = _frame(9, n_pos=10, n_neg=40)
    plain = cc.evaluate_confound(df, probs, ["gc"], 0.8, bootstrap_n=150, seed=4, max_smd=None)

    def inner():
        # The same entry point, re-entered mid-call on other data and seed.
        return cc.evaluate_confound(
            other_df, other_probs, ["length"], 0.8, bootstrap_n=30, seed=9, max_smd=None
        )

    standalone_inner = inner()
    scores = _ReentrantScores(probs, inner)
    reentrant = cc.evaluate_confound(df, scores, ["gc"], 0.8, bootstrap_n=150, seed=4, max_smd=None)

    assert reentrant == plain
    # Positive control: it re-entered once per scored id, and each inner call
    # got the answer it gets alone.
    assert len(scores.inner_results) == plain.n_positives + plain.n_matched_negatives
    assert all(r == standalone_inner for r in scores.inner_results)
    assert standalone_inner != plain


# ------------------------------------------------- interrupted runs, retries


class _InterruptAfter(Mapping):
    """Raises KeyboardInterrupt on the k-th lookup, as Ctrl-C would mid-run."""

    def __init__(self, base, k):
        self._base, self._k, self.lookups = base, k, 0

    def __getitem__(self, key):
        self.lookups += 1
        if self.lookups == self._k:
            raise KeyboardInterrupt
        return self._base[key]

    def __iter__(self):
        return iter(self._base)

    def __len__(self):
        return len(self._base)

    def __contains__(self, key):
        return key in self._base


def test_a_battery_interrupted_midway_then_rerun_matches_an_uninterrupted_run():
    df, probs = _frame(5)
    spec = {"gc": ["gc"], "length": ["length"], "both": ["gc", "length"]}
    kwargs = {"bootstrap_n": 150, "seed": 5, "max_smd": None}
    clean = cc.run_battery(df, probs, spec, 0.8, **kwargs)
    assert list(clean) == ["gc", "length", "both"]
    per_confound = clean["gc"].n_positives + clean["gc"].n_matched_negatives

    interrupted = _InterruptAfter(probs, per_confound + 7)  # inside the 2nd confound
    with pytest.raises(KeyboardInterrupt):
        cc.run_battery(df, interrupted, spec, 0.8, **kwargs)
    assert interrupted.lookups == per_confound + 7  # it got that far, and no further

    assert cc.run_battery(df, probs, spec, 0.8, **kwargs) == clean


@pytest.mark.parametrize(
    "make_rng, read_state",
    [
        (lambda: np.random.default_rng(11), lambda r: repr(r.bit_generator.state)),
        (lambda: np.random.RandomState(11), lambda r: repr(r.get_state(legacy=False))),
        (lambda: random.Random(11), lambda r: r.getstate()),
    ],
    ids=["Generator", "RandomState", "random.Random"],
)
def test_a_refused_control_span_leaves_the_callers_prng_where_it_was(make_rng, read_state):
    rng = make_rng()
    start = read_state(rng)
    refusals = [
        ((10, 11, []), {}, ValueError, "longer than the sequence"),
        ((10, 0, []), {}, ValueError, "must be positive"),
        ((10.0, 2, []), {}, TypeError, "length must be an integer"),
        ((10, 2, []), {"attempts": 2.0}, TypeError, "attempts must be an integer"),
    ]
    for args, kwargs, exc, match in refusals:
        with pytest.raises(exc, match=match):
            cc.sample_control_span(*args, rng, **kwargs)
        assert read_state(rng) == start, match

    # A retry with corrected arguments is the run a fresh PRNG gives ...
    retried = cc.sample_control_span(100, 10, [(40, 60)], rng)
    assert retried == cc.sample_control_span(100, 10, [(40, 60)], make_rng())
    assert retried.disjoint is True
    # ... and the positive control: a successful call does advance the PRNG.
    assert read_state(rng) != start


@pytest.mark.xfail(
    strict=True,
    raises=Reproduced,
    reason="sample_control_span unpacks `spans` only after drawing, so a refused call "
    "advances the caller's PRNG and a corrected retry is not the clean run",
)
def test_a_malformed_span_is_refused_before_the_callers_prng_is_drawn_from():
    rng = np.random.default_rng(11)
    start = repr(rng.bit_generator.state)
    with pytest.raises(ValueError, match="unpack"):
        cc.sample_control_span(100, 10, [(40, 60, "motif")], rng)

    # Positive control: the corrected call itself works and is deterministic.
    fresh = cc.sample_control_span(100, 10, [(40, 60)], np.random.default_rng(11))
    assert fresh == cc.sample_control_span(100, 10, [(40, 60)], np.random.default_rng(11))
    assert fresh.disjoint is True

    _expect(
        repr(rng.bit_generator.state) == start,
        "the refused call drew from the caller's PRNG before reading `spans`",
    )


@pytest.mark.xfail(
    strict=True,
    raises=Reproduced,
    reason="dinucleotide_shuffle reseeds a retry with seed + 7919*k, the first seed of "
    "another call, so seeds s and s+7919 return the same shuffle (BENCHMARK.md:123)",
)
def test_a_retried_shuffle_does_not_replay_another_seeds_shuffle():
    counts = cc.dinucleotide_counts(SEQ)
    results = {s: cc.dinucleotide_shuffle(SEQ, s) for s in range(200)}
    retried = [s for s, r in results.items() if r.attempts >= 2 and r.changed]

    # Positive controls: retries really happen on this input, every shuffle
    # keeps the dinucleotide counts, and seeds whose FIRST attempt succeeded
    # (no reseed involved) do not collide with seed + 7919.
    assert len(retried) >= 20
    for r in results.values():
        assert cc.dinucleotide_counts(r.sequence) == counts
    first_try = [s for s, r in results.items() if r.attempts == 1]
    assert first_try
    assert not any(
        results[s].sequence == cc.dinucleotide_shuffle(SEQ, s + 7919).sequence for s in first_try
    )

    replays = sum(
        results[s].sequence == cc.dinucleotide_shuffle(SEQ, s + 7919).sequence for s in retried
    )
    _expect(
        2 * replays < len(retried),
        f"{replays} of {len(retried)} retried seeds s returned exactly the shuffle of s + 7919",
    )


# --------------------------------------- bench/run.py: forked-child timeouts


@pytest.fixture(scope="module")
def bench_run():
    if "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("bench/run.py's with_timeout uses the fork start method")
    # The nearest ancestor holding bench/run.py: mutmut runs this suite from a
    # mutants/ copy inside the checkout, which has tests/ but not bench/.
    found = [d / "bench" / "run.py" for d in ROOT.parents if (d / "bench" / "run.py").is_file()]
    path = ROOT / "bench" / "run.py" if (ROOT / "bench" / "run.py").is_file() else found[0]
    spec = importlib.util.spec_from_file_location("bench_run_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hang():
    threading.Event().wait()


def _divide_by_zero():
    return 1 / 0


def test_with_timeout_reports_a_return_an_exception_and_a_hang(bench_run):
    secs, err = bench_run.with_timeout(lambda: 7, 60)
    assert err is None and secs >= 0.0
    assert bench_run.with_timeout(_divide_by_zero, 60)[1] == "ZeroDivisionError: division by zero"
    # Blocks forever, so the budget decides; no host is slow enough to matter.
    assert bench_run.with_timeout(_hang, 1) == (None, "timeout: killed after 1 s")


def _killed():
    os.kill(os.getpid(), signal.SIGKILL)  # what the kernel's OOM killer does


def _exits():
    sys.exit(3)  # SystemExit is not an Exception, so attempt() lets it through


@pytest.mark.xfail(
    strict=True,
    raises=EOFError,
    reason="bench/run.py with_timeout: a child that dies without sending (OOM-kill, "
    "sys.exit) makes poll() see EOF and recv() raise EOFError, aborting the bench run",
)
@pytest.mark.parametrize("crash", [_killed, _exits], ids=["SIGKILL", "sys.exit"])
def test_with_timeout_reports_a_child_that_died_without_answering(bench_run, crash):
    # Positive control: the same harness reports a normal return.
    assert bench_run.with_timeout(lambda: 7, 60)[1] is None

    secs, err = bench_run.with_timeout(crash, 60)
    assert secs is None
    assert isinstance(err, str) and err

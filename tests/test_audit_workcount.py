"""Work-count guards on the hot paths: count the work, bound it, never time it.

Each test counts something a hot path does -- neighbour queries and the
neighbours they return, Newton solves, AUROC evaluations, model fits,
probability lookups, PRNG constructions, list elements shifted, label
comparisons -- on an input whose answer is known by construction, and pins the
count exactly or bounds it. A wall-clock budget cannot tell a slow host from a
regression; a count can, and it fails the same way on every machine.

The strict xfails are performance defects this audit found and did not fix
(the change is test-only). Each asserts the bound a fix has to meet, after a
positive control showing that the same bound already holds where the code is
efficient and that the slow path still returns the right answer. When a fix
lands, the xfail turns into an unexpected pass and strict=True fails the run,
so the marker cannot outlive the defect.
"""

import functools
import math
import random
import string
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from confound_controls import (
    ShuffleResult,
    ablation,
    ablation_control,
    battery,
    bootstrap_auroc,
    dinucleotide_counts,
    dinucleotide_shuffle,
    evaluate_confound,
    grouped_delta_ci,
    incremental,
    incremental_validity,
    knockout_span,
    match_negatives,
    matching,
    metrics,
    paired_delta_auroc,
    propensity_logit,
    run_battery,
    sequence,
)

# --------------------------------------------------------------------------
# Instruments
# --------------------------------------------------------------------------


@pytest.fixture
def tree_work(monkeypatch):
    """Every KD-tree match_negatives builds, and the `k` of every query it makes."""
    work = types.SimpleNamespace(trees=0, ks=[])

    class CountingTree(cKDTree):
        def __init__(self, *args, **kwargs):
            work.trees += 1
            super().__init__(*args, **kwargs)

        def query(self, x, k=1, **kwargs):
            work.ks.append(k)
            return super().query(x, k=k, **kwargs)

    monkeypatch.setattr(matching, "cKDTree", CountingTree)
    return work


def _counting(fn, calls):
    """`fn`, appending to `calls` on every call."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        calls.append(args)
        return fn(*args, **kwargs)

    return wrapper


@pytest.fixture
def auroc_calls(monkeypatch):
    """Every roc_auc_score evaluation, in every module that imports it."""
    calls = []
    counted = _counting(roc_auc_score, calls)
    for module in (metrics, incremental, ablation):
        monkeypatch.setattr(module, "roc_auc_score", counted)
    return calls


@pytest.fixture
def solves(monkeypatch):
    """Every Newton step propensity_logit attempts, counted before it can raise."""
    calls = []
    monkeypatch.setattr(np.linalg, "solve", _counting(np.linalg.solve, calls))
    return calls


class _CountingMapping(dict):
    """A prob_map that counts membership tests and lookups, and records the keys."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.contains = []
        self.getitem = []

    def __contains__(self, key):
        self.contains.append(key)
        return super().__contains__(key)

    def __getitem__(self, key):
        self.getitem.append(key)
        return super().__getitem__(key)


class _ShiftCountingList(list):
    """A list that counts the elements its pops, removes and inserts move.

    `pop(i)` shifts the `len - 1 - i` elements after `i` down by one, so
    `pop(0)` on a list of L moves L - 1 of them and `pop()` moves none;
    `remove` and `insert` are charged the whole length, an upper bound.
    """

    shifted = 0

    def pop(self, i=-1):
        type(self).shifted += len(self) - 1 - (i % len(self) if self else 0)
        return super().pop(i)

    def remove(self, value):
        type(self).shifted += len(self)
        return super().remove(value)

    def insert(self, i, value):
        type(self).shifted += len(self)
        return super().insert(i, value)


@functools.total_ordering
class _Label:
    """A group label that counts every comparison and hash made on it."""

    __slots__ = ("value",)
    counts: ClassVar[dict] = {"eq": 0, "ne": 0, "lt": 0, "hash": 0}

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        _Label.counts["eq"] += 1
        return self.value == other.value

    def __ne__(self, other):
        _Label.counts["ne"] += 1
        return self.value != other.value

    def __lt__(self, other):
        _Label.counts["lt"] += 1
        return self.value < other.value

    def __hash__(self):
        _Label.counts["hash"] += 1
        return hash(self.value)

    @classmethod
    def reset(cls):
        for k in cls.counts:
            cls.counts[k] = 0

    @classmethod
    def comparisons(cls):
        return cls.counts["eq"] + cls.counts["ne"] + cls.counts["lt"]


def _object_labels(values):
    out = np.empty(len(values), dtype=object)
    out[:] = [_Label(v) for v in values]
    return out


def _acgt(n, seed):
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(n))


# --------------------------------------------------------------------------
# match_negatives / propensity_logit
# --------------------------------------------------------------------------

# Positives at 0..9, each with a twin negative 0.1 above it and ten decoys far
# above every positive: each positive's nearest negative is its own twin, free
# when it is reached, so one k=1 query settles it. The confound enters the
# propensity model linearly, so the logit is a linear map of it and preserves
# which negative is nearest.
_TWIN_POS = np.arange(10.0).reshape(-1, 1)
_TWIN_NEG = np.r_[np.arange(10.0) + 0.1, np.arange(10.0) + 15.0].reshape(-1, 1)
_TWIN_IDS = [f"t{i}" for i in range(10)] + [f"d{i}" for i in range(10)]


@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_a_match_builds_one_tree_fits_one_model_and_asks_one_query_per_free_twin(
    monkeypatch, tree_work, method
):
    fits = []
    monkeypatch.setattr(matching, "propensity_logit", _counting(propensity_logit, fits))
    res = match_negatives(_TWIN_POS, _TWIN_IDS, _TWIN_NEG, method=method)
    # Positive control: the answer known by construction.
    assert res.matched_ids == [f"t{i}" for i in range(10)]
    assert res.complete and res.selective
    # The work: one tree, one propensity fit (none for "nearest"), and one
    # k=1 query per positive.
    assert tree_work.trees == 1
    assert len(fits) == (1 if method == "propensity" else 0)
    assert tree_work.ks == [1] * 10


def test_queries_per_positive_stay_logarithmic_in_the_pool_when_every_negative_ties(
    tree_work,
):
    # 512 positives and 1,024 negatives all at 0.0: every negative ties for
    # nearest, and positive j finds the first j taken. The doubling search asks
    # k = 1, 2, 4, ... and stops at the first k holding a free negative, so
    # positive j makes 1 + ceil(log2(j + 1)) queries and none makes more than
    # 1 + log2(1024) = 11. Summed: 512 + sum_{m=1..512} ceil(log2 m) = 4,609.
    n_pos, n_pool = 512, 1024
    res = match_negatives(np.zeros((n_pos, 1)), list(range(n_pool)), np.zeros((n_pool, 1)))
    assert res.complete and res.n_matched == n_pos
    assert len(set(res.matched_ids)) == n_pos and set(res.distances) == {0.0}
    # Each positive's search restarts at k=1, so the k=1 queries count the searches.
    assert tree_work.ks.count(1) == n_pos
    assert max(tree_work.ks) <= 512
    per_positive_cap = 1 + math.ceil(math.log2(n_pool))
    assert len(tree_work.ks) <= n_pos * per_positive_cap
    assert len(tree_work.ks) == 4609


@pytest.mark.xfail(
    strict=True,
    reason=(
        "match_negatives re-fetches every taken neighbour on each doubling, so tied "
        "or clustered confounds cost O(n_pos**2) neighbours, not O(n log n)"
    ),
)
@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_neighbours_fetched_stay_n_log_n_on_a_binary_confound(tree_work, method):
    # A binary confound (sex, batch, a 0/1 flag) is the common way to get ties:
    # half the positives and half the negatives sit at 0, half at 1. Positive j
    # in a tie class finds the j before it took the nearest negatives, and the
    # search re-fetches all of them each time k doubles, so the neighbours
    # fetched grow with the square of the class size (matching.py:323-333).
    # Measured: 3,000 positives against 9,000 negatives take 2.1 s on a binary
    # confound and 0.07 s on a continuous one; 10,000 against 30,000, 14.8 s
    # and 0.19 s. A fix (dropping taken negatives from the search, or matching
    # tied rows by count) fetches O(log pool) neighbours per positive.
    n_pos, n_pool = 512, 1024
    budget = 8 * n_pos * math.ceil(math.log2(n_pool))  # 40,960

    # Positive control: where the nearest negative is free the match fetches one
    # neighbour per positive, far inside the budget.
    match_negatives(_TWIN_POS, _TWIN_IDS, _TWIN_NEG, method=method)
    assert sum(tree_work.ks) == 10
    tree_work.ks.clear()

    pos = np.repeat([0.0, 1.0], n_pos // 2).reshape(-1, 1)
    neg = np.repeat([0.0, 1.0], n_pool // 2).reshape(-1, 1)
    res = match_negatives(pos, list(range(n_pool)), neg, method=method)
    # The slow path is still right: every positive gets a negative of its own value.
    assert res.complete and len(set(res.matched_ids)) == n_pos
    assert set(res.distances) == {0.0}
    assert all((i < n_pool // 2) == (p < n_pos // 2) for p, i in zip(range(n_pos), res.matched_ids))

    assert sum(tree_work.ks) <= budget, f"{sum(tree_work.ks)} neighbours fetched"


def _lalonde():
    df = pd.read_csv(Path(__file__).parent / "data" / "lalonde.csv")
    cols = ["age", "educ", "married", "nodegree", "re74", "re75"]
    return df[df.treat == 1][cols].to_numpy(), df[df.treat == 0][cols].to_numpy()


def test_newton_stops_at_convergence_not_at_the_iteration_cap(solves):
    # Newton's method converges quadratically: on lalonde the steps shrink
    # 0.79, 0.22, 0.077, 0.0058, 2.7e-5, 5.4e-10, 1.7e-16, and the 7th is the
    # first under the 1e-10 tolerance. On a one-confound toy, the 4th.
    pos, neg = _lalonde()
    pos_logit, neg_logit = propensity_logit(pos, neg)
    assert (pos_logit.shape, neg_logit.shape) == ((185,), (429,))
    assert np.isfinite(pos_logit).all() and np.isfinite(neg_logit).all()
    assert len(solves) == 7
    solves.clear()
    propensity_logit([[0.0], [1.0]], [[0.5], [2.0], [-1.0]])
    assert len(solves) == 4
    assert len(solves) < matching._NEWTON_MAX_ITER


def test_separation_and_collinearity_end_the_newton_loop_early(solves):
    # Positive control: overlapping classes converge, in four steps.
    propensity_logit([[0.0], [1.0]], [[0.5], [2.0], [-1.0]])
    assert len(solves) == 4
    # Perfect separation: the logit runs past +-30 on the 12th step, which ends
    # the loop -- 12 solves, not the 100 of the cap.
    solves.clear()
    with pytest.raises(ValueError, match=r"^the propensity model did not converge"):
        propensity_logit([[2.0], [3.0]], [[0.0], [1.0]])
    assert len(solves) == 12
    # A duplicated column makes the Hessian singular: the first solve raises
    # LinAlgError and nothing is retried.
    solves.clear()
    pos, neg = _lalonde()
    with pytest.raises(ValueError, match=r"^the propensity model did not converge"):
        propensity_logit(np.c_[pos[:, 0], pos[:, 0]], np.c_[neg[:, 0], neg[:, 0]])
    assert len(solves) == 1


# --------------------------------------------------------------------------
# Bootstrap loops: one AUROC per model per usable resample, and no more
# --------------------------------------------------------------------------

# 40 rows, 20 per class: a resample misses a class with probability
# 2 * 0.5**40 < 2e-12, so every resample of the 200 is used.
_Y = np.tile([0, 1], 20)
_P = np.linspace(0.05, 0.95, 40)
_P2 = _P[::-1].copy()


def _usable_resamples(y, n, seed):
    """How many of the n RandomState(seed) resamples hold both classes."""
    rng = np.random.RandomState(seed)
    idx = np.arange(len(y))
    return sum(len(np.unique(y[rng.choice(idx, len(idx), replace=True)])) == 2 for _ in range(n))


def test_bootstrap_auroc_scores_once_plus_once_per_usable_resample(auroc_calls):
    want = bootstrap_auroc(_Y, _P, n=200, seed=42)
    assert len(auroc_calls) == 201
    # The instrument changes nothing it counts.
    auroc_calls.clear()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(metrics, "roc_auc_score", roc_auc_score)
        assert bootstrap_auroc(_Y, _P, n=200, seed=42) == want
    assert auroc_calls == []

    # One positive in 12: resamples that miss it are skipped, not scored.
    y = np.r_[1, np.zeros(11, dtype=int)]
    p = np.linspace(0.0, 1.0, 12)[::-1]
    used = _usable_resamples(y, 100, 0)
    assert 50 <= used < 100
    auroc_calls.clear()
    bootstrap_auroc(y, p, n=100, seed=0)
    assert len(auroc_calls) == 1 + used

    # Refusals cost nothing: no AUROC is computed before a single class or a
    # zero resample count is refused.
    auroc_calls.clear()
    with pytest.raises(ValueError, match="AUROC needs both classes present in y"):
        bootstrap_auroc(np.zeros(10), _P[:10], n=200)
    with pytest.raises(ValueError, match="n must be at least 1 resample, got 0"):
        bootstrap_auroc(_Y, _P, n=0)
    assert auroc_calls == []


@pytest.mark.parametrize("fn", [paired_delta_auroc, ablation_control], ids=["paired", "ablation"])
def test_paired_bootstraps_score_two_models_per_usable_resample(auroc_calls, fn):
    res = fn(_Y, _P, _P2, n=150, seed=3)
    # Positive control: every resample used, the deltas real.
    assert res.n_resamples_used == 150
    assert len(auroc_calls) == 2 + 2 * 150
    # With skipped resamples the count follows the resamples actually used.
    y = np.r_[1, np.zeros(11, dtype=int)]
    p = np.linspace(0.0, 1.0, 12)
    used = _usable_resamples(y, 100, 0)
    auroc_calls.clear()
    res = fn(y, p, p[::-1].copy(), n=100, seed=0)
    assert res.n_resamples_used == used
    assert len(auroc_calls) == 2 + 2 * used
    # A refusal costs nothing.
    auroc_calls.clear()
    with pytest.raises(ValueError, match="AUROC needs both classes present in y"):
        fn(np.ones(12), p, p, n=100)
    assert auroc_calls == []


def test_incremental_validity_fits_two_models_and_bootstraps_once(monkeypatch, auroc_calls):
    fits = {"scaler": 0, "model": 0, "predict": 0}

    class CountingScaler(StandardScaler):
        def fit(self, *a, **k):
            fits["scaler"] += 1
            return super().fit(*a, **k)

    class CountingModel(LogisticRegression):
        def fit(self, *a, **k):
            fits["model"] += 1
            return super().fit(*a, **k)

        def predict_proba(self, *a, **k):
            fits["predict"] += 1
            return super().predict_proba(*a, **k)

    rng = np.random.default_rng(0)
    xc_tr, xc_te = rng.normal(size=(80, 2)), rng.normal(size=(60, 2))
    f_tr, f_te = rng.normal(size=80), rng.normal(size=60)
    y_tr = (f_tr + 0.3 * rng.normal(size=80) > 0).astype(int)
    y_te = (f_te + 0.3 * rng.normal(size=60) > 0).astype(int)
    want = incremental_validity(xc_tr, xc_te, f_tr, f_te, y_tr, y_te, n=100, seed=1)
    auroc_calls.clear()

    monkeypatch.setattr(incremental, "StandardScaler", CountingScaler)
    monkeypatch.setattr(incremental, "LogisticRegression", CountingModel)
    got = incremental_validity(xc_tr, xc_te, f_tr, f_te, y_tr, y_te, n=100, seed=1)
    # Positive control: the instruments change nothing, and the feature adds signal.
    assert got == want and got.verdict == "adds-signal"
    # Confound-only and confound+feature: two scalers, two fits, two predictions.
    assert fits == {"scaler": 2, "model": 2, "predict": 2}
    assert len(auroc_calls) == 2 + 2 * got.n_resamples_used
    assert got.n_resamples_used == 100


# --------------------------------------------------------------------------
# evaluate_confound / run_battery
# --------------------------------------------------------------------------

_N_PAIRS = 20


def _twin_frame():
    """20 positives at gc = 0..19, each with a negative twin at gc + 0.01, and 40
    decoy negatives at gc >= 1000: the match is the twins, by construction, and
    the decoys -- two thirds of the pool -- are never evaluated."""
    rng = np.random.default_rng(5)
    rows = [(f"p{k:02d}", 1, float(k), 0.45 + 0.45 * rng.random()) for k in range(_N_PAIRS)]
    rows += [(f"t{k:02d}", 0, k + 0.01, 0.1 + 0.6 * rng.random()) for k in range(_N_PAIRS)]
    rows += [(f"d{k:02d}", 0, 1000.0 + k, 0.99) for k in range(2 * _N_PAIRS)]
    df = pd.DataFrame(rows, columns=["id", "label", "gc", "prob"])
    df["gc2"] = df["gc"] * 2.0
    return df


def test_evaluate_confound_looks_up_each_evaluated_probability_once(monkeypatch, auroc_calls):
    df = _twin_frame()
    probs = _CountingMapping(zip(df["id"], df["prob"]))
    match_calls, boot_calls = [], []
    monkeypatch.setattr(battery, "match_negatives", _counting(match_negatives, match_calls))
    monkeypatch.setattr(battery, "bootstrap_auroc", _counting(bootstrap_auroc, boot_calls))

    res = evaluate_confound(df, probs, ["gc"], 0.8, bootstrap_n=100)
    # Positive control: the twins are the match.
    assert (res.n_positives, res.n_matched_negatives) == (_N_PAIRS, _N_PAIRS)
    assert res.match_complete and res.match_selective
    evaluated = {f"p{k:02d}" for k in range(_N_PAIRS)} | {f"t{k:02d}" for k in range(_N_PAIRS)}
    # One membership test and one lookup per evaluated row; the 40 decoys in
    # the pool are never touched.
    assert len(probs.contains) == len(probs.getitem) == 2 * _N_PAIRS
    assert set(probs.contains) == set(probs.getitem) == evaluated
    # One match, one bootstrap of n resamples, n + 1 AUROCs.
    assert len(match_calls) == len(boot_calls) == 1
    assert len(auroc_calls) == 1 + 100

    # A missing probability is refused after the membership pass, before any
    # probability is read.
    probs = _CountingMapping(zip(df["id"], df["prob"]))
    del probs["t07"]
    with pytest.raises(ValueError, match=r"^confound: 1 evaluated ids have no probability"):
        evaluate_confound(df, probs, ["gc"], 0.8, bootstrap_n=100)
    assert len(probs.contains) == 2 * _N_PAIRS
    assert probs.getitem == []


def test_run_battery_matches_and_bootstraps_once_per_declared_confound(monkeypatch, auroc_calls):
    df = _twin_frame()
    probs = _CountingMapping(zip(df["id"], df["prob"]))
    match_calls, boot_calls = [], []
    monkeypatch.setattr(battery, "match_negatives", _counting(match_negatives, match_calls))
    monkeypatch.setattr(battery, "bootstrap_auroc", _counting(bootstrap_auroc, boot_calls))
    spec = {"gc": ["gc"], "gc2": ["gc2"], "joint": ["gc", "gc2"]}

    results = run_battery(df, probs, spec, 0.8, bootstrap_n=50)
    # Positive control: every confound matched the twins.
    assert list(results) == ["gc", "gc2", "joint"]
    assert all(r.n_positives == r.n_matched_negatives == _N_PAIRS for r in results.values())
    assert len(match_calls) == len(boot_calls) == 3
    assert len(auroc_calls) == 3 * (1 + 50)
    assert len(probs.getitem) == 3 * 2 * _N_PAIRS


# --------------------------------------------------------------------------
# Sequence controls
# --------------------------------------------------------------------------


def test_a_knockout_shuffles_the_span_and_never_reads_the_flanks(monkeypatch):
    seq = _acgt(100_000, seed=11)
    start, end = 50_000, 50_040
    counted = []
    original = sequence.dinucleotide_counts
    monkeypatch.setattr(
        sequence, "dinucleotide_counts", lambda s: counted.append(len(s)) or original(s)
    )
    res = knockout_span(seq, start, end, seed=0)
    # Positive control: the span changed, its counts held, the flanks are the
    # same bytes.
    assert res.changed and res.attempts == 3
    assert res.sequence[:start] == seq[:start] and res.sequence[end:] == seq[end:]
    assert original(res.sequence[start:end]) == original(seq[start:end])
    # The work: two attempts rejected by the connectivity check before any walk,
    # then one count check on the 40-base walk and one on the 40-base input.
    # Nothing proportional to the 100,000-base sequence.
    assert counted == [40, 40]


def test_a_shuffle_constructs_one_prng_plus_one_per_failed_attempt(monkeypatch):
    built = []

    class CountingRandom(random.Random):
        def __init__(self, seed=None):
            built.append(seed)
            super().__init__(seed)

    monkeypatch.setattr(sequence, "random", types.SimpleNamespace(Random=CountingRandom))
    # Below 3 bases nothing is attempted and no PRNG is built.
    assert dinucleotide_shuffle("AC", seed=0) == ShuffleResult("AC", False, 0)
    assert built == []
    # The pinned shuffles of tests/test_sequence.py: seed 0 is accepted on the
    # first draw (one PRNG), seed 1 on the third (the first, and two reseeds).
    seq = "ACGTACGTTGCAACGTTTGCAGGCATACG"
    assert dinucleotide_shuffle(seq, seed=0).attempts == 1
    assert built == [0]
    built.clear()
    assert dinucleotide_shuffle(seq, seed=1).attempts == 3
    assert built == [1, 1 + 7919, 1 + 2 * 7919]
    # "ACG"*40 + "T" with seed 1 fails all 50 attempts (tests/test_sequence.py):
    # the first PRNG, and a reseed after each failure.
    built.clear()
    seq = "ACG" * 40 + "T"
    assert dinucleotide_shuffle(seq, seed=1) == ShuffleResult(seq, False, 50)
    assert built == [1] + [1 + 7919 * k for k in range(1, 51)]
    # A str seed is made a number once, by one extra PRNG, then retried as above.
    built.clear()
    dinucleotide_shuffle(seq, seed="s")
    assert len(built) == 52 and built[:2] == ["s", "s"]


def test_shift_counting_list_tells_a_front_pop_from_a_back_pop():
    # The instrument the next test relies on: pop(0) on 4 elements moves 3,
    # pop() moves none, pop(1) on the remaining 2 moves 0.
    _ShiftCountingList.shifted = 0
    xs = _ShiftCountingList([1, 2, 3, 4])
    assert (xs.pop(0), _ShiftCountingList.shifted) == (1, 3)
    assert (xs.pop(), _ShiftCountingList.shifted) == (4, 3)
    assert (xs.pop(1), _ShiftCountingList.shifted) == (3, 3)
    assert (xs.pop(-1), _ShiftCountingList.shifted) == (2, 3)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "dinucleotide_shuffle walks the Eulerian path with list.pop(0), "
        "so a shuffle of n bases moves O(n**2) list elements"
    ),
)
def test_the_eulerian_walk_moves_a_linear_number_of_list_elements(monkeypatch):
    # sequence.py:183 takes each next base with `edges[cur].pop(0)`, which
    # shifts the rest of that base's successor list: about n**2 / 8 element
    # moves for n bases over ACGT. Measured: 100 kb shuffles in 0.8 s, 200 kb
    # in 3.0 s, 400 kb in 19.6 s, 800 kb in 98 s. Popping from the end of a
    # reversed list, or walking an index, moves none.
    n = 4096
    seq = _acgt(n, seed=2)
    want = dinucleotide_shuffle(seq, seed=0)
    # The module's `list` is what builds the successor lists; shadow it.
    monkeypatch.setattr(sequence, "list", _ShiftCountingList, raising=False)
    _ShiftCountingList.shifted = 0
    got = dinucleotide_shuffle(seq, seed=0)
    # Positive control: the instrument changes nothing, the shuffle is real, and
    # where every successor list is one long (52 distinct letters) the same walk
    # moves nothing on a pop and stays inside the same per-base budget.
    assert got == want and got.changed
    assert dinucleotide_counts(got.sequence) == dinucleotide_counts(seq)
    _ShiftCountingList.shifted = 0
    assert dinucleotide_shuffle(string.ascii_letters, seed=0).attempts == 1
    assert _ShiftCountingList.shifted <= 2 * len(string.ascii_letters)
    _ShiftCountingList.shifted = 0
    dinucleotide_shuffle(seq, seed=0)
    assert _ShiftCountingList.shifted <= 2 * n, f"{_ShiftCountingList.shifted} elements moved"


def test_a_cluster_bootstrap_looks_up_each_resampled_group_once():
    # 8 groups of 8 rows: each resample draws 8 groups and may touch each
    # drawn label at most once (a dict lookup), never scan the 64 rows for it.
    # The bound is on the work each extra resample adds, so it holds for a
    # dict keyed by label (exactly one hash per drawn group) and for an index
    # built once from np.unique's codes (no label work per resample at all),
    # and fails for any per-draw `groups == g` (64 comparisons per draw).
    groups = _object_labels(np.repeat(np.arange(8), 8))
    real = np.linspace(0.0, 1.0, 64)
    ko = real * 0.5

    def label_work(n):
        _Label.reset()
        res = grouped_delta_ci(real, ko, groups, n=n, seed=4)
        return res, _Label.counts["hash"] + _Label.comparisons()

    _, one = label_work(1)
    res, fifty_one = label_work(51)
    # Positive control: the object labels give the integer labels' interval.
    assert res == grouped_delta_ci(real, ko, np.repeat(np.arange(8), 8), n=51, seed=4)
    assert res.n_groups == 8
    # Positive control for the probe: building the index does touch the labels.
    assert one > 0
    # 50 more resamples of 8 drawn groups: at most one lookup per drawn group.
    assert fifty_one - one <= 50 * 8, (one, fifty_one, dict(_Label.counts))


def test_indexing_the_groups_costs_n_log_n_comparisons_not_groups_times_rows():
    # sequence.py used to build {g: np.where(groups == g)[0] for g in uniq}, a
    # pass over every row for every group. With one row per group that is
    # n**2 comparisons: 256 rows cost 65,536 equality tests, 40,000 rows
    # 1.6e9 (about 1 s of the call). np.unique(..., return_inverse=True) and
    # one stable argsort index every group in O(n log n). This counts label
    # comparisons only; test_audit_scale counts the integer-code scans.
    n_rows = 256
    budget = 4 * n_rows * math.ceil(math.log2(n_rows))  # 8,192
    real = np.linspace(0.0, 1.0, n_rows)
    ko = real * 0.5

    # Positive control: with 4 groups the scans cost 4 * 256 and fit the budget.
    _Label.reset()
    few = grouped_delta_ci(real, ko, _object_labels(np.arange(n_rows) % 4), n=10, min_groups=1)
    assert few == grouped_delta_ci(real, ko, np.arange(n_rows) % 4, n=10, min_groups=1)
    assert _Label.comparisons() <= budget

    _Label.reset()
    res = grouped_delta_ci(real, ko, _object_labels(np.arange(n_rows)), n=10)
    assert res == grouped_delta_ci(real, ko, np.arange(n_rows), n=10)
    assert res.n_groups == n_rows
    assert _Label.comparisons() <= budget, f"{_Label.counts}"

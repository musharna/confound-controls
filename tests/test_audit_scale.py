"""Scale audit: large inputs, bounded by WORK COUNTS and MEMORY, never wall-clock.

A wall-clock budget cannot tell a slow host from a broken test (CLAUDE.md), so
every bound here counts something the code does: neighbours requested from the
KD-tree, elements a group lookup scans, list elements a `pop(0)` shifts, PRNG
draws, passes of a fixed-point loop, or bytes `tracemalloc` saw allocated. The
instruments are bound by monkeypatching a name the module looks up at call
time, and every test checks the exact answer on the same input (or a
positive control on a scaled-down one), so a bound cannot be met by doing
nothing.

Each `xfail(strict=True)` test reproduces a defect that is still in the
source; this file does not change any module. Strict, so a fix makes it XPASS
and the suite fails until the marker comes off.
"""

from __future__ import annotations

import math
import random
import tracemalloc
import types

import numpy as np
import pytest
from scipy.spatial import cKDTree

from confound_controls import (
    MatchResult,
    balance_report,
    bootstrap_auroc,
    dinucleotide_counts,
    dinucleotide_shuffle,
    grouped_delta_ci,
    match_negatives,
    matching,
    sample_control_span,
    sequence,
    standardized_mean_differences,
)
from confound_controls.balance import _as_matrix

# --------------------------------------------------------------------------
# Instruments
# --------------------------------------------------------------------------


def _counting_kdtree(log: list):
    """A cKDTree whose `query` appends the `k` it was asked for to `log`."""

    class CountingTree(cKDTree):
        def query(self, x, k=1, **kwargs):
            log.append(int(k))
            return super().query(x, k=k, **kwargs)

    return CountingTree


class _ShiftCountingList(list):
    """A list that counts the elements each `pop(i)` moves (what CPython memmoves).

    `pop()` from the end moves nothing; `pop(0)` moves every remaining element.
    """

    shifted = 0
    made = 0

    def __init__(self, *args):
        super().__init__(*args)
        type(self).made += 1

    def pop(self, i=-1):
        j = i if i >= 0 else len(self) + i
        type(self).shifted += len(self) - 1 - j
        return super().pop(i)


@pytest.fixture
def shift_counter(monkeypatch):
    """Make `sequence`'s own `list(...)` calls build _ShiftCountingList.

    `sequence` resolves `list` through its module globals before builtins, so
    setting the module attribute rebinds it there and nowhere else.
    """

    class Counter(_ShiftCountingList):
        shifted = 0
        made = 0

    monkeypatch.setattr(sequence, "list", Counter, raising=False)
    return Counter


# Every numpy call that can find a family's rows by value: a scan (where,
# nonzero, flatnonzero, argwhere) or a sort-and-count index (unique, argsort,
# sort, searchsorted, bincount). Counting `where` alone stopped binding when
# #46 rewrote the scan as `flatnonzero(codes == k)`, still one pass over every
# row per family, and the many-groups xfail below then passed on nothing.
_INDEXING = (
    "where",
    "nonzero",
    "flatnonzero",
    "argwhere",
    "unique",
    "argsort",
    "sort",
    "searchsorted",
    "bincount",
)


@pytest.fixture
def where_counter(monkeypatch):
    """Replace `sequence.np` with numpy whose row-indexing calls sum their input sizes."""
    scanned = [0]
    proxy = types.ModuleType("numpy_counting_indexing")
    proxy.__dict__.update(np.__dict__)

    def counted(real):
        def call(a, *args, **kwargs):
            scanned[0] += int(np.size(a))
            return real(a, *args, **kwargs)

        return call

    for name in _INDEXING:
        setattr(proxy, name, counted(getattr(np, name)))
    monkeypatch.setattr(sequence, "np", proxy)
    return scanned


class _CountingRandom(random.Random):
    draws = 0

    def randint(self, a, b):
        self.draws += 1
        return super().randint(a, b)


def _peak_bytes(fn, *args, **kwargs):
    """(result, peak bytes traced while fn ran). numpy reports to tracemalloc."""
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        result = fn(*args, **kwargs)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak


# --------------------------------------------------------------------------
# match_negatives: neighbour requests
# --------------------------------------------------------------------------

P = 1024  # positives; the pool is 2 * P, so every match is selective


def _tied_groups():
    """A 0/1 confound: every positive is 1, half the pool is 1, half is 0.

    The commonest confound there is (strand, coding/non-coding, a batch flag).
    Every positive is at distance 0 from every negative valued 1, so the
    perfect match exists and is unique up to tie order.
    """
    return np.ones((P, 1)), np.r_[np.ones((P, 1)), np.zeros((P, 1))]


def _continuous_groups():
    rng = np.random.RandomState(0)
    return rng.rand(P, 1), rng.rand(2 * P, 1)


# A linear bound with a generous constant: a search that remembered where it
# had got to, or skipped used negatives, would ask for O(1) amortised per
# positive. Restarting from k=1 and doubling asks for ~4i at positive i.
NEIGHBOUR_BUDGET = 16 * (P + 2 * P)


def test_a_continuous_confound_is_matched_within_a_linear_neighbour_budget(monkeypatch):
    # Positive control for the xfail below: the same budget, the same sizes,
    # on a confound with no ties, is met with room to spare.
    log: list = []
    monkeypatch.setattr(matching, "cKDTree", _counting_kdtree(log))
    pos, neg = _continuous_groups()
    res = match_negatives(pos, list(range(2 * P)), neg)
    assert (res.complete, res.n_matched, res.n_pool) == (True, P, 2 * P)
    assert len(set(res.matched_ids)) == P
    assert log, "the counting KD-tree was never queried; the instrument did not bind"
    assert sum(log) <= NEIGHBOUR_BUDGET, (sum(log), len(log))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_negatives restarts each positive's search at k=1 and doubles, so a "
    "tied confound costs O(P**2) neighbour requests (matching.py:319-333)",
)
def test_a_tied_confound_is_matched_within_a_linear_neighbour_budget(monkeypatch):
    log: list = []
    monkeypatch.setattr(matching, "cKDTree", _counting_kdtree(log))
    pos, neg = _tied_groups()
    res = match_negatives(pos, list(range(2 * P)), neg)
    # The answer is right: every positive gets its own distance-0 negative.
    assert (res.complete, res.n_matched, res.n_pool) == (True, P, 2 * P)
    assert sorted(res.matched_ids) == list(range(P))
    assert res.distances == [0.0] * P
    assert log, "the counting KD-tree was never queried; the instrument did not bind"
    # The cost is not: positive i finds the i used negatives nearest first,
    # every time, and ~1.4 million neighbours are requested for 1024 positives
    # (8000 positives take ~11 s, 80 000 would take ~20 min).
    assert sum(log) <= NEIGHBOUR_BUDGET, (sum(log), len(log))


# --------------------------------------------------------------------------
# match_negatives: many rows of large-but-finite confounds
# --------------------------------------------------------------------------


def _uniform_groups(n_pos):
    rng = np.random.RandomState(0)
    return 1.0 + rng.rand(n_pos, 1), 1.0 + rng.rand(2 * n_pos, 1)


def _match(pos, neg, method):
    return match_negatives(pos, list(range(len(neg))), neg, method=method)


@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_many_rows_match_as_their_power_of_two_scaled_copy(method):
    # 3072 rows scaled by 2**600: their sum stays far inside the float range,
    # and a power of two scales exactly, so the match is the same bits as the
    # unscaled one (the invariant tests/test_properties.py holds to 2**+-900).
    pos, neg = _uniform_groups(1024)
    expected = _match(pos, neg, method)
    assert (expected.complete, expected.n_matched) == (True, 1024)
    assert _match(np.ldexp(pos, 600), np.ldexp(neg, 600), method) == expected


@pytest.mark.parametrize("method", ["nearest", "propensity"])
@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="_spread's x.mean(0) sums the raw column, which overflows to inf once "
    "n * |x| passes the float range though every value is finite (matching.py:141)",
)
def test_many_rows_of_large_confounds_match_as_their_scaled_down_copy(method):
    # Positive control: 48 rows scaled by 2**1014 sum to ~2**1020 and match
    # exactly as the unscaled rows do.
    few_pos, few_neg = _uniform_groups(16)
    big = 1014
    assert _match(np.ldexp(few_pos, big), np.ldexp(few_neg, big), method) == _match(
        few_pos, few_neg, method
    )
    # The same values, 3072 rows: every one is finite and < 2**1015, but the
    # column sum passes 2**1024. "nearest" then leaks scipy's "data must be
    # finite, check for nan or inf values" from the KD-tree (matching.py:315);
    # "propensity" reports that the confounds "separate positives from
    # negatives (almost) perfectly" (matching.py:220), which is false: the
    # groups are the same uniform draw.
    pos, neg = _uniform_groups(1024)
    expected = _match(pos, neg, method)
    assert (expected.complete, expected.n_matched) == (True, 1024)
    assert _match(np.ldexp(pos, big), np.ldexp(neg, big), method) == expected


def test_an_incomplete_match_of_many_positives_has_a_bounded_message():
    # 100 000 positives and an empty pool: the refusal lists the first ten
    # positions, not 100 000 of them.
    res = match_negatives(np.zeros((100_000, 1)), [], np.empty((0, 1)))
    assert res == MatchResult([], list(range(100_000)), 100_000, 0)
    with pytest.raises(ValueError) as info:
        res.require_complete()
    assert str(info.value) == (
        "matched only 0 of 100000 positives; the negative pool ran out. "
        "Unmatched positive positions: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]..."
    )
    # Positive control: a complete match passes the same call through.
    done = match_negatives(np.zeros((3, 1)), list("abcd"), np.zeros((4, 1)))
    assert done.require_complete() is done


# --------------------------------------------------------------------------
# balance: many rows, large values
# --------------------------------------------------------------------------


def test_smd_over_many_binary_rows_is_exact():
    # 400 000 rows of a 0/1 confound: p = 3/4 vs 1/4. Each mean is an integer
    # sum over n, exact; each variance is p(1 - p) = 3/16, so the pooled SD is
    # sqrt(3/16) and the SMD is 0.5 / sqrt(0.1875), with no rounding but the
    # square root's own.
    n = 400_000
    pos = np.r_[np.ones(3 * n // 4), np.zeros(n // 4)].reshape(-1, 1)
    neg = np.r_[np.ones(n // 4), np.zeros(3 * n // 4)].reshape(-1, 1)
    assert standardized_mean_differences(pos, neg) == [0.5 / math.sqrt(0.1875)]
    # Positive control: identical groups are exactly balanced.
    assert standardized_mean_differences(pos, pos) == [0.0]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="_variance squares raw deviations, so a column varying by ~2**600 gets "
    "var=inf, SD=inf and SMD 0.0: reported balanced whatever the difference "
    "(balance.py:77)",
)
def test_smd_of_large_values_equals_the_scaled_down_smd():
    # Two rows per group: means +1 and -1, sample variances 2 and 2, so the
    # pooled SD is sqrt(2) and the SMD is 2 / sqrt(2). A power-of-two scale
    # changes none of those bits.
    pos, neg = np.array([[0.0], [2.0]]), np.array([[-2.0], [0.0]])
    expected = [2.0 / math.sqrt(2.0)]
    assert standardized_mean_differences(pos, neg) == expected  # positive control
    report = balance_report(pos, neg, pos, neg)
    assert (report.smd_after, report.variance_ratio_after) == (expected, [1.0])
    s = 600  # deviations of 2**601: in range; their squares are not
    big_pos, big_neg = np.ldexp(pos, s), np.ldexp(neg, s)
    # Today: [0.0], so `balanced()` passes for groups 1.41 SDs apart, and the
    # variance ratio is inf / inf = nan.
    assert standardized_mean_differences(big_pos, big_neg) == expected
    report = balance_report(big_pos, big_neg, big_pos, big_neg)
    assert (report.smd_after, report.variance_ratio_after) == (expected, [1.0])


# --------------------------------------------------------------------------
# Deep nesting
# --------------------------------------------------------------------------


def _nested(depth):
    x = 1.0
    for _ in range(depth):
        x = [x]
    return x


def test_a_deeply_nested_input_is_refused_by_its_dimension_count():
    # 33 levels of list: numpy builds a 33-D array (its limit is 64), and the
    # refusal names the dimension count rather than failing deeper in.
    with pytest.raises(ValueError) as info:
        _as_matrix(_nested(33), "pos")
    assert str(info.value) == "expected a 2-D (n_samples, n_confounds) array, got 33-D"
    with pytest.raises(ValueError) as info:
        match_negatives(_nested(33), ["a"], _nested(33))
    assert str(info.value) == "pos_vecs and neg_vecs must both be 2-D"
    # Positive control: two levels is a (1, 1) matrix, and matches.
    assert _as_matrix(_nested(2), "pos").shape == (1, 1)
    assert match_negatives(_nested(2), ["a"], _nested(2)) == MatchResult(
        ["a"], [], 1, 1, [0], [0.0]
    )


# --------------------------------------------------------------------------
# grouped_delta_ci: group indexing work, and memory
# --------------------------------------------------------------------------

N_ROWS = 4000
# Per-row: a lookup that sorts or hashes the groups once scans each row O(1)
# times; one `groups == g` scan per distinct group scans N rows G times.
SCAN_BUDGET = 8 * N_ROWS


def test_grouped_delta_ci_with_few_groups_scans_within_a_linear_budget(where_counter):
    # Positive control for the xfail below: five groups (the default minimum)
    # over the same rows. delta = 1 on every row, so every resample mean is 1.
    groups = np.arange(N_ROWS) % 5
    res = grouped_delta_ci(np.ones(N_ROWS), np.zeros(N_ROWS), groups, n=3)
    assert (res.mean, res.lo, res.hi, res.n_groups) == (1.0, 1.0, 1.0, 5)
    assert where_counter[0] > 0, "the counting np.where never ran; the instrument did not bind"
    assert where_counter[0] <= SCAN_BUDGET, where_counter[0]


def test_grouped_delta_ci_with_many_groups_scans_within_a_linear_budget(where_counter):
    # One group per row, which is what a caller with unclustered rows passes.
    groups = np.arange(N_ROWS)
    res = grouped_delta_ci(np.ones(N_ROWS), np.zeros(N_ROWS), groups, n=3)
    assert (res.mean, res.lo, res.hi, res.n_groups) == (1.0, 1.0, 1.0, N_ROWS)
    assert where_counter[0] > 0, "the counting numpy never ran; the instrument did not bind"
    # One scan per group was 16 000 000 elements for 4000 rows; 10**6 rows
    # would scan 10**12.
    assert where_counter[0] <= SCAN_BUDGET, where_counter[0]


def test_grouped_delta_ci_memory_does_not_grow_with_rows_times_resamples():
    # 100 000 rows, 200 resamples. Holding every resample's rows at once would
    # need 200 * 100 000 * 8 bytes = 160 MB; one resample at a time needs a few
    # row-length arrays. The bound is 128 bytes a row (12.8 MB).
    rows = 100_000
    res, peak = _peak_bytes(
        grouped_delta_ci, np.ones(rows), np.zeros(rows), np.arange(rows) % 5, n=200
    )
    assert (res.mean, res.lo, res.hi, res.n_groups) == (1.0, 1.0, 1.0, 5)
    assert 0 < peak <= 128 * rows, peak


def test_bootstrap_auroc_memory_does_not_grow_with_rows_times_resamples():
    # Perfectly separated scores: every resample that holds both classes has
    # AUROC exactly 1, so the interval is exactly [1, 1]. 200 resamples of
    # 10 000 rows held at once would need 16 MB; the bound is 2.56 MB.
    rows = 10_000
    y = np.r_[np.ones(rows // 2), np.zeros(rows // 2)]
    ci, peak = _peak_bytes(bootstrap_auroc, y, y.copy(), n=200)
    assert (ci.point, ci.lo, ci.hi) == (1.0, 1.0, 1.0)
    assert 0 < peak <= 256 * rows, peak


# --------------------------------------------------------------------------
# Sequences: long inputs
# --------------------------------------------------------------------------


def _random_dna(length, seed=0, alphabet="ACGT"):
    return "".join(np.random.RandomState(seed).choice(list(alphabet), length))


def test_dinucleotide_counts_of_a_megabase_are_exact_in_constant_memory():
    seq = "ACGT" * 250_000
    counts, peak = _peak_bytes(dinucleotide_counts, seq)
    assert counts == {"AC": 250_000, "CG": 250_000, "GT": 250_000, "TA": 249_999}
    # The counts live in a dict of at most |alphabet|**2 keys; a list of the
    # 999 999 dinucleotides would be ~56 MB. 64 kB is a generous constant.
    assert peak <= 64 * 1024, peak
    # Positive control: the short case by hand.
    assert dinucleotide_counts("AACA") == {"AA": 1, "AC": 1, "CA": 1}


def test_shuffle_connectivity_passes_do_not_grow_with_sequence_length(monkeypatch):
    # Every pass of _connected_to_last and every attempt's vertex loop iterates
    # `verts`; with four bases that is at most 4 + 4 iterations an attempt,
    # however long the sequence. Counted by making `_vertices` return a list
    # that counts its own iterations.
    iterations = [0]

    class CountingVerts(list):
        def __iter__(self):
            iterations[0] += 1
            return super().__iter__()

    real_vertices = sequence._vertices
    monkeypatch.setattr(sequence, "_vertices", lambda g: CountingVerts(real_vertices(g)))
    for length in (50, 50_000):
        iterations[0] = 0
        seq = _random_dna(length)
        res = dinucleotide_shuffle(seq, 7)
        assert res.changed
        assert dinucleotide_counts(res.sequence) == dinucleotide_counts(seq)
        assert sorted(res.sequence) == sorted(seq)
        assert 0 < iterations[0] <= res.attempts * 8, (length, iterations[0], res.attempts)


# Elements moved by pop(i), per base of the input. Taking successors from the
# end of a reversed list, or from an index, moves none.
SHIFT_BUDGET_PER_BASE = 8


def test_shuffle_walk_with_low_out_degree_moves_within_a_linear_budget(shift_counter):
    # Positive control for the xfail below: 16 letters, 64 bases, so each
    # vertex has ~4 successors and pop(0) moves ~6 elements a vertex.
    seq = _random_dna(64, seed=1, alphabet="ABCDEFGHIJKLMNOP")
    res = dinucleotide_shuffle(seq, 3)
    assert res.changed
    assert dinucleotide_counts(res.sequence) == dinucleotide_counts(seq)
    assert shift_counter.made > 0, "sequence never built a list; the instrument did not bind"
    assert shift_counter.shifted <= SHIFT_BUDGET_PER_BASE * len(seq), shift_counter.shifted


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="dinucleotide_shuffle walks with edges[cur].pop(0), which moves every "
    "remaining successor, O(len**2 / |alphabet|) (sequence.py:183)",
)
def test_shuffle_walk_of_long_dna_moves_within_a_linear_budget(shift_counter):
    seq = _random_dna(4000)
    res = dinucleotide_shuffle(seq, 3)
    assert res.changed
    assert dinucleotide_counts(res.sequence) == dinucleotide_counts(seq)
    assert shift_counter.made > 0, "sequence never built a list; the instrument did not bind"
    # ~2 000 000 elements moved for 4000 bases (~500 a base); a 10**6-base
    # genome shuffle moves ~10**11.
    assert shift_counter.shifted <= SHIFT_BUDGET_PER_BASE * len(seq), shift_counter.shifted


def test_control_span_among_many_spans_draws_at_most_attempts_plus_one():
    # 10 000 real spans tile [0, 100 000) leaving a one-base gap at every
    # 10i + 9. A length-1 control fits only in a gap; a length-2 one never fits.
    length = 100_000
    spans = [(10 * i, 10 * i + 9) for i in range(10_000)]

    def clear(start, total):
        return all(start + total <= s or start >= e for s, e in spans)

    rng = _CountingRandom(0)
    span = sample_control_span(length, 2, spans, rng, attempts=50)
    # Never fits: 50 rejected draws plus the reported fallback, and the
    # fallback is reported as what it is.
    assert rng.draws == 51
    assert (span.length, span.disjoint) == (2, False)
    assert not clear(span.start, 2)
    assert 0 <= span.start <= length - 2

    # Positive control: a length-1 control does fit, is reported disjoint, and
    # stopped drawing at the first clear start.
    rng = _CountingRandom(0)
    span = sample_control_span(length, 1, spans, rng, attempts=50)
    assert (span.length, span.disjoint) == (1, True)
    assert clear(span.start, 1) and span.start % 10 == 9
    replay = random.Random(0)
    first_clear = next(k for k in range(1, 51) if clear(replay.randint(0, length - 1), 1))
    assert rng.draws == first_clear

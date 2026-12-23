"""Sequence ablation: the shuffle, the span controls, and the cluster bootstrap."""

import decimal
import itertools
import random
import re
import subprocess
import sys

import numpy as np
import pytest

from confound_controls import (
    CONFIRMED,
    NOT_CONFIRMED,
    GroupedDelta,
    ShuffleResult,
    confirm_knockout,
    dinucleotide_counts,
    dinucleotide_shuffle,
    grouped_delta_ci,
    knockout_span,
    sample_control_span,
    sequence,
)
from confound_controls.sequence import ControlSpan, _connected_to_last, _draw_start

SEQ = "ACGTACGTTGCAACGTTTGCAGGCATACG"


class _SweepCountingVerts(list):
    """A vertex list that counts the passes made over it and refuses one past
    `cap`, so a fixed-point loop that never settles fails instead of hanging."""

    def __init__(self, items, cap):
        super().__init__(items)
        self.sweeps = 0
        self.cap = cap

    def __iter__(self):
        self.sweeps += 1
        if self.sweeps > self.cap:
            raise AssertionError(f"verts walked {self.sweeps} times, cap {self.cap}")
        return super().__iter__()


@pytest.fixture(autouse=True)
def _connectivity_cannot_hang(monkeypatch):
    # _connected_to_last loops until a pass over `verts` changes nothing. Four of
    # its #16 mutants never settle, and they hung whichever shuffle test reached
    # them first, so they were timeouts, not failures. Every vertex list a
    # shuffle builds here is counted instead. dinucleotide_shuffle walks it once
    # per attempt and _connected_to_last at most len + 3 times, so 50 attempts
    # over 4 bases is at most 400 passes; the busiest test here makes 204. The
    # cap counts passes, not seconds, so a slow host cannot trip it.
    vertices = sequence._vertices
    monkeypatch.setattr(
        sequence, "_vertices", lambda graph: _SweepCountingVerts(vertices(graph), cap=10_000)
    )


def test_dinucleotide_counts_are_preserved_exactly():
    # The entire point of this shuffle over a naive one: composition AND
    # dinucleotide frequency are held fixed while order is destroyed.
    res = dinucleotide_shuffle(SEQ, seed=1)
    assert res.changed
    assert dinucleotide_counts(res.sequence) == dinucleotide_counts(SEQ)
    assert sorted(res.sequence) == sorted(SEQ)


def test_the_shuffle_is_deterministic_ACROSS_PROCESSES():
    """The determinism bug the source author found the hard way.

    Using `set(graph)` for the vertex list made rng.choice/rng.shuffle consume
    the PRNG in a different order per process, because set iteration order
    depends on the randomized hash of the string keys. Same (seq, seed),
    different shuffle, run to run. A same-process test cannot catch it -- the
    hash seed is fixed for the life of an interpreter.
    """
    prog = (
        "import sys; sys.path.insert(0, '.');"
        "from confound_controls import dinucleotide_shuffle;"
        f"print(dinucleotide_shuffle({SEQ!r}, 7).sequence)"
    )
    runs = {
        subprocess.run(
            [sys.executable, "-c", prog], capture_output=True, text=True, check=True
        ).stdout.strip()
        for _ in range(4)
    }
    assert len(runs) == 1, f"same (seq, seed) gave {len(runs)} different shuffles: {runs}"


def test_a_sequence_that_cannot_be_shuffled_reports_unchanged():
    # The source returned the input silently here, which downstream is a
    # knockout that knocked nothing out.
    res = dinucleotide_shuffle("AAAAAAAA", seed=3)
    assert not res.changed
    assert res.sequence == "AAAAAAAA"
    with pytest.raises(ValueError, match="returned the input unchanged"):
        res.require_changed()


def test_require_changed_passes_on_a_real_shuffle():
    # Positive control for the raise above: the guard must also say yes.
    assert dinucleotide_shuffle(SEQ, seed=5).require_changed().changed


def test_short_sequences_are_reported_not_silently_returned():
    res = dinucleotide_shuffle("AC", seed=1)
    assert res.sequence == "AC" and not res.changed


# Exact values, not invariants. "Counts preserved" and "changed" hold for every
# permutation the algorithm could emit, so a mutant that drops the seed, reseeds
# from the wrong offset, or skips the connectivity rejection still passes them.
# Same (seq, seed) -> same shuffle is the reproducibility contract a published
# ablation leans on; these pins are that contract, version to version.
@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        # accepted on the first draw of last-edges
        (0, ShuffleResult("ATAACACGGTTTTGTGTACAGCGCGCACG", True, 1)),
        # a draw rejected by the connectivity check, so where the retry draws
        # from (the same stream, further on) decides the output
        (1, ShuffleResult("ATGCGTACAAGCGTTGCACACGTTTACGG", True, 2)),
    ],
)
def test_the_shuffle_is_pinned_per_seed(seed, expected):
    assert dinucleotide_shuffle(SEQ, seed=seed) == expected


def test_three_is_the_shortest_length_that_is_attempted():
    # Below 3 nothing is tried (attempts == 0); at 3 the algorithm runs once
    # and finds the only Eulerian path, which is the input itself.
    assert dinucleotide_shuffle("AC", seed=0) == ShuffleResult("AC", False, 0)
    assert dinucleotide_shuffle("ACA", seed=0) == ShuffleResult("ACA", False, 1)


def test_exhausting_every_attempt_returns_the_input_flagged_unchanged():
    # "ACG"*40 + "T": the only G->T edge must be G's last edge, so a random draw
    # of last-edges passes the connectivity check about 1 time in 40 and the
    # 50-attempt backstop fires for roughly 3 seeds in 10. Seed 1 exhausts all
    # 50. (The sequence has exactly one Eulerian path, itself, so "unchanged" is
    # also the right answer here.)
    seq = "ACG" * 40 + "T"
    assert dinucleotide_shuffle(seq, seed=1) == ShuffleResult(seq, False, 50)
    # Positive control: one more attempt and the same seed reaches the success
    # path, so the result above really is the backstop, not an early exit.
    assert dinucleotide_shuffle(seq, seed=1, attempts=51) == ShuffleResult(seq, False, 51)


# Regression (#16): two surviving mutants -- the count re-check's `and` made
# `or`, and the post-walk reseed made `rng = None` -- could only be told from the
# original on a non-str seq, and there the original was wrong. The walk is
# joined into a str and its dinucleotide counts compared with the input's, so a
# tuple never matched its own counts: every attempt was discarded and it came
# back ShuffleResult(seq, False, 50) on every seed, which require_changed()
# blames on the sequence. A list, array or bytes raised an unrelated TypeError
# mid-shuffle, or came back unchanged when every draw was rejected; a non-str
# shorter than 3 came back with attempts=0.
_SEQ_SEED0 = ShuffleResult("ATAACACGGTTTTGTGTACAGCGCGCACG", True, 1)


@pytest.mark.parametrize(
    ("seq", "type_name", "as_str", "expected"),
    [
        (tuple(SEQ), "tuple", SEQ, _SEQ_SEED0),
        (list(SEQ), "list", SEQ, _SEQ_SEED0),
        (np.array(list(SEQ)), "ndarray", SEQ, _SEQ_SEED0),
        (SEQ.encode(), "bytes", SEQ, _SEQ_SEED0),
        (tuple("AC"), "tuple", "AC", ShuffleResult("AC", False, 0)),
    ],
    ids=["tuple", "list", "ndarray", "bytes", "short-tuple"],
)
def test_a_non_str_sequence_is_refused_not_reported_unshuffleable(seq, type_name, as_str, expected):
    msg = rf"^seq must be a str, got {type_name}; the shuffle is assembled and returned as a str$"
    with pytest.raises(TypeError, match=msg):
        dinucleotide_shuffle(seq, seed=0)
    # Positive control: the same bases as a str -- or a str subclass -- shuffle
    # (or, below length 3, come back unattempted) exactly as before.
    assert dinucleotide_shuffle(as_str, seed=0) == expected
    assert dinucleotide_shuffle(np.str_(as_str), seed=0) == expected


def test_knockout_leaves_the_flanks_byte_identical():
    res = knockout_span(SEQ, 8, 20, seed=0)
    assert res.changed
    assert res.sequence[:8] == SEQ[:8]
    assert res.sequence[20:] == SEQ[20:]
    assert res.sequence[8:20] != SEQ[8:20]
    assert len(res.sequence) == len(SEQ)


def test_knockout_rejects_a_span_outside_the_sequence():
    with pytest.raises(ValueError, match="not inside a sequence"):
        knockout_span(SEQ, 5, len(SEQ) + 1, seed=1)
    with pytest.raises(ValueError, match="not inside a sequence"):
        knockout_span(SEQ, 7, 7, seed=1)


def test_a_control_span_avoids_the_real_spans_when_there_is_room():
    rng = np.random.RandomState(0)
    span = sample_control_span(length=1000, total=10, spans=[(100, 150)], rng=rng)
    assert span.disjoint
    assert span.end <= 100 or span.start >= 150
    span.require_disjoint()


def test_a_control_span_that_cannot_avoid_them_says_so():
    # The source returned an overlapping start after 50 tries with no signal,
    # so the "random control" became a partial real knockout compared against
    # itself.
    rng = np.random.RandomState(0)
    span = sample_control_span(length=30, total=25, spans=[(0, 30)], rng=rng)
    assert not span.disjoint
    with pytest.raises(ValueError, match="OVERLAPS them"):
        span.require_disjoint()


def test_control_span_rejects_a_nonpositive_length():
    with pytest.raises(ValueError, match="must be positive"):
        sample_control_span(100, 0, [], np.random.RandomState(0))


def _clustered(n_groups=12, per=8, effect=0.3, seed=0):
    """Observations correlated WITHIN group -- the situation clustering exists for.

    The effect itself carries a group-level component. Without that the delta
    is identical for every row, both bootstraps return a zero-width interval,
    and the comparison below is vacuous -- which is exactly what the first
    version of this fixture did.
    """
    rng = np.random.default_rng(seed)
    groups, real, ko = [], [], []
    for g in range(n_groups):
        shift = rng.normal(0, 1.0)  # whole-family offset
        group_effect = effect + rng.normal(0, 0.25)  # effect varies BY family
        for _ in range(per):
            base = rng.normal(0, 0.2) + shift
            groups.append(g)
            real.append(base + group_effect + rng.normal(0, 0.05))
            ko.append(base)
    return np.array(real), np.array(ko), np.array(groups)


def test_the_cluster_bootstrap_is_wider_than_a_row_bootstrap():
    """Why grouped: rows within a paralog family are not independent.

    A row-level bootstrap treats 96 correlated observations as 96 independent
    ones and reports an interval far narrower than the data supports.
    """
    real, ko, groups = _clustered()
    grouped = grouped_delta_ci(real, ko, groups, n=1000)
    rowwise = grouped_delta_ci(real, ko, np.arange(len(real)), n=1000, min_groups=1)
    assert (grouped.hi - grouped.lo) > (rowwise.hi - rowwise.lo), (
        f"grouped {grouped.hi - grouped.lo:.4f} vs rowwise "
        f"{rowwise.hi - rowwise.lo:.4f}: clustering must not narrow the interval"
    )
    assert grouped.n_groups == 12


def test_a_real_effect_is_still_detected():
    # Positive control: widening must not mean detecting nothing.
    real, ko, groups = _clustered(effect=0.5)
    assert grouped_delta_ci(real, ko, groups, n=1000).excludes_zero


def test_too_few_groups_raises_rather_than_reporting_an_interval():
    real, ko, groups = _clustered(n_groups=3)
    with pytest.raises(ValueError, match="distinct group"):
        grouped_delta_ci(real, ko, groups, n=200)
    # ...and the override still works, so the guard is a choice not a wall.
    assert grouped_delta_ci(real, ko, groups, n=200, min_groups=1).n_groups == 3


def test_mismatched_shapes_raise():
    real, ko, groups = _clustered()
    with pytest.raises(ValueError, match="shapes differ"):
        grouped_delta_ci(real[:-1], ko, groups)


# The tests above compare interval WIDTHS and check `excludes_zero`. Both still
# hold when the seed, n, the percentiles or the rows that make up a family
# change, so 18 of grouped_delta_ci's 68 mutants survived (#16). These pin values.
#
# 12 paralog families of 1 to 4 rows, labels non-contiguous and interleaved, as
# real family ids are. Integer scores make every resample mean an exact
# fl(sum / count) whatever order numpy sums in, and RandomState's stream is
# frozen, so the pins do not move with the numpy version.
_FAMILY = [
    106, 115, 127, 109, 112, 133, 115, 124, 118, 115, 100, 124, 118, 106, 112,
    118, 124, 121, 118, 133, 133, 112, 124, 109, 112, 103, 121, 130, 115, 103,
]  # fmt: skip
_REAL = [
    -49, -17, 41, -15, -24, -46, -27, 61, 67, -20, 4, 58, 59, -54, -34,
    65, 64, -26, 61, -48, -37, -28, 64, -18, -34, 61, -29, 62, -16, 66,
]  # fmt: skip
_KO = [
    8, 7, 1, 4, 8, 2, 0, 3, 9, 5, 6, 1, 2, 0, 0,
    8, 8, 4, 1, 1, 9, 2, 8, 3, 0, 4, 2, 2, 8, 6,
]  # fmt: skip
# The 30 deltas sum to 89.
_PINNED = GroupedDelta(89 / 30, -25.039351851851855, 30.395202020202014, 12)


def _families(*labels):
    """The rows of the families named, in their original order."""
    keep = [i for i, g in enumerate(_FAMILY) if g in labels]
    return [_REAL[i] for i in keep], [_KO[i] for i in keep], [_FAMILY[i] for i in keep]


def test_grouped_delta_ci_is_pinned_at_its_defaults():
    # 2000 resamples, seed 42, the 2.5th and 97.5th percentiles, whole families
    # drawn with replacement: changing any one of them moves lo or hi on this
    # data. Of seeds 0 to 19,999 only 42 gives either bound, so a draw that
    # ignores the seed has no realistic chance of matching them.
    assert grouped_delta_ci(_REAL, _KO, _FAMILY) == _PINNED
    # The defaults are the ones the signature states.
    assert grouped_delta_ci(_REAL, _KO, _FAMILY, n=2000, seed=42, min_groups=5) == _PINNED


def test_grouped_delta_ci_resamples_each_familys_rows_in_row_order():
    # The family index is one stable argsort of np.unique's codes. An unstable
    # sort draws the same rows in another order, and a float mean of the same
    # values in another order can differ in the last bit, so the interval
    # changes. Reference by hand: each family's rows found one by one, in row
    # order, then the same draws as the function. 400 rows in 7 families is
    # far past the 16 elements below which numpy's quicksort is an insertion
    # sort, and so stable by accident.
    rs = np.random.RandomState(1)
    rows = 400
    groups = rs.randint(0, 7, rows)
    real, ko = rs.normal(size=rows), rs.normal(size=rows)
    d = real - ko
    families = sorted(set(groups.tolist()))
    rows_of = [[i for i in range(rows) if groups[i] == g] for g in families]
    draws = np.random.RandomState(42)
    stats = []
    for _ in range(200):
        drawn = draws.choice(len(families), len(families), replace=True)
        stats.append(float(d[[i for k in drawn for i in rows_of[k]]].mean()))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    expected = GroupedDelta(float(d.mean()), float(lo), float(hi), 7)
    assert grouped_delta_ci(real, ko, groups, n=200) == expected
    # Positive control: relabelling the families (same partition) changes nothing.
    assert grouped_delta_ci(real, ko, groups * 10 + 3, n=200) == expected


def test_five_families_clear_the_default_bar_and_four_do_not():
    # min_groups defaults to 5 and refuses FEWER families than that, so exactly
    # 5 is enough. The 11 deltas of these five sum to -166.
    five = grouped_delta_ci(*_families(100, 103, 106, 109, 112))
    assert five == GroupedDelta(-166 / 11, -41.666666666666664, 27.1, 5)
    # One family fewer is refused, and the whole message says why.
    with pytest.raises(ValueError) as exc:
        grouped_delta_ci(*_families(100, 103, 106, 109))
    assert str(exc.value) == (
        "only 4 distinct group(s); a cluster bootstrap resamples groups, so the "
        "interval would be drawn from at most 4 distinct values. Pass "
        "min_groups=1 to override if you know what that interval means."
    )


def test_no_observations_are_refused_but_a_single_one_is_not():
    # Refused by name before the family count is looked at, even with that bar
    # waived: min_groups=0 would otherwise reach the bootstrap with nothing.
    for min_groups in (5, 0):
        with pytest.raises(ValueError) as exc:
            grouped_delta_ci([], [], [], min_groups=min_groups)
        assert str(exc.value) == "no observations"
    # Positive control: one row is an observation. With the family bar waived,
    # every resample is that row, so the interval collapses onto its delta.
    one = grouped_delta_ci([1.0], [0.25], ["solo"], min_groups=1)
    assert one == GroupedDelta(0.75, 0.75, 0.75, 1)


@pytest.mark.skipif(
    np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant,
    reason="long double is float64 on this platform, so the cast has nothing to round",
)
def test_scores_are_cast_to_float64_before_they_are_differenced():
    # For every dtype float64 holds exactly, dropping one of the two casts
    # changes nothing: numpy promotes the uncast array against the other, cast,
    # one. Long double is what the cast rounds. Where it is wider than float64
    # (80-bit on x86-64 Linux) a dropped cast keeps bits the other platforms
    # never see, so float64 throughout is the answer that does not depend on
    # the machine.
    #
    # 1 + k * 2**-60 fits long double's 63-bit fraction, not float64's 52, and
    # rounds to exactly 1.0, so after the cast every delta is exactly 0.
    extra = np.longdouble(2) ** -60 * np.arange(1, 13)
    real, ko = 1 + extra, 1 + 2 * extra
    assert (real != real.astype(float)).all() and (ko != ko.astype(float)).all()
    assert (real.astype(float) == 1.0).all() and (ko.astype(float) == 1.0).all()
    assert grouped_delta_ci(real, ko, np.arange(12)) == GroupedDelta(0.0, 0.0, 0.0, 12)


@pytest.mark.parametrize("position", [0, 1], ids=["real", "ko"])
def test_complex_scores_are_refused_not_cast_to_their_real_part(position):
    # Regression (#16): the float casts kept only the real part of complex
    # scores, with nothing but a numpy ComplexWarning, so an effect of 0.5j on
    # every row came back as GroupedDelta(0.0, 0.0, 0.0, ...): no effect at
    # all. incremental_validity refuses complex input for the same reason
    # (#26); so does this, by name.
    scores = [_REAL, _KO]
    # Positive control: the same values, real, are accepted.
    assert grouped_delta_ci(*scores, _FAMILY) == _PINNED
    scores[position] = np.add(scores[position], 1j)
    with pytest.raises(ValueError) as exc:
        grouped_delta_ci(*scores, _FAMILY)
    name = ("real", "ko")[position]
    msg = f"{name} is complex; casting it to float would drop the imaginary part"
    assert str(exc.value) == msg


def _object_of(values, cell):
    """`values` as an OBJECT array of cell(value): numpy keeps each cell as given."""
    out = np.empty(np.shape(values), dtype=object)
    for index, value in np.ndenumerate(np.asarray(values)):
        out[index] = cell(value)
    return out


@pytest.mark.parametrize(
    ("real_cell", "complex_cell"),
    [(np.float64, np.complex128), (float, complex), (np.array, np.array)],
    ids=["numpy-scalars", "python-numbers", "0-d-arrays"],
)
@pytest.mark.parametrize("position", [0, 1], ids=["real", "ko"])
def test_complex_cells_of_an_object_array_are_refused_too(position, real_cell, complex_cell):
    # Regression (fail-loud audit): the check above asked np.iscomplexobj,
    # which reads only the dtype, so numpy complex scalars or 0-d arrays in an
    # object array came back as an interval on their real parts with only a
    # ComplexWarning; Python's complex leaked the cast's bare TypeError.
    scores = [_REAL, _KO]
    # Positive control: real cells in an object array give the pinned interval.
    as_object = list(scores)
    as_object[position] = _object_of(scores[position], real_cell)
    assert as_object[position].dtype == object  # the input this test is about
    assert grouped_delta_ci(*as_object, _FAMILY) == _PINNED
    as_object[position] = _object_of(np.add(scores[position], 1j), complex_cell)
    assert as_object[position].dtype == object  # the dtype still shows nothing
    with pytest.raises(ValueError) as exc:
        grouped_delta_ci(*as_object, _FAMILY)
    name = ("real", "ko")[position]
    assert str(exc.value) == f"{name} is complex; casting it to float would drop the imaginary part"


def _gd(mean, lo, hi):
    return GroupedDelta(mean, lo, hi, 12)


def test_confirmation_needs_all_three_clauses():
    pooled = _gd(0.30, 0.10, 0.50)
    weak_control = _gd(0.05, -0.05, 0.15)
    assert confirm_knockout(pooled, weak_control) == CONFIRMED

    # interval touches zero -> not confirmed
    assert confirm_knockout(_gd(0.30, -0.02, 0.60), weak_control) == NOT_CONFIRMED
    # drop is real but no larger than a length-matched control knockout: the
    # clause that stops "any perturbation hurts" reading as "this element matters"
    assert confirm_knockout(pooled, _gd(0.40, 0.20, 0.60)) == NOT_CONFIRMED
    # wrong direction
    assert confirm_knockout(_gd(-0.30, -0.50, -0.10), weak_control) == NOT_CONFIRMED


def test_the_silent_fallback_case_is_not_rare_on_real_spans():
    """Measured, not assumed.

    The source called the identity fallback "rare" in a comment and returned it
    silently. On this real 29-mer, knocking out [10:20] leaves the span UNCHANGED
    for 1 of the first 8 seeds, after all 50 attempts -- so a study looping over
    instances with sequential seeds gets inert knockouts at a rate nothing was
    reporting. ([8:20] was pinned here at seeds 2 and 3, but those were walks
    that rebuilt the input and stopped with attempts unspent; they now retry.)
    """
    outcomes = {s: knockout_span(SEQ, 10, 20, seed=s) for s in range(8)}
    unchanged = [s for s, ko in outcomes.items() if not ko.changed]
    assert unchanged == [6], outcomes
    assert outcomes[6].attempts == 50
    for s in unchanged:
        with pytest.raises(ValueError, match="returned the input unchanged"):
            knockout_span(SEQ, 10, 20, seed=s).require_changed()


def _walks_with_the_counts_of(seq: str) -> int:
    """How many strings share seq's first base and dinucleotide counts, by search."""
    left = dinucleotide_counts(seq)

    def walks(cur: str, steps: int) -> int:
        if steps == 0:
            return 1
        found = 0
        for pair in [p for p in left if p[0] == cur and left[p]]:
            left[pair] -= 1
            found += walks(pair[1], steps - 1)
            left[pair] += 1
        return found

    return walks(seq[0], len(seq) - 1)


def test_an_unchanged_shuffle_is_one_no_other_walk_could_change_on_every_short_sequence():
    # Every sequence of 3 to 7 bases over ACG and 3 to 5 over ACGT. A walk that
    # rebuilds the input used to end the retry loop at once, so a sequence with
    # other walks came back unchanged with attempts unspent; and one with no
    # other walk must still stop there, not spend every attempt looking.
    seqs = [
        "".join(t)
        for alphabet, longest in (("ACG", 7), ("ACGT", 5))
        for n in range(3, longest + 1)
        for t in itertools.product(alphabet, repeat=n)
    ]
    only_walk = 0
    for seq in seqs:
        n_walks = _walks_with_the_counts_of(seq)
        for seed in range(3):
            out = dinucleotide_shuffle(seq, seed)
            if n_walks == 1:
                only_walk += 1
                assert (out.sequence, out.changed) == (seq, False), (seq, seed, out)
                assert out.attempts < 50, (seq, seed, out)
            else:
                assert out.changed or out.attempts == 50, (seq, seed, n_walks, out)
    # Positive control: the search counts by hand-checked cases, and both kinds occur.
    assert [_walks_with_the_counts_of(s) for s in ("ACA", "AACA", "ACGT", "ACACA")] == [1, 2, 1, 1]
    assert _walks_with_the_counts_of("ACAGA") == 2  # ACAGA, AGACA
    assert 0 < only_walk < 3 * len(seqs)


def test_control_span_rejects_a_span_longer_than_the_sequence():
    # A control longer than the sequence cannot be placed at all. The source
    # clamped `hi` to 1 and returned start=0, so the span ran off the end while
    # being flagged disjoint -- the caller then scrambles fewer bases than it
    # asked for, and the "length-matched" control is not length-matched.
    with pytest.raises(ValueError, match="longer than the sequence"):
        sample_control_span(5, 6, [], np.random.RandomState(0))


def test_control_span_can_be_placed_flush_against_the_end():
    # length 10 with a 5-long control and (0,5) taken leaves exactly one legal
    # start: 5. numpy's randint excludes its upper bound, so the source could
    # only ever draw 0..4 and reported "cannot place" for a placeable span.
    span = sample_control_span(length=10, total=5, spans=[(0, 5)], rng=np.random.RandomState(0))
    assert span.disjoint
    assert span.start == 5
    assert span.end == 10


def test_control_span_never_mislabels_the_fallback_draw():
    # The fallback returned disjoint=False without checking the draw it had just
    # made, so a span that WAS clear got reported as overlapping.
    spans = [(0, 4)]
    for seed in range(60):
        s = sample_control_span(
            length=10, total=3, spans=spans, rng=np.random.RandomState(seed), attempts=1
        )
        really = all(s.start + s.length <= a or s.start >= b for a, b in spans)
        assert s.disjoint == really, f"seed {seed}: flagged {s.disjoint}, actually {really}"
        assert s.end <= 10


def test_control_span_accepts_the_generator_this_package_uses_elsewhere():
    # np.random.default_rng is used in these very tests, but Generator has no
    # .randint at all -- passing one raised AttributeError.
    span = sample_control_span(
        length=1000, total=10, spans=[(100, 150)], rng=np.random.default_rng(0)
    )
    assert span.disjoint
    assert span.end <= 100 or span.start >= 150


# _draw_start promises [lo, hi] INCLUSIVE for each PRNG flavour it dispatches on,
# and the three spell that three ways: Generator.integers and RandomState.randint
# exclude `high`, random.Random.randint includes it. No test passed a
# random.Random, none checked a Generator's bounds, and sample_control_span
# always passes lo=0, so 9 mutants survived (#16): all five on the stdlib
# branch, two Generator off-by-ones, and a dropped `lo` in both numpy branches.
_EVERY_PRNG_FLAVOUR = pytest.mark.parametrize(
    "make_rng",
    [np.random.default_rng, np.random.RandomState, random.Random],
    ids=["numpy-Generator", "numpy-RandomState", "stdlib-Random"],
)


@_EVERY_PRNG_FLAVOUR
def test_draw_start_draws_every_value_from_lo_to_hi_and_nothing_else(make_rng):
    # lo > 0 on purpose. sample_control_span only ever passes lo=0, where a call
    # that drops `lo` (`randint(hi + 1)` draws from [0, hi]) is identical, so the
    # public API cannot see a dropped `lo`.
    rng = make_rng(0)
    draws = [_draw_start(rng, 3, 5) for _ in range(200)]
    # A set, not a seeded sequence: numpy does not freeze Generator streams and
    # CPython does not freeze randint, so this must not hang on one stream; 200
    # draws miss one of three values with probability < 1e-34. Both ends
    # reached, nothing outside: an exclusive `hi` loses 5, a dropped `lo` adds
    # 0..2, one step past `hi` adds 6.
    assert set(draws) == {3, 4, 5}
    # A Python int, not a numpy scalar, whichever flavour drew it.
    assert {type(d) for d in draws} == {int}
    # lo == hi: an exclusive draw over that range is empty and raises.
    # sample_control_span asks for it whenever the control spans the sequence.
    assert [_draw_start(rng, 4, 4) for _ in range(20)] == [4] * 20


@_EVERY_PRNG_FLAVOUR
def test_every_prng_flavour_can_place_a_control_span_flush_against_the_end(make_rng):
    # test_control_span_can_be_placed_flush_against_the_end checks RandomState
    # only. With (0, 5) taken, 5 is the only clear start in a length-10 sequence;
    # a draw that excludes its upper bound never reaches it, and once every
    # attempt misses, the fallback reports an overlapping start. attempts=200 so
    # this does not hang on one stream either: an inclusive draw misses 5 on all
    # 201 draws with probability (5/6)**201 < 1e-15.
    span = sample_control_span(length=10, total=5, spans=[(0, 5)], rng=make_rng(0), attempts=200)
    assert span == ControlSpan(5, 5, True)


# sample_control_span's tests sat far from its edges: no control of length 1 or
# of the whole sequence, no real span starting exactly where a control would
# end, no case where 0 was the only clear start, and nothing that counted its
# draws, so 6 mutants survived (#16): both refusal thresholds one step off, `<=`
# made `<` in the overlap test, start 0 dropped from the loop's draws or from
# the fallback's, and the default of 50 attempts made 51.


@_EVERY_PRNG_FLAVOUR
def test_a_control_of_length_one_is_the_shortest_accepted(make_rng):
    # length 1, total 1: the only start is 0, so the result is exact on any stream.
    assert sample_control_span(1, 1, [], make_rng(0)) == ControlSpan(0, 1, True)
    with pytest.raises(ValueError) as exc:
        sample_control_span(1, 0, [], make_rng(0))
    assert str(exc.value) == "control span length must be positive, got 0"


@_EVERY_PRNG_FLAVOUR
def test_a_control_as_long_as_the_sequence_is_accepted_and_one_longer_is_not(make_rng):
    # total == length leaves exactly one start, 0; the refusal starts one past it.
    assert sample_control_span(5, 5, [], make_rng(0)) == ControlSpan(0, 5, True)
    with pytest.raises(ValueError) as exc:
        sample_control_span(5, 6, [], make_rng(0))
    assert str(exc.value) == (
        "control span length 6 is longer than the sequence (5), so no placement "
        "fits; the source clamped the range and returned a span running off the "
        "end, flagged as if it were valid."
    )


@_EVERY_PRNG_FLAVOUR
def test_a_control_can_end_exactly_where_a_real_span_starts(make_rng):
    # Spans are half-open: [0, 5) and [5, 10) share no base. With (5, 10) taken,
    # 0 is the only clear start, and it is also the lowest start there is, so this
    # fails if the overlap test counts touching as overlapping or if the draws
    # never reach 0. attempts=200 as in the flush-at-the-end test: an inclusive
    # draw misses 0 on all 201 draws with probability (5/6)**201 < 1e-15.
    span = sample_control_span(length=10, total=5, spans=[(5, 10)], rng=make_rng(0), attempts=200)
    assert span == ControlSpan(0, 5, True)


class _RecordingRandom(random.Random):
    """A stdlib PRNG that logs each randint(a, b) it serves and what it drew.

    CPython does not freeze randint's stream, so these tests pin the requests,
    which are exact, and read the drawn values back rather than hardcoding them.
    """

    def __init__(self, seed):
        super().__init__(seed)
        self.asked = []
        self.drawn = []

    def randint(self, a, b):
        drawn = super().randint(a, b)
        self.asked.append((a, b))
        self.drawn.append(drawn)
        return drawn


def test_a_control_span_draws_attempts_plus_one_starts_from_the_whole_range():
    # (0, 10) covers the sequence, so no start is clear: every attempt misses and
    # the fallback draw is what comes back, flagged as overlapping. Each draw is
    # over every legal start, [0, length - total], and there are exactly
    # attempts + 1 of them, with attempts defaulting to 50.
    rng = _RecordingRandom(0)
    span = sample_control_span(length=10, total=5, spans=[(0, 10)], rng=rng)
    assert rng.asked == [(0, 5)] * 51
    assert span == ControlSpan(rng.drawn[-1], 5, False)

    rng = _RecordingRandom(0)
    span = sample_control_span(length=10, total=5, spans=[(0, 10)], rng=rng, attempts=3)
    assert rng.asked == [(0, 5)] * 4
    assert span == ControlSpan(rng.drawn[-1], 5, False)

    # Positive control: with a clear start available, the search stops at the
    # first draw that lands on it, and reports it as clear.
    rng = _RecordingRandom(0)
    span = sample_control_span(length=10, total=5, spans=[(5, 10)], rng=rng)
    assert span == ControlSpan(0, 5, True)
    assert rng.drawn.index(0) == len(rng.drawn) - 1
    assert rng.asked == [(0, 5)] * len(rng.drawn)


# _connected_to_last is invisible through dinucleotide_shuffle. When the drawn
# last edges do not all lead to the last base, the walk that follows strands
# before it uses every edge, fails its own check, and the attempt fails just as
# a False here would have made it. When each attempt had its own PRNG the output
# was the same either way: a helper that always said True left every seed of
# every pinned shuffle unchanged, and 5 of its mutants survived (3 equivalent: None for False where
# only truthiness is read) and 4 more hung (#16). It is therefore tested
# directly: its answer, and how many sweeps it takes.


@pytest.mark.parametrize(
    "order, sweeps",
    [
        # Each pass reaches one more vertex back along A -> C -> G -> T: G, then
        # C, then A, then a pass that changes nothing. Plus the pass that builds
        # the table and the final all(): 1 + 4 + 1.
        (["A", "C", "G", "T"], 6),
        # The same chain listed from the last base outwards settles in one pass,
        # plus the pass that confirms it: 1 + 2 + 1.
        (["G", "C", "A", "T"], 4),
    ],
)
def test_connectivity_runs_to_a_fixed_point_and_stops(order, sweeps):
    verts = _SweepCountingVerts(order, cap=10)
    assert _connected_to_last("T", {"A": "C", "C": "G", "G": "T"}, verts) is True
    assert verts.sweeps == sweeps


def test_connectivity_is_false_when_a_last_edge_cycles_away_from_the_last_base():
    # A -> C -> A never reaches T, so the walk would strand.
    verts = _SweepCountingVerts(["A", "C", "G", "T"], cap=10)
    assert _connected_to_last("T", {"A": "C", "C": "A", "G": "T"}, verts) is False
    # Positive control: redirect C's last edge onto the path to T.
    verts = _SweepCountingVerts(["A", "C", "G", "T"], cap=10)
    assert _connected_to_last("T", {"A": "C", "C": "G", "G": "T"}, verts) is True


def test_connectivity_counts_only_the_last_base_and_listed_vertices_as_reachable():
    # "ACAT": T occurs only at the end, has no out-edges and so is not a vertex;
    # it is reachable because it is `last`. An edge to a base that is neither a
    # vertex nor `last` reaches nothing.
    verts = _SweepCountingVerts(["A", "C"], cap=10)
    assert _connected_to_last("T", {"A": "C", "C": "T"}, verts) is True
    verts = _SweepCountingVerts(["A", "C"], cap=10)
    assert _connected_to_last("T", {"A": "C", "C": "N"}, verts) is False


# dinucleotide_counts was only ever compared with itself (the shuffle's counts
# against the input's), so a count that added 2, set 1, read three bases or ran
# one step past the end changed both sides alike and 4 mutants survived (#16).
# Its answers are pinned by hand here.
def test_dinucleotide_counts_are_counted_by_hand():
    # "AACGAAA": AA at 0, 4 and 5; AC, CG and GA once each. The repeated AA
    # tells += 1 from = 1 or += 2; the run to the last pair tells a range one
    # short; nothing shorter or longer than a pair is a key.
    counts = dinucleotide_counts("AACGAAA")
    assert counts == {"AA": 3, "AC": 1, "CG": 1, "GA": 1}
    assert list(counts) == ["AA", "AC", "CG", "GA"]  # first-seen order
    assert type(counts) is dict  # not the defaultdict it is built in
    # A pair is the shortest input with a count; below that there is none.
    assert dinucleotide_counts("AC") == {"AC": 1}
    assert dinucleotide_counts("A") == {}
    assert dinucleotide_counts("") == {}


# knockout_span's tests used a span in the middle and matched its refusal on a
# substring, so a span may not start at 0 or end at the last base and the inner
# shuffle's attempt count could be dropped, and 4 mutants survived (#16).
@pytest.mark.parametrize(
    ("start", "end", "seed", "expected"),
    [
        # From the first base: start == 0 is inside the sequence.
        (0, 12, 1, ShuffleResult("ACGCACGTTGTA" + SEQ[12:], True, 4)),
        # To the last base: end == len(seq) is inside it (the span is half-open).
        (17, 29, 0, ShuffleResult(SEQ[:17] + "TGCATACGCAGG", True, 1)),
        # The whole sequence is the same draw as shuffling it directly.
        (0, 29, 1, ShuffleResult("ATGCGTACAAGCGTTGCACACGTTTACGG", True, 2)),
        # An inner shuffle that came back unchanged is reported unchanged, with
        # the attempts it took, not dressed up as a knockout. ACGTTGCA has one
        # walk, itself, found on attempt 2. ((0, 12, 3) was pinned here at 3
        # attempts, but that span reshuffles: the walk had rebuilt the input.)
        (4, 12, 0, ShuffleResult(SEQ, False, 2)),
    ],
    ids=["from-first-base", "to-last-base", "whole-sequence", "inner-unchanged"],
)
def test_knockout_span_is_pinned_at_both_ends(start, end, seed, expected):
    assert len(SEQ) == 29
    res = knockout_span(SEQ, start, end, seed=seed)
    assert res == expected
    # The scrambled span is exactly the inner shuffle of that slice, seed for seed.
    inner = dinucleotide_shuffle(SEQ[start:end], seed)
    assert res == ShuffleResult(
        SEQ[:start] + inner.sequence + SEQ[end:], inner.changed, inner.attempts
    )


@pytest.mark.parametrize(
    ("start", "end"),
    [(-1, 12), (5, 30), (7, 7), (12, 5)],
    ids=["before-the-start", "past-the-end", "empty", "reversed"],
)
def test_knockout_span_refuses_a_span_outside_the_sequence_by_its_bounds(start, end):
    with pytest.raises(ValueError) as exc:
        knockout_span(SEQ, start, end, seed=0)
    assert str(exc.value) == f"span [{start}, {end}) is not inside a sequence of length 29"
    # Positive control: the widest legal span, [0, 29), is accepted.
    assert knockout_span(SEQ, 0, 29, seed=0) == dinucleotide_shuffle(SEQ, 0)


# confirm_knockout's three clauses were tested well inside each one, so `>=`
# for `>` in any of them survived (#16). Each strict inequality is tested at
# its boundary, where it says no, and one float step past it, where it says yes.
def test_confirmation_is_strict_at_each_of_its_three_boundaries():
    control = _gd(0.05, -0.05, 0.15)
    up = np.nextafter
    # A pooled mean of exactly 0 is no drop, even with an interval above zero
    # (a percentile interval need not contain its mean).
    assert confirm_knockout(_gd(0.0, 0.01, 0.5), _gd(-0.1, -0.2, 0.0)) == NOT_CONFIRMED
    assert confirm_knockout(_gd(up(0.0, 1), 0.01, 0.5), _gd(-0.1, -0.2, 0.0)) == CONFIRMED
    # An interval whose lower bound is exactly 0 touches zero.
    assert confirm_knockout(_gd(0.3, 0.0, 0.5), control) == NOT_CONFIRMED
    assert confirm_knockout(_gd(0.3, up(0.0, 1), 0.5), control) == CONFIRMED
    # A drop exactly equal to the control's is no larger than it.
    assert confirm_knockout(_gd(0.3, 0.1, 0.5), _gd(0.3, 0.1, 0.5)) == NOT_CONFIRMED
    assert confirm_knockout(_gd(up(0.3, 1), 0.1, 0.5), _gd(0.3, 0.1, 0.5)) == CONFIRMED
    # The clauses are joined by AND: each one false on its own is enough.
    assert confirm_knockout(_gd(-0.3, 0.1, 0.5), _gd(-0.5, -0.6, -0.4)) == NOT_CONFIRMED
    assert confirm_knockout(_gd(0.3, -0.1, 0.5), control) == NOT_CONFIRMED
    assert confirm_knockout(_gd(0.3, 0.1, 0.5), _gd(0.4, 0.2, 0.6)) == NOT_CONFIRMED
    # The verdicts are the two module constants, spelled as published.
    assert (CONFIRMED, NOT_CONFIRMED) == ("confirmed", "not-confirmed")


# GroupedDelta had the hole AurocCI had (#16): it took any three numbers, so a
# real -0.10..0.40 interval passed with its bounds swapped excluded zero and
# confirm_knockout CONFIRMED a knockout whose interval straddles zero.
@pytest.mark.parametrize(
    ("mean", "lo", "hi"),
    [
        (0.3, 0.40, -0.10),  # bounds swapped
        (np.nan, np.nan, np.nan),
        (0.3, np.nan, 0.5),
        (0.3, 0.1, np.nan),
        (np.nan, 0.1, 0.5),
        # Infinite values satisfy lo <= hi: GroupedDelta(inf, 0.1, 0.5) was
        # CONFIRMED (review, #42).
        (np.inf, 0.1, 0.5),
        (0.3, 0.1, np.inf),
        (0.3, -np.inf, 0.5),
    ],
    ids=[
        "swapped",
        "all-nan",
        "nan-lo",
        "nan-hi",
        "nan-mean",
        "inf-mean",
        "inf-hi",
        "minus-inf-lo",
    ],
)
def test_a_grouped_delta_with_lo_above_hi_or_a_non_finite_value_is_refused(mean, lo, hi):
    with pytest.raises(ValueError) as exc:
        GroupedDelta(mean, lo, hi, 12)
    assert str(exc.value) == (
        f"GroupedDelta needs finite values with lo <= hi; got mean={mean}, lo={lo}, hi={hi}"
    )
    # Positive control: the same interval the right way round is accepted and
    # is not confirmed, because it straddles zero.
    ok = GroupedDelta(0.3, -0.10, 0.40, 12)
    assert not ok.excludes_zero
    assert confirm_knockout(ok, _gd(0.05, -0.05, 0.15)) == NOT_CONFIRMED
    # A zero-width interval (every resample agreed) is still an interval.
    assert GroupedDelta(0.75, 0.75, 0.75, 1).excludes_zero


@pytest.mark.parametrize(
    ("position", "bad"),
    [(0, np.nan), (0, np.inf), (1, -np.inf), (1, np.nan)],
    ids=["real-nan", "real-inf", "ko-minus-inf", "ko-nan"],
)
def test_non_finite_scores_are_refused_by_name(position, bad):
    # Regression (#16): one inf score came back as GroupedDelta(inf, 4.84375,
    # nan), which confirm_knockout CONFIRMED; one NaN came back all-NaN. The
    # bootstrap of a non-finite delta is not an interval.
    scores = [list(_REAL), list(_KO)]
    scores[position][3] = bad
    with pytest.raises(ValueError) as exc:
        grouped_delta_ci(*scores, _FAMILY)
    name = ("real", "ko")[position]
    assert str(exc.value) == (
        f"{name} has NaN or infinite values; the interval of a non-finite delta is not a measurement"
    )
    # Positive control: the same rows, finite, give the pinned interval.
    assert grouped_delta_ci(_REAL, _KO, _FAMILY) == _PINNED


# --- #39: positions and counts are integers, checked at the entry by name. ---
def _not_an_integer(name, value):
    return (
        "^"
        + re.escape(
            f"{name} must be an integer, got {type(value).__name__} {value!r}; "
            f"positions and counts are not rounded or truncated"
        )
        + "$"
    )


@pytest.mark.parametrize(
    ("start", "end", "named"),
    [
        (2.0, 5.0, "start"),  # the issue's own repro: start is checked first
        (2, 5.0, "end"),
        (np.float64(2.0), 5, "start"),
        (2, np.float64(5.0), "end"),
        (2.5, 5, "start"),
        ("2", 5, "start"),
        (2, np.array([5]), "end"),
    ],
    ids=[
        "both-floats",
        "float-end",
        "np.float64-start",
        "np.float64-end",
        "fractional",
        "str",
        "1-element-array",
    ],
)
def test_knockout_span_refuses_a_non_integer_bound_by_name(start, end, named):
    # Regression (#39): the bounds check compares floats happily, so 2.0 passed
    # it and the slice raised Python's own "slice indices must be integers"
    # TypeError, which names neither the argument nor knockout_span.
    bad = start if named == "start" else end
    with pytest.raises(TypeError, match=_not_an_integer(named, bad)):
        knockout_span(SEQ, start, end, seed=0)
    # Positive control: the same span as Python ints, numpy integers or 0-d
    # integer arrays (np.searchsorted returns these) is the same knockout.
    expected = knockout_span(SEQ, 8, 20, seed=0)
    assert expected.changed
    assert knockout_span(SEQ, np.int64(8), np.intp(20), seed=0) == expected
    assert knockout_span(SEQ, np.array(8), np.array(20), seed=0) == expected


def test_dinucleotide_shuffle_refuses_a_non_integer_attempts_by_name():
    # Regression (#39): range(50.0) leaked Python's own TypeError.
    with pytest.raises(TypeError, match=_not_an_integer("attempts", 50.0)):
        dinucleotide_shuffle(SEQ, seed=0, attempts=50.0)
    # Positive control: an integer attempts, of either kind, is the same shuffle.
    expected = dinucleotide_shuffle(SEQ, seed=0, attempts=50)
    assert expected.changed
    assert dinucleotide_shuffle(SEQ, seed=0, attempts=np.int64(50)) == expected


@_EVERY_PRNG_FLAVOUR
@pytest.mark.parametrize(
    ("argument", "bad"),
    [("length", 10.0), ("length", 10.5), ("total", 3.0), ("total", 2.5), ("attempts", 5.0)],
    ids=["whole-length", "fractional-length", "whole-total", "fractional-total", "attempts"],
)
def test_sample_control_span_refuses_a_non_integer_size_by_name(make_rng, argument, bad):
    # Regression (#39): under random.Random a float length or total leaked
    # randint's own TypeError; under numpy it was SILENTLY accepted, returning
    # ControlSpan(length=2.5), or drawing from a range numpy truncated.
    args = {"length": 10, "total": 3, "attempts": 5}
    args[argument] = bad
    with pytest.raises(TypeError, match=_not_an_integer(argument, bad)):
        sample_control_span(args["length"], args["total"], [(0, 2)], make_rng(0), args["attempts"])
    # Positive control: integers, Python or numpy, place the same span from the
    # same seed, and it is a span of whole positions.
    expected = sample_control_span(10, 3, [(0, 2)], make_rng(0), 5)
    assert expected.disjoint
    assert {type(expected.start), type(expected.length)} == {int}
    got = sample_control_span(np.int64(10), np.int32(3), [(0, 2)], make_rng(0), np.int8(5))
    assert got == expected
    assert {type(got.start), type(got.length)} == {int}


@pytest.mark.parametrize(
    "rng",
    [object(), None, 42],
    ids=["object", "None", "a-seed-not-an-rng"],
)
def test_an_unsupported_rng_is_refused_by_naming_the_supported_ones(rng):
    # Regression (#39): an rng with none of the three protocols fell through to
    # `rng.randint` and leaked a bare AttributeError naming none of them.
    msg = (
        "^rng must be a numpy.random.Generator, numpy.random.RandomState or "
        f"random.Random, got {re.escape(type(rng).__name__)}$"
    )
    with pytest.raises(TypeError, match=msg):
        sample_control_span(10, 3, [], rng)
    # The helper refuses it directly too, at bounds its caller never passes.
    with pytest.raises(TypeError, match=msg):
        _draw_start(rng, 3, 5)
    # Positive control: each supported flavour places the span.
    for make_rng in (np.random.default_rng, np.random.RandomState, random.Random):
        assert sample_control_span(10, 3, [], make_rng(0)).disjoint


@pytest.mark.parametrize(
    ("argument", "bad"),
    [("n", 100.0), ("n", 2.5), ("min_groups", 5.0)],
    ids=["whole-n", "fractional-n", "min_groups"],
)
def test_grouped_delta_ci_refuses_a_non_integer_count_by_name(argument, bad):
    # Regression (#39): a float n leaked range()'s TypeError; a float
    # min_groups was accepted as a threshold no integer count can equal.
    with pytest.raises(TypeError, match=_not_an_integer(argument, bad)):
        grouped_delta_ci(_REAL, _KO, _FAMILY, **{argument: bad})
    # Positive control: the same counts as integers give the pinned interval.
    assert grouped_delta_ci(_REAL, _KO, _FAMILY, n=np.int64(2000), min_groups=np.int64(5)) == (
        _PINNED
    )


@pytest.mark.parametrize("n", [0, -3])
def test_grouped_delta_ci_refuses_a_non_positive_resample_count(n):
    # Regression (#39): bootstrap_auroc, ablation_control and paired_delta_auroc
    # refuse n < 1 (#16); grouped_delta_ci did not, and np.percentile([]) leaked
    # IndexError.
    with pytest.raises(ValueError, match=rf"^n must be at least 1 resample, got {n}$"):
        grouped_delta_ci(_REAL, _KO, _FAMILY, n=n)
    # Positive control: the smallest valid n runs, and its interval is the one
    # resample's mean, so it has zero width.
    one = grouped_delta_ci(_REAL, _KO, _FAMILY, n=1)
    assert one.lo == one.hi
    assert one.n_groups == 12


# --- A seed random.Random accepts but the retry could not add to. Each failed
# attempt reseeded from `seed + 7919 * k`; a str, bytes or None seed passed the
# first attempt and broke the first retry with Python's own TypeError
# ("can only concatenate str (not "int") to str"). This sequence's last base
# occurs once, so seeds 3 and 1.5 both need retries (5 and 2 attempts).
_NEEDS_A_RETRY = "AGACACCCGCAACACCGAGCT"


def _random_takes(seed) -> bool:
    try:
        random.Random(seed)
    except TypeError:
        return False
    return True


@pytest.mark.parametrize("seed", ["x", b"x", bytearray(b"x"), None], ids=repr)
def test_a_seed_random_accepts_survives_the_retry(seed):
    if not _random_takes(seed):
        # Python 3.10's random.Random hashes a bytearray and refuses it; 3.11+
        # takes it. Which seeds work is the PRNG's call, so this one is left
        # to it, and the shuffle refuses it with the PRNG's own error.
        with pytest.raises(TypeError, match="unhashable type: 'bytearray'"):
            dinucleotide_shuffle(_NEEDS_A_RETRY, seed)
        return
    # Regression: TypeError from `seed + 7919 * (attempt + 1)`, the old reseed.
    out = dinucleotide_shuffle(_NEEDS_A_RETRY, seed)
    assert dinucleotide_counts(out.sequence) == dinucleotide_counts(_NEEDS_A_RETRY)
    assert out.changed == (out.sequence != _NEEDS_A_RETRY)
    if seed is not None:  # None asks random.Random for fresh entropy, by design
        assert out.attempts > 1  # the retry was actually reached
        assert dinucleotide_shuffle(_NEEDS_A_RETRY, seed) == out
    # Through knockout_span, which hands its seed straight to the shuffle.
    ko = knockout_span("TT" + _NEEDS_A_RETRY + "TT", 2, 2 + len(_NEEDS_A_RETRY), seed)
    assert ko.sequence[:2] == ko.sequence[-2:] == "TT"
    if seed is not None:
        assert ko.sequence[2:-2] == out.sequence
    # Positive control: a number seed retries too, pinned.
    assert dinucleotide_shuffle(_NEEDS_A_RETRY, 3) == ShuffleResult(
        "ACGAGCAAGACCCGCACACCT", True, 5
    )
    assert dinucleotide_shuffle(_NEEDS_A_RETRY, 1.5) == ShuffleResult(
        "ACCGCAGACAAGACGCCCACT", True, 2
    )
    # A str seed that never needs a retry shuffles as it always did.
    assert dinucleotide_shuffle("ACGTTGCA" * 5, "x") == ShuffleResult(
        "ACGTTGTGTTTTGTTGCAACAACGCACGTGCACGCGCAAA", True, 1
    )


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: float("nan"), id="float"),
        pytest.param(lambda: np.float64("nan"), id="np.float64"),
        pytest.param(lambda: np.float32("nan"), id="np.float32"),
        pytest.param(lambda: complex(float("nan"), 0.0), id="complex"),
        pytest.param(lambda: decimal.Decimal("NaN"), id="Decimal-NaN"),
        pytest.param(lambda: decimal.Decimal("sNaN"), id="Decimal-sNaN"),
    ],
)
def test_a_nan_seed_is_refused_by_name(make):
    # random.Random seeds a number from its hash, and from Python 3.10 a NaN
    # hashes by object identity: the same seed gave a different shuffle on
    # each call, depending on where the NaN sat in memory (the numerics
    # audit's 20 NaNs gave 5-6 shuffles on one CI run and 1 on the next).
    # Which other NaNs random.Random takes depends on the Python (3.10 takes
    # all but sNaN), so every one is refused, before any draw, naming seed.
    # Positive controls: a finite float and an infinity (hashed by value)
    # shuffle reproducibly, an infinity in a fresh object too.
    assert dinucleotide_shuffle(_NEEDS_A_RETRY, 1.5) == ShuffleResult(
        "ACCGCAGACAAGACGCCCACT", True, 2
    )
    inf = dinucleotide_shuffle(_NEEDS_A_RETRY, float("inf"))
    assert dinucleotide_shuffle(_NEEDS_A_RETRY, float("1e999")) == inf
    for seq in (_NEEDS_A_RETRY, "AC"):  # a span too short to shuffle as well
        with pytest.raises(ValueError, match=r"^seed is .*NaN seed hashes by object identity"):
            dinucleotide_shuffle(seq, make())
    with pytest.raises(ValueError, match=r"^seed is "):
        knockout_span("TT" + _NEEDS_A_RETRY + "TT", 2, 2 + len(_NEEDS_A_RETRY), make())


@pytest.mark.parametrize("seed", [np.int64(3), np.int32(3), np.uint8(3)], ids=repr)
def test_a_numpy_integer_seed_shuffles_as_the_same_int_does(seed):
    # Regression (review, #44): the reseed fix used the seed unchanged only if
    # it was a Python int or float, and numpy integers are neither, so on
    # Python 3.10 -- whose random.Random takes any hashable -- np.int64(3)
    # retried from an unrelated 64-bit draw where it used to shuffle exactly
    # as 3 does; and in its own type `np.uint8(3) + 7919` overflowed, so a
    # narrow numpy integer crashed the retry even before. 3.11+ refuses numpy
    # scalars as seeds, before and after.
    if not _random_takes(seed):
        with pytest.raises(TypeError, match="The only supported seed types are"):
            dinucleotide_shuffle(_NEEDS_A_RETRY, seed)
        return
    assert dinucleotide_shuffle(_NEEDS_A_RETRY, seed) == dinucleotide_shuffle(
        _NEEDS_A_RETRY, int(seed)
    )
    # Positive control: the int itself is still pinned.
    assert dinucleotide_shuffle(_NEEDS_A_RETRY, 3) == ShuffleResult(
        "ACGAGCAAGACCCGCACACCT", True, 5
    )


# --- Group membership is np.unique's own, over every element. ---------------
# grouped_delta_ci counted families with np.unique but collected each family's
# rows with `groups == g` and np.where(...)[0], then looked the drawn label up in
# a dict. Those three disagree with np.unique wherever equality is not identity
# or the input is not 1-D.


def test_rows_with_a_nan_family_label_form_one_family_as_np_unique_counts_them():
    # Regression: np.unique collapses every NaN label into one family (and
    # counts it in n_groups), but `groups == nan` is False everywhere and the
    # drawn NaN never equals the dict's NaN key, so the first resample that drew
    # it leaked a bare KeyError: nan. The rows are now that one family.
    real = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 100.0, 100.0]
    ko = [0.0] * 8
    labelled = grouped_delta_ci(real, ko, [0, 1, 2, 3, 4, 5, 6, 6], n=200, min_groups=1)
    # np.unique sorts NaN last, where 6 sorts, so the families are drawn in
    # the same order and the interval is the same, bit for bit.
    nan = float("nan")
    assert grouped_delta_ci(real, ko, [0, 1, 2, 3, 4, 5, nan, nan], n=200, min_groups=1) == (
        labelled
    )
    assert labelled.n_groups == 7
    # Positive control: the NaN family is resampled, not dropped. Without its
    # two 100s every resample mean is at most 6.
    assert labelled.hi > 6


@pytest.mark.parametrize("shape", [(15, 2), (2, 15), (5, 3, 2)], ids=["n-by-2", "2-by-n", "3-d"])
def test_a_multidimensional_input_is_resampled_by_element_as_it_is_counted(shape):
    # Regression: n_groups and the mean already took every element as an
    # observation, but np.where(groups == g)[0] returned only the ROW index of
    # each match, so a resample drew whole rows -- a row holding two families
    # was drawn for each -- and the interval described neither reading.
    real, ko, family = (np.reshape(v, shape) for v in (_REAL, _KO, _FAMILY))
    assert grouped_delta_ci(real, ko, family) == _PINNED


def test_a_column_vector_and_a_scalar_are_observations_too():
    # Positive control: an (n, 1) column -- df[["score"]].to_numpy() -- was
    # already right, since its row index is its element index; it still is.
    col = [np.reshape(v, (-1, 1)) for v in (_REAL, _KO, _FAMILY)]
    assert grouped_delta_ci(*col) == _PINNED
    # Regression: a 0-d input is one observation, as the 1-element list is,
    # where it leaked numpy's "Calling nonzero on 0d arrays is not allowed".
    one = GroupedDelta(0.75, 0.75, 0.75, 1)
    assert grouped_delta_ci(1.0, 0.25, "solo", min_groups=1) == one
    assert grouped_delta_ci([1.0], [0.25], ["solo"], min_groups=1) == one


@pytest.mark.parametrize("seq", [SEQ, "AC"], ids=["attempted", "too-short-to-attempt"])
@pytest.mark.parametrize("attempts", [-1, -50, np.int64(-3)], ids=repr)
def test_a_negative_attempt_budget_is_refused_not_reported_as_a_count(seq, attempts):
    # Regression: range() of a negative number is empty, so the shuffle made no
    # attempt and returned ShuffleResult(seq, False, attempts=-1), whose
    # require_changed() then blamed the sequence for failing "after -1 attempts".
    with pytest.raises(ValueError) as exc:
        dinucleotide_shuffle(seq, seed=0, attempts=attempts)
    assert str(exc.value) == f"attempts must be 0 or more, got {attempts}"
    # Positive control: 0 is a budget of none, reported as none, and 1 is
    # enough for this seed's first-draw shuffle.
    assert dinucleotide_shuffle(seq, seed=0, attempts=0) == ShuffleResult(seq, False, 0)
    if seq == SEQ:
        assert dinucleotide_shuffle(SEQ, seed=0, attempts=1) == _SEQ_SEED0


# --- Invariants, table-driven. ------------------------------------------------
# Hypothesis is not a declared dependency (tests/test_properties.py is skipped
# without it), so the module's main invariants are checked here over fixed
# tables that run everywhere: every row is an input a caller could hold.


def _bases(n, alphabet="ACGT", seed=0):
    return "".join(random.Random(seed).choice(alphabet) for _ in range(n))


_SHUFFLE_TABLE = [
    SEQ,
    "ACG" * 40 + "T",  # last base once: most attempts fail the connectivity check
    _NEEDS_A_RETRY,
    "AAAAAAAA",  # homopolymer: one Eulerian path
    "ACGT",  # every base distinct: one Eulerian path
    "ACA",
    "ab" * 20,
    "acgtNNacgtACGTnn",  # case and N are bases like any other
    "αβγαβγδαβ",  # non-ASCII code points
    "🧬🦠🧬🧬🦠🦠🧬",  # astral-plane code points
    "éáéa",  # combining marks are code points of their own
    _bases(200),
    _bases(97, "AC", seed=1),
    _bases(64, "ACGTN", seed=2),
]
_SEEDS_TABLE = [0, 1, 2, 3, 17, 2**31 - 1, -5, 2**80, 1.5, "x", b"seed"]


@pytest.mark.parametrize("seq", _SHUFFLE_TABLE, ids=range(len(_SHUFFLE_TABLE)))
@pytest.mark.parametrize("seed", _SEEDS_TABLE, ids=repr)
def test_every_shuffle_is_an_eulerian_path_of_its_input(seq, seed):
    out = dinucleotide_shuffle(seq, seed)
    assert type(out.sequence) is str and len(out.sequence) == len(seq)
    # Same dinucleotides, so the same bases; the walk starts where the input
    # starts and, using every edge, ends where it ends.
    assert dinucleotide_counts(out.sequence) == dinucleotide_counts(seq)
    assert sorted(out.sequence) == sorted(seq)
    assert out.sequence[0] == seq[0] and out.sequence[-1] == seq[-1]
    assert out.changed == (out.sequence != seq)
    assert 1 <= out.attempts <= 50
    assert dinucleotide_shuffle(seq, seed) == out
    if not out.changed:
        with pytest.raises(ValueError, match="returned the input unchanged"):
            out.require_changed()
    else:
        assert out.require_changed() is out


@pytest.mark.parametrize("seq", ["ACGT", "ACGTN", "αβγδ", "AAAAAAAA", "AAAAC"])
def test_a_sequence_with_one_eulerian_path_is_never_reported_changed(seq):
    # Distinct bases, a homopolymer, or a run that leaves its base once, admit
    # exactly one walk: the input. No seed may report it changed. ("AAAAC" must
    # draw A -> C as A's last edge, 1 time in 4, so it may take a few attempts.)
    for seed in range(25):
        out = dinucleotide_shuffle(seq, seed)
        assert (out.sequence, out.changed) == (seq, False)
        assert 1 <= out.attempts <= 50


def _name(value):
    """A test name without a backslash (tests/test_mutmut_copy.py says why)."""
    return ascii(value).replace("\\", "/")


@pytest.mark.parametrize("seq", ["", "A", "AC", "🧬🦠"], ids=_name)
def test_below_three_nothing_is_attempted_for_any_budget(seq):
    for attempts in (0, 1, 50):
        assert dinucleotide_shuffle(seq, 0, attempts) == ShuffleResult(seq, False, 0)


def test_a_check_that_wrongly_says_connected_is_caught_by_the_walk(monkeypatch):
    # _connected_to_last is the shuffle's first line of defence; the walk's
    # stranding check and the count re-check are its second. With the first
    # always saying yes, each draw it should have refused strands the walk,
    # which fails the attempt just as the refusal does. (The stranded walk has
    # drawn its exits' order too, so the next attempt, and the output, differ.)
    # What may never come out is a walk that lost bases or a wrong `changed`.
    cases = [(seq, s) for seq in (SEQ, "ACG" * 40 + "T", _NEEDS_A_RETRY) for s in range(6)]
    honest = [dinucleotide_shuffle(seq, seed) for seq, seed in cases]
    assert {r.attempts for r in honest} != {1}  # refusals happened
    monkeypatch.setattr(sequence, "_connected_to_last", lambda *_: True)
    fooled = [dinucleotide_shuffle(seq, seed) for seq, seed in cases]
    assert {r.attempts for r in fooled} != {1}  # and the walk still failed attempts
    for (seq, _), r in zip(cases, fooled):
        assert dinucleotide_counts(r.sequence) == dinucleotide_counts(seq)
        assert len(r.sequence) == len(seq)
        assert r.changed == (r.sequence != seq)


def test_a_vertex_with_no_out_edges_refuses_every_attempt(monkeypatch):
    # Every vertex the graph lists has an out-edge, so this branch is reached
    # only if the vertex list and the graph disagree. If they ever do, every
    # attempt is refused and the input comes back flagged, not walked.
    vertices = sequence._vertices
    monkeypatch.setattr(sequence, "_vertices", lambda graph: [*vertices(graph), "Z"])
    assert dinucleotide_shuffle(SEQ, 0, attempts=7) == ShuffleResult(SEQ, False, 7)
    # Positive control: the real vertex list shuffles this seed at once.
    monkeypatch.setattr(sequence, "_vertices", vertices)
    assert dinucleotide_shuffle(SEQ, 0, attempts=7) == _SEQ_SEED0


_KNOCKOUT_SEQ = _bases(60, seed=3)


@pytest.mark.parametrize(
    ("start", "end"),
    [(0, 1), (0, 2), (0, 3), (5, 25), (30, 60), (59, 60), (0, 60), (12, 13), (20, 41)],
)
@pytest.mark.parametrize("seed", [0, 1, 7, "x"], ids=repr)
def test_every_knockout_scrambles_only_inside_its_span(start, end, seed):
    out = knockout_span(_KNOCKOUT_SEQ, start, end, seed)
    assert len(out.sequence) == len(_KNOCKOUT_SEQ)
    assert out.sequence[:start] == _KNOCKOUT_SEQ[:start]
    assert out.sequence[end:] == _KNOCKOUT_SEQ[end:]
    inner, orig = out.sequence[start:end], _KNOCKOUT_SEQ[start:end]
    assert dinucleotide_counts(inner) == dinucleotide_counts(orig)
    # The span's own first and last bases stay put, so the junctions with the
    # flanks -- dinucleotides that cross the span's edges -- are unchanged too.
    assert inner[0] == orig[0] and inner[-1] == orig[-1]
    assert dinucleotide_counts(out.sequence) == dinucleotide_counts(_KNOCKOUT_SEQ)
    assert out.changed == (out.sequence != _KNOCKOUT_SEQ)
    shuffled = dinucleotide_shuffle(orig, seed)
    assert (inner, out.changed, out.attempts) == (
        shuffled.sequence,
        shuffled.changed,
        shuffled.attempts,
    )


@_EVERY_PRNG_FLAVOUR
@pytest.mark.parametrize(
    ("length", "total", "spans"),
    [
        (1, 1, []),
        (10, 10, [(0, 1)]),
        (10, 3, [(0, 2), (8, 10)]),
        (10, 3, [(3, 7)]),
        (50, 5, [(0, 10), (15, 20), (30, 45)]),
        (50, 5, [(i, i + 1) for i in range(0, 50, 4)]),  # no clear start at all
        (1000, 30, [(100, 150), (900, 1000)]),
        (8, 2, np.array([[2, 4], [5, 7]])),  # spans as a (k, 2) array
    ],
    ids=range(8),
)
def test_every_control_span_fits_and_flags_itself_truthfully(make_rng, length, total, spans):
    for seed in range(10):
        got = sample_control_span(length, total, spans, make_rng(seed))
        assert type(got.start) is int and got.length == total
        assert 0 <= got.start and got.end <= length
        assert got.disjoint == all(got.end <= s or got.start >= e for s, e in spans)
        # Same seed, same placement.
        assert sample_control_span(length, total, spans, make_rng(seed)) == got


def test_spans_may_be_a_one_shot_iterator():
    # They are read once into a list, so a generator is checked against every
    # draw, not exhausted by the first.
    def gen():
        yield (0, 4)
        yield (6, 10)

    for seed in range(20):
        got = sample_control_span(10, 2, gen(), random.Random(seed), attempts=200)
        assert got == ControlSpan(4, 2, True)


@pytest.mark.parametrize(
    "relabel",
    [
        lambda g: g * 10 + 3,
        lambda g: g.astype(float) / 7,
        lambda g: np.array([f"fam{x:04d}" for x in g]),
        lambda g: np.where(g == max(_FAMILY), np.nan, g.astype(float)),  # NaN sorts last
    ],
    ids=["affine", "float", "str", "nan-for-the-largest"],
)
def test_an_order_preserving_relabelling_gives_the_same_interval(relabel):
    # Families are drawn by their position in np.unique's sorted labels, so any
    # relabelling that keeps that order and keeps families apart draws the same
    # rows on every resample.
    assert grouped_delta_ci(_REAL, _KO, relabel(np.array(_FAMILY))) == _PINNED


@pytest.mark.parametrize(
    "shape", [(30,), (30, 1), (1, 30), (6, 5), (5, 6), (2, 3, 5), (30, 1, 1)], ids=str
)
def test_the_interval_does_not_depend_on_the_shape_of_the_input(shape):
    real, ko, family = (np.reshape(v, shape) for v in (_REAL, _KO, _FAMILY))
    assert grouped_delta_ci(real, ko, family) == _PINNED


@pytest.mark.parametrize("n", [1, 2, 50, 400])
@pytest.mark.parametrize("seed", [0, 42, 2**32 - 1])
def test_every_interval_is_ordered_finite_and_moves_with_the_data(n, seed):
    got = grouped_delta_ci(_REAL, _KO, _FAMILY, n=n, seed=seed)
    assert got.lo <= got.hi and np.isfinite([got.mean, got.lo, got.hi]).all()
    assert got.mean == 89 / 30 and got.n_groups == len(set(_FAMILY))
    # A resample mean is a mean of deltas, so the interval sits inside them.
    deltas = np.subtract(_REAL, _KO)
    assert deltas.min() <= got.lo and got.hi <= deltas.max()
    # Swapping real and ko negates every delta, so mirrors the interval.
    swapped = grouped_delta_ci(_KO, _REAL, _FAMILY, n=n, seed=seed)
    assert swapped.mean == pytest.approx(-got.mean, abs=1e-12)
    assert (swapped.lo, swapped.hi) == pytest.approx((-got.hi, -got.lo), abs=1e-9)
    # Shifting every real score shifts every resample mean by the same amount.
    shifted = grouped_delta_ci(np.add(_REAL, 1000), _KO, _FAMILY, n=n, seed=seed)
    assert (shifted.mean, shifted.lo, shifted.hi) == pytest.approx(
        (got.mean + 1000, got.lo + 1000, got.hi + 1000), abs=1e-9
    )
    # A delta that is the same in every row leaves nothing to resample.
    flat = grouped_delta_ci(np.add(_KO, 2.5), _KO, _FAMILY, n=n, seed=seed)
    assert flat == GroupedDelta(2.5, 2.5, 2.5, 12)


_GRID = [-0.2, 0.0, 0.1, 0.3]


@pytest.mark.parametrize("p_mean", _GRID)
@pytest.mark.parametrize("p_lo", _GRID)
@pytest.mark.parametrize("c_mean", _GRID)
def test_confirmation_is_exactly_its_three_clauses_over_a_grid(p_mean, p_lo, c_mean):
    pooled = GroupedDelta(p_mean, p_lo, max(p_lo, 0.5), 12)
    control = GroupedDelta(c_mean, -1.0, 1.0, 12)
    expected = CONFIRMED if (p_mean > 0 and p_lo > 0 and p_mean > c_mean) else NOT_CONFIRMED
    assert confirm_knockout(pooled, control) == expected
    # Only the pooled interval's lower bound and the two means are read.
    wider = GroupedDelta(c_mean, -9.0, 9.0, 3)
    assert confirm_knockout(GroupedDelta(p_mean, p_lo, 9.0, 3), wider) == expected

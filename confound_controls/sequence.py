"""Sequence-level ablation: knock out a span, keep composition, say whether it worked.

Extracted from an internal project (byte-identical in a second one):
`aim3_shuffle_promoters.dinucl_shuffle`, `ig_knockout_ism.knockout_instance` /
`delta_ci`, and `cg_ism._nonoverlap_start`. `cg_ism`'s own docstring says it
"reuses ig_knockout_ism (knockout_instance, delta_ci)", so the reuse was
already explicit -- it just had nowhere to live.

## What changed: three silent fallbacks, all in the same direction

Each of these returned a plausible value on failure, and each failure makes an
ablation weaker or absent -- which reads as the model SURVIVING it, the most
reassuring answer available.

1. `dinucl_shuffle` ended with

       # deterministic fallback: identity preserves counts (rare; logged by caller)
       return seq

   An un-shuffleable sequence came back UNCHANGED. Downstream that is a
   knockout that knocked nothing out, indistinguishable from a real one.
   "Logged by caller" is a promise, not a mechanism.

2. `_nonoverlap_start` tried 50 times to place a length-matched control span
   clear of the real motif spans, then returned `rng.randint(0, hi)` regardless
   -- a control span that may OVERLAP the motifs, i.e. a partial real knockout
   masquerading as the negative control it is being compared against.

3. `delta_ci` resampled groups with no check that there were enough distinct
   groups for the interval to mean anything.

The dinucleotide-shuffle algorithm itself (Altschul-Erikson) is ported
unchanged, including the determinism fix its author found the hard way -- see
`_vertices`.
"""

from __future__ import annotations

import math
import numbers
import operator
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ._checks import as_index, as_seed, is_finite_number, refuse_complex, restore_and_check


def _require_str(seq, why: str) -> None:
    """Refuse a `seq` that is not a str, saying why the caller needs one."""
    if not isinstance(seq, str):
        raise TypeError(f"seq must be a str, got {type(seq).__name__}; {why}")


def dinucleotide_counts(seq: str) -> dict:
    # Only dinucleotide_shuffle refused a non-str seq (#16), but the counts it
    # checks itself against are keyed by the same two-character slices: a list
    # or array slice is unhashable and leaked Python's own TypeError, and a
    # tuple or bytes came back keyed by tuples or bytes. One refusal for both.
    _require_str(seq, "dinucleotides are counted as its two-character str slices")
    c: dict = defaultdict(int)
    for i in range(len(seq) - 1):
        c[seq[i : i + 2]] += 1
    return dict(c)


def _vertices(graph):
    """`list(graph)`, never `set(graph)`.

    dict key order is insertion order since 3.7, so it is derived from the
    sequence. Set iteration order depends on the per-process randomized hash of
    the string keys, which made `rng.choice`/`rng.shuffle` consume the PRNG in a
    different order across process invocations -- so the same `(seq, seed)`
    produced DIFFERENT shuffles run to run despite the PRNG being correctly
    seeded. Preserved verbatim from the source, which carries the same warning.
    """
    return list(graph)


def _connected_to_last(last, last_edges, verts) -> bool:
    """Altschul-Erikson connectivity: every vertex with out-edges reaches `last`."""
    intree = {v: False for v in verts}
    intree[last] = True
    changed = True
    while changed:
        changed = False
        for v in verts:
            if not intree[v] and v in last_edges and intree.get(last_edges[v], False):
                intree[v] = True
                changed = True
    return all(intree[v] for v in verts)


def _is_the_only_walk(graph, last, last_edges, verts) -> bool:
    """True when no draw can walk any path but the one `last_edges` gave.

    A walk is fixed by two draws: each base's last exit (a tree into `last`,
    `last_edges`) and the order of its other exits. Different draws of either,
    told apart by base, walk different strings. So the walk is the only one
    when (1) no base has two different exits left to order, and (2) no other
    last-exit tree exists. Any two such trees are joined by a chain that
    changes one base's last exit at a time, each step still a tree, so (2)
    holds when no single change is one. Moving v's last exit to w keeps a
    tree exactly when w's path to `last` does not pass through v.
    """
    for v in verts:
        exits = set(graph[v])
        if v in last_edges and graph[v].count(last_edges[v]) == 1:
            exits.discard(last_edges[v])  # its one copy leaves last
        if len(exits) > 1:
            return False
    for v, chosen in last_edges.items():
        for w in set(graph[v]) - {chosen}:
            while w not in (v, last):
                w = last_edges[w]
            if w == last:
                return False
    return True


@dataclass(frozen=True)
class ShuffleResult:
    """A shuffle attempt, and whether it actually changed anything.

    `changed` is the question the source could not answer. A shuffle that
    returns its input is not a shuffle, and every ablation built on it is inert.
    """

    sequence: str
    changed: bool
    attempts: int

    def require_changed(self) -> ShuffleResult:
        if not self.changed:
            raise ValueError(
                f"dinucleotide shuffle returned the input unchanged after "
                f"{self.attempts} attempts, so any ablation built on it is "
                f"inert and will report the model as surviving an ablation "
                f"that never happened. Short, low-complexity or homopolymeric "
                f"sequences often cannot be reshuffled at all."
            )
        return self


def _is_nan(x) -> bool:
    """True for every NaN a number type can hold: the one value unequal to itself."""
    # Deliberately self-compared: math.isnan misses Decimal and complex, and
    # cmath.isnan overflows on a huge int; `x != x` asks the type itself.
    try:
        return bool(x != x)  # noqa: PLR0124 - NaN is the value unequal to itself
    except ArithmeticError:  # decimal's signaling NaN refuses even to compare
        return True


# The seed types random.Random seeds by value, on every Python this supports.
_SEEDED_BY_VALUE = (type(None), int, float, str, bytes, bytearray)


def _by_value(seed):
    """`seed` as random.Random seeds it by value, never by `hash()`.

    Python 3.11+ refuses any seed outside `_SEEDED_BY_VALUE` with its own
    TypeError. Python 3.10 took any hashable and seeded it by `hash()`, with a
    DeprecationWarning: a tuple seed then followed PYTHONHASHSEED from one
    process to the next, and `np.int64(-1)`, whose hash is -2, shuffled unlike
    -1. There a numpy integer is the int it equals (#44), and anything else is
    refused as 3.11+ refuses it.
    """
    if isinstance(seed, _SEEDED_BY_VALUE) or sys.version_info >= (3, 11):
        return seed
    if isinstance(seed, numbers.Integral):
        return operator.index(seed)
    raise TypeError(
        "The only supported seed types are:\nNone, int, float, str, bytes, and bytearray."
    )


def _retry_prng(base, attempt: int) -> random.Random:
    """The PRNG of retry `attempt` (1, 2, ...): `base + 7919 * attempt`, exactly.

    A float seed is held as the exact Fraction of its value: in float
    arithmetic the sum rounded back to the seed once 7919 * attempt fell under
    half its spacing (from about 2**66), so every retry replayed the first
    attempt. random.Random seeds a float by its hash cast to an unsigned 64-bit
    int, and a Fraction hashes as the float of equal value does, so wherever
    the float sum was exact this is the PRNG it built.
    """
    seed = base + 7919 * attempt
    if isinstance(seed, Fraction):
        seed = hash(seed) % 2**64
    return random.Random(seed)


def dinucleotide_shuffle(seq: str, seed: int, attempts: int = 50) -> ShuffleResult:
    """Altschul-Erikson shuffle preserving exact dinucleotide counts.

    Composition and dinucleotide frequency are held fixed while order is
    destroyed, which is what makes it a control for "did the model read order,
    or just composition?".

    Returns a ShuffleResult -- check `.changed` (or call `.require_changed()`)
    before using the output as an ablation.
    """
    # The body only works on a str: it joins the walk into one and compares
    # dinucleotide counts with the input's. Nothing else was refused: a tuple
    # never matched its own counts and came back "unchanged" on every seed,
    # which require_changed() blamed on the sequence; a list, array or bytes
    # raised an unrelated TypeError mid-shuffle, or came back unchanged when
    # every draw was rejected (#16). Refuse anything else first.
    _require_str(seq, "the shuffle is assembled and returned as a str")
    attempts = as_index(attempts, "attempts")
    # range() of a negative budget is empty, so nothing was tried and the
    # result reported attempts=-1, which require_changed() blamed on the seq.
    if attempts < 0:
        raise ValueError(f"attempts must be 0 or more, got {attempts}")
    # random.Random seeds a number from its hash, and since Python 3.10 a NaN
    # hashes by object identity, so float("nan") gave a different shuffle from
    # one call to the next, and every retry (reseeded from NaN + 7919 * k, a
    # fresh NaN) another again. A NaN names no stream; refuse it by name.
    if isinstance(seed, numbers.Number) and _is_nan(seed):
        raise ValueError(
            f"seed is {seed!r}; a NaN seed hashes by object identity, so it "
            f"cannot reproduce a shuffle. Pass an int, a finite float, a str or bytes"
        )
    if len(seq) < 3:
        return ShuffleResult(seq, False, 0)

    seed = _by_value(seed)
    rng = random.Random(seed)
    # Each failed attempt reseeds from `base + 7919 * k`, the source's rule. It
    # added to the seed itself, so a str, bytes, bytearray or None seed, which
    # random.Random takes, passed the first attempt and broke the first retry
    # with Python's own TypeError. Such a seed is made a number once, here, by
    # random.Random itself, and so is an infinite one, which absorbed the
    # 7919 * k and replayed attempt 1 on every retry. An int is added to as it
    # is and a finite float exactly (_retry_prng), so both shuffle exactly as
    # before wherever the sum was exact.
    if isinstance(seed, int):
        base = seed
    elif isinstance(seed, float) and math.isfinite(seed):
        base = Fraction(seed)
    else:
        base = random.Random(seed).getrandbits(64)
    last = seq[-1]
    graph = defaultdict(list)
    for i in range(len(seq) - 1):
        graph[seq[i]].append(seq[i + 1])
    verts = _vertices(graph)

    for attempt in range(attempts):
        last_edges = {}
        ok = True
        for v in verts:
            if v == last:
                continue
            if not graph[v]:
                ok = False
                break
            last_edges[v] = rng.choice(graph[v])
        if not ok or not _connected_to_last(last, last_edges, verts):
            rng = _retry_prng(base, attempt + 1)
            continue

        edges = {v: list(succ) for v, succ in graph.items()}
        for v, w in last_edges.items():
            edges[v].remove(w)
            rng.shuffle(edges[v])
            edges[v].append(w)  # the chosen last-edge departs last
        for v, succ_edges in edges.items():
            if v not in last_edges:
                rng.shuffle(succ_edges)
        # The walk takes each list front to back. It took them with pop(0),
        # which moves every successor left behind: O(len**2 / |alphabet|).
        # Reversed once, the same order comes off the end, moving nothing.
        for succ_edges in edges.values():
            succ_edges.reverse()

        result = [seq[0]]
        cur = seq[0]
        for _ in range(len(seq) - 1):
            if not edges.get(cur):
                ok = False
                break
            nxt = edges[cur].pop()
            result.append(nxt)
            cur = nxt
        out = "".join(result)
        # A walk that rebuilt the input is a failed attempt while another draw
        # could walk elsewhere: it used to end the loop with attempts unspent,
        # so a span the next seed reshuffles came back changed=False and was
        # blamed on the sequence.
        if (
            ok
            and dinucleotide_counts(out) == dinucleotide_counts(seq)
            and (out != seq or _is_the_only_walk(graph, last, last_edges, verts))
        ):
            return ShuffleResult(out, out != seq, attempt + 1)
        rng = _retry_prng(base, attempt + 1)

    # The source returned `seq` here silently. It is still the only
    # count-preserving answer available -- but it is reported, not disguised.
    #
    # Reached whenever every attempt fails the connectivity check or walks back
    # to the input itself. That is NOT
    # rare: when the final base occurs once, the one edge into it must be drawn
    # as its predecessor's last edge, about 1 time in out-degree. "ACG"*40 + "T"
    # lands here for ~3 seeds in 10 (tests/test_sequence.py pins one). A shorter
    # probe once reported this line unreachable; it was not.
    return ShuffleResult(seq, False, attempts)


def knockout_span(seq: str, start: int, end: int, seed: int) -> ShuffleResult:
    """Scramble `seq[start:end]` in place; flanks stay byte-identical."""
    # The bounds check below compares floats happily, so 2.0 passed it and
    # then broke the slice with Python's own TypeError (#39).
    start = as_index(start, "start")
    end = as_index(end, "end")
    if not 0 <= start < end <= len(seq):
        raise ValueError(f"span [{start}, {end}) is not inside a sequence of length {len(seq)}")
    inner = dinucleotide_shuffle(seq[start:end], seed)
    return ShuffleResult(seq[:start] + inner.sequence + seq[end:], inner.changed, inner.attempts)


@dataclass(frozen=True)
class ControlSpan:
    start: int
    length: int
    disjoint: bool

    @property
    def end(self) -> int:
        return self.start + self.length

    def require_disjoint(self) -> ControlSpan:
        if not self.disjoint:
            raise ValueError(
                f"could not place a length-{self.length} control span clear of "
                f"the real spans; the returned start {self.start} OVERLAPS them, "
                f"so the 'random control' is a partial real knockout and will be "
                f"compared against itself. Use a longer sequence, a shorter "
                f"total, or accept it explicitly."
            )
        return self


def _draw_start(rng, lo: int, hi: int) -> int:
    """Draw an integer in [lo, hi] INCLUSIVE, whichever PRNG flavour was passed.

    The three PRNGs this package already uses disagree about the upper bound:
    numpy's RandomState.randint and Generator.integers EXCLUDE it, stdlib
    random.Random.randint INCLUDES it -- and Generator has no `.randint` at all.
    `rng.randint(0, hi)` therefore meant a different range for different callers
    and, under numpy, could never draw the last legal start.
    """
    if hasattr(rng, "integers"):  # numpy Generator
        return int(rng.integers(lo, hi + 1))
    if hasattr(rng, "random_sample"):  # numpy RandomState
        return int(rng.randint(lo, hi + 1))
    if hasattr(rng, "randint"):  # stdlib random.Random
        return int(rng.randint(lo, hi))
    # Anything else fell through to `rng.randint` and leaked a bare
    # AttributeError that did not say what an rng is expected to be (#39).
    raise TypeError(
        f"rng must be a numpy.random.Generator, numpy.random.RandomState or "
        f"random.Random, got {type(rng).__name__}"
    )


def _as_spans(spans) -> list[tuple[int, int]]:
    """`spans` as a list of (start, end) int pairs with start < end, or an
    error that names `spans`.

    `_clear` assumes exactly that, and the source only listed `spans` and left
    unpacking to `_clear`, after the first draw. So a bare (start, end) pair,
    None or BED strings leaked Python's own error, naming nothing, from a
    call that had already drawn from the caller's PRNG; and a span written
    (end, start) passed `_clear` for nearly every start, so a control inside
    it came back disjoint=True. An empty span (start == end) is refused like
    knockout_span refuses one: whether it is a point to avoid or nothing is
    the caller's call.
    """
    try:
        items = list(spans)
    except TypeError:
        raise TypeError(
            f"spans must be an iterable of (start, end) pairs, got {type(spans).__name__} {spans!r}"
        ) from None
    pairs = []
    for i, span in enumerate(items):
        hint = f"spans[{i}] must be a (start, end) pair, got {span!r}"
        try:
            s, e = span
        except TypeError as err:
            raise TypeError(
                f"{hint} ({err}); wrap a single span in a list: [(start, end)]"
            ) from None
        except ValueError as err:
            raise ValueError(f"{hint} ({err})") from None
        s = as_index(s, f"spans[{i}] start")
        e = as_index(e, f"spans[{i}] end")
        if s >= e:
            raise ValueError(
                f"spans[{i}] is [{s}, {e}), which is "
                f"{'empty' if s == e else 'reversed'}; a real span needs start < end"
            )
        pairs.append((s, e))
    return pairs


def sample_control_span(length: int, total: int, spans, rng, attempts: int = 50) -> ControlSpan:
    """Place a length-matched control span avoiding every real span.

    The source returned a random start after 50 failures with no indication,
    so a control that overlapped the motifs it was controlling for looked
    identical to one that did not.
    """
    # A float length or total raised Python's own TypeError under random.Random
    # and, under numpy, came back as ControlSpan(length=2.5) or from a range
    # silently truncated to an integer (#39).
    length = as_index(length, "length")
    total = as_index(total, "total")
    attempts = as_index(attempts, "attempts")
    # As dinucleotide_shuffle: a negative budget skipped the loop and came back
    # as one unreported fallback draw.
    if attempts < 0:
        raise ValueError(f"attempts must be 0 or more, got {attempts}")
    if total <= 0:
        raise ValueError(f"control span length must be positive, got {total}")
    if total > length:
        raise ValueError(
            f"control span length {total} is longer than the sequence ({length}), "
            f"so no placement fits; the source clamped the range and returned a "
            f"span running off the end, flagged as if it were valid."
        )
    # Before the first draw, so a refused call leaves the caller's PRNG as it was.
    spans = _as_spans(spans)
    max_start = length - total  # INCLUSIVE: a span may sit flush at the end

    def _clear(st: int) -> bool:
        return all(st + total <= s or st >= e for s, e in spans)

    for _ in range(attempts):
        st = _draw_start(rng, 0, max_start)
        if _clear(st):
            return ControlSpan(st, total, True)
    # Report what the fallback draw ACTUALLY is. The source hardcoded False, so a
    # span that happened to land clear was reported as overlapping, and callers
    # discarded a usable control (or trusted require_disjoint's error over the data).
    st = _draw_start(rng, 0, max_start)
    return ControlSpan(st, total, _clear(st))


@dataclass(frozen=True)
class GroupedDelta:
    mean: float
    lo: float
    hi: float
    n_groups: int

    def __post_init__(self) -> None:
        # As AurocCI (#16): a -0.10..0.40 interval with its bounds swapped
        # excluded zero, and confirm_knockout confirmed it; so did an infinite
        # mean, which satisfies lo <= hi (review, #42).
        if not (all(map(is_finite_number, (self.mean, self.lo, self.hi))) and self.lo <= self.hi):
            raise ValueError(
                f"GroupedDelta needs finite values with lo <= hi; got "
                f"mean={self.mean}, lo={self.lo}, hi={self.hi}"
            )

    def __setstate__(self, state) -> None:
        restore_and_check(self, state)

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0


def _family_codes(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Each 1-D label's family as a code in range(k), and k, in np.unique's order.

    np.unique sorts, and a missing label in an object array -- None, or the NaN
    pandas reads from an empty text cell -- cannot be ordered against a str or
    an int, so it leaked numpy's "'<' not supported" TypeError. In a float
    array np.unique already gathers every NaN into one family, sorted last;
    a missing label in an object array is now that same one family, last, so
    `[0, 0, 1, None]` resamples exactly as `[0, 0, 1, 2]` does.
    """
    if labels.dtype != object:
        uniq, codes = np.unique(labels, return_inverse=True)
        return codes, len(uniq)
    missing = np.fromiter((g is None or _is_nan(g) for g in labels), dtype=bool, count=labels.size)
    uniq, present = np.unique(labels[~missing], return_inverse=True)
    codes = np.full(labels.size, len(uniq), dtype=np.intp)
    codes[~missing] = present
    return codes, len(uniq) + int(missing.any())


def _mean(x: np.ndarray, peak: float) -> float:
    """`x.mean()` for finite `x` whose largest magnitude is `peak`, without overflow.

    numpy divides a SUM by the count, so ten finite deltas of 1e308 summed to
    inf and GroupedDelta refused the result as non-finite. Scaling by a power
    of two is exact, so the mean is taken where the sum cannot overflow: at
    scale 2**0, i.e. unchanged to the bit, whenever `x.size` values of `peak`
    fit in a float, and otherwise with `peak` scaled below 1.
    """
    shift = int(np.frexp(peak)[1]) if peak > np.finfo(float).max / x.size else 0
    return float(np.ldexp(np.ldexp(x, -shift).mean(), shift))


def grouped_delta_ci(
    real, ko, groups, n: int = 2000, seed: int = 42, min_groups: int = 5
) -> GroupedDelta:
    """Paired CLUSTER bootstrap on mean(real - ko), resampling whole groups.

    Resampling groups rather than rows is the point: promoters from one paralog
    family are not independent observations, and a row-level bootstrap would
    report an interval far narrower than the data supports.

    `min_groups` guards the case the source did not check -- with a handful of
    clusters the percentile interval is a number, not evidence.

    `real`, `ko` and `groups` share one shape, of any dimension, and each
    element is one observation; families are the labels as `np.unique` tells
    them apart, so every NaN label is one family; so is every missing label
    (None or NaN) among str or int labels, which np.unique cannot sort.
    """
    # The float casts below keep only the real part of complex scores, and numpy
    # merely warns, so the interval described numbers the caller never passed.
    # Refuse them before the cast, by name, as incremental_validity does.
    # Asking only the dtype let an object array of complex cells through.
    refuse_complex(real, "real")
    refuse_complex(ko, "ko")
    # As bootstrap_auroc: a float n leaked range()'s TypeError, and unlike its
    # three siblings n < 1 was not refused, so np.percentile([]) leaked an
    # IndexError (#39).
    n = as_index(n, "n")
    min_groups = as_index(min_groups, "min_groups")
    if n < 1:
        raise ValueError(f"n must be at least 1 resample, got {n}")
    seed = as_seed(seed)  # a float leaked numpy's cast error, which names no argument
    real = np.asarray(real, dtype=float)
    ko = np.asarray(ko, dtype=float)
    groups = np.asarray(groups)
    if not (real.shape == ko.shape == groups.shape):
        raise ValueError(f"shapes differ: real={real.shape}, ko={ko.shape}, groups={groups.shape}")
    if real.size == 0:
        raise ValueError("no observations")
    # One inf score came back as GroupedDelta(inf, 4.84375, nan), which
    # confirm_knockout confirmed; one NaN came back all-NaN (#16).
    for name, values in (("real", real), ("ko", ko)):
        if not np.isfinite(values).all():
            raise ValueError(
                f"{name} has NaN or infinite values; "
                f"the interval of a non-finite delta is not a measurement"
            )

    # Every element is an observation and np.unique decides who is in which
    # family. The mean and n_groups always read it so, but the resample did
    # not: it collected a family's rows with `groups == g` and np.where(...)[0],
    # so a NaN family (one group to np.unique, equal to nothing under ==) leaked
    # KeyError, a 2-D input was resampled by ROW index, and a 0-d one leaked
    # numpy's nonzero error. The family codes now come from np.unique itself.
    d = (real - ko).ravel()
    codes, n_families = _family_codes(groups.ravel())
    if n_families < min_groups:
        raise ValueError(
            f"only {n_families} distinct group(s); a cluster bootstrap resamples "
            f"groups, so the interval would be drawn from at most {n_families} "
            f"distinct values. Pass min_groups=1 to override if you know what "
            f"that interval means."
        )
    peak = float(np.max(np.abs(d)))

    rng = np.random.RandomState(seed)
    # One stable sort of the codes lists every family's rows in O(n log n).
    # `flatnonzero(codes == k)` per family passed over every row once per
    # family, O(rows * families): 10**12 element tests for 10**6 unclustered
    # rows. Stable, so each family's rows stay in ascending order and every
    # resample concatenates exactly the rows, in exactly the order, it did.
    order = np.argsort(codes, kind="stable")
    # Every code in range(n_families) occurs, so bincount has one count per
    # family; [:-1] drops the end offset, so there is one slice per family.
    rows_of = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    stats = []
    for _ in range(n):
        # choice(k, k) draws the same indices choice(uniq, k) did, so every
        # interval on 1-D labels is unchanged to the bit.
        ks = rng.choice(n_families, n_families, replace=True)
        idx = np.concatenate([rows_of[k] for k in ks])
        stats.append(_mean(d[idx], peak))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return GroupedDelta(_mean(d, peak), float(lo), float(hi), n_families)


CONFIRMED = "confirmed"
NOT_CONFIRMED = "not-confirmed"


def confirm_knockout(pooled: GroupedDelta, control: GroupedDelta) -> str:
    """The source's confirmation criterion, unchanged.

    Confirmed iff the pooled knockout drops the score, its interval clears
    zero, AND it drops more than a length-matched control knockout does. The
    third clause is what stops "any perturbation hurts" being read as "this
    element matters".
    """
    return (
        CONFIRMED
        if (pooled.mean > 0 and pooled.lo > 0 and pooled.mean > control.mean)
        else NOT_CONFIRMED
    )

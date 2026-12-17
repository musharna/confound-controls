"""Fuzz audit: seeded-random fuzz of every decoder of caller-supplied input.

This package reads nothing from disk; its "external input" is what a caller
hands it: sequences (str), label/score vectors, confound matrices in any
container (list, ndarray, object array, DataFrame), a DataFrame plus a column
spec, and scalar knobs (seeds, counts, widths). Each test below drives one of
those decoders with seeded random input and accepts exactly two outcomes:

- a result whose value is pinned exactly (hand-computed, or required to be the
  same bits as the same input in another container, order or unit), or
- a refusal raised by one of this package's own `raise` lines.

Seeded `random.Random` / `numpy.random.RandomState` rather than Hypothesis, so
the module runs everywhere the suite runs (Hypothesis is not a locked
dependency; tests/test_properties.py skips without it).

Every test that pins a real bug is `xfail(strict=True)` with the bug in its
reason, and carries a positive control that the legitimate path works. Each
was run against the code it was written on and seen to fail for the stated
reason. Once master fixes a bug, its test loses the marker and stays as a
regression test (a comment above it names the fix).
"""

from __future__ import annotations

import linecache
import operator
import random
import warnings
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

_PACKAGE = Path(cc.__file__).resolve().parent


# --- helpers ------------------------------------------------------------------


def _raise_site(exc: BaseException) -> tuple[Path, str]:
    tb = exc.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    path = Path(tb.tb_frame.f_code.co_filename).resolve()
    return path, linecache.getline(str(path), tb.tb_lineno).strip()


def _is_refusal(exc: BaseException) -> bool:
    """A ValueError or TypeError raised by one of this package's own `raise` lines."""
    if not isinstance(exc, (ValueError, TypeError)):
        return False
    path, line = _raise_site(exc)
    return path.parent == _PACKAGE and line.startswith("raise")


def _call(fn, *args, **kwargs):
    """("ok", result) or ("refused", message); any other error propagates."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return "ok", fn(*args, **kwargs)
        except (ValueError, TypeError) as exc:
            if _is_refusal(exc):
                return "refused", str(exc)
            raise


def _assert_refused(fn, *args, **kwargs) -> str:
    """`fn` must refuse with a package `raise`; a leaked error or a result fails."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - classified, never swallowed
            path, line = _raise_site(exc)
            assert _is_refusal(exc), (
                f"leaked {type(exc).__name__}: {exc} (raised at {path.name}: {line!r})"
            )
            return str(exc)
    raise AssertionError(f"accepted and returned {result!r}")


def test_the_refusal_classifier_tells_a_package_raise_from_a_leaked_error():
    # Positive and negative control for the two helpers every test relies on.
    msg = _assert_refused(cc.recovery, 0.8, 0.5)
    assert msg.startswith("anchor must be above chance to divide by its signal; got 0.5.")
    assert _call(cc.recovery, 0.8, 0.7) == ("ok", pytest.approx(1.5))
    with pytest.raises(AssertionError, match="leaked IndexError"):
        _assert_refused(operator.getitem, (), 0)
    with pytest.raises(AssertionError, match="accepted and returned 1.5"):
        _assert_refused(cc.recovery, 0.8, 0.7)
    with pytest.raises(TypeError, match="unhashable"):  # Python's own, via sequence.py
        _call(cc.dinucleotide_counts, [["A"], ["C"], ["G"]])


# --- sequences: dinucleotide_counts / dinucleotide_shuffle / knockout_span -----

_ALPHABETS = ["ACGT", "ACG", "AC", "A", "ACGTN", "acgtACGT", "αβγ", "AC\x00G"]


def _random_sequences(seed: int, count: int, max_len: int = 60):
    rng = random.Random(seed)
    for _ in range(count):
        alphabet = rng.choice(_ALPHABETS)
        yield "".join(rng.choice(alphabet) for _ in range(rng.randint(0, max_len)))


def test_dinucleotide_counts_match_a_hand_count_on_fuzzed_strings():
    # Hand-computed, including overlap ("AAA" holds "AA" twice) and the
    # empty and one-character cases, which hold no dinucleotide.
    assert cc.dinucleotide_counts("ACGTAC") == {"AC": 2, "CG": 1, "GT": 1, "TA": 1}
    assert cc.dinucleotide_counts("AAA") == {"AA": 2}
    assert cc.dinucleotide_counts("") == {} == cc.dinucleotide_counts("A")
    for seq in _random_sequences(1, 300):
        counts = cc.dinucleotide_counts(seq)
        assert counts == dict(Counter(a + b for a, b in pairwise(seq)))
        assert sum(counts.values()) == max(len(seq) - 1, 0)


def test_a_shuffle_of_any_fuzzed_str_keeps_its_counts_and_is_stable():
    # Exact: "ACAGA" has exactly two Eulerian paths A->...->A over its edges
    # {AC, CA, AG, GA}, so a shuffle that changed it can only be "AGACA". A
    # sequence whose path is forced ("ACGTACGT": every vertex has one distinct
    # successor) comes back unchanged and is reported as such.
    assert cc.dinucleotide_shuffle("ACAGA", 0) == cc.ShuffleResult("AGACA", True, 1)
    assert cc.dinucleotide_shuffle("ACGTACGT", 0) == cc.ShuffleResult("ACGTACGT", False, 1)
    seed_rng = random.Random(2)
    for seq in _random_sequences(3, 250):
        # Every seed kind random.Random takes on every supported Python. (numpy
        # integers are refused by 3.11+'s random.Random itself, so not drawn.)
        seed = seed_rng.choice([seed_rng.randrange(-(2**40), 2**40), "s", b"b", 2.5, None])
        if seed is None:
            seed = 0  # None reseeds from the OS: no fixed output to compare
        out = cc.dinucleotide_shuffle(seq, seed)
        assert isinstance(out.sequence, str)
        assert Counter(out.sequence) == Counter(seq)
        assert cc.dinucleotide_counts(out.sequence) == cc.dinucleotide_counts(seq)
        assert out.sequence[:1] == seq[:1] and out.sequence[-1:] == seq[-1:]
        assert out.changed == (out.sequence != seq)
        assert 0 <= out.attempts <= 50
        assert cc.dinucleotide_shuffle(seq, seed) == out  # same input, same bits
        if len(seq) < 3:
            assert out == cc.ShuffleResult(seq, False, 0)


def test_a_knockout_of_a_fuzzed_span_changes_only_that_span():
    rng = random.Random(4)
    n_ok = 0
    for seq in _random_sequences(5, 250, max_len=40):
        # Bounds drawn around the sequence, so both sides of every check are hit.
        start = rng.randint(-2, len(seq) + 1)
        end, seed = rng.randint(start - 1, len(seq) + 2), rng.randint(0, 99)
        kind, out = _call(cc.knockout_span, seq, start, end, seed)
        if not 0 <= start < end <= len(seq):
            assert (kind, out) == (
                "refused",
                f"span [{start}, {end}) is not inside a sequence of length {len(seq)}",
            )
            continue
        n_ok += 1
        assert kind == "ok"
        inner = cc.dinucleotide_shuffle(seq[start:end], seed)
        want = seq[:start] + inner.sequence + seq[end:]
        assert out == cc.ShuffleResult(want, inner.changed, inner.attempts)
    assert n_ok > 50  # positive control: the fuzz reached the knockout itself
    assert cc.knockout_span("TTTTACAGATTTT", 4, 9, 0) == cc.ShuffleResult("TTTTAGACATTTT", True, 1)


@pytest.mark.xfail(
    strict=True,
    reason="dinucleotide_counts leaks Python's 'unhashable type' TypeError for a "
    "list or ndarray sequence instead of refusing non-str as dinucleotide_shuffle does",
)
@pytest.mark.parametrize("make", [list, lambda s: np.array(list(s))], ids=["list", "ndarray"])
def test_dinucleotide_counts_refuses_a_non_str_sequence(make):
    assert cc.dinucleotide_counts("ACGT") == {"AC": 1, "CG": 1, "GT": 1}  # positive control
    _assert_refused(cc.dinucleotide_shuffle, make("ACGT"), 0)  # its sibling refuses
    _assert_refused(cc.dinucleotide_counts, make("ACGT"))


def test_a_negative_attempts_count_is_refused_or_reports_a_real_count():
    # Found by this audit as a strict xfail (attempts=-3 came back as
    # ShuffleResult(attempts=-3)); fixed on master, so now a regression test.
    seq = "ACG" * 10 + "T"
    assert cc.dinucleotide_shuffle(seq, 0, 0) == cc.ShuffleResult(seq, False, 0)  # control
    assert _call(cc.dinucleotide_shuffle, seq, 0, -3) == (
        "refused",
        "attempts must be 0 or more, got -3",
    )


# Shuffleable sequences whose last base occurs once, so most attempts fail the
# connectivity check and the retry reseed (`base + 7919 * k`) is reached. Each
# shuffles on every int seed 0..9.
_RETRY_SEQUENCES = [
    "GGCAAAGACCAGAGCGGAAGGGACAGGAGAT",
    "ACACCAGAGGCCGCGCGCAACCGGAAGGCGT",
    "ACGCGCCGCAAAAAAGAACGACCAACGCGGT",
    "GCGCCGAGAAGCAGGAGCGAGCGCACAGGGT",
    "AACACGAGCCGCAAGCCGGGCGAGAGGACAT",
    "CCGGGGAGCCGGCGAGGCGACACACCCAGAT",
    "ACCAAAAGGCCAAAGCGGCGAGCACAACCAT",
    "CCACAGGGAGGAGGCCACAGAAGGCCCACGT",
    "CGGACCAGAAGCCCCGACGAGAACGGCAAAT",
    "CGGCACAGCCACAGCGCCGCAACGGAACACT",
]


@pytest.mark.xfail(
    strict=True,
    reason="dinucleotide_shuffle reseeds retries from float `seed + 7919*k`, which "
    "rounds back to `seed` for |seed| >= ~2**66 or inf, so every retry repeats one "
    "draw and a shuffleable sequence is reported unchanged after 50 attempts",
)
def test_a_large_float_seed_retries_from_fresh_states():
    def shuffled(seeds):
        return sum(cc.dinucleotide_shuffle(s, x).changed for s in _RETRY_SEQUENCES for x in seeds)

    # Positive controls: int seeds, big or small, and small float seeds shuffle
    # 81-100 of these 100 (measured: 100, 89, 81, 81). Under the bug the same
    # count of float seeds near 2**80 shuffles 4, and inf shuffles none.
    assert shuffled(range(10)) == 100
    assert shuffled(range(1000, 1010)) >= 60
    assert shuffled([2**80 + i * 2**40 for i in range(10)]) >= 60
    assert shuffled([i + 0.5 for i in range(10)]) >= 60
    assert shuffled([2.0**80 + i * 2.0**40 for i in range(10)]) >= 60
    assert shuffled([float("inf")]) >= 6


# --- scores and labels: bootstrap_auroc / ablation_control / paired_delta_auroc


def _labels_and_scores(rng: np.random.RandomState, n_scores: int):
    n = rng.randint(0, 15)
    y = rng.randint(0, 2, n)
    scores = [rng.choice([0.0, 0.25, 0.5, 0.75, 1.0, -3.0, 1e300], n) for _ in range(n_scores)]
    return y, scores


_CONTAINERS = [list, tuple, np.asarray, lambda a: pd.Series(a, index=np.arange(len(a))[::-1])]


def test_bootstrap_auroc_fuzzed_is_an_ordered_interval_the_same_in_every_container():
    rng = np.random.RandomState(6)
    n_ok = 0
    for _ in range(120):
        y, (p,) = _labels_and_scores(rng, 1)
        n, seed = int(rng.randint(-1, 30)), int(rng.randint(0, 2**31 - 1))
        outcomes = {
            _call(cc.bootstrap_auroc, box(y), box(p), n=n, seed=seed) for box in _CONTAINERS
        }
        assert len(outcomes) == 1, outcomes  # a container never changes the answer
        ((kind, ci),) = outcomes
        if kind == "ok":
            n_ok += 1
            assert 0.0 <= ci.lo <= ci.hi <= 1.0 and 0.0 <= ci.point <= 1.0
    assert n_ok > 20
    # Exact: a perfect ranking has AUROC 1 in every resample that holds both classes.
    assert cc.bootstrap_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n=20) == cc.AurocCI(1.0, 1.0, 1.0)


def test_paired_bootstraps_fuzzed_are_ordered_and_stable():
    rng = np.random.RandomState(7)
    n_ok = 0
    for _ in range(80):
        y, (a, b) = _labels_and_scores(rng, 2)
        n = int(rng.randint(-1, 25))
        for fn, ok_type in (
            (cc.ablation_control, cc.AblationResult),
            (cc.paired_delta_auroc, cc.DeltaResult),
        ):
            kind, res = _call(fn, y, a, b, n=n)
            assert _call(fn, list(y), list(a), list(b), n=n) == (kind, res)
            if kind == "ok":
                n_ok += 1
                assert isinstance(res, ok_type) and 1 <= res.n_resamples_used <= n
                lo, hi = (
                    (res.delta_lo, res.delta_hi) if fn is cc.ablation_control else (res.lo, res.hi)
                )
                assert -1.0 <= lo <= hi <= 1.0
    assert n_ok > 20
    # Exact: identical score vectors differ by 0 in every resample.
    same = cc.paired_delta_auroc([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], [0.1, 0.9, 0.2, 0.8], n=10)
    assert (same.delta, same.lo, same.hi, same.verdict) == (0.0, 0.0, 0.0, cc.NO_EFFECT)


_LEAKS_LEN = pytest.mark.xfail(
    strict=True,
    reason="a 0-d (scalar) score/label input leaks Python's 'len() of unsized object' "
    "TypeError from the length check instead of a refusal",
)
# bootstrap_auroc (leaked IndexError) and grouped_delta_ci (leaked numpy's 0-d
# nonzero ValueError) were found by this audit as strict xfails and fixed on
# master; they stay as regression cases.
_ZERO_D = [
    pytest.param(cc.bootstrap_auroc, (1, 0.5), {}, id="bootstrap_auroc"),
    pytest.param(
        cc.ablation_control, (1, 0.5, 0.4), {}, id="ablation_control-len", marks=_LEAKS_LEN
    ),
    pytest.param(
        cc.paired_delta_auroc, (1, 0.5, 0.4), {}, id="paired_delta_auroc-len", marks=_LEAKS_LEN
    ),
    pytest.param(cc.grouped_delta_ci, (1.0, 0.5, 1), {"min_groups": 1}, id="grouped_delta_ci"),
]


@pytest.mark.parametrize(("fn", "args", "kwargs"), _ZERO_D)
def test_a_scalar_where_an_array_belongs_is_refused(fn, args, kwargs):
    # Positive control: the same values as 1-element arrays are decoded (a
    # refusal for the AUROC entry points, which need both classes; a one-group
    # interval for grouped_delta_ci, which min_groups=1 allows).
    want = _call(fn, *[np.atleast_1d(a) for a in args], **kwargs)
    assert want[0] == ("ok" if fn is cc.grouped_delta_ci else "refused")
    got = _call(fn, *args, **kwargs)  # a leaked error propagates and fails here
    assert got == want or got[0] == "refused", got


_Y, _P = [0, 1, 0, 1, 0, 1], [0.1, 0.7, 0.3, 0.9, 0.2, 0.6]
_NAN_P = [0.1, float("nan"), 0.3, 0.9, 0.2, 0.6]
_NON_FINITE = [
    pytest.param(cc.bootstrap_auroc, (_Y, _NAN_P), id="bootstrap_auroc-nan-p"),
    pytest.param(cc.bootstrap_auroc, (_Y, [0.1, np.inf, 0.3, 0.9, 0.2, 0.6]), id="bootstrap-inf-p"),
    pytest.param(cc.bootstrap_auroc, ([0, 1, np.nan, 1, 0, 1], _P), id="bootstrap_auroc-nan-y"),
    pytest.param(cc.ablation_control, (_Y, _P, _NAN_P), id="ablation_control-nan-ablated"),
    pytest.param(cc.paired_delta_auroc, (_Y, _P, _NAN_P), id="paired_delta_auroc-nan-aug"),
]


@pytest.mark.xfail(
    strict=True,
    reason="AUROC entry points do not check scores/labels are finite; scikit-learn's "
    "'Input contains NaN' leaks without naming the argument (grouped_delta_ci refuses by name)",
)
@pytest.mark.parametrize(("fn", "args"), _NON_FINITE)
def test_a_non_finite_score_or_label_is_refused_by_name(fn, args):
    finite = tuple(_P if i else _Y for i in range(len(args)))
    assert _call(fn, *finite, n=50)[0] == "ok"  # positive control
    # Its sibling already does this:
    assert _assert_refused(cc.grouped_delta_ci, _NAN_P, _P, range(6)).startswith(
        "real has NaN or infinite values"
    )
    _assert_refused(fn, *args, n=50)


_WIDE_CI = cc.AurocCI(0.6, 0.3, 0.9)
_REVERSED = np.arange(10)[::-1] / 10
_NAN_WIDTH = [
    pytest.param(
        lambda w: cc.verdict(_WIDE_CI, 0.8, max_ci_width=w), cc.INCONCLUSIVE, id="verdict"
    ),
    pytest.param(
        lambda w: (
            cc.ablation_control(
                [0, 1] * 5, np.arange(10) / 10, _REVERSED, n=50, max_ci_width=w
            ).verdict
        ),
        cc.ABLATION_INCONCLUSIVE,
        id="ablation_control",
    ),
    pytest.param(
        lambda w: (
            cc.paired_delta_auroc(
                [0, 1] * 5, np.arange(10) / 10, _REVERSED, n=50, max_ci_width=w
            ).verdict
        ),
        cc.UNDERPOWERED,
        id="paired_delta_auroc",
    ),
]


@pytest.mark.parametrize(("score", "too_wide"), _NAN_WIDTH)
def test_a_nan_max_ci_width_is_refused(score, too_wide):
    # Found by this audit as a strict xfail (NaN silently disabled the width
    # check: `width > nan` is False); fixed on master by #45, so now a regression test.
    assert score(0.0) == too_wide  # positive control: a real limit flags this interval
    assert score(None) != too_wide
    assert _assert_refused(score, float("nan")).startswith(
        "max_ci_width is NaN; every comparison with NaN is False"
    )


# --- confounds: standardized_mean_differences / balance_report / match_negatives


def _dyadic_groups(rng: np.random.RandomState):
    """Values on a 2**-8 grid, so a 2**k rescale is exact for |k| <= 900."""
    k = rng.randint(1, 4)
    pos = rng.randint(-256, 257, (rng.randint(2, 7), k)) / 256.0
    neg = rng.randint(-256, 257, (rng.randint(2, 9), k)) / 256.0
    return pos, neg


def _boxes(a: np.ndarray, *, frame: bool = True):
    yield a
    yield a.tolist()
    yield a.astype(object)
    if frame:
        yield pd.DataFrame(a, columns=[f"c{j}" for j in range(a.shape[1])])


def test_smds_fuzzed_are_the_same_bits_in_any_container_and_within_2_pow_400_any_unit():
    # Hand-computed: means 2 and 1, sample variances 2 and 2, pooled SD sqrt(2).
    pos, neg = np.array([[1.0], [3.0]]), np.array([[0.0], [2.0]])
    assert cc.standardized_mean_differences(pos, neg) == [1 / np.sqrt(2)]
    assert cc.standardized_mean_differences(pos, neg, denominator="positives") == [1 / np.sqrt(2)]
    rng = np.random.RandomState(8)
    for _ in range(150):
        pos, neg = _dyadic_groups(rng)
        denominator = ["pooled", "positives"][rng.randint(2)]
        want = cc.standardized_mean_differences(pos, neg, denominator=denominator)
        for p, n in zip(_boxes(pos), _boxes(neg)):
            assert cc.standardized_mean_differences(p, n, denominator=denominator) == want
        k = int(rng.randint(-400, 401))  # every square stays a normal float
        scaled = cc.standardized_mean_differences(
            np.ldexp(pos, k), np.ldexp(neg, k), denominator=denominator
        )
        assert scaled == want, k


# Found by this audit as a strict xfail (raw squares gave SMD 0.0 at 2**600 and
# inf at 2**-600); fixed on master (0af234d, f59a6b4), so now a regression test.
@pytest.mark.parametrize("k", [600, -600])
def test_smd_and_variance_ratio_do_not_depend_on_the_units(k):
    pos, neg = np.array([[1.0], [3.0]]), np.array([[0.0], [2.0]])
    want = cc.balance_report(pos, neg, pos, neg)
    assert want.smd_before == want.smd_after == [1 / np.sqrt(2)]  # positive control
    assert want.variance_ratio_after == [1.0]
    big = cc.balance_report(*(np.ldexp(g, k) for g in (pos, neg, pos, neg)))
    assert (big.smd_before, big.smd_after, big.variance_ratio_after) == (
        want.smd_before,
        want.smd_after,
        want.variance_ratio_after,
    )


def _imbalanced_frame(k: int) -> tuple[pd.DataFrame, dict]:
    # Positives 10..19, negatives 0..14: nearest matching pairs 10..14 exactly and
    # the rest with the leftovers 9, 8, ..., so the match is still confounded.
    gc = np.r_[np.arange(10, 20), np.arange(15)].astype(float)
    ids = [f"s{i}" for i in range(len(gc))]
    df = pd.DataFrame({"id": ids, "label": [1] * 10 + [0] * 15, "gc": np.ldexp(gc, k)})
    return df, {i: float(g) / 100 for i, g in zip(ids, gc)}


# Found by this audit as a strict xfail (the gate passed this match at 2**600,
# its SMDs read 0.0); fixed on master with the units fix above.
def test_the_balance_gate_refuses_an_imbalanced_match_in_any_units():
    def outcome(k):
        df, probs = _imbalanced_frame(k)
        return _call(cc.evaluate_confound, df, probs, ["gc"], 0.8, name="gc", bootstrap_n=50)

    kind, unit = outcome(0)
    assert kind == "refused" and unit.startswith("gc: matching did not balance 'gc': |SMD| = ")
    # 2**400 is the positive control: the same refusal, word for word. At 2**600
    # the match is scored instead, its balance reported as SMD 0.0.
    assert {k: outcome(k) for k in (400, 600)} == {k: ("refused", unit) for k in (400, 600)}


def test_a_match_fuzzed_is_the_same_in_every_container_of_its_confounds():
    rng = np.random.RandomState(9)
    n_ok = 0
    for _ in range(80):
        pos, neg = _dyadic_groups(rng)
        ids = [f"n{i}" for i in range(len(neg))]
        method = ["nearest", "propensity"][rng.randint(2)]
        caliper = [None, 0.5][rng.randint(2)]
        want = _call(cc.match_negatives, pos, ids, neg, method=method, caliper=caliper)
        # A DataFrame is left out here: its values reach the matcher in column-major
        # order, which changes the last bits (see the xfail test below).
        for p, n in zip(_boxes(pos, frame=False), _boxes(neg, frame=False)):
            got = _call(cc.match_negatives, p, ids, n, method=method, caliper=caliper)
            assert got == want
        if want[0] == "ok":
            n_ok += 1
            m = want[1]
            assert sorted(m.matched_positions + m.unmatched_positions) == list(range(len(pos)))
            assert len(set(m.matched_ids)) == m.n_matched <= min(len(pos), len(neg))
    assert n_ok > 40
    # Exact: each positive has an identical negative, so every distance is 0.
    m = cc.match_negatives([[1.0], [5.0]], ["a", "b", "c"], [[5.0], [9.0], [1.0]])
    assert (m.matched_ids, m.matched_positions, m.distances) == (["c", "a"], [0, 1], [0.0, 0.0])


# Found by the fuzz above: [2, -2] is exactly as far from [3, -3] as from [1, -1].
_TIE_POS = np.array([[2.0, -2.0], [-2.0, -1.0], [-2.0, 1.0]])
_TIE_NEG = np.array(
    [[-3, -1], [3, -3], [1, 3], [2, 2], [0, -1], [-2, -2], [1, -1], [3, -1], [0, -1]], dtype=float
)


@pytest.mark.xfail(
    strict=True,
    reason="match_negatives gives a different result (tie-breaks, distance bits) for the "
    "same values in column-major order (a DataFrame, or evaluate_confound's to_numpy()): "
    "_spread's column std differs in the last bit with memory layout (matching.py:143)",
)
@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_a_match_does_not_depend_on_the_memory_layout_of_its_confounds(method):
    ids = [f"n{i}" for i in range(len(_TIE_NEG))]
    want = cc.match_negatives(_TIE_POS, ids, _TIE_NEG, method=method)
    # Positive control: C-ordered copies in other containers give the same bits.
    assert cc.match_negatives(_TIE_POS.tolist(), ids, _TIE_NEG.tolist(), method=method) == want
    if method == "nearest":
        assert want.matched_ids == ["n6", "n0", "n4"]
    for box in (np.asfortranarray, pd.DataFrame):
        assert cc.match_negatives(box(_TIE_POS), ids, box(_TIE_NEG), method=method) == want


# --- frames: evaluate_confound / run_battery ----------------------------------


def _frame(rng: np.random.RandomState):
    npos, nneg = int(rng.randint(8, 16)), int(rng.randint(30, 50))
    gc = np.r_[rng.normal(0.3, 1, npos), rng.normal(0, 1, nneg)].round(3)
    lab = np.r_[np.ones(npos, int), np.zeros(nneg, int)]
    ids = [f"s{i}" for i in range(npos + nneg)]
    score = (gc + rng.normal(0, 1, len(gc))).round(3)
    return pd.DataFrame({"id": ids, "label": lab, "gc": gc}), dict(zip(ids, score))


def test_evaluate_confound_fuzzed_frames_do_not_depend_on_index_or_column_dtypes():
    rng = np.random.RandomState(10)
    n_ok = 0
    for _ in range(12):
        df, probs = _frame(rng)
        kw = {"caliper": 0.25, "bootstrap_n": 60, "seed": int(rng.randint(0, 1000))}
        want = _call(cc.evaluate_confound, df, probs, ["gc"], 0.7, **kw)
        variants = [
            df.set_axis(rng.permutation(len(df)) * 3 + 100),  # arbitrary index
            df.set_axis([7] * len(df)),  # duplicated index
            df.assign(label=df.label.astype(bool)),
            df.assign(label=df.label.astype(float)),
            df.assign(gc=df.gc.astype(object)),
            df[["gc", "label", "id"]],  # column order
        ]
        for variant in variants:
            assert _call(cc.evaluate_confound, variant, probs, ["gc"], 0.7, **kw) == want
        assert _call(cc.evaluate_confound, df, pd.Series(probs), ["gc"], 0.7, **kw) == want
        if want[0] == "ok":
            n_ok += 1
            res = want[1]
            assert res.n_positives == res.n_matched_negatives  # 1:1 on matched positives
            assert res.balance.n_positives_after == res.n_positives
            assert res.verdict in {cc.ROBUST, cc.DRIVEN, cc.PARTIAL, cc.INVERTED}
    assert n_ok >= 6  # positive control: most fuzzed frames are scored, not refused


def test_evaluate_confound_refuses_malformed_frames_by_name():
    rng = np.random.RandomState(11)
    df, probs = _frame(rng)
    kw = {"caliper": 0.25, "bootstrap_n": 40}
    assert _call(cc.evaluate_confound, df, probs, ["gc"], 0.7, **kw)[0] == "ok"  # control
    cases = [
        ((df, probs, [], 0.7), "confound: no columns to match on; there is nothing to control for"),
        ((df, probs, iter([]), 0.7), "confound: no columns to match on"),
        ((df, probs, ["GC"], 0.7), "confound: columns not in frame: ['GC']"),
        ((df.assign(label=0), probs, ["gc"], 0.7), "confound: need both classes; got 0 positive"),
        ((df.assign(id="x"), probs, ["gc"], 0.7), "confound: 1 duplicate id(s) in column 'id'"),
        ((df.assign(gc=np.nan), probs, ["gc"], 0.7), "pos_vecs has NaN or infinite values"),
        ((df, {}, ["gc"], 0.7), "confound: "),
        ((df, probs, ["gc"], 0.5), "anchor must be above chance"),
    ]
    for args, prefix in cases:
        assert _assert_refused(cc.evaluate_confound, *args, **kw).startswith(prefix), prefix
    with pytest.raises(ValueError, match="^spec is empty; there is nothing to control for$"):
        cc.run_battery(df, probs, {}, 0.7)

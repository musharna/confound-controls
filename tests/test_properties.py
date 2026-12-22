"""Property-based tests of every public entry point.

Each test feeds an entry point arbitrary input from a wide domain (empty and
zero-column arrays, values at both ends of the float range, NaN and infinity
where a caller could plausibly hold one, every seed type the PRNG takes, mixed
dtypes) and accepts exactly two outcomes:

- a result that keeps the function's documented invariants, or
- a ValueError or TypeError raised by one of this package's own `raise`
  statements -- a deliberate refusal, not an error leaked from numpy, scipy,
  scikit-learn or Python.

So an IndexError from the KD-tree, a TypeError from arithmetic on a seed or a
numpy ufunc, or a "successful" result that breaks an invariant all fail here.
The fixes in the 2026-12-14 LESSONS entries were each found this way first.

Deterministic: `derandomize=True` fixes the examples, so a pass here is the
same pass on every host and every run, and `max_examples` keeps the whole
module to a few seconds. Hypothesis is not a locked dependency (adding it would
change uv.lock), so this module is skipped where it is not installed; the
nightly fuzz job installs it, and so can a contributor (`uv pip install
hypothesis`). Every crash it found also has a plain pytest regression test next
to the function's other tests, which runs everywhere.
"""

from __future__ import annotations

import linecache
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

hypothesis = pytest.importorskip("hypothesis")

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

import confound_controls as cc

_PACKAGE = Path(cc.__file__).resolve().parent


def _settings(n):
    return settings(
        max_examples=n,
        derandomize=True,
        deadline=None,
        database=None,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
    )


def _is_refusal(exc: BaseException) -> bool:
    """A ValueError or TypeError from one of this package's own `raise` lines."""
    if not isinstance(exc, (ValueError, TypeError)):
        return False
    frame = list(_walk(exc.__traceback__))[-1]
    path = Path(frame.tb_frame.f_code.co_filename).resolve()
    line = linecache.getline(str(path), frame.tb_lineno).strip()
    return path.parent == _PACKAGE and line.startswith("raise")


def _walk(tb):
    while tb is not None:
        yield tb
        tb = tb.tb_next


def _run(fn, *args, **kwargs):
    """`fn(*args, **kwargs)`, or None if it refused; anything else propagates."""
    with warnings.catch_warnings():
        # numpy and scikit-learn warn on overflow and degenerate input on the
        # way to a deliberate refusal; the outcome is what is under test.
        warnings.simplefilter("ignore")
        try:
            return fn(*args, **kwargs)
        except (ValueError, TypeError) as exc:
            if _is_refusal(exc):
                return None
            raise


def test_the_refusal_check_tells_a_library_raise_from_a_leaked_error():
    # Positive control for _run, which every test below relies on: a refusal
    # the package raises is accepted, and an error leaked through a package
    # frame from Python or numpy is not.
    assert _run(cc.recovery, 0.8, 0.5) is None  # `raise ValueError` in metrics.py
    assert _run(cc.recovery, 0.8, 0.7) == pytest.approx(1.5)
    with pytest.raises(TypeError):  # Python's own, from inside sequence.py
        _run(cc.knockout_span, None, 0, 1, 0)
    with pytest.raises(ValueError):  # numpy's, from a frame outside the package
        _run(np.max, np.array([]))


# --- strategies ---------------------------------------------------------------

# Values a confound or score can take, out to both ends of the float range.
# Not past +-1e300: a column whose SUM overflows has an infinite mean, which
# no standardisation survives (noted as not fixed in the PR that added this).
_WIDE = st.one_of(
    st.floats(-1e6, 1e6, allow_nan=False),
    st.floats(-1e300, 1e300, allow_nan=False),
    st.sampled_from([0.0, -0.0, 1e-170, -1e-170, 1e160, -1e160, 5e-324, 1e300]),
)
_NON_FINITE = st.sampled_from([float("nan"), float("inf"), float("-inf")])
_ANY_FLOAT = st.one_of(_WIDE, _NON_FINITE)


def _random_takes(seed) -> bool:
    try:
        random.Random(seed)
    except TypeError:
        return False
    return True


# Every seed type this Python's random.Random takes. Which those are is the
# PRNG's call (#39): 3.10 refuses a bytearray, 3.11+ takes it.
_SEEDS = st.one_of(
    st.integers(-(2**40), 2**40),
    st.floats(-1e6, 1e6, allow_nan=False),
    st.text(max_size=4),
    st.binary(max_size=4),
    st.binary(max_size=4).map(bytearray),
).filter(_random_takes)


@st.composite
def _labels_and_scores(draw, n_scores=1):
    n = draw(st.integers(0, 14))
    y = draw(hnp.arrays(np.int64, n, elements=st.integers(0, 1)))
    scores = [draw(hnp.arrays(np.float64, n, elements=_WIDE)) for _ in range(n_scores)]
    return (y, *scores)


@st.composite
def _confounds(draw, max_rows=7):
    """Positives and negatives, possibly empty, possibly with no columns."""
    k = draw(st.integers(0, 3))
    elements = draw(st.sampled_from([_WIDE, st.integers(-3, 3).map(float)]))
    pos = draw(hnp.arrays(np.float64, (draw(st.integers(0, max_rows)), k), elements=elements))
    neg = draw(hnp.arrays(np.float64, (draw(st.integers(0, max_rows + 3)), k), elements=elements))
    return pos, neg


# --- metrics ------------------------------------------------------------------


@given(_labels_and_scores(), st.integers(-2, 40), st.integers(0, 2**31 - 1))
@_settings(150)
def test_bootstrap_auroc_returns_an_ordered_interval_inside_0_1_or_refuses(data, n, seed):
    y, p = data
    ci = _run(cc.bootstrap_auroc, y, p, n=n, seed=seed)
    if ci is not None:
        assert isinstance(ci, cc.AurocCI)
        assert 0.0 <= ci.lo <= ci.hi <= 1.0 and 0.0 <= ci.point <= 1.0
        assert cc.bootstrap_auroc(y, p, n=n, seed=seed) == ci


@given(_ANY_FLOAT, _ANY_FLOAT, _ANY_FLOAT, _ANY_FLOAT, _ANY_FLOAT, _ANY_FLOAT)
@_settings(300)
def test_recovery_and_verdict_are_finite_and_in_vocabulary_or_refuse(
    point, lo, hi, anchor, threshold, width
):
    ratio = _run(cc.recovery, point, anchor)
    if ratio is not None:
        assert np.isfinite(ratio)
    ci = _run(cc.AurocCI, point, lo, hi)
    if ci is None:
        return
    assert np.isfinite([ci.point, ci.lo, ci.hi]).all() and ci.lo <= ci.hi
    for max_ci_width in (None, width):
        label = _run(cc.verdict, ci, anchor, threshold, max_ci_width)
        assert label in {None, cc.ROBUST, cc.DRIVEN, cc.PARTIAL, cc.INCONCLUSIVE, cc.INVERTED}


# --- matching -----------------------------------------------------------------


@given(
    _confounds(),
    st.sampled_from(["nearest", "propensity"]),
    st.one_of(st.none(), st.floats(1e-3, 5.0), st.just(float("inf"))),
)
@_settings(200)
def test_match_negatives_pairs_each_negative_at_most_once_or_refuses(groups, method, caliper):
    pos, neg = groups
    ids = [f"n{i}" for i in range(len(neg))]
    match = _run(cc.match_negatives, pos, ids, neg, method=method, caliper=caliper)
    if match is None:
        return
    assert len(set(match.matched_ids)) == len(match.matched_ids)
    assert set(match.matched_ids) <= set(ids)
    assert sorted(match.matched_positions + match.unmatched_positions) == list(range(len(pos)))
    assert match.matched_positions == sorted(match.matched_positions)
    assert match.n_matched <= min(len(pos), len(neg))
    assert (match.n_positives, match.n_pool) == (len(pos), len(neg))
    assert match.complete == (not match.unmatched_positions)
    assert len(match.distances) == match.n_matched
    assert all(np.isfinite(d) and d >= 0 for d in match.distances)
    if match.caliper is not None:
        assert all(d <= match.caliper for d in match.distances)


@st.composite
def _dyadic_confounds(draw):
    """Values on a 2**-10 grid, so scaling by 2**k for |k| <= 900 stays exact."""
    k = draw(st.integers(1, 3))
    grid = st.integers(-1024, 1024).map(lambda i: i / 1024)
    pos = draw(hnp.arrays(np.float64, (draw(st.integers(1, 6)), k), elements=grid))
    neg = draw(hnp.arrays(np.float64, (draw(st.integers(1, 9)), k), elements=grid))
    return pos, neg


@given(_dyadic_confounds(), st.integers(-900, 900), st.sampled_from(["nearest", "propensity"]))
@_settings(150)
def test_a_match_does_not_depend_on_the_units_of_the_confounds(groups, k, method):
    # Every step scales exactly by a power of two, so the standardised values,
    # and so the match, are the same bits in any units out to 2**+-900. Before
    # 2026-12-14 the propensity model squared raw deviations, so this failed
    # past ~2**+-500 (fix 1a61bd1).
    pos, neg = groups
    ids = list(range(len(neg)))
    want = _run(cc.match_negatives, pos, ids, neg, method=method)
    got = _run(cc.match_negatives, np.ldexp(pos, k), ids, np.ldexp(neg, k), method=method)
    assert got == want


@given(_confounds())
@_settings(150)
def test_propensity_logit_gives_one_finite_logit_per_sample_or_refuses(groups):
    pos, neg = groups
    logits = _run(cc.propensity_logit, pos, neg)
    if logits is not None:
        assert logits[0].shape == (len(pos),) and logits[1].shape == (len(neg),)
        assert np.isfinite(logits[0]).all() and np.isfinite(logits[1]).all()


# --- balance ------------------------------------------------------------------


@st.composite
def _four_groups(draw):
    k = draw(st.integers(0, 3))
    elements = draw(st.sampled_from([_WIDE, _ANY_FLOAT, st.integers(0, 1).map(float)]))
    groups = []
    for _ in range(4):
        cols = k if draw(st.booleans()) or draw(st.booleans()) else draw(st.integers(0, 3))
        groups.append(
            draw(hnp.arrays(np.float64, (draw(st.integers(0, 5)), cols), elements=elements))
        )
    return groups


@given(_four_groups(), st.sampled_from(["pooled", "positives"]))
@_settings(200)
def test_a_balance_report_can_always_be_read_or_is_refused(groups, denominator):
    report = _run(cc.balance_report, *groups, denominator=denominator)
    if report is None:
        return
    k = groups[0].shape[1]
    assert k > 0
    assert len(report.columns) == len(report.smd_before) == len(report.smd_after) == k
    assert len(report.variance_ratio_after) == k
    # Every summary of a report that was built can be read without an error.
    assert isinstance(report.balanced(), bool)
    assert report.worst_column in report.columns
    assert report.format().count("\n") == k
    checked = _run(report.require_balanced)
    assert checked is None or checked is report
    smd = _run(cc.standardized_mean_differences, groups[0], groups[1], denominator=denominator)
    assert smd is None or len(smd) == k


# --- sequence -----------------------------------------------------------------

# A last base that occurs once makes most attempts fail the connectivity check
# (sequence.py says why), so these reach the retry.
_SEQUENCES = st.one_of(
    st.text(alphabet="ACGT", max_size=40),
    st.text(alphabet="ACG", min_size=2, max_size=30).map(lambda s: s + "T"),
    st.text(max_size=12),
)


@given(_SEQUENCES, _SEEDS, st.integers(0, 60))
@_settings(250)
def test_a_shuffle_keeps_every_dinucleotide_count_for_any_seed_random_takes(seq, seed, attempts):
    out = _run(cc.dinucleotide_shuffle, seq, seed, attempts)
    assert out is not None  # a str and an int attempts are never refused
    assert isinstance(out.sequence, str) and sorted(out.sequence) == sorted(seq)
    assert cc.dinucleotide_counts(out.sequence) == cc.dinucleotide_counts(seq)
    assert out.changed == (out.sequence != seq)
    assert 0 <= out.attempts <= attempts
    assert cc.dinucleotide_shuffle(seq, seed, attempts) == out


@given(st.one_of(st.none(), st.integers(), st.lists(st.sampled_from("ACGT"))), _SEEDS)
@_settings(50)
def test_a_shuffle_of_anything_but_a_str_is_refused(seq, seed):
    assert _run(cc.dinucleotide_shuffle, seq, seed) is None


@given(_SEQUENCES, st.integers(-3, 45), st.integers(-3, 45), _SEEDS)
@_settings(200)
def test_a_knockout_changes_only_its_span(seq, start, end, seed):
    out = _run(cc.knockout_span, seq, start, end, seed)
    if out is None:
        assert not 0 <= start < end <= len(seq)
        return
    assert len(out.sequence) == len(seq)
    assert out.sequence[:start] == seq[:start] and out.sequence[end:] == seq[end:]
    inner = out.sequence[start:end]
    assert cc.dinucleotide_counts(inner) == cc.dinucleotide_counts(seq[start:end])


@given(
    st.integers(-2, 40),
    st.integers(-2, 40),
    st.lists(st.tuples(st.integers(-5, 45), st.integers(-5, 45)), max_size=4),
    st.sampled_from(["Generator", "RandomState", "Random"]),
    st.integers(0, 6),
    st.integers(0, 2**31 - 1),
)
@_settings(200)
def test_a_control_span_fits_and_reports_whether_it_overlaps(
    length, total, spans, kind, attempts, seed
):
    rng = {
        "Generator": np.random.default_rng(seed),
        "RandomState": np.random.RandomState(seed),
        "Random": random.Random(seed),
    }[kind]
    span = _run(cc.sample_control_span, length, total, spans, rng, attempts)
    if span is None:
        # An empty or reversed span is refused too, whatever the lengths.
        assert not 0 < total <= length or any(s >= e for s, e in spans)
        return
    assert 0 <= span.start and span.end <= length and span.length == total
    assert span.disjoint == all(span.end <= s or span.start >= e for s, e in spans)


@st.composite
def _grouped_scores(draw):
    n = draw(st.integers(0, 14))
    elements = draw(st.sampled_from([_WIDE, _ANY_FLOAT]))
    real = draw(hnp.arrays(np.float64, n, elements=elements))
    ko = draw(hnp.arrays(np.float64, n, elements=elements))
    groups = draw(hnp.arrays(np.int64, n, elements=st.integers(0, 7)))
    return real, ko, groups


@given(_grouped_scores(), st.integers(-1, 40), st.integers(-1, 7))
@_settings(150)
def test_grouped_delta_ci_returns_an_ordered_finite_interval_or_refuses(data, n, min_groups):
    real, ko, groups = data
    delta = _run(cc.grouped_delta_ci, real, ko, groups, n=n, min_groups=min_groups)
    if delta is None:
        return
    assert np.isfinite([delta.mean, delta.lo, delta.hi]).all() and delta.lo <= delta.hi
    assert delta.n_groups == len(np.unique(groups))
    control = cc.GroupedDelta(0.0, -1.0, 1.0, 5)
    assert cc.confirm_knockout(delta, control) in {cc.CONFIRMED, cc.NOT_CONFIRMED}


# --- ablation and incremental validity ----------------------------------------


@given(_labels_and_scores(n_scores=2), st.integers(-1, 40), st.one_of(st.none(), _ANY_FLOAT))
@_settings(150)
def test_paired_bootstraps_return_ordered_intervals_or_refuse(data, n, width):
    y, real, ablated = data
    result = _run(cc.ablation_control, y, real, ablated, n=n, max_ci_width=width)
    if result is not None:
        assert -1.0 <= result.delta_lo <= result.delta_hi <= 1.0
        assert 0.0 <= result.ablated_lo <= result.ablated_hi <= 1.0
        assert 1 <= result.n_resamples_used <= n
        assert result.verdict in {
            cc.STRUCTURE_DEPENDENT,
            cc.STRUCTURE_INDEPENDENT,
            cc.ABLATION_INCONCLUSIVE,
            "partial",
        }
    delta = _run(cc.paired_delta_auroc, y, real, ablated, n=n, max_ci_width=width)
    if delta is not None:
        assert -1.0 <= delta.lo <= delta.hi <= 1.0 and 0.0 <= delta.p_delta_le_0 <= 1.0
        assert delta.verdict in {cc.ADDS, cc.HARMS, cc.NO_EFFECT, cc.UNDERPOWERED}


_KINDS = ["float64", "complex128", "int64", "bool", "object", "U4", "datetime64[D]"]


def _as_kind(values: np.ndarray, kind: str) -> np.ndarray:
    if kind == "datetime64[D]":
        return values.astype(np.int64).astype(kind)
    if kind == "U4":
        return values.astype(np.int64).astype(kind)
    if kind == "object":
        return values.astype(float).astype(object)
    return values.astype(kind)


@given(
    hnp.arrays(np.int64, st.integers(0, 5), elements=st.integers(0, 3)),
    st.sampled_from(_KINDS),
    st.sampled_from(_KINDS),
    st.booleans(),
)
@_settings(200)
def test_the_ablation_guard_answers_for_every_pair_of_dtypes(values, kind_real, kind_ablated, same):
    real = _as_kind(values, kind_real)
    ablated = _as_kind(values if same else values + 1, kind_ablated)
    # Returns None (changed) or refuses (identical); never leaks numpy's error.
    _run(cc.assert_ablation_changed_input, real, ablated)
    # An input beside its own copy is always refused as unchanged.
    with pytest.raises(ValueError, match="the ablated input is identical"):
        cc.assert_ablation_changed_input(real, real.copy())


@given(st.integers(6, 16), st.integers(1, 3), st.integers(4, 12), st.integers(0, 2**31 - 1))
@_settings(10)
def test_incremental_validity_returns_an_ordered_interval_or_refuses(n_train, k, n_test, seed):
    rs = np.random.RandomState(seed)
    result = _run(
        cc.incremental_validity,
        rs.normal(size=(n_train, k)),
        rs.normal(size=(n_test, k)),
        rs.normal(size=n_train),
        rs.normal(size=n_test),
        np.arange(n_train) % 2,
        np.arange(n_test) % 2,
        n=30,
        seed=seed,
    )
    if result is not None:
        assert -1.0 <= result.lo <= result.hi <= 1.0


# --- the battery --------------------------------------------------------------


@st.composite
def _frames(draw):
    n = draw(st.integers(0, 14))
    ids = draw(st.lists(st.integers(0, 20), min_size=n, max_size=n))
    labels = draw(st.lists(st.integers(0, 1), min_size=n, max_size=n))
    gc = draw(st.lists(st.integers(-4, 4).map(float), min_size=n, max_size=n))
    df = pd.DataFrame({"id": ids, "label": labels, "gc": gc})
    probs = {i: draw(st.floats(0.0, 1.0)) for i in set(ids)}
    return df, probs


@given(
    _frames(),
    st.one_of(st.floats(0.5, 1.0, exclude_min=True), _NON_FINITE),
    st.sampled_from(["nearest", "propensity"]),
    st.one_of(st.none(), st.floats(0.05, 3.0)),
)
@_settings(80)
def test_a_battery_scores_every_confound_and_prints_it_or_refuses(frame, anchor, method, caliper):
    df, probs = frame
    results = _run(
        cc.run_battery,
        df,
        probs,
        {"gc": ["gc"]},
        anchor,
        method=method,
        caliper=caliper,
        max_smd=None,
        require_selective_match=False,
        bootstrap_n=20,
    )
    if results is None:
        return
    assert list(results) == ["gc"]
    result = results["gc"]
    assert np.isfinite(result.recovery)
    assert result.n_positives + result.n_matched_negatives <= len(df)
    text = cc.format_battery(results, anchor)
    assert f"-> {result.verdict}" in text
    assert text.endswith(f"BATTERY PASS: {cc.battery_passes(results)}")

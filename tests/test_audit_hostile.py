"""Hostile and malformed input at every public entry point.

Truncated, oversized, wrong-type, unicode, path-shaped and injection-shaped
input, each beside a positive control that the legitimate path still gives its
exact answer.

Tests marked `xfail(strict=True)` reproduce a defect that is still in the code:
each fails today for the reason in its `reason`, and turns into an XPASS -- a
failure under `strict` -- once the defect is fixed, so the marker has to come
off with the fix. Nothing here edits the package.

Five defects this file first recorded as xfails were fixed on master by the
fail-loud audit (#45): complex cells in object arrays (match_negatives,
incremental_validity, grouped_delta_ci), a NaN `recovery_threshold`, a NaN
`max_ci_width`, and an AUROC or anchor outside [0, 1] in `recovery`. Their
tests are plain regression tests now, each seen to fail on the code before #45.
"""

from __future__ import annotations

import linecache
import random
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

_PACKAGE = Path(cc.__file__).resolve().parent


def _raised_by_package(excinfo: pytest.ExceptionInfo) -> bool:
    """True if the exception came from one of this package's own `raise` lines,
    not leaked from numpy, scipy, scikit-learn or Python."""
    tb = excinfo.tb
    while tb.tb_next is not None:
        tb = tb.tb_next
    path = Path(tb.tb_frame.f_code.co_filename).resolve()
    line = linecache.getline(str(path), tb.tb_lineno).strip()
    return path.parent == _PACKAGE and line.startswith("raise")


@contextmanager
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _obj(values) -> np.ndarray:
    """An object array of numpy complex scalars: what a DataFrame object column holds."""
    return np.array([np.complex128(v) for v in values], dtype=object)


def test_the_package_raise_check_tells_a_refusal_from_a_leaked_error():
    with pytest.raises(ValueError) as own:
        cc.bootstrap_auroc([0, 1], [0.5])
    assert _raised_by_package(own)
    with pytest.raises(ValueError) as leaked:
        np.max(np.array([]))
    assert not _raised_by_package(leaked)


# --- truncated input ----------------------------------------------------------

_Y = np.array([0, 1] * 5)
_P = np.linspace(0.0, 1.0, 10)

_TRUNCATED = {
    "bootstrap_auroc": (
        lambda k: cc.bootstrap_auroc(_Y[:k], _P, n=20),
        "y has 9 entries, p has 10",
    ),
    "ablation_control": (
        lambda k: cc.ablation_control(_Y[:k], _P, _P[::-1], n=20),
        "lengths differ: y=9, real=10, ablated=10",
    ),
    "paired_delta_auroc": (
        lambda k: cc.paired_delta_auroc(_Y[:k], _P, _P[::-1], n=20),
        "lengths differ: y=9, base=10, augmented=10",
    ),
    "grouped_delta_ci": (
        lambda k: cc.grouped_delta_ci(_P[:k], _P[::-1], np.arange(10), n=20),
        "shapes differ: real=(9,), ko=(10,), groups=(10,)",
    ),
    "assert_ablation_changed_input": (
        lambda k: cc.assert_ablation_changed_input(_P[:k], _P[::-1]),
        (
            "ablation: shapes differ, real=(9,) ablated=(10,); these are meant to be the "
            "same inputs with structure destroyed"
        ),
    ),
    "match_negatives": (
        lambda k: cc.match_negatives(np.ones((2, 1)), list("abcdef")[:k], np.arange(6.0)[:, None]),
        "neg_ids has 5 entries but neg_vecs has 6 rows",
    ),
    "knockout_span": (
        lambda k: cc.knockout_span("ACGTACGTAC"[:k], 0, 10, 1),
        "span [0, 10) is not inside a sequence of length 9",
    ),
}


@pytest.mark.parametrize("entry", sorted(_TRUNCATED))
def test_an_input_one_element_short_is_refused_by_name(entry):
    call, message = _TRUNCATED[entry]
    call(None)  # positive control: the full-length input is accepted
    with pytest.raises(ValueError) as refused:
        call(-1)
    assert str(refused.value) == message
    assert _raised_by_package(refused)


# --- path-shaped, unicode and injection-shaped labels -------------------------

_HOSTILE_LABELS = [
    "../../etc/passwd",
    "/dev/zero",
    "C:\\Windows\\win.ini",
    "{0}{gc}%s%n",
    "'; DROP TABLE x; --",
    "$(touch pwned)",
    "\x1b[31mred\x1b[0m",
    "中文 路径",
    "ä¸­æ\x96\x87",  # mojibake of the same, C1 controls included
    "Ω≈ç√ 🧬",
    "",
]


class _NoOpens:
    """Records every file the interpreter opens while armed (an audit hook)."""

    armed: ClassVar[bool] = False
    opened: ClassVar[list] = []

    @classmethod
    def hook(cls, event, args):
        if cls.armed and event == "open":
            cls.opened.append(args[0])


sys.addaudithook(_NoOpens.hook)


@contextmanager
def _record_opens():
    _NoOpens.opened = []
    _NoOpens.armed = True
    try:
        yield _NoOpens.opened
    finally:
        _NoOpens.armed = False


def _labelled_frame(ids, gc_name):
    rs = np.random.RandomState(0)
    n = len(ids)
    df = pd.DataFrame({"id": ids, "label": [1] * 10 + [0] * (n - 10), gc_name: rs.normal(size=n)})
    return df, dict(zip(ids, rs.uniform(size=n)))


def test_path_shaped_ids_and_column_names_are_opaque_labels_and_nothing_is_opened(tmp_path):
    # Positive control: the hook does see an open, so an empty list below means
    # nothing was opened, not that nothing was watched.
    with _record_opens() as opened:
        (tmp_path / "x").write_text("")
    assert opened == [str(tmp_path / "x")]

    plain_ids = [f"g{i}" for i in range(40)]
    hostile_ids = [f"{_HOSTILE_LABELS[i % len(_HOSTILE_LABELS)]}#{i}" for i in range(40)]
    df, probs = _labelled_frame(plain_ids, "gc")
    expected = cc.evaluate_confound(df, probs, ["gc"], 0.8, bootstrap_n=50, max_smd=None)

    hostile_df, hostile_probs = _labelled_frame(hostile_ids, "../../etc/passwd")
    with _record_opens() as opened:
        got = cc.evaluate_confound(
            hostile_df, hostile_probs, ["../../etc/passwd"], 0.8, bootstrap_n=50, max_smd=None
        )
    assert opened == []
    assert got.ci == expected.ci
    assert got.verdict == expected.verdict
    assert got.balance.columns == ["../../etc/passwd"]
    assert got.balance.smd_after == expected.balance.smd_after


@pytest.mark.parametrize("label", _HOSTILE_LABELS)
def test_format_strings_in_names_are_printed_literally(label):
    ci = cc.AurocCI(0.75, 0.70, 0.80)
    result = cc.ConfoundResult(label, ci, 0.25 / 0.3, cc.ROBUST, 10, 10, True, True)
    plain = cc.ConfoundResult("gc", ci, 0.25 / 0.3, cc.ROBUST, 10, 10, True, True)
    tail = "AUROC=0.7500 CI[0.7000,0.8000] recovery=0.83 npos=10 -> confound-robust"
    assert cc.format_battery({"gc": plain}, 0.8).splitlines()[2] == f"  {'gc':18s} {tail}"
    assert cc.format_battery({label: result}, 0.8).splitlines()[2] == f"  {label:18s} {tail}"

    report = cc.BalanceReport([label], [0.5], [0.05], [1.0], 10, 10)
    assert report.format().splitlines()[1] == f"  {label}       0.500      0.050    1.000"


@pytest.mark.parametrize(
    "alphabet", ["ACGT", "acgt", "αβγδ", "🧬🦠🧫🔬", "\u0301e\u0308o"], ids=repr
)
def test_a_shuffle_of_any_unicode_alphabet_keeps_every_dinucleotide_count(alphabet):
    r = random.Random(5)
    seq = "".join(r.choice(alphabet) for _ in range(60))
    out = cc.dinucleotide_shuffle(seq, 3)
    assert out.changed is True and out.sequence != seq
    assert sorted(out.sequence) == sorted(seq)
    assert cc.dinucleotide_counts(out.sequence) == cc.dinucleotide_counts(seq)
    assert (out.sequence[0], out.sequence[-1]) == (seq[0], seq[-1])
    assert cc.dinucleotide_shuffle(seq, 3) == out
    knocked = cc.knockout_span(seq, 10, 50, 3)
    assert knocked.sequence[:10] == seq[:10] and knocked.sequence[50:] == seq[50:]
    assert cc.dinucleotide_counts(knocked.sequence[10:50]) == cc.dinucleotide_counts(seq[10:50])


class _Outcome:
    value = None
    refused = False


@contextmanager
def _maybe_refused():
    """Either the body's result (`.value`) or a refusal from the package itself."""
    outcome = _Outcome()
    try:
        yield outcome
    except ValueError as exc:
        info = pytest.ExceptionInfo.from_exc_info((type(exc), exc, exc.__traceback__))
        assert _raised_by_package(info), f"leaked: {exc!r}"
        outcome.refused = True


# --- oversized and undersized values ------------------------------------------


@pytest.mark.xfail(
    strict=True,
    reason="balance._variance squares raw deviations: SMD is 0 for a confound on 2**600 "
    "and inf on 2**-600, so a confounded match reads balanced",
)
@pytest.mark.parametrize("k", [600, -600])
def test_an_smd_does_not_depend_on_the_units_of_the_confound(k):
    pos = np.array([[1.0], [2.0], [3.0]])
    neg = np.array([[5.0], [6.0], [7.0]])
    assert cc.standardized_mean_differences(pos, neg) == [-4.0]  # positive control
    with _quiet():
        got = cc.standardized_mean_differences(np.ldexp(pos, k), np.ldexp(neg, k))
    assert got == pytest.approx([-4.0], rel=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason="balance_report standardises by raw-square variances: a confound on 2**600 has "
    "SMD -0.0 before and after matching and the report calls the match balanced",
)
def test_a_confounded_match_is_not_called_balanced_in_large_units():
    pos = np.arange(10.0)[:, None]
    neg = np.arange(10.0, 30.0)[:, None]
    unit = cc.balance_report(pos, neg, pos, neg[:10])
    assert unit.smd_after == [pytest.approx(-2.127980706395726, rel=1e-12)]
    assert unit.balanced() is False
    with _quiet():
        big = cc.balance_report(*(np.ldexp(g, 600) for g in (pos, neg, pos, neg[:10])))
    assert big.smd_before == pytest.approx(unit.smd_before, rel=1e-12)
    assert big.smd_after == pytest.approx(unit.smd_after, rel=1e-12)
    assert big.balanced() is False


@pytest.mark.xfail(
    strict=True,
    reason="matching._spread takes x.mean(0), whose sum overflows near the float max: "
    "'nearest' leaks scipy's KD-tree ValueError, 'propensity' matches on an "
    "intercept-only model at distance 0",
)
@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_a_match_near_the_float_maximum_is_the_same_match_or_a_refusal(method):
    pos = np.array([[1.0], [1.6], [2.2], [1.3]])
    neg = np.array([[1.4], [0.7], [1.9], [-1.0], [0.1], [0.3]])
    ids = list("abcdef")
    expected = cc.match_negatives(pos, ids, neg, method=method)
    # Positive control: 2**1020 is already units-invariant, bit for bit.
    assert cc.match_negatives(np.ldexp(pos, 1020), ids, np.ldexp(neg, 1020), method=method) == (
        expected
    )
    with _quiet(), _maybe_refused() as outcome:
        outcome.value = cc.match_negatives(
            np.ldexp(pos, 1022), ids, np.ldexp(neg, 1022), method=method
        )
    assert outcome.refused or outcome.value == expected


@pytest.mark.xfail(
    strict=True,
    reason="assert_ablation_changed_input uses allclose's absolute atol=1e-8, so an input "
    "whose every value changed sign is 'identical' when its values are ~1e-9",
)
def test_the_ablation_guard_does_not_depend_on_the_units_of_the_input():
    real = np.array([1.0, 2.0, -3.0, 4.0])
    assert cc.assert_ablation_changed_input(real, -real) is None  # positive control
    with pytest.raises(ValueError, match="the ablated input is identical"):
        cc.assert_ablation_changed_input(np.ldexp(real, -30), np.ldexp(real, -30))
    assert cc.assert_ablation_changed_input(np.ldexp(real, -30), np.ldexp(-real, -30)) is None


_NOT_AN_AUROC = (
    "must be an AUROC, a finite number in [0, 1]; got {}. Recovery is a ratio of "
    "distances from chance, so NaN, an infinity or a percentage would rescale every "
    "verdict silently."
)


def test_recovery_and_verdict_refuse_an_auroc_in_percent():
    # Recorded here as an xfail before #45 fixed it: the percent interval below
    # was classified confound-robust.
    assert cc.verdict(cc.AurocCI(0.50, 0.45, 0.55), 0.629) == cc.DRIVEN  # positive control
    assert cc.recovery(0.75, 1.0) == 0.5
    with pytest.raises(ValueError) as anchor:
        cc.recovery(0.75, 62.9)
    assert str(anchor.value) == "anchor " + _NOT_AN_AUROC.format(62.9)
    with pytest.raises(ValueError) as point:
        cc.verdict(cc.AurocCI(50.0, 45.0, 55.0), 0.629)
    assert str(point.value) == "auroc " + _NOT_AN_AUROC.format(50.0)


@pytest.mark.xfail(
    strict=True,
    reason="AurocCI checks only finite and lo <= hi, so AurocCI(50, 45, 55) constructs and "
    "its excludes_chance is True for a chance-level interval given in percent",
)
def test_an_auroc_interval_outside_0_1_is_refused_at_construction():
    assert cc.AurocCI(0.50, 0.45, 0.55).excludes_chance is False  # positive control
    with pytest.raises(ValueError, match="AurocCI"):
        cc.AurocCI(50.0, 45.0, 55.0)


# --- wrong-type and wrong-shape input -----------------------------------------


@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_match_negatives_refuses_complex_values_in_an_object_array(method):
    pos = [1 + 5j, 2 + 5j, 3 + 5j]
    neg = [1, 2, 9, 4, 0.5, 3.3]
    ids = list("abcdef")
    with pytest.raises(ValueError) as refused:
        cc.match_negatives(np.array(pos)[:, None], ids, np.array(neg)[:, None], method=method)
    assert str(refused.value) == (
        "pos_vecs is complex; casting it to float would drop the imaginary part"
    )
    # Positive control: an object array of real numbers is matched as floats.
    as_float = cc.match_negatives(
        np.array([[1.0], [2.0], [3.0]]), ids, np.array(neg, dtype=float)[:, None], method=method
    )
    as_object = cc.match_negatives(
        np.array([[1.0], [2.0], [3.0]], dtype=object),
        ids,
        np.array(neg, dtype=object)[:, None],
        method=method,
    )
    assert as_object == as_float
    with _quiet(), pytest.raises(ValueError) as in_object:
        cc.match_negatives(_obj(pos)[:, None], ids, _obj(neg)[:, None], method=method)
    assert str(in_object.value) == str(refused.value)


def _incremental_data():
    rs = np.random.RandomState(0)
    y = np.r_[np.zeros(20), np.ones(20)].astype(int)
    return rs.normal(size=(40, 1)), rs.normal(size=(40, 1)), rs.normal(size=40), y


def test_incremental_validity_refuses_complex_values_in_an_object_array():
    x, x_test, feature, y = _incremental_data()
    with pytest.raises(ValueError) as refused:
        cc.incremental_validity(x, x_test, feature + 1j, feature, y, y, n=50)
    assert str(refused.value) == (
        "feature_train is complex; casting it to float would drop the imaginary part"
    )
    expected = cc.incremental_validity(x, x_test, feature, feature, y, y, n=50)
    as_object = cc.incremental_validity(x, x_test, feature.astype(object), feature, y, y, n=50)
    assert as_object == expected  # positive control
    with _quiet(), pytest.raises(ValueError) as in_object:
        cc.incremental_validity(x, x_test, _obj(feature + 1j), feature, y, y, n=50)
    assert str(in_object.value) == str(refused.value)


def test_grouped_delta_ci_refuses_complex_values_in_an_object_array():
    real = np.r_[np.full(6, 1.0), np.full(6, 2.0)]
    ko = np.zeros(12)
    groups = np.arange(12)
    with pytest.raises(ValueError) as refused:
        cc.grouped_delta_ci(real + 1j, ko, groups, n=50)
    assert str(refused.value) == (
        "real is complex; casting it to float would drop the imaginary part"
    )
    expected = cc.grouped_delta_ci(real, ko, groups, n=50)
    assert cc.grouped_delta_ci(real.astype(object), ko, groups, n=50) == expected
    with _quiet(), pytest.raises(ValueError) as in_object:
        cc.grouped_delta_ci(_obj(real + 1j), ko, groups, n=50)
    assert str(in_object.value) == str(refused.value)


@pytest.mark.xfail(
    strict=True,
    reason="incremental_validity reshapes a 2-D feature with reshape(-1, 1), so a "
    "(n/2, 2) feature passes the row check and is fitted against the wrong rows",
)
def test_incremental_validity_refuses_a_two_column_feature():
    x, x_test, feature, y = _incremental_data()
    expected = cc.incremental_validity(x, x_test, feature, feature, y, y, n=50)
    column = feature.reshape(-1, 1)
    assert cc.incremental_validity(x, x_test, column, column, y, y, n=50) == expected
    folded = feature.reshape(20, 2)
    with pytest.raises(ValueError, match="feature"):
        cc.incremental_validity(x, x_test, folded, folded, y, y, n=50)


@pytest.mark.xfail(
    strict=True,
    reason="evaluate_confound runs list(columns), so columns='gc' becomes ['g', 'c'] and "
    "it silently matches on two other columns of the frame",
)
def test_a_single_column_name_passed_as_a_str_is_not_split_into_characters():
    rs = np.random.RandomState(0)
    n = 40
    df = pd.DataFrame(
        {
            "id": range(n),
            "label": [1] * 10 + [0] * 30,
            "gc": rs.normal(size=n),
            "g": rs.normal(size=n),
            "c": rs.normal(size=n),
        }
    )
    probs = dict(zip(df.id, rs.uniform(size=n)))
    expected = cc.evaluate_confound(df, probs, ["gc"], 0.8, bootstrap_n=50, max_smd=None)
    assert expected.balance.columns == ["gc"]  # positive control
    with _maybe_refused() as outcome:
        outcome.value = cc.evaluate_confound(df, probs, "gc", 0.8, bootstrap_n=50, max_smd=None)
    assert outcome.refused or outcome.value == expected


@pytest.mark.xfail(
    strict=True,
    reason="bootstrap_auroc reads y.shape[0] before checking y is an array, so a scalar "
    "leaks IndexError: tuple index out of range",
)
def test_bootstrap_auroc_refuses_scalar_input_by_name():
    with pytest.raises(ValueError) as refused:  # positive control: its own refusal
        cc.bootstrap_auroc([0], [0.5])
    assert str(refused.value) == "AUROC needs both classes present in y"
    with pytest.raises(ValueError) as refused:
        cc.bootstrap_auroc(1, 0.5)
    assert _raised_by_package(refused)


_THREE_CLASSES = np.array([0, 1, 2] * 10)
_SCORES = np.linspace(0.0, 1.0, 30)


@pytest.mark.xfail(
    strict=True,
    reason="a y with three classes passes 'both classes present' and leaks scikit-learn's "
    "ValueError \"multi_class must be in ('ovo', 'ovr')\"",
)
@pytest.mark.parametrize(
    "call",
    [
        lambda y: cc.bootstrap_auroc(y, _SCORES, n=20),
        lambda y: cc.ablation_control(y, _SCORES, _SCORES[::-1], n=20),
        lambda y: cc.paired_delta_auroc(y, _SCORES, _SCORES[::-1], n=20),
    ],
    ids=["bootstrap_auroc", "ablation_control", "paired_delta_auroc"],
)
def test_a_label_vector_with_three_classes_is_refused_by_the_package(call):
    call(_THREE_CLASSES % 2)  # positive control: two classes are scored
    with pytest.raises(ValueError) as refused:
        call(_THREE_CLASSES)
    assert _raised_by_package(refused)


_FEW = np.linspace(0.0, 1.0, 10)


@pytest.mark.xfail(
    strict=True,
    reason="the too-few-resamples refusal counts n_pos as y == 1 and n_neg as y == 0, so "
    "-1/+1 labels, which scikit-learn scores, are reported as having no negatives",
)
@pytest.mark.parametrize(
    "call, prefix",
    [
        (
            lambda y: cc.bootstrap_auroc(y, _FEW, n=1, seed=2),
            (
                "only 0 of 1 bootstrap resamples contained both classes; the interval "
                "would be built from too few replicates to mean anything"
            ),
        ),
        (
            lambda y: cc.paired_delta_auroc(y, _FEW, _FEW[::-1], n=1, seed=2),
            (
                "only 0 of 1 resamples contained both classes; the interval would rest on "
                "too few replicates to mean anything"
            ),
        ),
    ],
    ids=["bootstrap_auroc", "paired_delta_auroc"],
)
def test_the_resample_refusal_counts_each_class_whatever_its_label(call, prefix):
    with pytest.raises(ValueError) as zero_one:
        call(np.array([0] + [1] * 9))
    assert str(zero_one.value) == prefix + " (n_pos=9, n_neg=1)"  # positive control
    with pytest.raises(ValueError, match="only 0 of 1") as minus_plus:
        call(np.array([-1] + [1] * 9))
    assert "n_neg=0" not in str(minus_plus.value)


@pytest.mark.parametrize(
    "groups",
    [
        np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, np.nan, np.nan]),
        np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, None, None], dtype=object),
    ],
    ids=["nan", "None"],
)
@pytest.mark.xfail(
    strict=True,
    reason="a missing group label reaches np.unique / a dict keyed by NaN: NaN leaks "
    "KeyError, None leaks numpy's TypeError from sorting",
)
def test_a_missing_group_label_is_refused_or_kept_as_one_group(groups):
    real = np.arange(12, dtype=float)
    ko = np.zeros(12)
    labelled = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=float)
    expected = cc.grouped_delta_ci(real, ko, labelled, n=200)
    assert expected == cc.GroupedDelta(5.5, 2.8333333333333335, 8.166666666666666, 6)
    with _maybe_refused() as outcome:
        outcome.value = cc.grouped_delta_ci(real, ko, groups, n=200)
    assert outcome.refused or outcome.value == expected


@pytest.mark.xfail(
    strict=True,
    reason="sample_control_span never checks start < end, so a reversed span (15, 2) is "
    "nearly invisible and a control inside [2, 15) is reported disjoint=True",
)
@pytest.mark.parametrize("kind", ["Random", "RandomState", "Generator"])
def test_a_reversed_span_does_not_let_a_control_overlap_it(kind):
    def rng(seed):
        return {
            "Random": random.Random,
            "RandomState": np.random.RandomState,
            "Generator": np.random.default_rng,
        }[kind](seed)

    overlapping = []
    for seed in range(10):
        real = cc.sample_control_span(20, 3, [(2, 15)], rng(seed))  # positive control
        assert real.disjoint is True and real.start >= 15 and real.end <= 20
        with _maybe_refused() as outcome:
            outcome.value = cc.sample_control_span(20, 3, [(15, 2)], rng(seed))
        span = outcome.value
        if not outcome.refused and span.disjoint and span.start < 15 and span.end > 2:
            overlapping.append(span)
    assert overlapping == []


@pytest.mark.xfail(
    strict=True,
    reason="dinucleotide_shuffle checks attempts' type, not its sign: attempts=-3 returns "
    "ShuffleResult(attempts=-3) and require_changed blames the sequence",
)
def test_a_negative_attempt_count_is_refused():
    seq = "ACGTTGCAACGGTACCATGA"
    assert cc.dinucleotide_shuffle(seq, 1, attempts=0) == cc.ShuffleResult(seq, False, 0)
    assert cc.dinucleotide_shuffle(seq, 1) == cc.ShuffleResult(  # positive control
        "ATGTAACACGGTTGACCGCA", True, 2
    )
    with pytest.raises(ValueError, match="attempts"):
        cc.dinucleotide_shuffle(seq, 1, attempts=-3)


# --- non-finite and out-of-range parameters -----------------------------------

_NAN_THRESHOLD = (
    " is NaN; every comparison with NaN is False, so it would decide every result "
    "the same way without saying so"
)


def test_a_nan_recovery_threshold_is_refused():
    ci = cc.AurocCI(0.9, 0.85, 0.95)
    assert cc.verdict(ci, 0.9) == cc.ROBUST  # positive control
    assert cc.verdict(ci, 0.9, recovery_threshold=1.0) == cc.ROBUST
    with pytest.raises(ValueError) as refused:
        cc.verdict(ci, 0.9, recovery_threshold=float("nan"))
    assert str(refused.value) == "recovery_threshold" + _NAN_THRESHOLD


_rs = np.random.RandomState(0)
_WY = np.array([0, 1] * 20)
_WP = _rs.uniform(size=40)
_W_CLOSE = _WP + _rs.normal(scale=0.05, size=40)  # a delta that straddles zero
_W_OTHER = _rs.uniform(size=40)  # unrelated scores: the ablation leaves nothing


@pytest.mark.parametrize(
    "call, wide, narrow",
    [
        (
            lambda w: cc.verdict(cc.AurocCI(0.7, 0.51, 0.99), 0.9, max_ci_width=w),
            cc.INCONCLUSIVE,
            cc.PARTIAL,
        ),
        (
            lambda w: cc.ablation_control(_WY, _WP, _W_OTHER, n=200, max_ci_width=w).verdict,
            cc.ABLATION_INCONCLUSIVE,
            cc.STRUCTURE_DEPENDENT,
        ),
        (
            lambda w: cc.paired_delta_auroc(_WY, _WP, _W_CLOSE, n=200, max_ci_width=w).verdict,
            cc.UNDERPOWERED,
            cc.NO_EFFECT,
        ),
    ],
    ids=["verdict", "ablation_control", "paired_delta_auroc"],
)
def test_a_nan_max_ci_width_is_refused(call, wide, narrow):
    assert call(None) == narrow  # positive control: off
    assert call(0.01) == wide  # positive control: on
    with pytest.raises(ValueError) as refused:
        call(float("nan"))
    assert str(refused.value) == "max_ci_width" + _NAN_THRESHOLD


# --- seeds the PRNG takes but the retry arithmetic cannot use -----------------

# The final T occurs once, so most attempts fail the connectivity check and the
# shuffle depends on its retries (sequence.py explains why).
_RETRY_SEQ = "AGGACGCGGAGACCGAAGCGGCCGAAGAGCGAGAAGACACT"


@pytest.mark.xfail(
    strict=True,
    reason="retries reseed from seed + 7919 * k, which a float seed >= ~1e20 absorbs, so "
    "every retry reuses one seed and 39 of 40 seeds come back unchanged (ints: 6)",
)
def test_a_large_float_seed_retries_with_fresh_draws():
    ints = [cc.dinucleotide_shuffle(_RETRY_SEQ, k) for k in range(1, 41)]
    assert sum(not r.changed for r in ints) == 6  # positive control
    assert sum(not cc.dinucleotide_shuffle(_RETRY_SEQ, float(k)).changed for k in range(1, 41)) == 6
    large = [cc.dinucleotide_shuffle(_RETRY_SEQ, 1e300 * k) for k in range(1, 41)]
    assert sum(not r.changed for r in large) <= 20


@pytest.mark.xfail(
    strict=True,
    reason="random.Random hashes a float seed, and hash(nan) is per object since Python "
    "3.10, so dinucleotide_shuffle(seq, nan) differs from call to call",
)
def test_a_nan_seed_is_reproducible_or_refused():
    seq = "ABABBABAABABABBABABAABABBBABABAABABABBAB"
    same = {cc.dinucleotide_shuffle(seq, 5, attempts=1) for _ in range(8)}
    assert len(same) == 1 and same.pop().changed is True  # positive control
    nans = [float("nan") for _ in range(8)]  # alive together: eight distinct objects
    with _maybe_refused() as outcome:
        outcome.value = {cc.dinucleotide_shuffle(seq, x, attempts=1).sequence for x in nans}
    assert outcome.refused or len(outcome.value) == 1

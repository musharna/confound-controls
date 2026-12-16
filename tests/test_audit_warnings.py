"""Warnings hygiene: every public path run with warnings as errors.

The rest of the suite runs under pytest's default filters, and the property
tests silence warnings outright (`warnings.simplefilter("ignore")` in
tests/test_properties.py), because numpy warns on the way to some deliberate
refusals. So nothing checked what a caller who runs with `-W error` -- or who
reads their warnings -- actually gets. Here every test runs with every warning
turned into an exception, and checks two things:

- the valid paths, on realistic inputs, raise no warning at all -- not a
  DeprecationWarning, ResourceWarning, RuntimeWarning or a library
  FutureWarning -- and return exactly the pinned result; and
- where a warning IS the only sign that something went wrong (numpy's
  ComplexWarning on a cast that drops data, an overflow that zeroes an SMD,
  a deprecated stdlib seeding path), the defect is recorded as a strict xfail
  whose `raises=` names the exception it fails with today, so it is seen to
  fail for the stated reason and turns into an XPASS the day it is fixed.

Every pinned value below was computed on both CI Pythons (3.10 and 3.13)
against their locked dependency versions and is identical on each.
"""

from __future__ import annotations

import gc
import math
import random
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc
from confound_controls import (
    ABLATION_INCONCLUSIVE,
    ADDS,
    CONFIRMED,
    NO_EFFECT,
    NOT_CONFIRMED,
    PARTIAL,
    ROBUST,
    STRUCTURE_DEPENDENT,
    AblationResult,
    AurocCI,
    BalanceReport,
    ControlSpan,
    DeltaResult,
    GroupedDelta,
    MatchResult,
    ShuffleResult,
)

pytestmark = pytest.mark.filterwarnings("error")

ComplexWarning = np.exceptions.ComplexWarning
_COMPLEX = "is complex; casting it to float would drop the imaginary part$"


def _recorded(fn, *args, **kwargs):
    """`(fn(*args, **kwargs), [(category name, message), ...])`.

    Records rather than raises, so a test sees every warning a call emits, not
    only the first; `gc.collect()` runs inside the recorder so a file or socket
    left open warns (ResourceWarning) while it is still being listened for.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
        gc.collect()
    return out, [(w.category.__name__, str(w.message).splitlines()[0]) for w in caught]


def _filter_is_live() -> None:
    """Positive control: the module's filter turns a numpy warning into an error."""
    with pytest.raises(RuntimeWarning, match="^overflow encountered in scalar multiply$"):
        np.float64(1e308) * np.float64(10.0)


# --- the harness can fail ---------------------------------------------------


def test_the_recorder_sees_runtime_resource_and_deprecation_warnings():
    _filter_is_live()

    def leak_a_file():
        open(__file__, "rb")  # noqa: SIM115 - left open on purpose

    def deprecated():
        warnings.warn("old", DeprecationWarning, stacklevel=1)
        return 7

    assert _recorded(lambda: np.float64(1e308) * np.float64(10.0)) == (
        np.inf,
        [("RuntimeWarning", "overflow encountered in scalar multiply")],
    )
    out, caught = _recorded(leak_a_file)
    assert out is None
    assert [c for c, _ in caught] == ["ResourceWarning"]
    assert _recorded(deprecated) == (7, [("DeprecationWarning", "old")])
    # And a silent call records nothing.
    assert _recorded(lambda: 3) == (3, [])


# --- the valid paths are silent and exact ------------------------------------


def _scores(n_pos=30, n_neg=30, seed=0):
    rng = np.random.RandomState(seed)
    y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    p = np.round(rng.random_sample(n_pos + n_neg) + 0.3 * y, 3)
    q = np.round(rng.random_sample(n_pos + n_neg) + 0.1 * y, 3)
    return y, p, q


def test_the_auroc_entry_points_are_silent_and_exact():
    _filter_is_live()
    y, p, q = _scores()
    assert _recorded(cc.bootstrap_auroc, y, p, n=200, seed=1) == (
        AurocCI(point=0.8711111111111112, lo=0.7797689865689866, hi=0.956377737328794),
        [],
    )
    # Boolean labels, the other dtype a caller's mask hands in: the same answer.
    assert _recorded(cc.bootstrap_auroc, y.astype(bool), p, n=200, seed=1) == (
        AurocCI(point=0.8711111111111112, lo=0.7797689865689866, hi=0.956377737328794),
        [],
    )
    assert _recorded(cc.ablation_control, y, p, q, n=200, seed=1) == (
        AblationResult(
            auroc_real=0.8711111111111112,
            auroc_ablated=0.4633333333333333,
            delta=0.40777777777777785,
            delta_lo=0.24040178571428567,
            delta_hi=0.5509056732740945,
            ablated_lo=0.32537077120410457,
            ablated_hi=0.6077305927579365,
            verdict=STRUCTURE_DEPENDENT,
            n_resamples_used=200,
        ),
        [],
    )
    # max_ci_width small enough to fire: the INCONCLUSIVE branch is silent too.
    abl, caught = _recorded(cc.ablation_control, y, p, q, n=200, seed=1, max_ci_width=0.1)
    assert (abl.verdict, caught) == (ABLATION_INCONCLUSIVE, [])
    assert _recorded(cc.paired_delta_auroc, y, q, p, n=200, seed=1) == (
        DeltaResult(
            auroc_base=0.4633333333333333,
            auroc_augmented=0.8711111111111112,
            delta=0.40777777777777785,
            lo=0.24040178571428567,
            hi=0.5509056732740945,
            p_delta_le_0=0.0,
            verdict=ADDS,
            n_resamples_used=200,
        ),
        [],
    )
    # recovery and verdict on operands exact in binary: 0.25 / 0.5.
    assert _recorded(cc.recovery, 0.75, 1.0) == (0.5, [])
    assert _recorded(cc.verdict, AurocCI(0.75, 0.625, 0.875), 1.0) == (PARTIAL, [])
    assert _recorded(cc.verdict, AurocCI(0.875, 0.75, 1.0), 1.0) == (ROBUST, [])
    # Negative control in the same test: a single-class y is refused, silently.
    with pytest.raises(ValueError, match="^AUROC needs both classes present in y$"):
        cc.bootstrap_auroc(np.ones(10), p[:10])


def test_incremental_validity_is_silent_and_exact():
    # scikit-learn's LogisticRegression and StandardScaler are where a library
    # FutureWarning or ConvergenceWarning would surface; none does here.
    _filter_is_live()
    rng = np.random.RandomState(3)
    x_tr, x_te = rng.normal(size=(80, 2)), rng.normal(size=(60, 2))
    y_tr = np.r_[np.ones(40, int), np.zeros(40, int)]
    y_te = np.r_[np.ones(30, int), np.zeros(30, int)]
    f_tr = rng.normal(size=80) + 0.8 * y_tr
    f_te = rng.normal(size=60) + 0.8 * y_te
    assert _recorded(cc.incremental_validity, x_tr, x_te, f_tr, f_te, y_tr, y_te, n=200) == (
        DeltaResult(
            auroc_base=0.5022222222222222,
            auroc_augmented=0.6233333333333333,
            delta=0.12111111111111106,
            lo=-0.02786197626992956,
            hi=0.27915282988616325,
            p_delta_le_0=0.065,
            verdict=NO_EFFECT,
            n_resamples_used=200,
        ),
        [],
    )
    with pytest.raises(ValueError, match="^train rows differ: confounds=80, feature=79$"):
        cc.incremental_validity(x_tr, x_te, f_tr[:79], f_te, y_tr, y_te, n=200)


def _match_inputs():
    pos = np.round(np.random.RandomState(5).normal(0.5, 1, size=(12, 2)), 2)
    neg = np.round(np.random.RandomState(6).normal(0.0, 1, size=(40, 2)), 2)
    return pos, [f"n{i}" for i in range(40)], neg


def test_nearest_matching_is_silent_and_exact():
    _filter_is_live()
    pos, ids, neg = _match_inputs()
    assert _recorded(cc.match_negatives, pos, ids, neg) == (
        MatchResult(
            matched_ids=["n35", "n5", "n10", "n19", "n7", "n26", "n25", "n11", "n36", "n21"]
            + ["n39", "n17"],
            unmatched_positions=[],
            n_positives=12,
            n_pool=40,
            matched_positions=list(range(12)),
            distances=[
                0.2761584932438065,
                0.4551155792180403,
                0.3682498636396446,
                0.33191286259215314,
                0.5453687202629138,
                0.3081204936950248,
                0.2085488122694578,
                0.3252760872597438,
                0.6459913331654468,
                0.2834859512055398,
                0.49637109733862245,
                0.4615319188122144,
            ],
            caliper=None,
        ),
        [],
    )
    # A constant confound column, which "nearest" divides by a substituted
    # spread of 1 rather than by 0: no divide-by-zero warning, same match.
    with_const = _recorded(
        cc.match_negatives, np.c_[pos, np.ones(12)], ids, np.c_[neg, np.ones(40)]
    )
    assert (with_const[0].matched_ids, with_const[1]) == (
        ["n35", "n5", "n10", "n19", "n7", "n26", "n25", "n11", "n36", "n21", "n39", "n17"],
        [],
    )
    with pytest.raises(ValueError, match="^pos_vecs has NaN or infinite values; "):
        cc.match_negatives(np.r_[pos[:-1], [[np.nan, 0.0]]], ids, neg)


def test_propensity_matching_is_silent_and_pinned():
    # The Newton loop's exp() is where an overflow warning would come from.
    # Floats here go through LAPACK, so they are pinned to 1e-9, not bitwise.
    _filter_is_live()
    pos, ids, neg = _match_inputs()
    got, caught = _recorded(cc.match_negatives, pos, ids, neg, method="propensity", caliper=0.2)
    assert caught == []
    assert got.matched_ids == ["n7", "n26", "n39", "n34", "n19", "n25", "n8", "n27", "n6", "n4"] + [
        "n17"
    ]
    assert (got.unmatched_positions, got.n_positives, got.n_pool) == ([2], 12, 40)
    assert got.matched_positions == [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    assert got.caliper == pytest.approx(0.11564350214184532, rel=1e-9)
    assert got.distances == pytest.approx(
        [
            0.04234669021860049,
            0.011674230216992543,
            0.008475915531026779,
            0.06460022107431396,
            0.035793278894327596,
            0.012460128921003566,
            0.05173892094217081,
            0.06023128019146484,
            0.07368115440841227,
            0.007731692751486996,
            0.047337092622787624,
        ],
        rel=1e-9,
    )
    (pl, nl), caught = _recorded(cc.propensity_logit, pos, neg)
    assert caught == []
    assert pl[:3].tolist() == pytest.approx(
        [-1.2643157987756624, -1.1720628179999781, -0.15771748788794238], rel=1e-9
    )
    assert nl[:3].tolist() == pytest.approx(
        [-0.9662865489161145, -1.904971234027852, -0.9112265520297769], rel=1e-9
    )
    # Perfect separation is refused -- and the refusal itself is silent: the
    # loop stops on |logit| > 30 before exp() can overflow.
    with pytest.raises(ValueError, match="^the propensity model did not converge"):
        cc.propensity_logit(pos + 100.0, neg - 100.0)


def test_balance_is_silent_and_exact():
    _filter_is_live()
    # Hand-computed: means 2 and -2, both variances 2, pooled SD sqrt(2).
    assert _recorded(cc.standardized_mean_differences, [1.0, 3.0], [-3.0, -1.0]) == (
        [4.0 / math.sqrt(2.0)],
        [],
    )
    # A constant column (no spread, equal means) and a 0/1 column: the two
    # branches that divide by something that can be zero, silent.
    report, caught = _recorded(
        cc.balance_report,
        [[1.0, 0.0], [1.0, 1.0], [1.0, 1.0]],
        [[1.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        [[1.0, 1.0], [1.0, 0.0]],
        [[1.0, 0.0], [1.0, 1.0]],
        columns=["const", "flag"],
    )
    assert caught == []
    assert report == BalanceReport(
        columns=["const", "flag"],
        smd_before=[0.0, 0.7071067811865475],  # (2/3 - 1/3) / sqrt(2/9)
        smd_after=[0.0, 0.0],
        variance_ratio_after=[pytest.approx(float("nan"), nan_ok=True)] * 2,
        n_positives_after=2,
        n_negatives_after=2,
    )
    table = (
        "  confound  SMD before  SMD after  var ratio\n"
        "  const       0.000      0.000        -\n"
        "  flag        0.707      0.000        -"
    )
    assert _recorded(report.format) == (table, [])
    assert _recorded(report.balanced) == (True, [])
    with pytest.raises(ValueError, match="^no confound columns; there is nothing to balance$"):
        cc.standardized_mean_differences(np.empty((3, 0)), np.empty((3, 0)))


def _battery_frame():
    n_pos, n_neg = 40, 120
    r = np.random.RandomState(8)
    gc_ = np.round(np.r_[r.normal(0.3, 1, n_pos), r.normal(0, 1, n_neg)], 3)
    df = pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n_pos + n_neg)],
            "label": [1] * n_pos + [0] * n_neg,
            "gc": gc_,
            "len": np.round(r.normal(0, 1, n_pos + n_neg), 3),
        }
    )
    prob = dict(zip(df.id, np.round(r.random_sample(n_pos + n_neg) + 0.2 * df.label, 3)))
    return df, prob


def test_the_battery_is_silent_and_exact():
    # The pandas path: boolean masks, set_index().loc[], isin(), duplicated().
    # A pandas FutureWarning or SettingWithCopyWarning would surface here.
    _filter_is_live()
    df, prob = _battery_frame()
    spec = {"gc": ["gc"], "joint": ["gc", "len"]}
    results, caught = _recorded(cc.run_battery, df, prob, spec, 0.8, bootstrap_n=200, max_smd=None)
    assert caught == []
    assert {
        k: (r.ci, r.verdict, r.n_positives, r.n_matched_negatives) for k, r in results.items()
    } == {
        "gc": (AurocCI(0.6965625, 0.5927265576901636, 0.7949682539682541), PARTIAL, 40, 40),
        "joint": (AurocCI(0.690625, 0.5885344611528821, 0.7919817955691285), PARTIAL, 40, 40),
    }
    assert results["gc"].balance.smd_after == [0.0031779964544610133]
    text = (
        "confound battery (anchor AUROC=0.8000)\n"
        "\n"
        "  gc                 AUROC=0.6966 CI[0.5927,0.7950] recovery=0.66 npos=40 -> partial\n"
        "  joint              AUROC=0.6906 CI[0.5885,0.7920] recovery=0.64 npos=40 -> partial\n"
        "\n"
        "BATTERY PASS: False"
    )
    assert _recorded(cc.format_battery, results, 0.8) == (text, [])
    assert _recorded(cc.battery_passes, results) == (False, [])
    # The same frame with nullable and categorical dtypes: the same answer, silently.
    exotic = df.assign(
        label=df.label.astype("Int64"), gc=df.gc.astype("Float64"), id=df.id.astype("category")
    )
    again, caught = _recorded(cc.evaluate_confound, exotic, prob, ["gc"], 0.8, bootstrap_n=200)
    assert (again.ci, caught) == (results["gc"].ci, [])
    with pytest.raises(ValueError, match="^spec is empty; there is nothing to control for$"):
        cc.run_battery(df, prob, {}, 0.8)


_NEEDS_A_RETRY = "AGACACCCGCAACACCGAGCT"  # as tests/test_sequence.py
_SEQ = "ACGTACGTTGCAACGTTTGCAGGCATACG"  # as tests/test_sequence.py


def test_the_sequence_entry_points_are_silent_and_exact():
    _filter_is_live()
    assert _recorded(cc.dinucleotide_counts, "ACGA") == ({"AC": 1, "CG": 1, "GA": 1}, [])
    assert _recorded(cc.dinucleotide_shuffle, _NEEDS_A_RETRY, 3) == (
        ShuffleResult("ACAGAGCCACCACCGCGAACT", True, 20),
        [],
    )
    # Every seed type random.Random documents on every supported Python.
    for seed in (3, -1, 1.5, "abc", b"abc"):
        out, caught = _recorded(cc.dinucleotide_shuffle, _NEEDS_A_RETRY, seed)
        assert (cc.dinucleotide_counts(out.sequence), caught) == (
            cc.dinucleotide_counts(_NEEDS_A_RETRY),
            [],
        ), seed
    assert _recorded(cc.knockout_span, _SEQ, 4, 20, 7) == (
        ShuffleResult("ACGTACAACGTTGCGTTTGCAGGCATACG", True, 2),
        [],
    )
    for make, start in (
        (np.random.default_rng, 77),
        (np.random.RandomState, 64),
        (random.Random, 5),
    ):
        assert _recorded(cc.sample_control_span, 100, 10, [(20, 60)], make(0)) == (
            ControlSpan(start, 10, True),
            [],
        ), make
    real = np.round(np.random.RandomState(9).normal(0.4, 1, 30), 3)
    ko = np.round(np.random.RandomState(10).normal(0.0, 1, 30), 3)
    groups = np.repeat(np.arange(6), 5)
    pooled = GroupedDelta(0.2812333333333334, -0.27609083333333334, 0.7951, 6)
    assert _recorded(cc.grouped_delta_ci, real, ko, groups, n=300, seed=2) == (pooled, [])
    # String group labels, as a DataFrame's family column hands them in.
    labels = np.array(list("abcdef"))[groups]
    assert _recorded(cc.grouped_delta_ci, real, ko, labels, n=300, seed=2) == (pooled, [])
    control = GroupedDelta(-0.2812333333333334, -0.7951, 0.27609083333333334, 6)
    assert _recorded(cc.grouped_delta_ci, ko, real, groups, n=300, seed=2) == (control, [])
    assert _recorded(cc.confirm_knockout, pooled, control) == (NOT_CONFIRMED, [])
    assert _recorded(cc.confirm_knockout, GroupedDelta(0.5, 0.25, 0.75, 6), control) == (
        CONFIRMED,
        [],
    )
    with pytest.raises(ValueError, match=r"^span \[4, 40\) is not inside a sequence of length 29$"):
        cc.knockout_span(_SEQ, 4, 40, 7)


def test_the_ablation_input_guard_is_silent_on_every_dtype_pair():
    # The exact path compares across dtypes (`real == ablated`), where numpy
    # has in the past warned "elementwise comparison failed" instead of answering.
    _filter_is_live()
    pairs = [
        (np.array([1.0, np.nan]), np.array([2.0, np.nan])),
        (np.array(["a", "b"]), np.array([1, 2])),
        (np.array(["2020-01-01", "NaT"], "M8[D]"), np.array([1, 2])),
        (np.array([1, "a"], object), np.array(["x", "a"])),
        (np.array([1.0]), np.array(["2020-01-01"], "M8[D]")),
    ]
    for real, ablated in pairs:
        assert _recorded(cc.assert_ablation_changed_input, real, ablated) == (None, [])
    # Negative control: identical input holding NaN is refused, silently.
    with pytest.raises(ValueError, match="^ablation: the ablated input is identical"):
        cc.assert_ablation_changed_input(np.array([1.0, np.nan]), np.array([1.0, np.nan]))


# --- defects: a warning is the only sign something went wrong ---------------
#
# Each test below is a strict xfail whose `raises=` is the exception it fails
# with today, so it is seen to fail for the stated reason and not some other.


def _object_complex(values, imag=1.0):
    """`values` as an object array of numpy complex scalars -- what a DataFrame
    with a complex column beside a non-numeric one hands over from .to_numpy()."""
    a = np.asarray(values, dtype=float)
    out = np.empty(a.shape, dtype=object)
    for i, v in np.ndenumerate(a):
        out[i] = np.complex128(v + 1j * imag)
    return out


def _as_object(values):
    a = np.asarray(values, dtype=float)
    return a.astype(object)


@pytest.mark.xfail(
    strict=True,
    raises=ComplexWarning,
    reason="match_negatives refuses a complex ndarray by dtype only; an object array of "
    "complex scalars is cast to its real part with only a ComplexWarning, and matched",
)
@pytest.mark.parametrize("method", ["nearest", "propensity"])
def test_match_negatives_refuses_complex_values_in_an_object_array(method):
    pos, ids, neg = _match_inputs()
    # Positive control: the same real values in object arrays match exactly as
    # the float arrays do, silently.
    want = cc.match_negatives(pos, ids, neg, method=method)
    assert _recorded(cc.match_negatives, _as_object(pos), ids, _as_object(neg), method=method) == (
        want,
        [],
    )
    # The defect: with an imaginary part the caller sees a MatchResult made on
    # the real parts (and, with -W error, numpy's ComplexWarning) instead of
    # the refusal a complex ndarray gets.
    with pytest.raises(ValueError, match="^pos_vecs " + _COMPLEX):
        cc.match_negatives(_object_complex(pos), ids, _as_object(neg), method=method)


@pytest.mark.xfail(
    strict=True,
    raises=ComplexWarning,
    reason="evaluate_confound on an object column of complex confounds raises numpy's "
    "ComplexWarning (from match_negatives' cast) under -W error, not its own refusal",
)
def test_evaluate_confound_refuses_a_complex_object_column_under_warnings_as_errors():
    df, prob = _battery_frame()
    kw = {"max_smd": None, "bootstrap_n": 200}
    # Positive control: the same real values as an object column, silently.
    want = cc.evaluate_confound(df, prob, ["gc"], 0.8, **kw)
    as_object = df.assign(gc=pd.Series(_as_object(df.gc), dtype=object))
    assert _recorded(cc.evaluate_confound, as_object, prob, ["gc"], 0.8, **kw) == (want, [])
    cplx = df.assign(gc=pd.Series(_object_complex(df.gc), dtype=object))
    # tests/test_balance.py accepts either message; without -W error the
    # balance check refuses it, after the match was made on the real parts.
    with pytest.raises(ValueError, match="^(unmatched: pos|pos_vecs) " + _COMPLEX):
        cc.evaluate_confound(cplx, prob, ["gc"], 0.8, **kw)


@pytest.mark.xfail(
    strict=True,
    raises=ComplexWarning,
    reason="incremental_validity refuses a complex ndarray by dtype only; an object array "
    "of complex scalars is fitted on its real part with only a ComplexWarning",
)
@pytest.mark.parametrize(
    "name", ["X_train_confounds", "X_test_confounds", "feature_train", "feature_test"]
)
def test_incremental_validity_refuses_complex_values_in_an_object_array(name):
    rng = np.random.RandomState(3)
    args = {
        "X_train_confounds": rng.normal(size=(80, 2)),
        "X_test_confounds": rng.normal(size=(60, 2)),
    }
    y_tr = np.r_[np.ones(40, int), np.zeros(40, int)]
    y_te = np.r_[np.ones(30, int), np.zeros(30, int)]
    args["feature_train"] = rng.normal(size=80) + 0.8 * y_tr
    args["feature_test"] = rng.normal(size=60) + 0.8 * y_te

    def run(**override):
        merged = {**args, **override}
        return cc.incremental_validity(**merged, y_train=y_tr, y_test=y_te, n=200)

    # Positive control: the same reals in an object array, the same result, silently.
    assert _recorded(run, **{name: _as_object(args[name])}) == (run(), [])
    with pytest.raises(ValueError, match=f"^{name} " + _COMPLEX):
        run(**{name: _object_complex(args[name])})


@pytest.mark.xfail(
    strict=True,
    raises=ComplexWarning,
    reason="grouped_delta_ci refuses a complex ndarray by dtype only; an object array of "
    "complex scalars is bootstrapped on its real part with only a ComplexWarning",
)
@pytest.mark.parametrize("name", ["real", "ko"])
def test_grouped_delta_ci_refuses_complex_values_in_an_object_array(name):
    scores = {
        "real": np.round(np.random.RandomState(9).normal(0.4, 1, 30), 3),
        "ko": np.round(np.random.RandomState(10).normal(0.0, 1, 30), 3),
    }
    groups = np.repeat(np.arange(6), 5)
    pooled = GroupedDelta(0.2812333333333334, -0.27609083333333334, 0.7951, 6)
    as_object = {**scores, name: _as_object(scores[name])}
    assert _recorded(cc.grouped_delta_ci, **as_object, groups=groups, n=300, seed=2) == (
        pooled,
        [],
    )
    cplx = {**scores, name: _object_complex(scores[name])}
    with pytest.raises(ValueError, match=f"^{name} " + _COMPLEX):
        cc.grouped_delta_ci(**cplx, groups=groups, n=300, seed=2)


@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(2.0**20, id="2**20-control"),
        pytest.param(
            2.0**660,
            id="2**660-overflow",
            marks=pytest.mark.xfail(
                strict=True,
                raises=RuntimeWarning,
                reason="standardized_mean_differences squares raw deviations; variances "
                "overflow to inf with a RuntimeWarning and the SMD reads 0.0 (balanced)",
            ),
        ),
        pytest.param(
            2.0**-700,
            id="2**-700-underflow",
            marks=pytest.mark.xfail(
                strict=True,
                raises=AssertionError,
                reason="standardized_mean_differences squares raw deviations; variances "
                "underflow to 0 silently and the SMD reads inf",
            ),
        ),
    ],
)
def test_smd_is_unchanged_by_a_power_of_two_rescale(scale):
    # A power of two scales every mean, deviation and SD exactly, so the SMD
    # comes back as the same bits -- until a variance of raw squares leaves the
    # float range. matching._spread fixed this for the matchers (#33, LESSONS
    # 2026-12-14); balance._variance still squares raw deviations.
    pos, neg = np.array([1.0, 3.0]), np.array([-3.0, -1.0])
    want = [4.0 / math.sqrt(2.0)]
    assert cc.standardized_mean_differences(pos, neg) == want  # positive control
    # Called directly, under the module's filter: an overflow warning raises.
    assert cc.standardized_mean_differences(pos * scale, neg * scale) == want
    # What a caller is told about that match: still imbalanced at any scale.
    report = cc.balance_report(pos * scale, neg * scale, pos * scale, neg * scale)
    assert (report.smd_after, report.balanced()) == (want, False)


_FIRST_TRY = "ACGTTGCAAGCTTACG" * 2


@pytest.mark.xfail(
    sys.version_info < (3, 11),
    strict=True,
    raises=DeprecationWarning,
    reason="on Python 3.10 dinucleotide_shuffle hands a numpy integer seed to "
    "random.Random, which seeds by hash with a DeprecationWarning; np.int64(-1) "
    "hashes to -2 and shuffles unlike -1",
)
@pytest.mark.parametrize("seed", [np.int64(-1), np.int64(3), np.uint8(3)], ids=repr)
def test_a_numpy_integer_seed_is_never_seeded_through_a_deprecated_path(seed):
    # Positive control: the Python int itself shuffles silently.
    want, caught = _recorded(cc.dinucleotide_shuffle, _FIRST_TRY, int(seed))
    assert caught == []
    # Either outcome is the package's documented contract (tests/test_sequence.py,
    # #44): the seed shuffles exactly as the same int does, or -- 3.11+, where
    # random.Random refuses numpy scalars -- the PRNG's own TypeError. What is
    # not acceptable is a third outcome that only a DeprecationWarning reveals.
    try:
        got = cc.dinucleotide_shuffle(_FIRST_TRY, seed)
    except TypeError as exc:
        assert sys.version_info >= (3, 11)
        assert str(exc).startswith("The only supported seed types are")
    else:
        assert got == want


def _family_scores():
    real = np.round(np.random.RandomState(9).normal(0.4, 1, 30), 3)
    ko = np.round(np.random.RandomState(10).normal(0.0, 1, 30), 3)
    return real, ko, np.repeat(np.arange(6.0), 5)


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason="grouped_delta_ci keys its group index on np.unique's NaN, which no other NaN "
    "equals, so a NaN group label leaks KeyError: np.float64(nan)",
)
def test_grouped_delta_ci_takes_or_refuses_a_nan_group_label():
    # Found while sweeping this module for warnings; not itself a warning. A
    # family column read from a table with a missing family is float with NaN.
    real, ko, groups = _family_scores()
    with_nan, relabelled = groups.copy(), groups.copy()
    with_nan[:5] = np.nan
    relabelled[:5] = 99.0  # sorts last, where np.unique puts NaN
    # Positive control: the same grouping with an ordinary label, silently.
    want, caught = _recorded(cc.grouped_delta_ci, real, ko, relabelled, n=300, seed=2)
    assert caught == []
    assert want.n_groups == 6
    try:
        got = cc.grouped_delta_ci(real, ko, with_nan, n=300, seed=2)
    except ValueError as exc:  # a refusal naming the cause is a fix too
        assert "NaN" in str(exc) and "group" in str(exc)
    else:
        assert got == want


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="assert_ablation_changed_input compares object arrays holding pd.NA with "
    "`a != a`, which yields NA, and leaks TypeError: boolean value of NA is ambiguous",
)
def test_the_ablation_guard_handles_pandas_na_in_an_object_array():
    # Found while sweeping this module for warnings; not itself a warning.
    # `.to_numpy()` of a nullable (Float64/Int64) frame holding a missing value
    # is an object array of pd.NA, which _missing's docstring sets out to cover.
    frame = pd.DataFrame({"a": pd.array([1.0, None, 3.0], dtype="Float64"), "b": [1.0, 2.0, 3.0]})
    real = frame.to_numpy()
    assert real.dtype == object and real[1, 0] is pd.NA
    # Positive control: the same with np.nan, pandas' other missing value.
    nan_real = np.array([[1.0, 1.0], [np.nan, 2.0], [3.0, 3.0]], dtype=object)
    with pytest.raises(ValueError, match="^ablation: the ablated input is identical"):
        cc.assert_ablation_changed_input(nan_real, nan_real.copy())
    changed = frame.assign(b=[9.0, 9.0, 9.0]).to_numpy()
    assert cc.assert_ablation_changed_input(real, changed) is None
    with pytest.raises(ValueError, match="^ablation: the ablated input is identical"):
        cc.assert_ablation_changed_input(real, real.copy())

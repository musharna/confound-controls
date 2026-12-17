"""Audit: hidden shared state between calls, between tests and between processes.

What is checked, for every public entry point:

- it neither reads nor moves a process-wide stream (numpy's global RandomState,
  the `random` module) and leaves process-wide settings (numpy's error state,
  scikit-learn's config, the warnings filters, the environment) as it found them;
- nothing is cached between calls: an intervening call on other values of the
  same shape does not change the next answer;
- it does not write to its inputs, and its results are not aliased to them;
- string keys (ids, groups) give the same answer in processes with different
  hash seeds.

Every check pins the exact answer, so a test that passes because a call did
nothing (or raised early) cannot pass. Two bugs are reproduced as strict
xfails at the end: a refusal that holds only while a process-wide
scikit-learn setting is off, and a seed that Python 3.10 hashes per process.
"""

from __future__ import annotations

import collections
import contextlib
import copy
import os
import random
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn

from confound_controls import (
    ablation_control,
    balance_report,
    bootstrap_auroc,
    dinucleotide_shuffle,
    evaluate_confound,
    grouped_delta_ci,
    incremental_validity,
    knockout_span,
    match_negatives,
    paired_delta_auroc,
    propensity_logit,
    run_battery,
    sample_control_span,
)

ROOT = Path(__file__).resolve().parents[1]
TESTS = Path(__file__).resolve().parent
SEQ = "ACGTTGCAACGGTACGATCGATCGGCTAGCTAACG"
TIGHT = {"rel": 1e-12, "abs": 1e-12}


# --- inputs ----------------------------------------------------------------
# Built fresh on every call, never held at module level, and handed over
# READ-ONLY: a call that wrote into its input would raise instead of passing.


def _frozen(*arrays):
    for a in arrays:
        a.flags.writeable = False
    return arrays


def _scores(shift=0):
    y = np.array([0, 1] * 20)
    rs = np.random.RandomState(3 + shift)
    p = rs.rand(40) * 0.8 + 0.25 * y
    q = rs.rand(40) * 0.8 + 0.1 * y
    return _frozen(y, p, q)


def _confounds():
    rs = np.random.RandomState(5)
    pos = rs.normal(size=(12, 2)) + 0.3
    neg = rs.normal(size=(40, 2))
    return _frozen(pos, neg)


def _frame(id_prefix=""):
    rs = np.random.RandomState(9)
    n_pos, n_neg = 20, 80
    ids = [f"{id_prefix}{i}" if id_prefix else i for i in range(n_pos + n_neg)]
    df = pd.DataFrame(
        {
            "id": ids,
            "label": [1] * n_pos + [0] * n_neg,
            "gc": np.r_[rs.normal(0.2, 1, n_pos), rs.normal(0, 1, n_neg)],
            "len": np.r_[rs.normal(0.1, 1, n_pos), rs.normal(0, 1, n_neg)],
        }
    )
    prob = rs.rand(n_pos + n_neg) * 0.7 + 0.3 * df["label"].to_numpy()
    return df, dict(zip(ids, prob.tolist()))


def _knockout_scores(group_prefix=None):
    rs = np.random.RandomState(4)
    real = rs.normal(size=30)
    ko = real - 0.3 + rs.normal(scale=0.2, size=30)
    groups = np.repeat(np.arange(6), 5)
    if group_prefix is not None:
        groups = np.array([f"{group_prefix}{g}" for g in groups])
    return _frozen(real, ko, groups)


def _incremental():
    rs = np.random.RandomState(2)
    x_tr, x_te = rs.normal(size=(60, 2)), rs.normal(size=(40, 2))
    y_tr, y_te = np.array([0, 1] * 30), np.array([0, 1] * 20)
    f_tr = rs.normal(size=60) + 0.8 * y_tr
    f_te = rs.normal(size=40) + 0.8 * y_te
    return _frozen(x_tr, x_te, f_tr, f_te, y_tr, y_te)


# --- every public entry point, as a flat summary of its result ---------------

_BATTERY_KW = {"bootstrap_n": 200, "seed": 7, "max_smd": 0.25}


def _call(name):
    if name == "bootstrap_auroc":
        y, p, _ = _scores()
        r = bootstrap_auroc(y, p, n=200, seed=7)
        return (r.point, r.lo, r.hi)
    if name == "ablation_control":
        y, p, q = _scores()
        r = ablation_control(y, p, q, n=200, seed=7)
        return (r.delta, r.delta_lo, r.delta_hi, r.ablated_lo, r.ablated_hi, r.verdict)
    if name == "paired_delta_auroc":
        y, p, q = _scores()
        r = paired_delta_auroc(y, q, p, n=200, seed=7)
        return (r.delta, r.lo, r.hi, r.p_delta_le_0, r.verdict)
    if name == "incremental_validity":
        r = incremental_validity(*_incremental(), n=200, seed=7)
        return (r.auroc_base, r.auroc_augmented, r.lo, r.hi, r.verdict)
    if name == "match_negatives":
        pos, neg = _confounds()
        r = match_negatives(pos, list(range(40)), neg)
        return (*r.matched_ids, r.distances[0])
    if name == "match_negatives_propensity":
        pos, neg = _confounds()
        r = match_negatives(pos, list(range(40)), neg, method="propensity", caliper=0.2)
        return (*r.matched_ids, *r.unmatched_positions, r.caliper)
    if name == "propensity_logit":
        pos, neg = _confounds()
        a, b = propensity_logit(pos, neg)
        return (a[0], a[1], b[0], b[1])
    if name == "balance_report":
        pos, neg = _confounds()
        r = balance_report(pos, neg, pos, neg[:12])
        return (*r.smd_before, *r.smd_after, *r.variance_ratio_after)
    if name == "evaluate_confound":
        df, pm = _frame()
        r = evaluate_confound(df, pm, ["gc", "len"], 0.75, **_BATTERY_KW)
        return (r.ci.point, r.ci.lo, r.ci.hi, r.verdict, r.n_positives, r.n_matched_negatives)
    if name == "run_battery":
        df, pm = _frame()
        r = run_battery(df, pm, {"gc": ["gc"], "len": ["len"]}, 0.75, **_BATTERY_KW)
        return (r["gc"].ci.point, r["gc"].verdict, r["len"].ci.point, r["len"].verdict)
    if name == "dinucleotide_shuffle":
        r = dinucleotide_shuffle(SEQ, 7)
        return (r.sequence, r.changed, r.attempts)
    if name == "knockout_span":
        r = knockout_span(SEQ, 5, 20, 3)
        return (r.sequence, r.changed)
    if name == "sample_control_span":
        r = sample_control_span(100, 10, [(20, 40), (60, 70)], random.Random(11))
        return (r.start, r.length, r.disjoint)
    if name == "grouped_delta_ci":
        r = grouped_delta_ci(*_knockout_scores(), n=200, seed=7)
        return (r.mean, r.lo, r.hi, r.n_groups)
    raise KeyError(name)


EXPECTED = {
    "bootstrap_auroc": (0.835, 0.7173625, 0.9428356799450549),
    "ablation_control": (
        0.235,
        0.04797979797979801,
        0.39680303030303044,
        0.43046699228890645,
        0.7920426065162908,
        "structure-dependent",
    ),
    "paired_delta_auroc": (
        0.235,
        0.04797979797979801,
        0.39680303030303044,
        0.0,
        "adds-signal",
    ),
    "incremental_validity": (
        0.47,
        0.5875,
        -0.04272781954887214,
        0.2756892230576441,
        "no-added-signal",
    ),
    "match_negatives": (
        *(20, 28, 7, 27, 17, 31, 18, 14, 30, 35, 32, 12),
        0.17588350212459683,
    ),
    "match_negatives_propensity": (
        *(2, 27, 23, 26, 4, 28, 30, 1, 22, 8, 12),
        8,
        0.03874379451915288,
    ),
    "propensity_logit": (
        -1.299626354519268,
        -1.3238165108811963,
        -1.1263911172879313,
        -1.364792698744536,
    ),
    "balance_report": (
        -0.013974385669224142,
        0.18534606842273363,
        -0.20109037400507515,
        0.027690870652179313,
        6.737700214345706,
        1.4413772824562878,
    ),
    "evaluate_confound": (0.825, 0.7067272727272728, 0.9399749373433585, "confound-robust", 20, 20),
    "run_battery": (0.8025, "confound-robust", 0.78, "confound-robust"),
    "dinucleotide_shuffle": ("AAGCGGACGCTGCGGACGTAATACTCACGTATTCG", True, 1),
    "knockout_span": ("ACGTTGACAATACGTCGGCGATCGGCTAGCTAACG", True),
    "sample_control_span": (71, 10, True),
    "grouped_delta_ci": (0.30408877570933013, 0.20822419842005144, 0.3895441258172359, 6),
}
NAMES = sorted(EXPECTED)


def _same(actual, expected):
    """Floats to 1e-12, everything else (labels, ids, counts) exactly.

    Not one `pytest.approx` over the whole tuple: with a relative tolerance,
    pytest 9.2 raises TypeError on a str element (a verdict, a sequence)
    instead of comparing it, where 9.1 compared it with ==.
    """
    return len(actual) == len(expected) and all(
        a == pytest.approx(e, **TIGHT) if isinstance(e, float) else a == e
        for a, e in zip(actual, expected)
    )


def _matches(name, summary):
    return _same(summary, EXPECTED[name])


@pytest.fixture
def restore_global_rngs():
    """These tests reseed the global streams on purpose; put them back after."""
    np_state, py_state = np.random.get_state(), random.getstate()
    yield
    np.random.set_state(np_state)
    random.setstate(py_state)


def _process_state():
    np_rng = np.random.get_state()
    return {
        "numpy global RandomState": (np_rng[0], np_rng[1].tobytes(), *np_rng[2:]),
        "random module": random.getstate(),
        "numpy error state": np.geterr(),
        "numpy print options": np.get_printoptions(),
        "scikit-learn config": sklearn.get_config(),
        "warnings filters": list(warnings.filters),
        "environment": dict(os.environ),
    }


# --- process-wide state ----------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_a_call_leaves_every_process_wide_setting_and_stream_as_it_found_it(
    name, restore_global_rngs, monkeypatch
):
    # Twice, from two different starting states. A call that SETS a setting
    # (or reseeds a stream) to a fixed value leaves it as it found it whenever
    # it was already at that value -- on a second call, or after another test
    # set it -- but it cannot match two different starting states.
    for start in ("defaults", "altered"):
        with contextlib.ExitStack() as stack:
            if start == "altered":
                np.random.seed(1)
                random.seed(1)
                stack.enter_context(np.errstate(under="warn"))
                stack.enter_context(sklearn.config_context(working_memory=512))
                stack.enter_context(warnings.catch_warnings())
                warnings.filterwarnings("default", message="audit sentinel")
                monkeypatch.setenv("CONFOUND_CONTROLS_AUDIT", "altered")
            else:
                np.random.seed(0)
                random.seed(0)
            before = _process_state()
            summary = _call(name)
            after = _process_state()
        changed = [key for key in before if before[key] != after[key]]
        assert changed == [], f"{name} changed {changed}, starting from {start}"
        assert _matches(name, summary)  # positive control: the call did its work


@pytest.mark.parametrize("name", NAMES)
def test_a_result_does_not_depend_on_where_the_global_streams_stand(name, restore_global_rngs):
    np.random.seed(0)
    random.seed(0)
    first = _call(name)
    np.random.seed(123456)
    random.seed("another stream")
    second = _call(name)
    assert first == second
    assert _matches(name, first)


def test_sample_control_span_draws_from_the_rng_it_is_given_and_no_other(restore_global_rngs):
    np.random.seed(1)
    random.seed(1)
    before = _process_state()
    rng = random.Random(11)
    untouched = random.Random(11).getstate()
    span = sample_control_span(100, 10, [(20, 40), (60, 70)], rng)
    assert _process_state() == before  # the global streams did not move
    assert rng.getstate() != untouched  # the caller's stream did: it was used
    assert (span.start, span.length, span.disjoint) == (71, 10, True)
    # A fresh rng seeded alike gives the same span: no stream is carried over.
    again = sample_control_span(100, 10, [(20, 40), (60, 70)], random.Random(11))
    assert again == span


# --- nothing carried from one call to the next ------------------------------


def test_bootstrap_auroc_answers_each_call_from_its_own_inputs():
    y, p, _ = _scores()
    y2, p2, _ = _scores(shift=1)  # same shapes, other values
    first = bootstrap_auroc(y, p, n=200, seed=7)
    other = bootstrap_auroc(y2, p2, n=200, seed=7)
    again = bootstrap_auroc(y, p, n=200, seed=7)
    assert again == first
    assert (first.point, first.lo, first.hi) == pytest.approx(EXPECTED["bootstrap_auroc"], **TIGHT)
    assert other.point != first.point  # the intervening call really was different


def test_evaluate_confound_reads_the_probabilities_it_is_given_on_every_call():
    df, pm = _frame()
    flipped = {k: 1.0 - v for k, v in pm.items()}  # same frame, same ids, new scores
    first = evaluate_confound(df, pm, ["gc", "len"], 0.75, **_BATTERY_KW)
    other = evaluate_confound(df, flipped, ["gc", "len"], 0.75, **_BATTERY_KW)
    again = evaluate_confound(df, pm, ["gc", "len"], 0.75, **_BATTERY_KW)
    assert again == first
    assert other.ci.point == pytest.approx(1.0 - first.ci.point, **TIGHT)
    assert other.verdict == "inverted"
    assert (first.ci.point, first.verdict) == (0.825, "confound-robust")


def test_dinucleotide_shuffle_depends_only_on_its_own_sequence_and_seed():
    first = dinucleotide_shuffle(SEQ, 7)
    other = dinucleotide_shuffle(SEQ[::-1], 7)  # same length and composition
    again = dinucleotide_shuffle(SEQ, 7)
    assert again == first
    assert other.sequence != first.sequence
    assert (first.sequence, first.changed) == EXPECTED["dinucleotide_shuffle"][:2]


def test_a_battery_entry_does_not_depend_on_which_entries_ran_before_it():
    df, pm = _frame()
    forward = run_battery(df, pm, {"gc": ["gc"], "len": ["len"]}, 0.75, **_BATTERY_KW)
    backward = run_battery(df, pm, {"len": ["len"], "gc": ["gc"]}, 0.75, **_BATTERY_KW)
    alone = evaluate_confound(df, pm, ["len"], 0.75, name="len", **_BATTERY_KW)
    assert forward["gc"] == backward["gc"]
    assert forward["len"] == backward["len"] == alone
    assert (forward["len"].ci.point, forward["len"].verdict) == (0.78, "confound-robust")


# --- inputs are not written to, results are not aliased to them ---------------


def test_evaluate_confound_writes_to_neither_the_frame_nor_the_probability_map():
    df, pm = _frame()
    df_before, pm_before = df.copy(deep=True), dict(pm)
    columns = ["gc", "len"]
    result = evaluate_confound(df, pm, columns, 0.75, **_BATTERY_KW)
    pd.testing.assert_frame_equal(df, df_before)
    assert pm == pm_before
    columns.append("id")  # the caller reuses its list afterwards
    assert result.balance.columns == ["gc", "len"]
    assert (result.ci.point, result.verdict) == (0.825, "confound-robust")


def test_a_defaultdict_probability_map_is_looked_up_not_grown():
    df, pm = _frame()
    missing_one = collections.defaultdict(float, pm)
    del missing_one[0]  # id 0 is a positive, so it is always evaluated
    with pytest.raises(ValueError, match=r"1 evaluated ids have no probability \(e\.g\. \[0\]\)"):
        evaluate_confound(df, missing_one, ["gc", "len"], 0.75, **_BATTERY_KW)
    # The lookup that found the gap must not have filled it with 0.0, or the
    # next call on the same map scores the gap as data.
    assert 0 not in missing_one
    assert len(missing_one) == len(pm) - 1
    complete = collections.defaultdict(float, pm)
    result = evaluate_confound(df, complete, ["gc", "len"], 0.75, **_BATTERY_KW)
    assert len(complete) == len(pm)
    assert (result.ci.point, result.verdict) == (0.825, "confound-robust")


def test_match_and_balance_results_are_not_aliased_to_their_inputs_or_each_other():
    pos, neg = _confounds()
    neg_ids = list(range(40))
    first = match_negatives(pos, neg_ids, neg)
    neg_ids.reverse()  # the caller reuses its id list
    first.matched_ids.clear()  # and edits a result it holds
    second = match_negatives(pos, list(range(40)), neg)
    # A result handed back again (a cache) or built on the caller's list
    # would show either edit here.
    assert (*second.matched_ids, second.distances[0]) == pytest.approx(
        EXPECTED["match_negatives"], **TIGHT
    )

    columns = ["gc", "len"]
    report = balance_report(pos, neg, pos, neg[:12], columns=columns)
    columns[0] = "renamed"
    report.smd_after[0] = 0.0
    fresh = balance_report(pos, neg, pos, neg[:12], columns=["gc", "len"])
    assert report.columns == ["gc", "len"]
    assert fresh.smd_after == pytest.approx(EXPECTED["balance_report"][2:4], **TIGHT)


def test_sample_control_span_does_not_consume_or_edit_the_callers_spans():
    spans = [(20, 40), (60, 70)]
    snapshot = copy.deepcopy(spans)
    first = sample_control_span(100, 10, spans, random.Random(11))
    assert spans == snapshot  # checked after each call: two edits can cancel
    second = sample_control_span(100, 10, spans, random.Random(11))
    assert spans == snapshot
    assert first == second
    assert (first.start, first.disjoint) == (71, True)


# --- across processes --------------------------------------------------------


def _string_keyed_summary():
    """The same data as EXPECTED, keyed by strings instead of ints.

    np.unique and a DataFrame keep string keys in a fixed order, so these
    results must equal the int-keyed ones exactly -- in every process,
    whatever its hash seed.
    """
    df, pm = _frame(id_prefix="s")
    r = evaluate_confound(df, pm, ["gc", "len"], 0.75, **_BATTERY_KW)
    pos, neg = _confounds()
    m = match_negatives(pos, [f"n{i}" for i in range(40)], neg)
    g = grouped_delta_ci(*_knockout_scores(group_prefix="g"), n=200, seed=7)
    s = dinucleotide_shuffle(SEQ, 7)
    return (
        (r.ci.point, r.ci.lo, r.ci.hi, r.verdict, r.n_positives, r.n_matched_negatives),
        tuple(m.matched_ids),
        (g.mean, g.lo, g.hi, g.n_groups),
        s.sequence,
    )


def _in_child(code, hash_seed):
    env = {**os.environ, "PYTHONHASHSEED": str(hash_seed)}
    prelude = f"import sys; sys.path[:0] = [{str(ROOT)!r}, {str(TESTS)!r}]\n"
    done = subprocess.run(
        [sys.executable, "-c", prelude + code],
        capture_output=True,
        text=True,
        check=False,  # the assert below shows the child's stderr
        env=env,
        cwd=ROOT,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_string_keys_give_the_same_answer_in_every_process():
    here = _string_keyed_summary()
    # Positive control: string keys change nothing but the labels.
    assert _same(here[0], EXPECTED["evaluate_confound"])
    assert here[1] == tuple(f"n{i}" for i in EXPECTED["match_negatives"][:-1])
    assert here[2] == pytest.approx(EXPECTED["grouped_delta_ci"], **TIGHT)
    assert here[3] == EXPECTED["dinucleotide_shuffle"][0]
    code = "import test_audit_sharedstate as t; print(repr(t._string_keyed_summary()))"
    runs = {_in_child(code, hash_seed) for hash_seed in (0, 1, 2)}
    assert runs == {repr(here)}


_INT_SEED_CHILD = """
from confound_controls import dinucleotide_shuffle
print(dinucleotide_shuffle({seq!r}, 7).sequence)
"""
_TUPLE_SEED_CHILD = """
from confound_controls import dinucleotide_shuffle
try:
    print(dinucleotide_shuffle({seq!r}, ("chr1", 5)).sequence)
except TypeError as e:
    print("TypeError:", e)
"""


@pytest.mark.xfail(
    sys.version_info < (3, 11),
    strict=True,
    raises=pytest.fail.Exception,
    reason="dinucleotide_shuffle accepts a tuple seed on Python 3.10, where "
    "random.Random hashes it per process: the shuffle changes with PYTHONHASHSEED",
)
def test_a_seed_is_refused_or_shuffles_alike_in_every_process():
    # Positive control: an int seed is the same shuffle in every process.
    int_runs = {_in_child(_INT_SEED_CHILD.format(seq=SEQ), h) for h in (0, 1, 2)}
    assert int_runs == {EXPECTED["dinucleotide_shuffle"][0]}
    runs = {_in_child(_TUPLE_SEED_CHILD.format(seq=SEQ), h) for h in (0, 1, 2)}
    refused = {r for r in runs if r.startswith("TypeError:")}
    if refused and refused != runs:
        pytest.fail(f"a tuple seed was refused in some processes only: {runs}")
    if len(runs) != 1:
        pytest.fail(
            f"the same (seq, seed) gave {len(runs)} different shuffles in "
            f"{len(runs)} processes: {sorted(runs)}"
        )


# --- a refusal that holds only while a process-wide setting is off ------------


def _with_nan(name):
    """Call `name` with one NaN score or feature; everything else as in EXPECTED."""
    if name in ("bootstrap_auroc", "ablation_control", "paired_delta_auroc"):
        y, p, q = _scores()
        p = p.copy()
        p[3] = np.nan
        if name == "bootstrap_auroc":
            return bootstrap_auroc(y, p, n=200, seed=7)
        if name == "ablation_control":
            return ablation_control(y, p, q, n=200, seed=7)
        return paired_delta_auroc(y, q, p, n=200, seed=7)
    if name == "evaluate_confound":
        df, pm = _frame()
        pm[0] = float("nan")  # id 0 is a positive, so it is always evaluated
        return evaluate_confound(df, pm, ["gc", "len"], 0.75, **_BATTERY_KW)
    if name == "incremental_validity":
        x_tr, x_te, f_tr, f_te, y_tr, y_te = _incremental()
        f_te = f_te.copy()
        f_te[0] = np.nan
        return incremental_validity(x_tr, x_te, f_tr, f_te, y_tr, y_te, n=200, seed=7)
    if name == "grouped_delta_ci":
        real, ko, groups = _knockout_scores()
        real = real.copy()
        real[0] = np.nan
        return grouped_delta_ci(real, ko, groups, n=200, seed=7)
    if name == "match_negatives":
        pos, neg = _confounds()
        pos = pos.copy()
        pos[0, 0] = np.nan
        return match_negatives(pos, list(range(40)), neg)
    raise KeyError(name)


def _relies_on_sklearn(where):
    return pytest.mark.xfail(
        strict=True,
        raises=pytest.fail.Exception,
        reason=f"{where} refuses a NaN score only through scikit-learn's input "
        f"check, which sklearn.set_config(assume_finite=True) turns off process-wide",
    )


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("bootstrap_auroc", marks=_relies_on_sklearn("bootstrap_auroc")),
        pytest.param("ablation_control", marks=_relies_on_sklearn("ablation_control")),
        pytest.param("paired_delta_auroc", marks=_relies_on_sklearn("paired_delta_auroc")),
        pytest.param("incremental_validity", marks=_relies_on_sklearn("incremental_validity")),
        # These check for NaN themselves, so the setting cannot reach them.
        # evaluate_confound joined them in #48 (its missing-probability refusal).
        "evaluate_confound",
        "grouped_delta_ci",
        "match_negatives",
    ],
)
def test_a_nan_input_is_refused_whatever_the_process_wide_sklearn_config(name):
    # Positive controls: the refusal exists with the default config, and the
    # setting changes nothing about a finite input.
    with pytest.raises(ValueError, match="NaN"):
        _with_nan(name)
    with sklearn.config_context(assume_finite=True):
        assert _matches(name, _call(name))
    # The setting is process-wide: set by any other library, or by a caller
    # for speed, it reaches every later call. A NaN score is then ranked as a
    # number and comes back as a confident result instead of a refusal: here
    # bootstrap_auroc moves from 0.835 to 0.8425, paired_delta_auroc says
    # "adds-signal", evaluate_confound "confound-robust".
    with sklearn.config_context(assume_finite=True):
        try:
            result = _with_nan(name)
        except ValueError as e:
            assert "NaN" in str(e)
        else:
            pytest.fail(f"{name} returned {result} for a NaN input")

"""Table-driven invariants of the battery (evaluate_confound, run_battery,
battery_passes, format_battery).

Hypothesis is not a locked dependency (see tests/test_properties.py), so these
run everywhere as tables: each invariant is checked on every row of a small
grid of datasets, matching methods and calipers, and each states something the
battery must hold whatever the data -- a count identity, a symmetry, or an
input change that must not move the result. Every equality is exact unless
the arithmetic says otherwise, so a regression that moves one bit fails.
"""

from __future__ import annotations

import itertools
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from confound_controls import (
    DRIVEN,
    INCONCLUSIVE,
    INVERTED,
    PARTIAL,
    ROBUST,
    AurocCI,
    BalanceReport,
    ConfoundResult,
    battery_passes,
    evaluate_confound,
    format_battery,
    match_negatives,
    recovery,
    run_battery,
    verdict,
)

BOOT = 60


def _data(seed, n_pos, n_neg, drives):
    """Two confounds, a third column nobody reads, and scores without ties.

    `drives` picks what the score tracks: the label ("label"), confound a
    ("a"), or nothing ("noise"). Negatives are spread wider than positives so
    the pool always holds close and far candidates.
    """
    rng = np.random.default_rng(seed)
    n = n_pos + n_neg
    label = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    a = np.r_[rng.normal(0.6, 0.5, n_pos), rng.normal(0.0, 1.0, n_neg)]
    b = rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "id": [f"s{i:04d}" for i in range(n)],
            "label": label,
            "a": a,
            "b": b,
            "unread": rng.normal(0, 1, n),
        }
    )
    noise = rng.random(n)
    if drives == "label":
        raw = label + rng.normal(0, 0.6, n)
    elif drives == "a":
        raw = a + rng.normal(0, 0.05, n)
    else:
        raw = noise
    score = 1 / (1 + np.exp(-raw))
    assert len(np.unique(score)) == n, "the table relies on scores without ties"
    return df, dict(zip(df["id"], score))


# seed, n_pos, n_neg, what the score tracks, columns, method, caliper
CASES = [
    (0, 30, 120, "label", ["a"], "nearest", None),
    (1, 25, 100, "a", ["a"], "nearest", 0.3),
    (2, 40, 90, "noise", ["a", "b"], "nearest", None),
    (3, 30, 150, "label", ["a", "b"], "propensity", None),
    (4, 35, 140, "a", ["a"], "propensity", 0.2),
    (5, 12, 40, "label", ["b"], "nearest", 0.5),
]
IDS = [f"seed{c[0]}-{c[3]}-{c[5]}-{c[6]}" for c in CASES]


def _eval(df, probs, case, **kw):
    _, _, _, _, columns, method, caliper = case
    kw = {
        "method": method,
        "caliper": caliper,
        "max_smd": None,
        "bootstrap_n": BOOT,
        **kw,
    }
    return evaluate_confound(df, probs, columns, 0.8, **kw)


def _case(case):
    seed, n_pos, n_neg, drives, *_ = case
    df, probs = _data(seed, n_pos, n_neg, drives)
    return df, probs, _eval(df, probs, case)


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_the_scored_design_is_one_to_one_and_accounts_for_every_positive(case):
    df, _, res = _case(case)
    n_pos = int((df["label"] == 1).sum())
    b = res.balance
    assert res.n_positives == res.n_matched_negatives
    assert (b.n_positives_after, b.n_negatives_after) == (res.n_positives, res.n_positives)
    assert res.n_positives + len(res.unmatched_positions) == n_pos
    assert res.match_complete == (res.unmatched_positions == [])
    assert res.unmatched_positions == sorted(set(res.unmatched_positions))
    assert all(0 <= i < n_pos for i in res.unmatched_positions)
    assert res.match_selective == (res.n_matched_negatives < int((df["label"] == 0).sum()))


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_recovery_and_verdict_are_those_of_the_returned_interval(case):
    _, _, res = _case(case)
    assert res.recovery == recovery(res.ci.point, 0.8)
    assert res.verdict == verdict(res.ci, 0.8, 0.70)
    assert res.ci.lo <= res.ci.hi and 0.0 <= res.ci.lo and res.ci.hi <= 1.0
    assert res.verdict in {ROBUST, DRIVEN, PARTIAL, INVERTED}


_RENAMES = {
    "int": lambda s: int(s[1:]) * 7 + 3,
    "tuple": lambda s: ("chr1", int(s[1:])),
    "unicode": lambda s: "é中\U0001f9ec" + s,
    "bytes": lambda s: s.encode(),
    "mixed int/str": lambda s: int(s[1:]) if int(s[1:]) % 2 else s,
    "negative int": lambda s: -int(s[1:]) - 1,
}


@pytest.mark.parametrize("rename", list(_RENAMES), ids=list(_RENAMES))
@pytest.mark.parametrize("case", CASES[:4], ids=IDS[:4])
def test_renaming_ids_one_to_one_changes_nothing_but_the_ids(case, rename):
    df, probs, res = _case(case)
    f = _RENAMES[rename]
    renamed = df.assign(id=[f(i) for i in df["id"]])
    assert _eval(renamed, {f(k): v for k, v in probs.items()}, case) == res


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_what_the_evaluation_does_not_read_does_not_move_it(case):
    df, probs, res = _case(case)
    # Columns it does not read, in any order, and another frame index.
    shuffled = df[["unread", "b", "label", "a", "id"]].assign(extra="x")
    shuffled.index = [7] * len(df)  # duplicated index labels
    # Probabilities for ids not in the frame, and new scores for every
    # negative the match did not take (each a new value, not a missing one).
    taken = set(df["id"]) - set(_unscored(df, probs, case))
    extra = {f"ghost{i}": float(i) for i in range(5)}
    moved = {k: (v if k in taken else 1.0 - v) for k, v in probs.items()}
    assert _eval(shuffled, {**moved, **extra}, case) == res


def _unscored(df, probs, case):
    """Ids the match leaves out: negatives it did not take, positives it dropped."""
    _, _, _, _, columns, method, caliper = case
    pos, neg = df[df["label"] == 1], df[df["label"] == 0]
    m = match_negatives(
        pos[columns].to_numpy(),
        neg["id"].tolist(),
        neg[columns].to_numpy(),
        method=method,
        caliper=caliper,
    )
    out = sorted(set(neg["id"]) - set(m.matched_ids))
    out += [pos["id"].iloc[i] for i in m.unmatched_positions]
    # Cross-check against the guard, not only the matcher: a NaN score on an
    # id the evaluation leaves out is accepted, and on one it scores is not.
    _eval(df, {**probs, out[0]: float("nan")}, case)
    scored = next(i for i in df["id"] if i not in set(out))
    with pytest.raises(ValueError, match="missing or infinite probability"):
        _eval(df, {**probs, scored: float("nan")}, case)
    return out


@pytest.mark.parametrize(
    "transform",
    [lambda p: p**3, lambda p: np.log(p / (1 - p)), lambda p: 2 * p + 1, np.exp],
    ids=["cube", "logit", "affine", "exp"],
)
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_a_strictly_increasing_transform_of_the_scores_changes_nothing(case, transform):
    # AUROC is a statistic of ranks, and the bootstrap draws the same rows
    # whatever the scores are, so the whole result is bit-for-bit the same.
    df, probs, res = _case(case)
    assert _eval(df, {k: float(transform(v)) for k, v in probs.items()}, case) == res


@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_reversing_the_scores_reflects_the_auroc_about_chance(case):
    df, probs, res = _case(case)
    flipped = _eval(df, {k: -v for k, v in probs.items()}, case, max_smd=None)
    assert flipped.ci.point == pytest.approx(1.0 - res.ci.point, abs=1e-12)
    assert flipped.ci.lo == pytest.approx(1.0 - res.ci.hi, abs=1e-12)
    assert flipped.ci.hi == pytest.approx(1.0 - res.ci.lo, abs=1e-12)
    assert flipped.balance == res.balance  # the match never sees the scores


_BALANCE_SQUARES = pytest.mark.xfail(
    strict=True,
    reason="balance.py (out of this review's scope) takes the SD from squared raw "
    "deviations: at 2**-1000 they square to 0 and |SMD| reads inf (a balanced match "
    "is refused), at 2**1000 to inf and |SMD| reads 0.0 (any match passes max_smd). "
    "The class #33 fixed in matching._spread. Remove this mark with that fix.",
)


@pytest.mark.parametrize(
    "k",
    [
        pytest.param(-1000, marks=_BALANCE_SQUARES),
        -500,
        -30,
        -1,
        1,
        30,
        500,
        pytest.param(1000, marks=_BALANCE_SQUARES),
    ],
)
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_confounds_in_other_power_of_two_units_give_the_same_result(case, k):
    # Matching standardises each confound; a power of two rescales exactly, so
    # the match, the SMDs and the interval are the same bits.
    df, probs, res = _case(case)
    cols = case[4]
    scaled = df.assign(**{c: np.ldexp(df[c].to_numpy(), k) for c in cols})
    got = _eval(scaled, probs, case)
    assert got.ci == res.ci
    assert got.unmatched_positions == res.unmatched_positions
    assert got.balance.smd_after == res.balance.smd_after
    assert got.balance.smd_before == res.balance.smd_before


@pytest.mark.parametrize(
    "convert",
    [lambda v: Decimal(float(v)), Fraction, np.float32, np.array, lambda v: [v]],
    ids=["Decimal", "Fraction", "float32", "0-d array", "one-element list"],
)
def test_score_types_that_rank_as_numbers_are_scored_as_before(convert):
    # Positive control for the missing-or-infinite guard: it judges missing
    # values only, so every score type that used to rank still ranks the same.
    case = CASES[0]
    df, probs, res = _case(case)
    got = _eval(df, {k: convert(v) for k, v in probs.items()}, case)
    if convert is np.float32:  # rounding to float32 keeps the order here
        assert got.ci.point == res.ci.point
    else:
        assert got == res


# --- run_battery / battery_passes / format_battery over tables ---------------

SPECS = [
    {"a": ["a"]},
    {"a": ["a"], "b": ["b"], "joint": ["a", "b"]},
    {"joint": ("b", "a"), 3: ["a"], ("x", 1): ["b"]},
]


@pytest.mark.parametrize("spec", SPECS, ids=["one", "three", "odd keys"])
@pytest.mark.parametrize("case", CASES[:3], ids=IDS[:3])
def test_a_battery_is_its_entries_and_prints_one_row_each(case, spec):
    seed, n_pos, n_neg, drives, _, method, caliper = case
    df, probs = _data(seed, n_pos, n_neg, drives)
    kw = {"method": method, "caliper": caliper, "max_smd": None, "bootstrap_n": BOOT}
    got = run_battery(df, probs, spec, 0.8, **kw)
    assert list(got) == list(spec)
    for name, cols in spec.items():
        assert got[name] == evaluate_confound(df, probs, cols, 0.8, name=name, **kw)
    assert battery_passes(got) == all(r.verdict == ROBUST for r in got.values())
    lines = format_battery(got, 0.8).split("\n")
    assert len(lines) == len(spec) + 4
    assert lines[:2] == ["confound battery (anchor AUROC=0.8000)", ""]
    assert lines[-2:] == ["", f"BATTERY PASS: {battery_passes(got)}"]
    for line, (name, r) in zip(lines[2:-2], got.items()):
        assert line.startswith(f"  {name!s:18s} AUROC={r.ci.point:.4f} ")
        assert f"npos={r.n_positives} -> {r.verdict}" in line


def _result(verdict_, complete, selective, smd_after):
    return ConfoundResult(
        name="x",
        ci=AurocCI(0.7, 0.6, 0.8),
        recovery=0.5,
        verdict=verdict_,
        n_positives=4,
        n_matched_negatives=4,
        match_complete=complete,
        match_selective=selective,
        unmatched_positions=[] if complete else [1, 2],
        balance=None
        if smd_after is None
        else BalanceReport(["c"], [1.0], [smd_after], [1.0], 4, 4),
    )


FLAG_GRID = list(
    itertools.product(
        [ROBUST, DRIVEN, PARTIAL, INVERTED, INCONCLUSIVE],
        [True, False],
        [True, False],
        [None, 0.0, 0.1, -0.1, 0.1000001, float("inf")],
    )
)


@pytest.mark.parametrize("verdict_, complete, selective, smd", FLAG_GRID)
def test_each_flag_is_printed_exactly_when_its_condition_holds_and_in_order(
    verdict_, complete, selective, smd
):
    line = format_battery({"x": _result(verdict_, complete, selective, smd)}, 0.9).split("\n")[2]
    flags = line.split(f"-> {verdict_}", 1)[1]
    want = ""
    if not complete:
        want += "  [INCOMPLETE MATCH: 2 positives left out]"
    if not selective:
        want += "  [VACUOUS CONTROL: whole pool used]"
    if smd is not None and abs(smd) > 0.1:
        want += f"  [IMBALANCED: max |SMD| = {abs(smd):.3f}]"
    assert flags == want


@pytest.mark.parametrize(
    "verdicts", list(itertools.product([ROBUST, DRIVEN, INCONCLUSIVE], repeat=3))
)
def test_a_battery_passes_exactly_when_every_verdict_is_robust(verdicts):
    results = {i: _result(v, True, True, 0.0) for i, v in enumerate(verdicts)}
    assert battery_passes(results) == all(v == ROBUST for v in verdicts)
    assert format_battery(results, 0.9).endswith(f"BATTERY PASS: {battery_passes(results)}")

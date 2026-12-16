"""Invariants of `standardized_mean_differences` and `balance_report`, table-driven.

Hypothesis is not a locked dependency of this repo (tests/test_properties.py
skips without it), so the domain here is a fixed table: every case is built
from a seeded generator, the same on every host and every run. The table spans
what a confound can hold -- one row or many, ties and duplicated rows, 0/1
flags, small integers, normal draws, and values from 2**-1000 to 2**1000 --
and each test asserts a property that must hold on every row of it.

Exact (`==`) where the arithmetic is exact (negating, reordering columns,
swapping the groups of a symmetric sum, rescaling by a power of two);
`approx` where it only reorders a floating-point sum.
"""

from __future__ import annotations

import numpy as np
import pytest

from confound_controls import balance_report, standardized_mean_differences

_FAMILIES = ("normal", "integers", "flags", "mixed", "ties", "wide")


def _draw(family: str, rng: np.random.Generator, n: int, k: int) -> np.ndarray:
    if family == "normal":
        return rng.normal(rng.uniform(-3, 3), rng.uniform(0.1, 5), (n, k))
    if family == "integers":
        return rng.integers(-3, 4, (n, k)).astype(float)
    if family == "flags":
        return rng.integers(0, 2, (n, k)).astype(float)
    if family == "mixed":  # column 0 a 0/1 flag, the rest continuous
        out = rng.normal(0, 1, (n, k))
        out[:, 0] = rng.integers(0, 2, n)
        return out
    if family == "ties":  # few distinct values, many repeats
        return rng.choice([-1.5, 0.0, 2.25], size=(n, k))
    # "wide": each column in its own units, from 2**-1000 to 2**1000
    units = rng.integers(-1000, 1000, k)
    return np.ldexp(rng.normal(0, 1, (n, k)), units)


def _cases():
    rng = np.random.default_rng(20261215)
    cases = []
    for family in _FAMILIES:
        for n_pos, n_neg in ((1, 1), (1, 4), (2, 2), (3, 7), (40, 25)):
            k = int(rng.integers(1, 4)) if family != "mixed" else 3
            if family == "wide":
                pos = _draw("wide", rng, n_pos + n_neg, k)
                pos, neg = pos[:n_pos], pos[n_pos:]  # one set of units per column
            else:
                pos, neg = _draw(family, rng, n_pos, k), _draw(family, rng, n_neg, k)
            # A matched sample: a subset of each group's rows, with repeats.
            mp = pos[rng.integers(0, n_pos, max(1, n_pos // 2 + 1))]
            mn = neg[rng.integers(0, n_neg, len(mp))]
            cases.append(pytest.param(pos, neg, mp, mn, id=f"{family}-{n_pos}x{n_neg}-k{k}"))
    return cases


CASES = _cases()
DENOMINATORS = ("pooled", "positives")


def _same(a, b) -> bool:
    """Equal element for element, nan matching nan."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def test_the_table_reaches_every_kind_of_answer():
    # Control on the table itself: a property checked only on finite non-zero
    # SMDs would say nothing about the 0.0, +-inf and 0/1 branches.
    seen = set()
    for case in CASES:
        pos, neg, _, _ = case.values
        for v in standardized_mean_differences(pos, neg):
            seen.add("zero" if v == 0 else "inf" if np.isinf(v) else "finite")
    assert seen == {"zero", "inf", "finite"}
    assert {c.id.split("-")[0] for c in CASES} == set(_FAMILIES)


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_one_smd_per_confound_each_computed_from_its_own_column(pos, neg, mp, mn):
    for denominator in DENOMINATORS:
        whole = standardized_mean_differences(mp, mn, denominator=denominator, reference=(pos, neg))
        assert len(whole) == pos.shape[1]
        assert all(isinstance(v, float) for v in whole)
        for j in range(pos.shape[1]):
            alone = standardized_mean_differences(
                mp[:, j], mn[:, j], denominator=denominator, reference=(pos[:, j], neg[:, j])
            )
            assert _same(alone, [whole[j]])
        # Reordering the columns reorders the answer and changes nothing else.
        order = np.arange(pos.shape[1])[::-1]
        flipped = standardized_mean_differences(
            mp[:, order], mn[:, order], denominator=denominator,
            reference=(pos[:, order], neg[:, order]),
        )  # fmt: skip
        assert _same(flipped, np.asarray(whole)[order])


def _textbook_smd(pos, neg, ref_pos, ref_neg, denominator):
    """Austin (2009) eq. 1 and 2, written out independently of the module, in
    units of the column's largest magnitude (an ordinary division) so that the
    squares stay inside the float range."""
    # Whether a column is 0/1 is a property of the raw values: {0, 2.25} over
    # its unit would read as {0, 1}.
    flag = np.isin(np.r_[ref_pos, ref_neg], (0.0, 1.0)).all()
    unit = 1.0 if flag else (np.max(np.abs(np.r_[pos, neg, ref_pos, ref_neg])) or 1.0)
    pos, neg, ref_pos, ref_neg = (g / unit for g in (pos, neg, ref_pos, ref_neg))
    if flag:  # p(1 - p)
        v1, v0 = (g.mean() * (1 - g.mean()) for g in (ref_pos, ref_neg))
    else:
        v1, v0 = (g.var(ddof=1) if len(g) > 1 else 0.0 for g in (ref_pos, ref_neg))
    sd = np.sqrt((v1 + v0) / 2) if denominator == "pooled" else np.sqrt(v1)
    return pos.mean() - neg.mean(), sd


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_each_smd_is_the_textbook_formula(pos, neg, mp, mn):
    for denominator in DENOMINATORS:
        for groups in ((pos, neg, pos, neg), (mp, mn, pos, neg)):
            got = standardized_mean_differences(
                groups[0], groups[1], denominator=denominator, reference=groups[2:]
            )
            for j, value in enumerate(got):
                diff, sd = _textbook_smd(*(g[:, j] for g in groups), denominator)
                if sd == 0:
                    assert value == (0.0 if diff == 0 else np.sign(diff) * np.inf)
                elif abs(diff) < 1e-12 * sd:  # a difference of rounding error
                    assert abs(value) < 1e-9
                else:
                    assert value == pytest.approx(diff / sd, rel=1e-9)


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_the_pooled_smd_changes_sign_when_the_groups_swap(pos, neg, mp, mn):
    # Pooled SD is symmetric in the groups; the difference flips exactly.
    forward = standardized_mean_differences(pos, neg)
    assert _same(standardized_mean_differences(neg, pos), [-v for v in forward])
    # Positive control: the positives' SD is NOT symmetric, so on unequal
    # spreads the swap changes the magnitude -- the property is not vacuous.
    a, b = np.array([[0.0], [2.0], [4.0]]), np.array([[0.0], [1.0], [2.0]])
    one = standardized_mean_differences(a, b, denominator="positives")[0]
    two = standardized_mean_differences(b, a, denominator="positives")[0]
    assert one != -two


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_negating_a_continuous_confound_negates_its_smd(pos, neg, mp, mn):
    for denominator in DENOMINATORS:
        smd = standardized_mean_differences(pos, neg, denominator=denominator)
        neg_smd = standardized_mean_differences(-pos, -neg, denominator=denominator)
        for j in range(pos.shape[1]):
            if np.isin(np.r_[pos[:, j], neg[:, j]], (0.0, 1.0)).all():
                continue  # -1/0 is not a flag; the flip of a flag is 1 - x, below
            assert _same([neg_smd[j]], [-smd[j]])


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_flipping_a_0_1_confound_negates_its_smd(pos, neg, mp, mn):
    for j in range(pos.shape[1]):
        if not np.isin(np.r_[pos[:, j], neg[:, j]], (0.0, 1.0)).all():
            continue
        for denominator in DENOMINATORS:
            smd = standardized_mean_differences(pos[:, j], neg[:, j], denominator=denominator)
            flip = standardized_mean_differences(
                1 - pos[:, j], 1 - neg[:, j], denominator=denominator
            )
            if np.isinf(smd[0]) or smd[0] == 0:
                assert _same(flip, [-smd[0]])
            else:
                # p and 1 - p have the same p(1-p); the means differ by rounding.
                assert flip[0] == pytest.approx(-smd[0], rel=1e-12)


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
@pytest.mark.parametrize("exponent", [-1000, -537, 0, 537, 1000])
def test_rescaling_by_a_power_of_two_changes_nothing(pos, neg, mp, mn, exponent):
    # Exact: the SMD and the variance ratio are ratios of the data to itself.
    # 0/1 columns are left alone (a rescaled flag is not a flag).
    flags = [np.isin(np.r_[pos[:, j], neg[:, j]], (0.0, 1.0)).all() for j in range(pos.shape[1])]

    def scale(g):
        g = g.copy()
        for j, is_flag in enumerate(flags):
            if not is_flag:
                # Stay inside the float range: "wide" columns already span it.
                top = np.frexp(np.max(np.abs(np.r_[pos[:, j], neg[:, j]])))[1]
                low = np.frexp(np.min(np.abs(np.r_[pos[:, j], neg[:, j]])) or 1.0)[1]
                g[:, j] = np.ldexp(g[:, j], int(np.clip(exponent, -1000 - low, 1000 - top)))
        return g

    for denominator in DENOMINATORS:
        want = balance_report(pos, neg, mp, mn, denominator=denominator)
        got = balance_report(scale(pos), scale(neg), scale(mp), scale(mn), denominator=denominator)
        assert _same(got.smd_before, want.smd_before)
        assert _same(got.smd_after, want.smd_after)
        assert _same(got.variance_ratio_after, want.variance_ratio_after)


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_reordering_rows_changes_an_smd_only_by_rounding(pos, neg, mp, mn):
    rng = np.random.default_rng(len(pos) * 131 + len(neg))
    for denominator in DENOMINATORS:
        want = standardized_mean_differences(pos, neg, denominator=denominator)
        got = standardized_mean_differences(
            pos[rng.permutation(len(pos))], neg[rng.permutation(len(neg))], denominator=denominator
        )
        for g, w in zip(got, want):
            if np.isfinite(w) and w != 0:
                assert g == pytest.approx(w, rel=1e-9, abs=1e-12)
            else:
                assert _same([g], [w]) or abs(g) < 1e-12


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_a_report_is_its_own_parts(pos, neg, mp, mn):
    for denominator in DENOMINATORS:
        report = balance_report(pos, neg, mp, mn, denominator=denominator)
        k = pos.shape[1]
        assert report.columns == [f"x{j}" for j in range(k)]
        assert report.denominator == denominator
        assert (report.n_positives_after, report.n_negatives_after) == (len(mp), len(mn))
        assert _same(
            report.smd_before, standardized_mean_differences(pos, neg, denominator=denominator)
        )
        assert _same(
            report.smd_after,
            standardized_mean_differences(mp, mn, denominator=denominator, reference=(pos, neg)),
        )
        # Matching that keeps every row changes nothing.
        same = balance_report(pos, neg, pos, neg, denominator=denominator)
        assert _same(same.smd_after, same.smd_before)


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_the_variance_ratio_is_var_pos_over_var_neg_or_nan_for_a_flag(pos, neg, mp, mn):
    report = balance_report(pos, neg, mp, mn)
    swapped = balance_report(neg, pos, mn, mp)
    for j, ratio in enumerate(report.variance_ratio_after):
        if np.isin(np.r_[pos[:, j], neg[:, j]], (0.0, 1.0)).all():
            assert np.isnan(ratio)
            continue
        # The oracle divides by the largest magnitude (an ordinary, inexact
        # division) so that numpy's own var does not overflow on "wide" columns.
        unit = np.max(np.abs(np.r_[mp[:, j], mn[:, j]])) or 1.0
        v_pos = np.var(mp[:, j] / unit, ddof=1) if len(mp) > 1 else 0.0
        v_neg = np.var(mn[:, j] / unit, ddof=1) if len(mn) > 1 else 0.0
        back = swapped.variance_ratio_after[j]
        if v_pos == 0 and v_neg == 0:
            assert np.isnan(ratio) and np.isnan(back)
        elif v_neg == 0:
            assert ratio == np.inf and back == 0.0
        elif v_pos == 0:
            assert ratio == 0.0 and back == np.inf
        else:
            assert ratio > 0 and ratio * back == pytest.approx(1.0, rel=1e-12)
            assert ratio == pytest.approx(v_pos / v_neg, rel=1e-9)


@pytest.mark.parametrize(("pos", "neg", "mp", "mn"), CASES)
def test_every_summary_agrees_with_the_smds_it_summarises(pos, neg, mp, mn):
    report = balance_report(pos, neg, mp, mn)
    worst = float(np.max(np.abs(report.smd_after)))
    assert report.max_abs_smd_after == worst
    assert report.max_abs_smd_before == float(np.max(np.abs(report.smd_before)))
    assert abs(report.smd_after[report.columns.index(report.worst_column)]) == worst
    for threshold in (0.0, 0.1, worst, np.nextafter(worst, -np.inf), np.inf):
        ok = report.balanced(threshold)
        assert ok is (worst <= threshold)
        if ok:
            assert report.require_balanced(threshold) is report
        else:
            with pytest.raises(
                ValueError, match=f"matching did not balance '{report.worst_column}'"
            ):
                report.require_balanced(threshold, name="m")
    lines = report.format().split("\n")
    assert len(lines) == 1 + pos.shape[1]
    assert lines[0].split() == ["confound", "SMD", "before", "SMD", "after", "var", "ratio"]
    for line, name in zip(lines[1:], report.columns):
        assert line.split()[0] == name

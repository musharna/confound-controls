"""Audit: every status field, verdict vocabulary and retry lifecycle in the package.

This package has no job objects, but it has state machines all the same: each
result type carries a status (`verdict`, `changed`, `complete`, `selective`,
`disjoint`, `balanced()`), set by a fixed precedence of rules, plus a retry
loop (`dinucleotide_shuffle`, `sample_control_span`) whose `attempts` field
reports how the lifecycle ended. These tests pin, for each:

- every reachable state, at the exact boundary between neighbouring states
  (operands exact in float64, so a `>` mutated to `>=` is told apart);
- the precedence between rules when more than one applies;
- that a returned status agrees with the fields it was derived from, so a
  caller re-deriving it from the interval gets the same answer;
- illegal transitions: a frozen result cannot be edited into another state,
  and `dataclasses.replace` into an invalid one is refused;
- repeated events: a `require_*` gate called twice, and a pipeline run twice
  on the same input, change nothing.

Bugs found are kept as strict xfails; each reason names the defect.
"""

from __future__ import annotations

import dataclasses
import random

import numpy as np
import pandas as pd
import pytest

from confound_controls import (
    ABLATION_INCONCLUSIVE,
    ADDS,
    CONFIRMED,
    DRIVEN,
    HARMS,
    INCONCLUSIVE,
    INVERTED,
    NO_EFFECT,
    NOT_CONFIRMED,
    PARTIAL,
    ROBUST,
    STRUCTURE_DEPENDENT,
    STRUCTURE_INDEPENDENT,
    UNDERPOWERED,
    AurocCI,
    BalanceReport,
    ConfoundResult,
    ControlSpan,
    GroupedDelta,
    MatchResult,
    ShuffleResult,
    ablation_control,
    battery_passes,
    confirm_knockout,
    dinucleotide_counts,
    dinucleotide_shuffle,
    evaluate_confound,
    format_battery,
    knockout_span,
    match_negatives,
    paired_delta_auroc,
    recovery,
    run_battery,
    sample_control_span,
    verdict,
)
from confound_controls.ablation import PARTIAL as ABLATION_PARTIAL

# --- metrics.verdict: five states, one precedence -----------------------------

# anchor 0.75 puts 0.25 of signal above chance; every value below is dyadic, so
# recovery() and the interval comparisons are exact in float64.
_ANCHOR = 0.75


@pytest.mark.parametrize(
    ("ci", "kwargs", "expected"),
    [
        # ROBUST: recovery 1.0 >= 0.70 and the interval clears chance from above.
        (AurocCI(0.75, 0.625, 0.875), {}, ROBUST),
        # The recovery threshold is inclusive: recovery exactly 1.0 at threshold 1.0.
        (AurocCI(0.75, 0.625, 0.875), {"recovery_threshold": 1.0}, ROBUST),
        # One ulp above it, the same interval drops to PARTIAL.
        (
            AurocCI(0.75, 0.625, 0.875),
            {"recovery_threshold": float(np.nextafter(1.0, 2.0))},
            PARTIAL,
        ),
        # A lower bound exactly AT chance does not clear it: DRIVEN, not ROBUST,
        # although recovery is 1.0.
        (AurocCI(0.75, 0.5, 0.875), {}, DRIVEN),
        # ...and one ulp above chance does.
        (AurocCI(0.75, float(np.nextafter(0.5, 1.0)), 0.875), {}, ROBUST),
        # PARTIAL: clears chance from above, recovery 0.5 < 0.70.
        (AurocCI(0.625, 0.5625, 0.6875), {}, PARTIAL),
        # INVERTED: clears chance from below.
        (AurocCI(0.375, 0.25, 0.4375), {}, INVERTED),
        # An upper bound exactly AT chance does not clear it from below.
        (AurocCI(0.375, 0.25, 0.5), {}, DRIVEN),
        (AurocCI(0.375, 0.25, float(np.nextafter(0.5, 0.0))), {}, INVERTED),
        # A degenerate interval exactly at chance straddles nothing and excludes
        # nothing: DRIVEN.
        (AurocCI(0.5, 0.5, 0.5), {}, DRIVEN),
        # INCONCLUSIVE overrides every other state once the width exceeds the cap...
        (AurocCI(0.75, 0.625, 0.875), {"max_ci_width": 0.125}, INCONCLUSIVE),
        (AurocCI(0.375, 0.25, 0.4375), {"max_ci_width": 0.125}, INCONCLUSIVE),
        (AurocCI(0.5, 0.25, 0.75), {"max_ci_width": 0.25}, INCONCLUSIVE),
        # ...and is not entered at the cap itself (strict >).
        (AurocCI(0.75, 0.625, 0.875), {"max_ci_width": 0.25}, ROBUST),
        (AurocCI(0.375, 0.25, 0.4375), {"max_ci_width": 0.1875}, INVERTED),
        (AurocCI(0.5, 0.25, 0.75), {"max_ci_width": 0.5}, DRIVEN),
    ],
)
def test_verdict_state_table_at_every_boundary(ci, kwargs, expected):
    assert verdict(ci, _ANCHOR, **kwargs) == expected


def test_verdict_agrees_with_excludes_chance_in_every_state():
    # DRIVEN is exactly "the interval does not exclude chance"; every other
    # non-INCONCLUSIVE state excludes it. A caller reading `ci.excludes_chance`
    # must never disagree with the verdict built from the same interval.
    grid = [x / 16 for x in range(17)]
    seen = set()
    for lo in grid:
        for hi in grid:
            if lo > hi:
                continue
            for point in {lo, hi, (lo + hi) / 2}:
                ci = AurocCI(point, lo, hi)
                label = verdict(ci, _ANCHOR)
                seen.add(label)
                assert (label == DRIVEN) == (not ci.excludes_chance), (ci, label)
                if label == INVERTED:
                    assert ci.hi < 0.5
                if label in (ROBUST, PARTIAL):
                    assert ci.lo > 0.5
                if label == ROBUST:
                    assert recovery(ci.point, _ANCHOR) >= 0.70
    # Positive control: the grid reaches every state but INCONCLUSIVE, which
    # needs max_ci_width.
    assert seen == {ROBUST, PARTIAL, DRIVEN, INVERTED}


@pytest.mark.xfail(
    strict=True,
    reason=(
        "verdict returns confound-robust for an AurocCI lying entirely below chance "
        "when its point sits above the interval (ROBUST checks two-sided excludes_chance)"
    ),
)
def test_an_interval_entirely_below_chance_is_never_robust():
    # Positive control: the same point and anchor with the interval above
    # chance is ROBUST.
    assert verdict(AurocCI(0.75, 0.625, 0.875), _ANCHOR) == ROBUST
    # AurocCI only enforces finite values and lo <= hi, so this is accepted:
    # the point is above chance, the whole interval below it. The ROBUST rule
    # asks `recovery(point) >= threshold and ci.excludes_chance`, and
    # excludes_chance is two-sided, so an interval that clears chance from
    # BELOW is called confound-robust -- the opposite of INVERTED. The docstring
    # defines ROBUST as "enough signal survived AND the interval clears
    # chance", i.e. from above. Either fix is accepted here: refuse a point
    # outside [lo, hi] at construction, or never return ROBUST for hi < 0.5.
    try:
        below = AurocCI(0.75, 0.25, 0.4375)
    except ValueError:
        return
    assert verdict(below, _ANCHOR) != ROBUST


# --- ablation_control: the returned verdict re-derives from its own fields ----


def _ablation_rule(r, max_ci_width):
    delta_excludes_zero = r.delta_lo > 0 or r.delta_hi < 0
    ablated_excludes_chance = r.ablated_lo > 0.5 or r.ablated_hi < 0.5
    if max_ci_width is not None and (r.delta_hi - r.delta_lo) > max_ci_width:
        return ABLATION_INCONCLUSIVE
    if not ablated_excludes_chance and delta_excludes_zero:
        return STRUCTURE_DEPENDENT
    if ablated_excludes_chance and not delta_excludes_zero:
        return STRUCTURE_INDEPENDENT
    return ABLATION_PARTIAL


def _labels(n_each=100):
    return np.r_[np.zeros(n_each, int), np.ones(n_each, int)]


def test_ablation_verdict_reaches_every_state_and_matches_its_fields():
    y = _labels()
    rng = np.random.default_rng(3)
    real = y + rng.normal(0, 0.5, len(y))
    cases = {
        "dependent": (rng.normal(0, 1, len(y)), None),
        # Identical scores: every paired delta is exactly 0, so the delta
        # interval is [0, 0] and cannot exclude zero.
        "independent": (real.copy(), None),
        "partial": (0.4 * y + rng.normal(0, 0.5, len(y)), None),
        "inconclusive": (0.4 * y + rng.normal(0, 0.5, len(y)), 0.0),
    }
    got = {}
    for key, (ablated, width) in cases.items():
        r = ablation_control(y, real, ablated, n=300, seed=1, max_ci_width=width)
        assert r.verdict == _ablation_rule(r, width), (key, r)
        # The property a caller reads agrees with the verdict's own rule.
        assert r.ablated_includes_chance == (not (r.ablated_lo > 0.5 or r.ablated_hi < 0.5))
        assert 2 * r.n_resamples_used >= 300 and r.n_resamples_used <= 300
        got[key] = r.verdict
    assert got == {
        "dependent": STRUCTURE_DEPENDENT,
        "independent": STRUCTURE_INDEPENDENT,
        "partial": ABLATION_PARTIAL,
        "inconclusive": ABLATION_INCONCLUSIVE,
    }
    # The identical-score case is exactly zero-width, so a zero cap is not
    # exceeded: INCONCLUSIVE is entered on strict >, never at the cap.
    same = ablation_control(y, real, real.copy(), n=300, seed=1, max_ci_width=0.0)
    assert (same.delta_lo, same.delta_hi, same.delta) == (0.0, 0.0, 0.0)
    assert same.verdict == STRUCTURE_INDEPENDENT


@pytest.mark.parametrize(
    ("lo", "hi", "includes"),
    [
        (0.5, 0.75, True),  # a bound exactly at chance still includes it
        (0.25, 0.5, True),
        (0.5, 0.5, True),
        (float(np.nextafter(0.5, 1.0)), 0.75, False),
        (0.25, float(np.nextafter(0.5, 0.0)), False),
    ],
)
def test_ablated_includes_chance_is_closed_at_both_bounds(lo, hi, includes):
    from confound_controls import AblationResult

    r = AblationResult(0.75, 0.5, 0.25, 0.125, 0.375, lo, hi, STRUCTURE_DEPENDENT, 100)
    assert r.ablated_includes_chance is includes
    # The same closed interval decides the verdict's "ablated excludes chance".
    assert r.ablated_includes_chance == (not (lo > 0.5 or hi < 0.5))


# --- paired_delta_auroc: ADDS/HARMS take precedence over UNDERPOWERED ---------


def _delta_rule(r, max_ci_width):
    if r.lo > 0:
        return ADDS
    if r.hi < 0:
        return HARMS
    if max_ci_width is not None and (r.hi - r.lo) > max_ci_width:
        return UNDERPOWERED
    return NO_EFFECT


def test_paired_delta_reaches_every_state_with_its_precedence():
    y = _labels()
    rng = np.random.default_rng(5)
    noise = rng.normal(0, 1, len(y))
    strong = y + rng.normal(0, 0.5, len(y))
    # The same signal under independent noise of the same size: equal expected
    # AUROC, different scores, so the delta interval straddles 0 with width > 0.
    twin = y + rng.normal(0, 0.5, len(y))
    cases = {
        "adds": (noise, strong, None),
        "harms": (strong, noise, None),
        # A wide-enough interval that excludes zero stays ADDS under a cap it
        # exceeds: the cap reclassifies only NO_EFFECT.
        "adds-capped": (noise, strong, 1e-9),
        "harms-capped": (strong, noise, 1e-9),
        "no-effect": (strong, twin, None),
        "underpowered": (strong, twin, 1e-9),
        # Identical models: [0, 0], not wider than a zero cap.
        "identical-capped": (noise, noise.copy(), 0.0),
    }
    got = {}
    for key, (base, aug, width) in cases.items():
        r = paired_delta_auroc(y, base, aug, n=300, seed=2, max_ci_width=width)
        assert r.verdict == _delta_rule(r, width), (key, r)
        assert r.excludes_zero == (r.verdict in (ADDS, HARMS)), (key, r)
        if key != "identical-capped":
            assert r.hi - r.lo > 1e-9  # the cap really was exceeded
        got[key] = r.verdict
    assert got == {
        "adds": ADDS,
        "harms": HARMS,
        "adds-capped": ADDS,
        "harms-capped": HARMS,
        "no-effect": NO_EFFECT,
        "underpowered": UNDERPOWERED,
        "identical-capped": NO_EFFECT,
    }


# --- MatchResult: complete x selective, and the gates on them -----------------


def _match(pos, neg, **kw):
    pos = np.asarray(pos, dtype=float).reshape(-1, 1)
    neg = np.asarray(neg, dtype=float).reshape(-1, 1)
    return match_negatives(pos, [f"n{i}" for i in range(len(neg))], neg, **kw)


@pytest.mark.parametrize(
    ("pos", "neg", "kw", "complete", "selective", "n_matched"),
    [
        ([0, 1], [0, 1, 5], {}, True, True, 2),
        ([0, 1], [0, 1], {}, True, False, 2),
        ([0, 1, 2], [0, 1], {}, False, False, 2),
        # The caliper leaves the far positive unmatched with negatives to spare.
        ([0, 100], [0, 0.1, 0.2], {"caliper": 0.05}, False, True, 1),
        # Edge states: an empty pool, and no positives at all.
        ([0, 1], [], {}, False, False, 0),
        ([], [0, 1], {}, True, True, 0),
        ([], [], {}, True, False, 0),
    ],
    ids=[
        "complete-selective",
        "complete-vacuous",
        "exhausted",
        "caliper-incomplete",
        "empty-pool",
        "no-positives",
        "both-empty",
    ],
)
def test_match_state_and_its_gates_agree(pos, neg, kw, complete, selective, n_matched):
    m = _match(pos, neg, **kw)
    assert (m.complete, m.selective, m.n_matched) == (complete, selective, n_matched)
    assert m.complete == (m.unmatched_positions == [])
    assert m.selective == (m.n_matched < m.n_pool)
    assert sorted(m.matched_positions + m.unmatched_positions) == list(range(len(pos)))
    # Each gate raises exactly when its state is False, and otherwise returns
    # the same object; calling it again is a no-op either way.
    for gate, state in ((m.require_complete, complete), (m.require_selective, selective)):
        for _ in range(2):
            if state:
                assert gate() is m
            else:
                with pytest.raises(ValueError):
                    gate()
    assert m == _match(pos, neg, **kw)  # the gates mutated nothing


def test_an_exhausted_pool_is_reported_as_one_by_its_whole_message():
    m = _match([0, 1, 2], [0, 1])
    with pytest.raises(ValueError) as e:
        m.require_complete()
    assert str(e.value) == (
        "matched only 2 of 3 positives; the negative pool ran out. "
        "Unmatched positive positions: [2]"
    )
    with pytest.raises(ValueError) as e:
        m.require_selective()
    assert str(e.value) == (
        "matching consumed the entire negative pool (2 matched from 2 available), so it "
        "selected nothing and the control is vacuous -- the matched comparison equals the "
        "unmatched one and will report the confound as ruled out. Supply more negatives "
        "than positives, or pass require_selective_match=False if you intend this."
    )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "MatchResult.require_complete says 'the negative pool ran out' when a caliper, "
        "not the pool, left positives unmatched"
    ),
)
def test_a_caliper_incomplete_match_does_not_blame_the_pool():
    # Positive control: a real exhaustion is still diagnosed as one.
    with pytest.raises(ValueError, match="the negative pool ran out"):
        _match([0, 1, 2], [0, 1]).require_complete()
    # Three negatives, one positive matched, two negatives unused: the pool did
    # not run out, the caliper refused the far positive. The MatchResult knows
    # this (`caliper` is set, n_matched < n_pool), but the message is fixed and
    # sends the caller to "supply more negatives" instead of the caliper.
    m = _match([0, 100], [0, 0.1, 0.2], caliper=0.05)
    assert (m.n_matched, m.n_pool, m.unmatched_positions) == (1, 3, [1])
    with pytest.raises(ValueError) as e:
        m.require_complete()
    assert "ran out" not in str(e.value)
    assert "caliper" in str(e.value)


# --- dinucleotide_shuffle: the retry lifecycle --------------------------------


def _check_shuffle_state(seq, seed, budget, r):
    assert r.changed == (r.sequence != seq)
    assert dinucleotide_counts(r.sequence) == dinucleotide_counts(seq)
    if len(seq) < 3:
        assert (r.sequence, r.changed, r.attempts) == (seq, False, 0)
    else:
        assert 1 <= r.attempts <= budget
    # Repeated call: the same state, not a continuation of the last one.
    assert dinucleotide_shuffle(seq, seed, budget) == r


def test_shuffle_lifecycle_reaches_each_terminal_state():
    seq = "ACG" * 40 + "T"
    states = {
        # never started
        "short": ("AC", 0, 50, ShuffleResult("AC", False, 0)),
        # every attempt failed the connectivity check: the backstop
        "exhausted": (seq, 1, 50, ShuffleResult(seq, False, 50)),
        # a budget of zero is spent at once
        "zero-budget": ("ACGTTGCA" * 3, 0, 0, ShuffleResult("ACGTTGCA" * 3, False, 0)),
    }
    for key, (s, seed, budget, expected) in states.items():
        r = dinucleotide_shuffle(s, seed, budget)
        assert r == expected, key
        if key != "zero-budget":
            _check_shuffle_state(s, seed, budget, r)
    # Positive control: success after retries, on the same sequence and seed
    # whose 50-attempt budget ran out, once the budget allows one more.
    assert dinucleotide_shuffle(seq, 1, 51).attempts == 51


def test_shuffle_state_is_consistent_over_many_sequences_and_seeds():
    rnd = random.Random(11)
    seen_changed = seen_unchanged = seen_retry = False
    for _ in range(60):
        seq = "".join(rnd.choice("ACGT") for _ in range(rnd.randint(0, 24)))
        for seed in range(4):
            r = dinucleotide_shuffle(seq, seed, 50)
            _check_shuffle_state(seq, seed, 50, r)
            seen_changed |= r.changed
            seen_unchanged |= not r.changed and len(seq) >= 3
            seen_retry |= r.attempts > 1
    assert seen_changed and seen_unchanged and seen_retry


_SEQ = "ACGTTTTGTACAGCGCGCACGATAACACGGT"


def test_require_changed_gates_on_the_state_and_is_repeatable():
    ok = dinucleotide_shuffle(_SEQ, 0)
    assert ok.changed
    assert ok.require_changed() is ok
    assert ok.require_changed() is ok
    stuck = dinucleotide_shuffle("ACG" * 40 + "T", 1)
    for _ in range(2):
        with pytest.raises(ValueError) as e:
            stuck.require_changed()
        assert str(e.value).startswith(
            "dinucleotide shuffle returned the input unchanged after 50 attempts, "
        )


@pytest.mark.xfail(
    strict=True,
    reason=(
        "dinucleotide_shuffle stops on the first count-preserving walk even when it "
        "reproduces the input, so a reshufflable sequence comes back changed=False "
        "after 1 of 50 attempts"
    ),
)
def test_an_attempt_that_reproduces_the_input_is_retried_not_final():
    # "AACA" has two Eulerian paths with its dinucleotide counts (AA, AC, CA):
    # itself and "ACAA". Positive control: seed 1 finds the other one.
    assert dinucleotide_shuffle("AACA", 1) == ShuffleResult("ACAA", True, 1)
    # Seed 0's first walk happens to be the input. The function returns it at
    # once as ShuffleResult("AACA", False, 1), and require_changed() then says
    # the sequence "often cannot be reshuffled at all" with 49 attempts unspent.
    # Its second attempt would reseed to Random(0 + 7919), whose first walk is
    # the shuffle:
    assert dinucleotide_shuffle("AACA", 7919) == ShuffleResult("ACAA", True, 1)
    r = dinucleotide_shuffle("AACA", 0)
    assert r.changed, r
    assert r.sequence == "ACAA" and 1 < r.attempts <= 50
    # The same early exit reaches knockout_span: a 4-base knockout with flanks.
    ko = knockout_span("TTTTAACATTTT", 4, 8, seed=0)
    assert ko.changed and ko.sequence == "TTTTACAATTTT", ko


@pytest.mark.xfail(
    strict=True,
    reason="dinucleotide_shuffle accepts a negative attempts and reports it as the attempt count",
)
def test_a_negative_attempt_budget_is_refused():
    # Positive control: the smallest budget that runs the loop.
    assert dinucleotide_shuffle(_SEQ, 5, 1) == ShuffleResult(
        "AAGTACGCACGCACGGTTTACACGCGATGTT", True, 1
    )
    # attempts=-3 returns ShuffleResult(seq, False, -3): a count field below
    # zero, and require_changed() then says "unchanged after -3 attempts" and
    # blames the sequence. Every other count in the package refuses n < 1.
    with pytest.raises(ValueError, match="attempts"):
        dinucleotide_shuffle(_SEQ, 5, -3)


def test_knockout_span_carries_the_inner_lifecycle_state_exactly():
    seq = "GGGG" + "ACGTTGCAACGTAC" + "CCCC"
    for seed in range(6):
        inner = dinucleotide_shuffle(seq[4:18], seed)
        ko = knockout_span(seq, 4, 18, seed)
        assert ko == ShuffleResult("GGGG" + inner.sequence + "CCCC", inner.changed, inner.attempts)
    # Too short to attempt: the never-started state passes through too.
    assert knockout_span(seq, 4, 6, 0) == ShuffleResult(seq, False, 0)


# --- sample_control_span: the fallback reports what it drew -------------------


def test_a_zero_attempt_budget_makes_one_draw_and_reports_its_true_state():
    # With attempts=0 the loop never runs and the fallback draws once; its
    # `disjoint` must be computed from that draw, not assumed. Seeds are chosen
    # by a twin generator so both outcomes are exercised.
    spans = [(0, 4)]
    seen = set()
    for seed in range(20):
        twin = random.Random(seed)
        start = twin.randint(0, 10 - 3)
        span = sample_control_span(10, 3, spans, random.Random(seed), attempts=0)
        assert span == ControlSpan(start, 3, start >= 4)
        seen.add(span.disjoint)
        if span.disjoint:
            assert span.require_disjoint() is span
        else:
            with pytest.raises(ValueError, match="OVERLAPS"):
                span.require_disjoint()
    assert seen == {True, False}


# --- confirm_knockout: three clauses, each flipped at its boundary ------------


@pytest.mark.parametrize(
    ("pooled", "control", "expected"),
    [
        (GroupedDelta(0.25, 0.125, 0.375, 5), GroupedDelta(0.125, -0.25, 0.5, 5), CONFIRMED),
        # lo exactly 0 does not clear zero
        (GroupedDelta(0.25, 0.0, 0.375, 5), GroupedDelta(0.125, -0.25, 0.5, 5), NOT_CONFIRMED),
        # equal to the control's drop is not more than it
        (GroupedDelta(0.25, 0.125, 0.375, 5), GroupedDelta(0.25, -0.25, 0.5, 5), NOT_CONFIRMED),
        # one ulp more than the control is
        (
            GroupedDelta(0.25, 0.125, 0.375, 5),
            GroupedDelta(float(np.nextafter(0.25, 0.0)), -0.25, 0.5, 5),
            CONFIRMED,
        ),
        # a mean of exactly 0 is not a drop, whatever the interval says
        (GroupedDelta(0.0, 0.125, 0.375, 5), GroupedDelta(-0.5, -1.0, 0.0, 5), NOT_CONFIRMED),
        # an interval clearing zero from BELOW is not a confirmed drop
        (GroupedDelta(-0.25, -0.375, -0.125, 5), GroupedDelta(-0.5, -1.0, 0.0, 5), NOT_CONFIRMED),
    ],
)
def test_confirm_knockout_state_table(pooled, control, expected):
    assert confirm_knockout(pooled, control) == expected
    if expected == CONFIRMED:
        assert pooled.excludes_zero


# --- illegal transitions on frozen result types -------------------------------


@pytest.mark.parametrize(
    ("obj", "field", "value"),
    [
        (ShuffleResult("AACA", False, 1), "changed", True),
        (ControlSpan(0, 3, False), "disjoint", True),
        (AurocCI(0.75, 0.625, 0.875), "lo", 0.25),
        (GroupedDelta(0.25, 0.125, 0.375, 5), "lo", -1.0),
        (MatchResult([], [0], 1, 3), "unmatched_positions", []),
    ],
    ids=["shuffle", "span", "auroc", "grouped", "match"],
)
def test_a_result_cannot_be_edited_into_another_state(obj, field, value):
    before = getattr(obj, field)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obj, field, value)
    assert getattr(obj, field) == before
    # Positive control: building a NEW value with the field changed works...
    assert getattr(dataclasses.replace(obj, **{field: value}), field) == value


@pytest.mark.parametrize(
    ("obj", "changes"),
    [
        (AurocCI(0.75, 0.625, 0.875), {"lo": 0.9}),
        (AurocCI(0.75, 0.625, 0.875), {"point": float("nan")}),
        (AurocCI(0.75, 0.625, 0.875), {"hi": float("inf")}),
        (GroupedDelta(0.25, 0.125, 0.375, 5), {"hi": 0.0}),
        (GroupedDelta(0.25, 0.125, 0.375, 5), {"mean": float("-inf")}),
    ],
)
def test_replace_into_an_invalid_interval_is_refused(obj, changes):
    # ...but not when the new value breaks the type's invariant: replace()
    # re-runs __post_init__, so no path builds a swapped or non-finite interval.
    kind = type(obj).__name__
    with pytest.raises(ValueError, match=rf"^{kind} needs finite values with lo <= hi; got "):
        dataclasses.replace(obj, **changes)
    assert dataclasses.replace(obj) == obj  # positive control: a no-op replace is fine


# --- BalanceReport: balanced() and its gate at the threshold -------------------


def _report(smd_after):
    return BalanceReport(
        columns=["gc", "len"],
        smd_before=[0.5, -0.75],
        smd_after=list(smd_after),
        variance_ratio_after=[1.0, 1.0],
        n_positives_after=8,
        n_negatives_after=8,
    )


def test_balanced_and_require_balanced_switch_at_the_same_point():
    at = _report([0.125, -0.0625])
    assert at.balanced(0.125) is True
    for _ in range(2):
        assert at.require_balanced(0.125) is at
    below = float(np.nextafter(0.125, 0.0))
    assert at.balanced(below) is False
    for _ in range(2):
        with pytest.raises(ValueError) as e:
            at.require_balanced(below, name="gc")
        assert str(e.value).startswith(
            "gc: matching did not balance 'gc': |SMD| = 0.125 after matching (was 0.750) exceeds "
        )
    # The worst column follows |SMD|, not the sign.
    assert _report([0.0625, -0.125]).worst_column == "len"
    assert at == _report([0.125, -0.0625])  # the gate mutated nothing


# --- the battery: pass/fail over every verdict --------------------------------


def _result(name, label):
    return ConfoundResult(
        name=name,
        ci=AurocCI(0.75, 0.625, 0.875),
        recovery=1.0,
        verdict=label,
        n_positives=10,
        n_matched_negatives=10,
        match_complete=True,
        match_selective=True,
    )


@pytest.mark.parametrize(
    "other",
    [
        DRIVEN,
        PARTIAL,
        INCONCLUSIVE,
        INVERTED,
        # A label from another vocabulary is not "confound-robust" either.
        STRUCTURE_INDEPENDENT,
        ADDS,
        CONFIRMED,
    ],
)
def test_one_non_robust_verdict_fails_the_whole_battery(other):
    clean = {"a": _result("a", ROBUST), "b": _result("b", ROBUST)}
    assert battery_passes(clean) is True
    assert format_battery(clean, _ANCHOR).endswith("\n\nBATTERY PASS: True")
    for where in ("first", "last"):
        mixed = (
            {"x": _result("x", other), **clean}
            if where == "first"
            else {**clean, "x": _result("x", other)}
        )
        assert battery_passes(mixed) is False
        assert format_battery(mixed, _ANCHOR).endswith("\n\nBATTERY PASS: False")
    assert battery_passes({"x": _result("x", other)}) is False


# --- evaluate_confound / run_battery: a repeated run is the same run ----------


def _frame(seed=0, n_pos=40, n_twin=80, n_low=80):
    rng = np.random.default_rng(seed)
    gc = np.r_[
        rng.normal(0.55, 0.05, n_pos),
        rng.normal(0.55, 0.05, n_twin),
        rng.normal(0.40, 0.04, n_low),
    ]
    n = len(gc)
    label = np.r_[np.ones(n_pos, int), np.zeros(n_twin + n_low, int)]
    df = pd.DataFrame({"id": [f"g{i:03d}" for i in range(n)], "label": label, "gc": gc})
    score = label + rng.normal(0, 0.6, n)
    probs = dict(zip(df["id"], 1 / (1 + np.exp(-score))))
    return df, probs


def test_a_repeated_evaluation_changes_no_input_and_no_output():
    df, probs = _frame()
    df_before, probs_before = df.copy(deep=True), dict(probs)
    anchor = 0.9
    first = evaluate_confound(df, probs, ["gc"], anchor, name="gc", bootstrap_n=200)
    second = evaluate_confound(df, probs, ["gc"], anchor, name="gc", bootstrap_n=200)
    assert first == second
    pd.testing.assert_frame_equal(df, df_before)
    assert probs == probs_before
    # The result's status fields agree with the parts they summarise.
    assert first.verdict == verdict(first.ci, anchor, 0.70)
    assert first.recovery == recovery(first.ci.point, anchor)
    assert (first.match_complete, first.match_selective) == (True, True)
    assert first.unmatched_positions == []
    assert first.balance is not None and first.balance.balanced(0.1)
    assert (first.n_positives, first.n_matched_negatives) == (40, 40)
    # run_battery is the same evaluation per name, and also repeatable.
    battery = run_battery(df, probs, {"gc": ["gc"]}, anchor, bootstrap_n=200)
    assert battery == {"gc": first}
    assert run_battery(df, probs, {"gc": ["gc"]}, anchor, bootstrap_n=200) == battery
    pd.testing.assert_frame_equal(df, df_before)


def test_the_complete_gate_is_checked_before_the_selective_gate():
    # A match that is both incomplete and vacuous (3 positives, 2 negatives)
    # reports the incompleteness first; with that gate opened, the vacuous one.
    df = pd.DataFrame(
        {
            "id": ["p0", "p1", "p2", "n0", "n1"],
            "label": [1, 1, 1, 0, 0],
            "gc": [0.1, 0.2, 0.3, 0.15, 0.25],
        }
    )
    probs = dict(zip(df["id"], [0.9, 0.8, 0.7, 0.2, 0.1]))
    with pytest.raises(ValueError, match=r"^matched only 2 of 3 positives; the negative pool"):
        evaluate_confound(df, probs, ["gc"], 0.9)
    with pytest.raises(ValueError, match=r"^matching consumed the entire negative pool"):
        evaluate_confound(df, probs, ["gc"], 0.9, require_complete_match=False)

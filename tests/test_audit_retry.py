"""Audit: retries, resumption and idempotency.

Every retry loop, give-up path and seeded resampler in the package, driven
three ways:

* the same call twice, and the same call after another call that failed
  part-way (does a crash leave state behind that changes the next answer?);
* a retry budget run to exhaustion and then resumed with a larger one;
* retry seeds checked for collisions, between attempts of one call and between
  calls made with different seeds.

Tests marked `xfail(strict=True)` reproduce a bug that is still in the code;
each reason names the defect. They assert the behaviour the bug violates, so
a fix turns them into a strict XPASS, which fails until the mark is removed.
"""

import random

import numpy as np
import pandas as pd
import pytest

from confound_controls import (
    ShuffleResult,
    ablation_control,
    bootstrap_auroc,
    dinucleotide_counts,
    dinucleotide_shuffle,
    evaluate_confound,
    grouped_delta_ci,
    knockout_span,
    match_negatives,
    paired_delta_auroc,
    run_battery,
    sample_control_span,
)
from confound_controls.matching import MatchResult
from confound_controls.sequence import ControlSpan

# tests/test_sequence.py's 29-mer. Over 5000 integer seeds none came back
# unchanged, so on this sequence an unchanged result is the retry path failing,
# not the sequence.
SEQ = "ACGTACGTTGCAACGTTTGCAGGCATACG"
# Its last base occurs once, so most attempts fail the connectivity check and
# the reseed decides the output (tests/test_sequence.py: seed 3 takes 20).
NEEDS_A_RETRY = "AGACACCCGCAACACCGAGCT"

_EVERY_PRNG_FLAVOUR = pytest.mark.parametrize(
    "make_rng",
    [np.random.default_rng, np.random.RandomState, random.Random],
    ids=["numpy-Generator", "numpy-RandomState", "stdlib-Random"],
)


# --- dinucleotide_shuffle: the retry budget ------------------------------------


def test_an_exhausted_budget_resumed_with_a_larger_one_gives_the_one_shot_result():
    # Attempt k always reseeds from base + 7919 * k, whatever earlier attempts
    # drew, so a budget that runs out one attempt short is a prefix of the
    # run that succeeds. Seed 3 succeeds on its 20th attempt.
    one_shot = dinucleotide_shuffle(NEEDS_A_RETRY, 3)
    assert one_shot == ShuffleResult("ACAGAGCCACCACCGCGAACT", True, 20)
    # One attempt short: the input comes back, flagged, with the count spent.
    assert dinucleotide_shuffle(NEEDS_A_RETRY, 3, attempts=19) == ShuffleResult(
        NEEDS_A_RETRY, False, 19
    )
    # No attempts: nothing tried, nothing claimed.
    assert dinucleotide_shuffle(NEEDS_A_RETRY, 3, attempts=0) == ShuffleResult(
        NEEDS_A_RETRY, False, 0
    )
    # Resuming with exactly the attempts needed, or with the default budget
    # after an exhausted call, gives the one-shot result, not a new draw.
    assert dinucleotide_shuffle(NEEDS_A_RETRY, 3, attempts=20) == one_shot
    assert dinucleotide_shuffle(NEEDS_A_RETRY, 3, attempts=50) == one_shot
    # The same call twice is the same answer.
    assert dinucleotide_shuffle(NEEDS_A_RETRY, 3) == one_shot


@pytest.mark.parametrize(
    "call",
    [
        # Fixed by #46: it used to return ShuffleResult(seq, False, -1).
        "dinucleotide_shuffle",
        pytest.param(
            "sample_control_span",
            marks=pytest.mark.xfail(
                strict=True,
                reason="sample_control_span accepts a negative attempts and returns a "
                "single fallback draw instead of refusing it",
            ),
        ),
    ],
)
def test_a_negative_retry_budget_is_refused(call):
    # sequence.py:129 and :271 check attempts is an integer, not that it is a
    # count. A negative one skips the loop: the shuffle comes back
    # ShuffleResult(SEQ, False, -1), whose require_changed() then reports "after
    # -1 attempts" and blames the sequence, and the control span is a single
    # unreported fallback draw. Every other count here (n, min_groups) refuses
    # n < 1 by name.
    if call == "dinucleotide_shuffle":
        # Positive control: the smallest real budget shuffles, pinned.
        assert dinucleotide_shuffle(SEQ, 0, attempts=1) == ShuffleResult(
            "ATAACACGGTTTTGTGTACAGCGCGCACG", True, 1
        )
        with pytest.raises(ValueError, match="attempts"):
            dinucleotide_shuffle(SEQ, 0, attempts=-1)
    else:
        # Positive control: length 3, total 3 has one start, so this is exact.
        assert sample_control_span(3, 3, [], random.Random(0), attempts=1) == ControlSpan(
            0, 3, True
        )
        with pytest.raises(ValueError, match="attempts"):
            sample_control_span(10, 3, [(0, 4)], random.Random(0), attempts=-5)


@pytest.mark.xfail(
    strict=True,
    reason="an identity walk ends dinucleotide_shuffle's retry loop with attempts "
    "unspent, so a reshufflable span comes back changed=False and is blamed on the sequence",
)
def test_an_identity_shuffle_does_not_end_the_retry_loop():
    # sequence.py:187-188 return as soon as a walk passes the count check,
    # even when the walk is the input itself. On SEQ[8:20] seed 2 returns
    # ShuffleResult("TGCAACGTTTGC", False, 3): 47 of 50 attempts unspent, and
    # require_changed() then says the sequence "often cannot be reshuffled at
    # all". tests/test_sequence.py pins seeds 2 and 3 of knockout_span(SEQ, 8,
    # 20) as unchanged and calls it "the identity fallback", but neither is the
    # fallback: they stopped after 3 and 4 attempts. 22 of the first 200 seeds
    # do this on this 12-mer.
    inner = SEQ[8:20]
    assert inner == "TGCAACGTTTGC"
    # Positive control: the same span IS reshufflable, at seed 0.
    assert dinucleotide_shuffle(inner, 0) == ShuffleResult("TTGCGTTGCAAC", True, 2)

    out = dinucleotide_shuffle(inner, 2)
    assert dinucleotide_counts(out.sequence) == dinucleotide_counts(inner)
    assert out.changed, out
    # Through knockout_span, which is where the inert knockout lands.
    ko = knockout_span(SEQ, 8, 20, 2)
    assert ko.sequence[:8] == SEQ[:8] and ko.sequence[20:] == SEQ[20:]
    assert ko.changed, ko


# --- dinucleotide_shuffle: where each retry reseeds from ----------------------


@pytest.mark.xfail(
    strict=True,
    reason="a huge float seed (1e30) or inf makes base + 7919 * k round back to base, "
    "so every retry replays attempt 1 and SEQ exhausts all 50 attempts",
)
@pytest.mark.parametrize("seed", [1e30, float("inf")], ids=repr)
def test_every_retry_of_a_float_seed_draws_a_fresh_stream(seed):
    # sequence.py:144-145 keep a float seed as a float, and :165/:189 reseed
    # from random.Random(base + 7919 * (attempt + 1)). Once 7919 * k is under
    # half a float's spacing the sum rounds back to base: retry 1 from 2**66,
    # all 49 retries from 2**72 (1e30 is about 2**100); inf + anything is inf.
    # random.Random then gets the same seed every time, the retries replay the
    # first attempt's draws and fail the same way, and the result reports 50
    # attempts. random.Random takes both seeds.
    #
    # Positive control: the same magnitude as an int retries with exact
    # arithmetic, and SEQ never exhausts on an integer seed (0 of 5000).
    assert dinucleotide_shuffle(SEQ, 10**30) == ShuffleResult(
        "ACACGGCATTTTGTAAGTGCGTACACGCG", True, 9
    )
    random.Random(seed)  # the PRNG takes it, so the shuffle must handle it
    try:
        out = dinucleotide_shuffle(SEQ, seed)
    except (TypeError, ValueError):
        # Refusing such a seed by name is a fix as well: the bug is the
        # silent replay, not the seed.
        return
    # Today: ShuffleResult(SEQ, False, 50).
    assert dinucleotide_counts(out.sequence) == dinucleotide_counts(SEQ)
    assert out.changed, out


@pytest.mark.xfail(
    strict=True,
    reason="seeds s and s + 7919 replay each other's retry streams (attempt k+1 of s is "
    "attempt k of s + 7919), so ~2/3 of such seed pairs give the same shuffle of SEQ",
)
def test_seeds_7919_apart_do_not_give_the_same_shuffle():
    # Attempt 0 of seed s is random.Random(s); attempt k > 0 is
    # random.Random(s + 7919 * k) (sequence.py:165, :189). So attempt 1 of s
    # IS attempt 0 of s + 7919, attempt 2 of s IS attempt 1 of s + 7919, and
    # whenever s fails its first attempt the two calls run in lockstep and
    # return the same "independent" shuffle. Seeds 1, 7920 and 15839 all give
    # ACACGCGTGTTGTTAACATTAGGCGCACG. A null built from range(n) seeds with n >
    # 7919 duplicates about two thirds of its draws past index 7919.
    seeds = range(100)

    def collisions(offset):
        return [
            s
            for s in seeds
            if dinucleotide_shuffle(SEQ, s).sequence
            == dinucleotide_shuffle(SEQ, s + offset).sequence
        ]

    # Positive control: one seed further apart, two shuffles never coincide,
    # so a coincidence below is the reseed rule, not chance.
    assert collisions(7920) == []
    assert collisions(7919) == []  # today: 71 of these 100 seeds


# --- sample_control_span: a failed call and the caller's PRNG ---------------


@pytest.mark.xfail(
    strict=True,
    reason="sample_control_span draws from the caller's rng before checking spans, so a "
    "call refused for bad spans (BED strings) still advances it and a retry differs",
)
@_EVERY_PRNG_FLAVOUR
def test_a_call_refused_for_its_spans_leaves_the_callers_rng_untouched(make_rng):
    # sequence.py:280-288 read `spans` only inside _clear, after the first
    # _draw_start. Spans parsed from a BED file as strings raise Python's own
    # TypeError ("'<=' not supported between instances of 'int' and 'str'")
    # one draw into the caller's PRNG, so retrying with the spans fixed gives a
    # different control from the one a clean first call gives. A caller
    # placing many controls from one PRNG cannot resume a run that hit one.
    fresh = sample_control_span(100, 10, [(10, 20)], make_rng(0))
    # Positive control: the same call is the same answer from the same state.
    assert sample_control_span(100, 10, [(10, 20)], make_rng(0)) == fresh
    assert fresh.disjoint and (fresh.end <= 10 or fresh.start >= 20)

    rng = make_rng(0)
    with pytest.raises((TypeError, ValueError)):
        sample_control_span(100, 10, [("10", "20")], rng)
    assert sample_control_span(100, 10, [(10, 20)], rng) == fresh


# --- match_negatives: the widening search, run to exhaustion and twice ------


_EXHAUSTING_POOLS = {
    # Three positives, two negatives. The second positive's nearest negative
    # (a) is taken, so its search widens to k = 2 and finds b; the third's
    # search widens to k = 2, finds both taken, and gives up at k == len(pool).
    "nearest": ([[0.0], [0.1], [10.0]], [[0.0], [10.0]], ["a", "b"]),
    # Interleaved classes, so a propensity score exists; still one positive
    # more than there are negatives.
    "propensity": ([[0.0], [2.0], [4.0], [1.0]], [[1.0], [3.0], [0.5]], ["a", "b", "c"]),
}


@pytest.mark.parametrize("method", list(_EXHAUSTING_POOLS))
def test_a_match_that_exhausts_the_pool_is_the_same_answer_twice_and_leaves_input_alone(
    method,
):
    pos_rows, neg_rows, ids = _EXHAUSTING_POOLS[method]
    pos, neg, ids = np.array(pos_rows), np.array(neg_rows), list(ids)
    pos_before, neg_before, ids_before = pos.copy(), neg.copy(), list(ids)

    first = match_negatives(pos, ids, neg, method=method)
    second = match_negatives(pos, ids, neg, method=method)
    assert first == second
    # The inputs are read, never written: a rerun sees what the first run saw.
    assert np.array_equal(pos, pos_before) and np.array_equal(neg, neg_before)
    assert ids == ids_before

    if method == "nearest":
        assert first == MatchResult(
            matched_ids=["a", "b"],
            unmatched_positions=[2],
            n_positives=3,
            n_pool=2,
            matched_positions=[0, 1],
            # Standardised over all five values, so 9.9 units is 9.9 / SD.
            distances=[0.0, pytest.approx(9.9 / np.std([0.0, 0.1, 10.0, 0.0, 10.0]), rel=1e-12)],
            caliper=None,
        )
        assert not first.complete
        with pytest.raises(ValueError, match=r"^matched only 2 of 3 positives"):
            first.require_complete()
    else:
        # One more positive than negatives: exactly one is left over, and the
        # pool is spent.
        assert first.n_matched == 3 and len(first.unmatched_positions) == 1
        assert sorted(first.matched_ids) == ["a", "b", "c"]
        assert not first.selective


# --- seeded resamplers: rerun, and no hidden state -----------------------------


def _scores():
    rng = np.random.RandomState(7)
    y = np.r_[np.ones(30, dtype=int), np.zeros(30, dtype=int)]
    p = y * 0.4 + rng.uniform(size=60)
    q = y * 0.2 + rng.uniform(size=60)
    return y, p, q


_RESAMPLERS = {
    "bootstrap_auroc": lambda seed: bootstrap_auroc(_scores()[0], _scores()[1], n=200, seed=seed),
    "paired_delta_auroc": lambda seed: paired_delta_auroc(*_scores(), n=200, seed=seed),
    "ablation_control": lambda seed: ablation_control(*_scores(), n=200, seed=seed),
    "grouped_delta_ci": lambda seed: grouped_delta_ci(
        _scores()[1], _scores()[2], np.arange(60) // 6, n=200, seed=seed
    ),
}


@pytest.mark.parametrize("name", list(_RESAMPLERS))
def test_a_seeded_resampler_reruns_identically_and_leaves_numpy_global_state_alone(name):
    run = _RESAMPLERS[name]
    np.random.seed(12345)
    before = np.random.get_state()
    first = run(42)
    after = np.random.get_state()
    # A resampler that drew from the global PRNG would make a rerun depend on
    # whatever ran before it -- including a call that crashed part-way.
    assert before[0] == after[0] and np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    # Interleave global draws, as other code in the process would.
    np.random.uniform(size=17)
    assert run(42) == first
    # Positive control: the seed is wired through, so another one differs.
    assert run(43) != first


# --- run_battery: a battery that crashes part-way, then resumed --------------


def _battery_frame():
    rng = np.random.RandomState(3)
    n_pos, n_neg = 40, 160
    frame = pd.DataFrame(
        {
            "id": [f"g{i}" for i in range(n_pos + n_neg)],
            "label": np.r_[np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)],
            "gc": np.r_[rng.normal(0.55, 0.05, n_pos), rng.normal(0.50, 0.05, n_neg)],
            "length": np.r_[rng.normal(1100, 200, n_pos), rng.normal(1000, 200, n_neg)],
        }
    )
    probs = dict(zip(frame["id"], frame["label"] * 0.3 + rng.uniform(size=len(frame))))
    return frame, probs


def test_a_battery_resumed_after_a_crash_matches_the_one_shot_battery():
    frame, probs = _battery_frame()
    frame_before = frame.copy()
    spec = {"gc": ["gc"], "length": ["length"], "joint": ["gc", "length"]}
    kwargs = {"max_smd": None, "bootstrap_n": 200}
    one_shot = run_battery(frame, probs, spec, 0.7, **kwargs)
    assert list(one_shot) == ["gc", "length", "joint"]

    # A spec whose second confound is refused (column missing) aborts the
    # whole battery: nothing is returned for "gc" either.
    crashing = {"gc": ["gc"], "missing": ["no_such_column"], "length": ["length"]}
    with pytest.raises(ValueError, match=r"^missing: columns not in frame: \['no_such_column'\]"):
        run_battery(frame, probs, crashing, 0.7, **kwargs)
    pd.testing.assert_frame_equal(frame, frame_before)  # the crash wrote nothing

    # Resuming confound by confound, in any order, gives the one-shot answers:
    # each confound reseeds its own bootstrap, so none depends on what ran
    # before it, or on a run that crashed.
    for name in ["joint", "length", "gc"]:
        resumed = evaluate_confound(frame, probs, spec[name], 0.7, name=name, **kwargs)
        assert resumed == one_shot[name]
    assert run_battery(frame, probs, spec, 0.7, **kwargs) == one_shot
    # Positive control: the seed reaches every confound's bootstrap.
    reseeded = run_battery(frame, probs, spec, 0.7, seed=43, **kwargs)
    assert all(reseeded[name].ci != one_shot[name].ci for name in spec)

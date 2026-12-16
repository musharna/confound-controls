"""Configuration audit: every option an entry point takes, its default, its
precedence over other options, and what a caller sees when it is missing,
invalid or in conflict.

This package reads no environment variable and no file: every setting is a
keyword argument (README: "the frame, the probabilities, the confound spec and
the anchor are all arguments"). So the "config keys" audited here are those
keywords: `evaluate_confound`'s fourteen and the run_battery `**kwargs` that
forward to them, the thresholds (`recovery_threshold`, `max_ci_width`,
`max_smd`, `caliper`, `min_groups`) and the counts (`bootstrap_n`, `n`,
`attempts`).

The frames are hand-built on an integer grid, so which negative each positive
gets and every SMD after matching are known in closed form:

    positives  gc = 10..19
    balanced   negatives gc = 0..19  -> matched to 10..19, SMD after 0
    imbalanced negatives gc = 0..18  -> matched to 9..18, mean gap 1
    vacuous    negatives gc = 10..19 -> the pool IS the match

Tests marked xfail(strict=True) reproduce a defect in the current code; the
reason names it. Each also asserts the legitimate path first, so it cannot
pass, or fail, for an unrelated reason.
"""

import importlib.metadata
import inspect
import math
import random
import re

import numpy as np
import pandas as pd
import pytest

import confound_controls
from confound_controls import (
    ABLATION_INCONCLUSIVE,
    DRIVEN,
    INCONCLUSIVE,
    INVERTED,
    NO_EFFECT,
    PARTIAL,
    ROBUST,
    STRUCTURE_DEPENDENT,
    UNDERPOWERED,
    AurocCI,
    BalanceReport,
    ablation_control,
    balance_report,
    battery_passes,
    bootstrap_auroc,
    dinucleotide_shuffle,
    evaluate_confound,
    format_battery,
    grouped_delta_ci,
    incremental_validity,
    match_negatives,
    paired_delta_auroc,
    recovery,
    run_battery,
    sample_control_span,
    standardized_mean_differences,
    verdict,
)

POS = list(range(10, 20))
# Sample variances (ddof=1) of the integer runs a..a+k-1 are k(k+1)/12.
VAR_POS = 10 * 11 / 12  # gc 10..19
VAR_NEG_0_18 = 19 * 20 / 12  # gc 0..18
POOLED_SD_IMBALANCED = math.sqrt((VAR_POS + VAR_NEG_0_18) / 2)
# Imbalanced frame: positives 10..19 (mean 14.5) are matched to 9..18 (mean 13.5).
SMD_AFTER_IMBALANCED = 1.0 / POOLED_SD_IMBALANCED
SMD_BEFORE_IMBALANCED = (14.5 - 9.0) / POOLED_SD_IMBALANCED


def _frame(neg, *, id_column="id", label_column="label"):
    ids = [f"p{i}" for i in range(len(POS))] + [f"n{v}" for v in neg]
    return pd.DataFrame(
        {
            id_column: ids,
            label_column: [1] * len(POS) + [0] * len(neg),
            "gc": [float(v) for v in POS] + [float(v) for v in neg],
        }
    )


BALANCED = list(range(20))
IMBALANCED = list(range(19))
VACUOUS = list(range(10, 20))


def _perfect_probs(df, id_column="id", label_column="label"):
    """Every positive above every negative: each resample's AUROC is exactly 1."""
    return {g: (0.9 if y == 1 else 0.1) for g, y in zip(df[id_column], df[label_column])}


def _overlapping_probs(df):
    """Deterministic, overlapping scores, so the interval depends on n and seed."""
    out = {}
    for g in df["id"]:
        k = int(g[1:])
        out[g] = 0.3 + 0.05 * k if g.startswith("p") else 0.05 * (k - 10)
    return out


def _outcome(fn):
    """('value', result) or ('raised', exception type), for either-way checks."""
    try:
        return ("value", fn())
    except (TypeError, ValueError) as exc:
        return ("raised", type(exc))


# --- defaults --------------------------------------------------------------


@pytest.mark.parametrize(
    ("fn", "expected"),
    [
        (
            evaluate_confound,
            {
                "name": "confound",
                "id_column": "id",
                "label_column": "label",
                "recovery_threshold": 0.70,
                "method": "nearest",
                "caliper": None,
                "max_smd": 0.1,
                "smd_denominator": "pooled",
                "require_complete_match": None,
                "require_selective_match": True,
                "bootstrap_n": 2000,
                "seed": 42,
            },
        ),
        (verdict, {"recovery_threshold": 0.70, "max_ci_width": None}),
        (bootstrap_auroc, {"n": 2000, "seed": 42}),
        (paired_delta_auroc, {"n": 2000, "seed": 42, "max_ci_width": None}),
        (incremental_validity, {"seed": 42, "n": 2000, "max_ci_width": None}),
        (ablation_control, {"n": 2000, "seed": 42, "max_ci_width": None}),
        (match_negatives, {"method": "nearest", "caliper": None}),
        (standardized_mean_differences, {"denominator": "pooled", "reference": None}),
        (balance_report, {"columns": None, "denominator": "pooled"}),
        (BalanceReport.balanced, {"threshold": 0.1}),
        (BalanceReport.require_balanced, {"threshold": 0.1, "name": "match"}),
        (grouped_delta_ci, {"n": 2000, "seed": 42, "min_groups": 5}),
        (dinucleotide_shuffle, {"attempts": 50}),
        (sample_control_span, {"attempts": 50}),
    ],
    ids=lambda v: getattr(v, "__qualname__", ""),
)
def test_every_documented_default_is_pinned(fn, expected):
    # A default is configuration the caller never wrote down: changing one
    # silently re-scores every existing call. Pin all of them, and only them.
    params = inspect.signature(fn).parameters.values()
    defaults = {p.name: p.default for p in params if p.default is not inspect.Parameter.empty}
    assert defaults == expected
    # Positive control: the comparison sees a changed default.
    assert {**expected, next(iter(expected)): object()} != defaults


def test_evaluate_confound_defaults_behave_as_their_explicit_values():
    df = _frame(BALANCED)
    probs = _overlapping_probs(df)
    implicit = evaluate_confound(df, probs, ["gc"], 0.8)
    explicit = evaluate_confound(
        df,
        probs,
        ["gc"],
        0.8,
        name="confound",
        id_column="id",
        label_column="label",
        recovery_threshold=0.70,
        method="nearest",
        caliper=None,
        max_smd=0.1,
        smd_denominator="pooled",
        require_complete_match=True,
        require_selective_match=True,
        bootstrap_n=2000,
        seed=42,
    )
    assert implicit == explicit
    assert implicit.name == "confound"
    assert implicit.ci == bootstrap_auroc(
        [1] * 10 + [0] * 10, [probs[f"p{i}"] for i in range(10)] + [0.05 * k for k in range(10)]
    )
    # Positive control: the comparison sees a changed setting.
    assert evaluate_confound(df, probs, ["gc"], 0.8, seed=43) != implicit


def test_installed_distribution_version_matches_the_package():
    # The release job checks the tag against pyproject only; __version__ is a
    # second copy. The installed metadata is built from pyproject, so this
    # drives the real packaging rather than re-reading a file.
    assert importlib.metadata.version("confound-controls") == confound_controls.__version__
    assert re.fullmatch(r"\d+\.\d+\.\d+", confound_controls.__version__)
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.version("confound-controls-no-such-dist")


# --- evaluate_confound: precedence between options --------------------------


def test_require_complete_match_defaults_from_caliper_and_an_explicit_value_wins():
    df = _frame(IMBALANCED)
    probs = _perfect_probs(df)
    # caliper=0.1 SD pairs 10..18 with their exact twins and leaves gc=19
    # (position 9) without one; 10 of the 19 negatives are never used.
    default = evaluate_confound(df, probs, ["gc"], 0.75, caliper=0.1, bootstrap_n=20)
    assert default.match_complete is False
    assert default.unmatched_positions == [9]
    assert default.n_positives == 9
    assert default.n_matched_negatives == 9
    assert default.balance.smd_after == [0.0]
    assert default.verdict == ROBUST

    msg = "matched only 9 of 10 positives; the negative pool ran out. "
    msg += "Unmatched positive positions: [9]"
    with pytest.raises(ValueError, match="^" + re.escape(msg) + "$"):
        evaluate_confound(
            df, probs, ["gc"], 0.75, caliper=0.1, require_complete_match=True, bootstrap_n=20
        )
    # Explicit False without a caliper: complete anyway here, so the result
    # equals the default call's on the balanced frame.
    bal = _frame(BALANCED)
    assert evaluate_confound(
        bal, _perfect_probs(bal), ["gc"], 0.75, require_complete_match=False, bootstrap_n=20
    ) == evaluate_confound(bal, _perfect_probs(bal), ["gc"], 0.75, bootstrap_n=20)


@pytest.mark.xfail(
    strict=True,
    reason="require_complete() blames 'the negative pool ran out' when a caliper, "
    "not the pool, left a positive unmatched (10 of 19 negatives unused)",
)
def test_incomplete_match_from_a_caliper_is_not_blamed_on_the_pool():
    df = _frame(IMBALANCED)
    probs = _perfect_probs(df)
    match = match_negatives(
        df[df.label == 1][["gc"]].to_numpy(),
        df[df.label == 0]["id"].tolist(),
        df[df.label == 0][["gc"]].to_numpy(),
        caliper=0.1,
    )
    assert (match.n_matched, match.n_pool, match.unmatched_positions) == (9, 19, [9])
    with pytest.raises(ValueError) as exc:
        evaluate_confound(
            df, probs, ["gc"], 0.75, caliper=0.1, require_complete_match=True, bootstrap_n=20
        )
    assert "caliper" in str(exc.value)
    assert "pool ran out" not in str(exc.value)


def test_an_exhausted_pool_is_refused_first_as_incomplete_then_as_vacuous():
    df = _frame(list(range(10, 18)))  # 8 negatives for 10 positives
    probs = _perfect_probs(df)
    with pytest.raises(
        ValueError,
        match="^"
        + re.escape(
            "matched only 8 of 10 positives; the negative pool ran out. "
            "Unmatched positive positions: [8, 9]"
        )
        + "$",
    ):
        evaluate_confound(df, probs, ["gc"], 0.75, bootstrap_n=20)
    vacuous = (
        "matching consumed the entire negative pool (8 matched from 8 available), so it "
        "selected nothing and the control is vacuous -- the matched comparison equals the "
        "unmatched one and will report the confound as ruled out. Supply more negatives "
        "than positives, or pass require_selective_match=False if you intend this."
    )
    with pytest.raises(ValueError, match="^" + re.escape(vacuous) + "$"):
        evaluate_confound(df, probs, ["gc"], 0.75, require_complete_match=False, bootstrap_n=20)
    # Positive control: switch both off and the result says what happened.
    r = evaluate_confound(
        df,
        probs,
        ["gc"],
        0.75,
        require_complete_match=False,
        require_selective_match=False,
        max_smd=None,
        bootstrap_n=20,
    )
    assert (r.match_complete, r.match_selective, r.unmatched_positions) == (False, False, [8, 9])
    assert (r.n_positives, r.n_matched_negatives) == (8, 8)


def test_require_selective_match_false_is_carried_into_the_printed_battery():
    df = _frame(VACUOUS)
    probs = _perfect_probs(df)
    with pytest.raises(ValueError, match=r"^matching consumed the entire negative pool \(10 "):
        evaluate_confound(df, probs, ["gc"], 0.75, bootstrap_n=20)
    r = evaluate_confound(df, probs, ["gc"], 0.75, require_selective_match=False, bootstrap_n=20)
    assert (r.match_complete, r.match_selective) == (True, False)
    assert format_battery({"gc": r}, 0.75) == (
        "confound battery (anchor AUROC=0.7500)\n\n"
        "  gc                 AUROC=1.0000 CI[1.0000,1.0000] recovery=2.00 npos=10 "
        "-> confound-robust  [VACUOUS CONTROL: whole pool used]\n\n"
        "BATTERY PASS: True"
    )


# --- max_smd and smd_denominator ---------------------------------------------


def test_max_smd_default_refuses_the_imbalanced_match_with_the_full_message():
    df = _frame(IMBALANCED)
    probs = _perfect_probs(df)
    msg = (
        f"confound: matching did not balance 'gc': |SMD| = {SMD_AFTER_IMBALANCED:.3f} after "
        f"matching (was {SMD_BEFORE_IMBALANCED:.3f}) exceeds 0.1. The matched set is still "
        f"confounded, so a classifier that separates it has not been shown to be robust to "
        f"this confound. Pass caliper=... to drop positives with no close negative (try "
        f"0.2), supply a larger negative pool, or pass max_smd=None to inspect the result "
        f"anyway."
    )
    assert f"{SMD_AFTER_IMBALANCED:.3f}" == "0.221"
    with pytest.raises(ValueError, match="^" + re.escape(msg) + "$"):
        evaluate_confound(df, probs, ["gc"], 0.75, bootstrap_n=20)
    # A threshold just under the achieved SMD still refuses; one at it passes.
    with pytest.raises(ValueError, match=r"exceeds 0\.22\. "):
        evaluate_confound(df, probs, ["gc"], 0.75, max_smd=0.22, bootstrap_n=20)
    r = evaluate_confound(df, probs, ["gc"], 0.75, max_smd=SMD_AFTER_IMBALANCED, bootstrap_n=20)
    assert r.balance.smd_after == [pytest.approx(SMD_AFTER_IMBALANCED, rel=1e-12)]
    assert r.balance.smd_before == [pytest.approx(SMD_BEFORE_IMBALANCED, rel=1e-12)]
    # None reports instead of raising, with the same numbers.
    assert evaluate_confound(df, probs, ["gc"], 0.75, max_smd=None, bootstrap_n=20) == r


def test_balanced_threshold_is_inclusive_at_the_default():
    def report(smd):
        return BalanceReport(["gc"], [1.0], [smd], [1.0], 10, 10)

    assert report(0.1).balanced() is True
    assert report(-0.1).balanced() is True
    assert report(math.nextafter(0.1, 1.0)).balanced() is False
    assert report(0.1).require_balanced().worst_column == "gc"
    with pytest.raises(ValueError, match=r"^match: matching did not balance 'gc': "):
        report(math.nextafter(0.1, 1.0)).require_balanced()


def test_smd_denominator_is_forwarded_and_recorded():
    df = _frame(IMBALANCED)
    probs = _perfect_probs(df)
    r = evaluate_confound(
        df, probs, ["gc"], 0.75, smd_denominator="positives", max_smd=None, bootstrap_n=20
    )
    assert r.balance.denominator == "positives"
    assert r.balance.smd_after == [pytest.approx(1.0 / math.sqrt(VAR_POS), rel=1e-12)]
    assert r.balance.smd_before == [pytest.approx(5.5 / math.sqrt(VAR_POS), rel=1e-12)]
    pooled = evaluate_confound(df, probs, ["gc"], 0.75, max_smd=None, bootstrap_n=20)
    assert pooled.balance.denominator == "pooled"
    assert pooled.balance.smd_after == [pytest.approx(SMD_AFTER_IMBALANCED, rel=1e-12)]
    msg = "denominator must be one of ('pooled', 'positives'), got 'Pooled'"
    with pytest.raises(ValueError, match="^" + re.escape(msg) + "$"):
        evaluate_confound(df, probs, ["gc"], 0.75, smd_denominator="Pooled", bootstrap_n=20)


def _nan_refusal(name):
    return (
        f"^{name} is NaN; every comparison with NaN is False, so it would decide every "
        f"result the same way without saying so$"
    )


def test_a_nan_max_smd_is_refused_as_a_setting_not_blamed_on_the_match():
    # Seen to fail before #45: the balanced-enough match (|SMD| 0.221) was
    # refused as "matching did not balance ... exceeds nan".
    df = _frame(IMBALANCED)
    probs = _perfect_probs(df)
    assert evaluate_confound(df, probs, ["gc"], 0.75, max_smd=0.5, bootstrap_n=20).verdict == ROBUST
    with pytest.raises(ValueError, match=_nan_refusal("max_smd")):
        evaluate_confound(df, probs, ["gc"], 0.75, max_smd=float("nan"), bootstrap_n=20)


@pytest.mark.xfail(
    strict=True,
    reason="format_battery flags [IMBALANCED] against a hardcoded 0.1, so a match the "
    "caller's max_smd=0.5 accepted is printed as imbalanced",
)
def test_format_battery_honours_the_configured_max_smd():
    df = _frame(IMBALANCED)
    probs = _perfect_probs(df)
    # Positive control: with no threshold the imbalance is flagged.
    unchecked = evaluate_confound(df, probs, ["gc"], 0.75, max_smd=None, bootstrap_n=20)
    assert "[IMBALANCED: max |SMD| = 0.221]" in format_battery({"gc": unchecked}, 0.75)
    accepted = evaluate_confound(df, probs, ["gc"], 0.75, max_smd=0.5, bootstrap_n=20)
    assert "IMBALANCED" not in format_battery({"gc": accepted}, 0.75)


# --- method and caliper ------------------------------------------------------


def test_method_is_forwarded_and_an_unknown_one_is_refused_by_name():
    df = _frame(IMBALANCED)
    probs = _perfect_probs(df)
    msg = "method must be one of ('nearest', 'propensity'), got 'Nearest'"
    with pytest.raises(ValueError, match="^" + re.escape(msg) + "$"):
        evaluate_confound(df, probs, ["gc"], 0.75, method="Nearest", bootstrap_n=20)
    with pytest.raises(ValueError, match="^" + re.escape(msg) + "$"):
        match_negatives([[0.0]], ["a", "b"], [[0.0], [1.0]], method="Nearest")
    r = evaluate_confound(
        df, probs, ["gc"], 0.75, method="propensity", caliper=0.2, max_smd=None, bootstrap_n=20
    )
    direct = match_negatives(
        df[df.label == 1][["gc"]].to_numpy(),
        df[df.label == 0]["id"].tolist(),
        df[df.label == 0][["gc"]].to_numpy(),
        method="propensity",
        caliper=0.2,
    )
    assert r.unmatched_positions == direct.unmatched_positions
    assert r.n_matched_negatives == direct.n_matched
    assert direct.n_matched > 0


@pytest.mark.parametrize(
    ("caliper", "shown"),
    [(0, "0"), (0.0, "0.0"), (-0.2, "-0.2"), (float("nan"), "nan"), (float("-inf"), "-inf")],
)
def test_a_non_positive_caliper_is_refused_with_its_value(caliper, shown):
    with pytest.raises(ValueError, match="^" + re.escape(f"caliper must be positive, got {shown}")):
        match_negatives([[0.0]], ["a", "b"], [[0.0], [1.0]], caliper=caliper)
    # Positive controls: a positive caliper and an infinite one both match.
    assert match_negatives([[0.0]], ["a", "b"], [[0.0], [1.0]], caliper=0.2).matched_ids == ["a"]
    unlimited = match_negatives([[0.0]], ["a", "b"], [[0.0], [1.0]], caliper=float("inf"))
    assert (unlimited.matched_ids, unlimited.caliper) == (["a"], float("inf"))


@pytest.mark.xfail(
    strict=True,
    reason="a str caliper leaks Python's \"'>' not supported between instances of "
    "'str' and 'int'\", which does not name caliper",
)
def test_a_string_caliper_is_refused_by_name():
    assert match_negatives([[0.0]], ["a", "b"], [[0.0], [1.0]], caliper=0.2).matched_ids == ["a"]
    with pytest.raises((TypeError, ValueError), match="caliper"):
        match_negatives([[0.0]], ["a", "b"], [[0.0], [1.0]], caliper="0.2")


# --- columns, id_column, label_column, name ---------------------------------


def test_custom_id_and_label_columns_give_the_same_result_as_the_defaults():
    default = _frame(BALANCED)
    renamed = _frame(BALANCED, id_column="gene", label_column="y")
    a = evaluate_confound(default, _perfect_probs(default), ["gc"], 0.75, bootstrap_n=20)
    b = evaluate_confound(
        renamed,
        _perfect_probs(renamed, "gene", "y"),
        ["gc"],
        0.75,
        id_column="gene",
        label_column="y",
        bootstrap_n=20,
    )
    assert a == b
    # The defaults are not looked for once renamed, and the refusal lists both.
    msg = "gc: columns not in frame: ['id', 'label']. Present: ['gene', 'y', 'gc']"
    with pytest.raises(ValueError, match="^" + re.escape(msg) + "$"):
        evaluate_confound(renamed, _perfect_probs(renamed, "gene", "y"), ["gc"], 0.75, name="gc")


def test_missing_column_refusal_lists_at_most_twelve_present_columns():
    df = _frame(BALANCED)
    for k in range(11):
        df[f"extra{k}"] = 0.0
    present = ["id", "label", "gc"] + [f"extra{k}" for k in range(9)]
    msg = f"confound: columns not in frame: ['GC']. Present: {present}"
    with pytest.raises(ValueError, match="^" + re.escape(msg) + "$"):
        evaluate_confound(df, _perfect_probs(df), ["GC"], 0.75)
    with pytest.raises(ValueError, match=r"^confound: no columns to match on; there is nothing"):
        evaluate_confound(df, _perfect_probs(df), [], 0.75)
    assert evaluate_confound(df, _perfect_probs(df), ["gc"], 0.75, bootstrap_n=20).verdict == ROBUST


@pytest.mark.xfail(
    strict=True,
    reason="a str column spec ({'gc': 'gc'}) is split into characters and refused as "
    "\"columns not in frame: ['g', 'c']\" although 'gc' is in the frame",
)
def test_a_single_column_given_as_a_string_is_not_split_into_characters():
    df = _frame(BALANCED)
    probs = _perfect_probs(df)
    as_list = run_battery(df, probs, {"gc": ["gc"]}, 0.75, bootstrap_n=20)
    assert as_list["gc"].verdict == ROBUST
    outcome = _outcome(lambda: run_battery(df, probs, {"gc": "gc"}, 0.75, bootstrap_n=20))
    if outcome[0] == "value":
        assert outcome[1] == as_list
    else:
        with pytest.raises(outcome[1]) as exc:
            run_battery(df, probs, {"gc": "gc"}, 0.75, bootstrap_n=20)
        assert "['g', 'c']" not in str(exc.value)
        assert "gc" in str(exc.value)


# --- bootstrap_n, seed, recovery_threshold through evaluate_confound ----------


def test_bootstrap_n_and_seed_reach_the_interval():
    df = _frame(BALANCED)
    probs = _overlapping_probs(df)
    y = [1] * 10 + [0] * 10
    p = [probs[f"p{i}"] for i in range(10)] + [probs[f"n{v}"] for v in range(10, 20)]
    r = evaluate_confound(df, probs, ["gc"], 0.8, bootstrap_n=37, seed=7)
    assert r.ci == bootstrap_auroc(y, p, n=37, seed=7)
    # Positive control: the interval does depend on both settings here.
    assert bootstrap_auroc(y, p, n=37, seed=8) != r.ci
    assert bootstrap_auroc(y, p, n=38, seed=7) != r.ci


@pytest.mark.xfail(
    strict=True,
    reason="evaluate_confound(bootstrap_n=0) is refused as 'n must be at least 1 "
    "resample', naming bootstrap_auroc's parameter, not the caller's bootstrap_n",
)
def test_an_invalid_bootstrap_n_is_refused_by_the_name_the_caller_used():
    df = _frame(BALANCED)
    probs = _perfect_probs(df)
    assert evaluate_confound(df, probs, ["gc"], 0.75, bootstrap_n=1).ci == AurocCI(1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="bootstrap_n"):
        evaluate_confound(df, probs, ["gc"], 0.75, bootstrap_n=0)


def test_recovery_threshold_is_forwarded_and_inclusive():
    df = _frame(BALANCED)
    probs = _perfect_probs(df)
    # AUROC 1 against anchor 0.75: recovery (1 - 0.5) / (0.75 - 0.5) = 2, exactly.
    assert recovery(1.0, 0.75) == 2.0
    at = evaluate_confound(df, probs, ["gc"], 0.75, recovery_threshold=2.0, bootstrap_n=20)
    assert (at.recovery, at.verdict) == (2.0, ROBUST)
    past = evaluate_confound(
        df, probs, ["gc"], 0.75, recovery_threshold=math.nextafter(2.0, 3.0), bootstrap_n=20
    )
    assert (past.recovery, past.verdict) == (2.0, PARTIAL)


# --- run_battery's spec and **kwargs ------------------------------------------


def test_run_battery_forwards_every_kwarg_to_every_confound():
    df = _frame(IMBALANCED)
    df["gc2"] = df["gc"] * 2.0
    probs = _perfect_probs(df)
    with pytest.raises(ValueError, match="^spec is empty; there is nothing to control for$"):
        run_battery(df, probs, {}, 0.75)
    # The default max_smd refuses the first confound, naming it.
    with pytest.raises(ValueError, match=r"^a: matching did not balance 'gc': "):
        run_battery(df, probs, {"a": ["gc"], "b": ["gc2"]}, 0.75, bootstrap_n=20)
    out = run_battery(
        df,
        probs,
        {"a": ["gc"], "b": ["gc2"]},
        0.75,
        max_smd=None,
        smd_denominator="positives",
        bootstrap_n=20,
    )
    assert list(out) == ["a", "b"]
    assert [r.name for r in out.values()] == ["a", "b"]
    for r in out.values():
        assert r.balance.denominator == "positives"
        assert r.balance.smd_after == [pytest.approx(1.0 / math.sqrt(VAR_POS), rel=1e-12)]
    with pytest.raises(TypeError, match="max_sdm"):
        run_battery(df, probs, {"a": ["gc"]}, 0.75, max_sdm=None)


@pytest.mark.xfail(
    strict=True,
    reason="run_battery accepts a non-str spec key (0), then format_battery crashes "
    "with \"Unknown format code 's' for object of type 'int'\"",
)
def test_format_battery_prints_a_non_string_confound_name():
    df = _frame(BALANCED)
    probs = _perfect_probs(df)
    by_str = run_battery(df, probs, {"0": ["gc"]}, 0.75, bootstrap_n=20)
    by_int = run_battery(df, probs, {0: ["gc"]}, 0.75, bootstrap_n=20)
    assert by_int[0].ci == by_str["0"].ci
    assert battery_passes(by_int) is True
    assert format_battery(by_int, 0.75) == format_battery(by_str, 0.75)


# --- verdict thresholds ------------------------------------------------------


def test_verdict_default_threshold_is_inclusive_and_width_check_comes_first():
    assert recovery(0.85, 1.0) == 0.7
    assert verdict(AurocCI(0.85, 0.8, 0.9), 1.0) == ROBUST
    assert verdict(AurocCI(math.nextafter(0.85, 0.0), 0.8, 0.9), 1.0) == PARTIAL
    # max_ci_width is checked before ROBUST, inclusive at the width itself.
    wide = AurocCI(0.85, 0.6, 0.9)
    width = wide.hi - wide.lo
    assert verdict(wide, 1.0, max_ci_width=width) == ROBUST
    assert verdict(wide, 1.0, max_ci_width=math.nextafter(width, 0.0)) == INCONCLUSIVE
    assert verdict(AurocCI(0.1, 0.05, 0.15), 0.9) == INVERTED
    assert verdict(AurocCI(0.5, 0.4, 0.6), 0.9) == DRIVEN


@pytest.mark.xfail(
    strict=True,
    reason="verdict does not validate recovery_threshold: at -1 or below an interval "
    "entirely below chance (0.05-0.15) is reported confound-robust",
)
@pytest.mark.parametrize("threshold", [-1.0, -2.0, float("-inf")])
def test_an_inverted_interval_is_never_robust_whatever_the_threshold(threshold):
    inverted = AurocCI(0.1, 0.05, 0.15)
    assert verdict(inverted, 0.9) == INVERTED
    assert recovery(0.1, 0.9) == pytest.approx(-1.0, rel=1e-12)
    assert _outcome(lambda: verdict(inverted, 0.9, recovery_threshold=threshold)) != (
        "value",
        ROBUST,
    )


def test_a_nan_recovery_threshold_is_refused_by_verdict_and_evaluate_confound():
    # Seen to fail before #45: a 0.85-0.95 interval at anchor 0.9 read 'partial'.
    strong = AurocCI(0.9, 0.85, 0.95)
    assert verdict(strong, 0.9) == ROBUST
    with pytest.raises(ValueError, match=_nan_refusal("recovery_threshold")):
        verdict(strong, 0.9, recovery_threshold=float("nan"))
    df = _frame(BALANCED)
    probs = _perfect_probs(df)
    assert evaluate_confound(df, probs, ["gc"], 0.75, bootstrap_n=20).verdict == ROBUST
    with pytest.raises(ValueError, match=_nan_refusal("recovery_threshold")):
        evaluate_confound(df, probs, ["gc"], 0.75, recovery_threshold=float("nan"), bootstrap_n=20)


def _width_calls():
    """Each entry point taking max_ci_width, on input where the width decides."""
    y = np.r_[np.ones(20), np.zeros(20)]
    ramp = np.linspace(0.0, 1.0, 40)
    noise0 = np.random.RandomState(0).rand(40)
    noise1 = np.random.RandomState(1).rand(40)
    straddling = 0.5 * noise0 + 0.25 * noise1  # paired delta interval straddles 0
    return {
        "verdict": lambda w: verdict(AurocCI(0.9, 0.6, 0.99), 0.9, max_ci_width=w),
        "paired_delta_auroc": lambda w: (
            paired_delta_auroc(y, noise0, straddling, n=20, max_ci_width=w).verdict
        ),
        "ablation_control": lambda w: (
            ablation_control(y, ramp, noise0, n=20, max_ci_width=w).verdict
        ),
    }


# (width switched off, width 0 switched on) for each entry point.
_WIDTH_VERDICTS = {
    "verdict": (ROBUST, INCONCLUSIVE),
    "paired_delta_auroc": (NO_EFFECT, UNDERPOWERED),
    "ablation_control": (STRUCTURE_DEPENDENT, ABLATION_INCONCLUSIVE),
}


@pytest.mark.parametrize("entry", sorted(_WIDTH_VERDICTS))
def test_max_ci_width_is_off_by_default_and_decides_when_set(entry):
    call = _width_calls()[entry]
    off, on = _WIDTH_VERDICTS[entry]
    assert call(None) == off
    assert call(1e9) == off
    assert call(0.0) == on


@pytest.mark.parametrize("entry", sorted(_WIDTH_VERDICTS))
def test_a_nan_max_ci_width_is_refused(entry):
    # Seen to fail before #45: 'x > nan' is False, so NaN switched the opt-in
    # check off without a word, in all three entry points.
    call = _width_calls()[entry]
    off, on = _WIDTH_VERDICTS[entry]
    assert (call(None), call(0.0)) == (off, on)
    with pytest.raises(ValueError, match=_nan_refusal("max_ci_width")):
        call(float("nan"))


# --- counts: min_groups, attempts ---------------------------------------------


def test_min_groups_default_is_five_and_the_refusal_names_the_override():
    real = [1.0, 2.0, 3.0, 4.0]
    ko = [0.0, 0.0, 0.0, 0.0]
    msg = (
        "only 4 distinct group(s); a cluster bootstrap resamples groups, so the interval "
        "would be drawn from at most 4 distinct values. Pass min_groups=1 to override if "
        "you know what that interval means."
    )
    with pytest.raises(ValueError, match="^" + re.escape(msg) + "$"):
        grouped_delta_ci(real, ko, [0, 1, 2, 3], n=10)
    four = grouped_delta_ci(real, ko, [0, 1, 2, 3], n=10, min_groups=4)
    assert (four.mean, four.n_groups) == (2.5, 4)
    five = grouped_delta_ci(real + [5.0], ko + [0.0], [0, 1, 2, 3, 4], n=10)
    assert (five.mean, five.n_groups) == (3.0, 5)


def test_dinucleotide_shuffle_attempts_default_is_fifty():
    # "ACG"*40 + "T": the T occurs once, so seed 1 fails every connectivity
    # check and falls back; seed 0 succeeds on its third attempt.
    seq = "ACG" * 40 + "T"
    fallback = dinucleotide_shuffle(seq, 1)
    assert (fallback.sequence, fallback.changed, fallback.attempts) == (seq, False, 50)
    assert dinucleotide_shuffle(seq, 1, attempts=50) == fallback
    assert dinucleotide_shuffle(seq, 1, attempts=7).attempts == 7
    assert dinucleotide_shuffle(seq, 0).attempts == 3


@pytest.mark.xfail(
    strict=True,
    reason="dinucleotide_shuffle(attempts=-3) is accepted and returns "
    "ShuffleResult(attempts=-3), a negative count of attempts made",
)
def test_a_negative_attempts_is_refused():
    seq = "ACGTACGTTGCA" * 3
    assert dinucleotide_shuffle(seq, 1, attempts=1).attempts == 1
    with pytest.raises(ValueError, match="attempts"):
        dinucleotide_shuffle(seq, 1, attempts=-3)


class _CountingRandom(random.Random):
    def __init__(self, seed):
        super().__init__(seed)
        self.draws = 0

    def randint(self, a, b):
        self.draws += 1
        return super().randint(a, b)


def test_sample_control_span_attempts_default_is_fifty_plus_one_reported_draw():
    rng = _CountingRandom(0)
    span = sample_control_span(100, 10, [(0, 100)], rng)
    assert (span.length, span.disjoint, rng.draws) == (10, False, 51)
    rng = _CountingRandom(0)
    assert sample_control_span(100, 10, [(0, 100)], rng, attempts=4).disjoint is False
    assert rng.draws == 5
    # Positive control: with nothing to avoid the first draw is kept.
    rng = _CountingRandom(0)
    assert sample_control_span(100, 10, [], rng).disjoint is True
    assert rng.draws == 1

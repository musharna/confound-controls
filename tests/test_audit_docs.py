"""Documentation drift audit: what README.md, CHANGELOG.md, BENCHMARK.md,
CITATION.cff and the docstrings say, run against the code that ships.

Every example, quoted number, quoted message, default and verdict vocabulary
the docs show is executed or recomputed here, and compared with the doc's own
text where the doc states a value, so the prose cannot move without a red test.

Where the docs and the code disagree, the test sits at the bottom of this
file: a strict xfail naming the file and line of the code at fault while the
bug is open, an ordinary regression test once it is fixed.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import os
import random
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_balance import COVARIATES, DATA, confounded_frame
from test_battery import _frame
from test_sequence import _FAMILY, _KO, _REAL, SEQ, _clustered

import confound_controls as cc
from confound_controls import (
    AurocCI,
    ConfoundResult,
    GroupedDelta,
    ablation,
    assert_ablation_changed_input,
    balance_report,
    battery_passes,
    bootstrap_auroc,
    confirm_knockout,
    dinucleotide_counts,
    dinucleotide_shuffle,
    evaluate_confound,
    format_battery,
    grouped_delta_ci,
    incremental,
    knockout_span,
    match_negatives,
    metrics,
    paired_delta_auroc,
    propensity_logit,
    recovery,
    run_battery,
    sample_control_span,
    sequence,
    standardized_mean_differences,
    verdict,
)

ROOT = Path(__file__).parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
BENCHMARK = (ROOT / "BENCHMARK.md").read_text(encoding="utf-8")
CITATION = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
# numpy moved ComplexWarning to np.exceptions in 1.25; pyproject allows 1.24.
_COMPLEX_WARNING = getattr(np, "exceptions", np).ComplexWarning


def _flat(text: str) -> str:
    return " ".join(text.split())


def _blocks(text: str, lang: str) -> list[str]:
    """Bodies of the fenced code blocks tagged `lang`, in order."""
    return re.findall(rf"^```{lang}\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


PY_BLOCKS = _blocks(README, "python")


def _block_with(needle: str) -> str:
    (block,) = [b for b in PY_BLOCKS if needle in b]
    return block


def _documented_vocabulary(block: str, expr: str) -> set[str]:
    """The `a | b | c` alternatives a README block's comment lists after `expr`."""
    (line,) = [ln for ln in block.splitlines() if ln.strip().startswith(expr)]
    return {v.strip() for v in line.split("#", 1)[1].split("|")}


def _module_constants(module, names) -> set[str]:
    return {getattr(module, n) for n in names}


def _run_readme(block: str, ns: dict) -> None:
    """Execute one README example in `ns`. The block is the README's own text,
    read from this checkout; running it as written is what this file tests."""
    exec(compile(block, "README.md", "exec"), ns)  # noqa: S102 - trusted repo README, run on purpose


def _subprocess_env(**extra) -> dict:
    return {**os.environ, **extra}


# ---------------------------------------------------------------------------
# Versions, metadata, and the install section
# ---------------------------------------------------------------------------


def test_every_place_that_states_the_version_states_the_installed_one():
    installed = importlib.metadata.version("confound-controls")
    assert cc.__version__ == installed
    (cited,) = re.findall(r"^version: (\S+)$", CITATION, flags=re.MULTILINE)
    assert cited == installed
    # BENCHMARK.md's tool table names the version of this repo it ran.
    assert f"| this repo | confound-controls | {installed} | this checkout |" in BENCHMARK
    # The CHANGELOG's newest release heading is that version, released on the
    # date CITATION.cff gives.
    releases = re.findall(r"^## \[(\d[^\]]*)\] - (\d{4}-\d{2}-\d{2})$", CHANGELOG, re.MULTILINE)
    assert releases[0][0] == installed, releases[:3]
    (released,) = re.findall(r'^date-released: "([^"]+)"$', CITATION, flags=re.MULTILINE)
    assert releases[0][1] == released
    # Negative control: a version the package is not is not matched.
    assert f"| this repo | confound-controls | {installed}9 |" not in BENCHMARK


def test_the_install_section_names_extras_and_dependencies_the_metadata_declares():
    meta = importlib.metadata.metadata("confound-controls")
    extras = set(meta.get_all("Provides-Extra"))
    # `pip install -e ".[dev]"` must name an extra that exists, and both
    # extras install pytest, which the next README line runs.
    assert 'pip install -e ".[dev]"' in README
    assert {"dev", "test"} <= extras
    requires = meta.get_all("Requires-Dist")
    for extra in ("dev", "test"):
        assert any(r.startswith("pytest") and f'extra == "{extra}"' in r for r in requires)
    # "Requires numpy, pandas, scipy, scikit-learn." -- exactly the runtime deps.
    (line,) = re.findall(r"^Requires (.+)\.$", README, flags=re.MULTILINE)
    named = {n.strip() for n in line.split(",")}
    runtime = {re.split(r"[<>=!; ]", r)[0] for r in requires if "extra ==" not in r}
    assert named == runtime == {"numpy", "pandas", "scipy", "scikit-learn"}
    # The badge's floor is the declared floor.
    assert "python-3.10%2B" in README
    assert meta["Requires-Python"] == ">=3.10"


def test_every_name_the_readme_imports_or_calls_out_is_public():
    imported = set()
    for block in PY_BLOCKS:
        for group in re.findall(r"from confound_controls import (\([^)]*\)|[^\n]*)", block):
            names = group.strip("()").replace("\n", ",").split(",")
            imported |= {n.strip() for n in names if n.strip()}
    assert imported == {
        "run_battery",
        "format_battery",
        "bootstrap_auroc",
        "incremental_validity",
        "assert_ablation_changed_input",
        "ablation_control",
        "knockout_span",
        "sample_control_span",
        "grouped_delta_ci",
        "confirm_knockout",
    }
    # "`standardized_mean_differences`, `balance_report` and `propensity_logit`
    # are usable on their own."
    standalone = {"standardized_mean_differences", "balance_report", "propensity_logit"}
    assert "`standardized_mean_differences`, `balance_report` and\n`propensity_logit`" in README
    for name in imported | standalone:
        assert name in cc.__all__, name
        assert callable(getattr(cc, name)), name
    # Negative control: a name the package does not export is not in __all__.
    assert "match_on_everything" not in cc.__all__


# ---------------------------------------------------------------------------
# Every README python example, executed
# ---------------------------------------------------------------------------


def test_the_readme_has_exactly_the_four_examples_this_file_executes():
    # A fifth example would run nowhere; make adding one a red test here.
    assert len(PY_BLOCKS) == 4, [b.splitlines()[0] for b in PY_BLOCKS]


def test_the_readme_battery_example_runs_as_written():
    block = _block_with("run_battery(")
    df, prob_map = _frame(n_pos=150, n_neg=600)
    # The example's spec names a `log_expr` column; give the fixture one that
    # does not separate the classes, so the joint match can balance it.
    df["log_expr"] = np.random.default_rng(7).normal(5, 1, len(df))
    probs = [prob_map[i] for i in df["id"]]
    ns = {"df": df, "prob_map": prob_map, "probs": probs, "print": lambda *a: printed.extend(a)}
    printed: list = []
    _run_readme(block, ns)

    results, anchor = ns["results"], ns["anchor"]
    assert anchor == bootstrap_auroc(df["label"], probs).point
    assert list(results) == ["gc", "expression", "joint"]
    # The score tracks the label, not gc or log_expr: every control is robust.
    assert {r.verdict for r in results.values()} == {cc.ROBUST}
    assert all(r.n_positives == 150 and r.balance.balanced() for r in results.values())
    (out,) = printed
    assert out == format_battery(results, anchor)
    assert out.splitlines()[0] == f"confound battery (anchor AUROC={anchor:.4f})"
    assert out.splitlines()[-1] == "BATTERY PASS: True"
    # Negative control, the README's opening claim: the same example on a score
    # that IS gc collapses to chance when matched on gc, and the battery fails.
    gc_df, gc_probs = _frame(n_pos=150, n_neg=600, confound_drives=True)
    gc_df["log_expr"] = df["log_expr"].to_numpy()
    printed.clear()
    ns = {"df": gc_df, "prob_map": gc_probs, "probs": [gc_probs[i] for i in gc_df["id"]]}
    ns["print"] = lambda *a: printed.extend(a)
    _run_readme(block, ns)
    verdicts = {k: r.verdict for k, r in ns["results"].items()}
    assert verdicts == {"gc": cc.DRIVEN, "expression": cc.ROBUST, "joint": cc.DRIVEN}
    assert printed[0].splitlines()[-1] == "BATTERY PASS: False"


def test_the_readme_battery_example_runs_in_a_fresh_interpreter_from_the_installed_package():
    # Real execution at the package boundary: a child Python outside the
    # checkout, so the README's imports resolve against the installed package.
    block = _block_with("run_battery(")
    harness = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT / 'tests')!r})\n"
        "import numpy as np\n"
        "from test_battery import _frame\n"
        "df, prob_map = _frame(n_pos=150, n_neg=600)\n"
        "df['log_expr'] = np.random.default_rng(7).normal(5, 1, len(df))\n"
        "probs = [prob_map[i] for i in df['id']]\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", harness + block],
        capture_output=True,
        text=True,
        cwd=ROOT / "tests" / "data",
        env=_subprocess_env(),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert lines[0].startswith("confound battery (anchor AUROC=0.98")
    assert [ln.split()[0] for ln in lines[2:5]] == ["gc", "expression", "joint"]
    assert lines[-1] == "BATTERY PASS: True"


def test_the_readme_incremental_example_runs_and_lists_every_verdict():
    block = _block_with("incremental_validity(")
    rng = np.random.default_rng(3)
    n = 400
    y = rng.integers(0, 2, 2 * n)
    conf = rng.normal(0, 1, (2 * n, 2)) + 0.3 * y[:, None]
    feat = y + rng.normal(0, 0.6, 2 * n)  # carries signal the confounds do not
    ns = {
        "conf_train": conf[:n],
        "conf_test": conf[n:],
        "feat_train": feat[:n],
        "feat_test": feat[n:],
        "y_train": y[:n],
        "y_test": y[n:],
    }
    _run_readme(block, ns)
    assert ns["res"].verdict == cc.ADDS
    assert ns["res"].lo > 0
    documented = _documented_vocabulary(block, "res.verdict")
    assert documented == {"adds-signal", "harms", "no-added-signal", "underpowered"}
    assert documented == _module_constants(
        incremental, ["ADDS", "HARMS", "NO_EFFECT", "UNDERPOWERED"]
    )
    # Negative control: with the feature replaced by noise nothing is added.
    ns["feat_train"], ns["feat_test"] = rng.normal(0, 1, n), rng.normal(0, 1, n)
    _run_readme(block, ns)
    assert ns["res"].verdict == cc.NO_EFFECT


def test_the_readme_ablation_example_runs_and_lists_every_verdict():
    block = _block_with("ablation_control(")
    rng = np.random.default_rng(5)
    y = np.r_[np.ones(100, int), np.zeros(100, int)]
    real_inputs = [SEQ] * 200
    ablated_inputs = [knockout_span(SEQ, 8, 20, seed=1).require_changed().sequence] * 200
    ns = {
        "real_inputs": real_inputs,
        "ablated_inputs": ablated_inputs,
        "y": y,
        "p_real": y + rng.normal(0, 0.4, 200),
        "p_ablated": rng.normal(0, 1, 200),
    }
    _run_readme(block, ns)
    assert ns["res"].verdict == cc.STRUCTURE_DEPENDENT
    documented = _documented_vocabulary(block, "res.verdict")
    assert documented == {
        "structure-dependent",
        "structure-independent",
        "partial",
        "inconclusive",
    }
    assert documented == _module_constants(
        ablation, ["STRUCTURE_DEPENDENT", "STRUCTURE_INDEPENDENT", "PARTIAL", "INCONCLUSIVE"]
    )
    # "That first call is not optional politeness": a broken ablation that left
    # the input unchanged stops the example at its first line.
    ns["ablated_inputs"] = list(real_inputs)
    with pytest.raises(ValueError, match=r"^ablation: the ablated input is identical"):
        _run_readme(block, ns)


def test_the_readme_sequence_example_runs_and_lists_every_verdict():
    block = _block_with("confirm_knockout(")
    real, ko, groups = _clustered(effect=0.5)
    ctl = real - np.random.default_rng(1).normal(0, 0.01, len(real))
    ns = {
        # Twice the 29-mer: the README's control span must fit clear of [8:20].
        "seq": SEQ + SEQ,
        "start": 8,
        "end": 20,
        "motif_spans": [(8, 20)],
        "rng": np.random.RandomState(0),
        "real_scores": real,
        "ko_scores": ko,
        "ctl_scores": ctl,
        "family_ids": groups,
    }
    _run_readme(block, ns)
    assert ns["ko"].changed and ns["ko"].sequence[:8] == SEQ[:8]
    assert ns["ko"].sequence[20:] == (SEQ + SEQ)[20:]
    assert ns["ctl"].disjoint and (ns["ctl"].end <= 8 or ns["ctl"].start >= 20)
    assert confirm_knockout(ns["pooled"], ns["control"]) == cc.CONFIRMED
    documented = _documented_vocabulary(block, "confirm_knockout(")
    assert documented == {"confirmed", "not-confirmed"}
    assert documented == _module_constants(sequence, ["CONFIRMED", "NOT_CONFIRMED"])
    # Negative control: the control knockout drops the score as much as the
    # real one, so "any perturbation hurts" is not read as confirmation.
    assert confirm_knockout(ns["pooled"], ns["pooled"]) == cc.NOT_CONFIRMED


# ---------------------------------------------------------------------------
# The README's verdict table and quoted numbers
# ---------------------------------------------------------------------------


def _verdict_table() -> dict[str, str]:
    section = README.split("## Verdicts", 1)[1].split("\n## ", 1)[0]
    return dict(re.findall(r"^\| `([a-z-]+)` +\| (.+?) +\|$", section, flags=re.MULTILINE))


def test_the_verdict_table_is_the_verdict_vocabulary_and_each_row_is_reachable():
    table = _verdict_table()
    assert set(table) == _module_constants(
        metrics, ["ROBUST", "DRIVEN", "PARTIAL", "INCONCLUSIVE", "INVERTED"]
    )
    # One interval per row, classified as the row describes it.
    assert verdict(AurocCI(0.88, 0.84, 0.92), anchor=0.9) == "confound-robust"
    assert verdict(AurocCI(0.52, 0.45, 0.60), anchor=0.9) == "confound-driven"
    assert verdict(AurocCI(0.62, 0.55, 0.69), anchor=0.9) == "partial"
    assert verdict(AurocCI(0.40, 0.33, 0.47), anchor=0.9) == "inverted"
    wide = AurocCI(0.75, 0.30, 0.98)
    assert "opt in via `max_ci_width`" in table["inconclusive"]
    assert verdict(wide, anchor=0.9, max_ci_width=0.3) == "inconclusive"
    # ...and only when opted in, as the row says.
    assert verdict(wide, anchor=0.9) == "confound-driven"


def test_the_grouped_vs_row_level_widths_quoted_are_what_the_bundled_fixture_gives():
    (grouped_q, row_q) = re.findall(
        r"grouped (\d\.\d+) wide vs row-level (\d\.\d+)", _flat(README)
    )[0]
    real, ko, groups = _clustered()
    assert len(real) == 96  # "treats 96 correlated rows as 96 independent ones"
    assert "treats 96 correlated rows as 96 independent ones" in _flat(README)
    grouped = grouped_delta_ci(real, ko, groups, n=1000)
    rowwise = grouped_delta_ci(real, ko, np.arange(len(real)), n=1000, min_groups=1)
    assert f"{grouped.hi - grouped.lo:.3f}" == grouped_q == "0.189"
    assert f"{rowwise.hi - rowwise.lo:.3f}" == row_q == "0.071"


def test_the_quoted_inert_knockout_rate_on_the_real_29_mer_is_measured():
    flat = _flat(README)
    assert "measured on a real 29-mer, knocking out `[10:20]` leaves it unchanged for " in flat
    (k, of) = map(int, re.findall(r"\*\*(\d+) of the first (\d+) seeds\*\*", flat)[0])
    assert len(SEQ) == 29
    unchanged = [s for s in range(of) if not knockout_span(SEQ, 10, 20, seed=s).changed]
    assert len(unchanged) == k == 13
    # Each spent every attempt: a fallback, not a walk that rebuilt the input
    # and stopped, which `[8:20]` did for 2 of 8 seeds before that was retried.
    assert {knockout_span(SEQ, 10, 20, seed=s).attempts for s in unchanged} == {50}
    # Positive control: the other seeds did change the span, and only the span.
    changed = knockout_span(SEQ, 10, 20, seed=0)
    assert changed.changed and changed.sequence[:10] + changed.sequence[20:] == SEQ[:10] + SEQ[20:]


def test_the_acg_backstop_rate_in_the_shuffle_comment_is_measured():
    # sequence.py: '"ACG"*40 + "T" lands here for ~3 seeds in 10'.
    src = _flat(inspect.getsource(sequence).replace("#", " "))
    assert '"ACG"*40 + "T" lands here for ~3 seeds in 10' in src
    seq = "ACG" * 40 + "T"
    backstop = [s for s in range(100) if dinucleotide_shuffle(seq, s).attempts == 50]
    assert len(backstop) == 30
    assert all(dinucleotide_shuffle(seq, s) == cc.ShuffleResult(seq, False, 50) for s in backstop)
    # Positive control: a seed outside the list found an Eulerian path early.
    assert dinucleotide_shuffle(seq, 0).attempts < 50


def test_the_lalonde_pair_count_quoted_is_what_the_propensity_match_makes():
    flat = _flat(README)
    (n_pairs,) = map(int, re.findall(r"picks the same (\d+) pairs", flat))
    df = pd.read_csv(DATA / "lalonde.csv")
    pos, neg = df[df.treat == 1], df[df.treat == 0]
    res = match_negatives(
        pos[COVARIATES].to_numpy(),
        neg.id.tolist(),
        neg[COVARIATES].to_numpy(),
        method="propensity",
        caliper=0.2,
    )
    assert res.n_matched == n_pairs == 184
    # "0.2 is the usual width" -- of the logit's SD over every sample.
    pos_l, neg_l = propensity_logit(pos[COVARIATES], neg[COVARIATES])
    assert res.caliper == 0.2 * np.r_[pos_l, neg_l].std(ddof=1)


def test_the_0_3_2_failure_the_readme_describes_is_what_the_opt_out_still_reports():
    # "300 positives, 900 negatives, a score computed from nothing but GC,
    # matched on GC -- verdict `confound-robust`, AUROC 0.807, battery PASS."
    # The default now refuses it; max_smd=None reproduces the 0.3.2 scoring.
    assert "300 positives, 900 negatives" in _flat(README)
    assert "verdict `confound-robust`, AUROC 0.807, battery PASS" in _flat(README)
    df, prob, anchor = confounded_frame()
    assert (df.label == 1).sum() == 300 and (df.label == 0).sum() == 900
    with pytest.raises(ValueError, match=r"^gc: matching did not balance 'gc'"):
        evaluate_confound(df, prob, ["gc"], anchor, name="gc")
    res = evaluate_confound(df, prob, ["gc"], anchor, name="gc", max_smd=None)
    assert (f"{res.ci.point:.3f}", res.verdict) == ("0.807", "confound-robust")
    printed = format_battery({"gc": res}, anchor)
    # "`[IMBALANCED]` in `format_battery`" (CHANGELOG: "[IMBALANCED: max |SMD| = ...]").
    assert "  [IMBALANCED: max |SMD| = 0.987]" in printed
    assert printed.endswith("BATTERY PASS: True")


def test_a_vacuous_match_scores_exactly_the_unmatched_comparison():
    # "The matched comparison is then identical to the unmatched one".
    assert "The\nmatched comparison is then identical to the unmatched one" in README
    df, probs = _frame(n_pos=150, n_neg=150, confound_drives=True)
    unmatched = bootstrap_auroc(df["label"], [probs[i] for i in df["id"]])
    res = evaluate_confound(
        df,
        probs,
        ["gc"],
        unmatched.point,
        name="gc",
        require_selective_match=False,
        max_smd=None,
    )
    assert res.ci == unmatched
    assert (res.match_selective, res.n_positives, res.n_matched_negatives) == (False, 150, 150)
    # Positive control: a pool four times the positives is selective and
    # scores something else.
    df4, probs4 = _frame(n_pos=150, n_neg=600, confound_drives=True)
    res4 = evaluate_confound(df4, probs4, ["gc"], 0.9, name="gc", max_smd=None)
    assert res4.match_selective is True
    assert res4.ci != bootstrap_auroc(df4["label"], [probs4[i] for i in df4["id"]])


def test_the_conventional_lines_the_readme_names_are_the_defaults():
    params = inspect.signature(evaluate_confound).parameters
    assert "`max_smd=0.1` is the conventional line" in README
    assert params["max_smd"].default == 0.1
    assert params["require_selective_match"].default is True
    assert params["method"].default == "nearest"
    assert inspect.signature(cc.BalanceReport.balanced).parameters["threshold"].default == 0.1
    # "tried 50 times" -- both silent-fallback loops default to 50 attempts.
    assert "tried 50 times to avoid the real motif spans" in _flat(README)
    assert inspect.signature(sample_control_span).parameters["attempts"].default == 50
    assert inspect.signature(dinucleotide_shuffle).parameters["attempts"].default == 50
    # Docstring: "Of seeds ... `min_groups` guards"; README: "a `min_groups` floor".
    assert inspect.signature(grouped_delta_ci).parameters["min_groups"].default == 5


def test_the_shuffle_is_deterministic_across_hash_seeds_that_do_reorder_a_set():
    """README: "the suite runs four subprocesses and compares".

    tests/test_sequence.py leaves PYTHONHASHSEED to the environment; where CI
    exports a fixed value, its four runs share one hash seed and cannot fail.
    Here each child gets a different, explicit hash seed, and the control below
    shows those seeds do reorder `set(graph)` -- the bug's mechanism -- so the
    agreement is evidence, not an accident of one hash seed.

    The seeds are found on the running interpreter, not hardcoded: str hashing,
    and so set order under a given PYTHONHASHSEED, differs between Python
    versions (seeds 0, 2, 3, 5 give four orders on 3.13 and three on 3.10).
    """
    set_order = (
        "from collections import defaultdict\n"
        f"s = {SEQ!r}\n"
        "g = defaultdict(list)\n"
        "for i in range(len(s) - 1): g[s[i]].append(s[i + 1])\n"
        "print(''.join(set(g)))\n"
    )
    shuffle = (
        "from confound_controls import dinucleotide_shuffle\n"
        f"print(dinucleotide_shuffle({SEQ!r}, 7).sequence)\n"
    )

    def run(prog, h):
        return subprocess.run(
            [sys.executable, "-c", prog],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT / "tests" / "data",
            env=_subprocess_env(PYTHONHASHSEED=h),
        ).stdout.strip()

    seeds, orders = [], set()
    for h in map(str, range(32)):
        order = run(set_order, h)
        if order not in orders:
            seeds.append(h)
            orders.add(order)
        if len(seeds) == 4:
            break
    # The control: at least two hash seeds really do reorder the vertex set,
    # or this test could not have caught the set(graph) bug at all.
    assert len(orders) >= 2, orders
    outputs = {run(shuffle, h) for h in seeds}
    assert outputs == {dinucleotide_shuffle(SEQ, 7).sequence}


def test_ablation_check_handles_sequences_where_allclose_raises():
    # README: "a first-class function that also handles non-float inputs like
    # sequences, where `np.allclose` raises".
    real = np.array(["ACGTACGT", "GGCCAATT"])
    with pytest.raises(TypeError):
        np.allclose(real, real.copy())
    with pytest.raises(ValueError, match=r"^seq: the ablated input is identical"):
        assert_ablation_changed_input(list(real), list(real), name="seq")
    # Positive control: one changed sequence is a change.
    assert assert_ablation_changed_input(list(real), ["ACGTACGT", "GCGCATAT"]) is None


def test_readme_source_differences_each_hold():
    # "`battery_passes` counts every result."
    robust = _hand("a", cc.ROBUST)
    assert battery_passes({"a": robust, "b": robust}) is True
    assert battery_passes({"a": robust, "extra": _hand("extra", cc.PARTIAL)}) is False
    # "`recovery()` ... An anchor at or below chance ... is now refused."
    assert recovery(0.7, 0.9) == pytest.approx(0.5, abs=1e-15)
    with pytest.raises(ValueError, match=r"^anchor must be above chance"):
        recovery(0.7, 0.5)
    # "The bootstrap silently skipped single-class resamples ... It now raises".
    # Seed 2's one resample misses the lone positive.
    y = np.r_[1, np.zeros(39, int)]
    with pytest.raises(ValueError, match=r"^only 0 of 1 bootstrap resamples contained both"):
        bootstrap_auroc(y, np.linspace(0, 1, 40), n=1, seed=2)
    assert bootstrap_auroc(y, np.linspace(0, 1, 40), n=1, seed=0).point == 0.0
    assert bootstrap_auroc(
        np.r_[np.ones(20, int), np.zeros(20, int)], np.r_[np.ones(20), np.zeros(20)]
    ) == AurocCI(1.0, 1.0, 1.0)
    # "`MatchResult.complete` now answers this, and it is enforced by default."
    df, probs = _frame(n_pos=150, n_neg=100)
    with pytest.raises(ValueError, match=r"^matched only 100 of 150 positives"):
        evaluate_confound(df, probs, ["gc"], 0.9)


def _hand(name, verdict_):
    return ConfoundResult(name, AurocCI(0.8, 0.7, 0.9), 1.0, verdict_, 10, 10, True, True)


# ---------------------------------------------------------------------------
# Docstrings
# ---------------------------------------------------------------------------


def test_require_complete_match_defaults_as_the_docstring_says():
    # "`require_complete_match` defaults to True without a caliper and False with one."
    df, prob, anchor = confounded_frame()
    res = evaluate_confound(df, prob, ["gc"], anchor, name="gc", caliper=0.1)
    assert (res.match_complete, len(res.unmatched_positions), res.n_positives) == (False, 152, 148)
    assert "[INCOMPLETE MATCH: 152 positives left out]" in README
    with pytest.raises(ValueError, match=r"^matched only 148 of 300 positives"):
        evaluate_confound(
            df, prob, ["gc"], anchor, name="gc", caliper=0.1, require_complete_match=True
        )


def test_propensity_matches_in_order_of_decreasing_propensity_and_nearest_in_index_order():
    # match_negatives: "Positives are then taken in order of decreasing
    # propensity: the hardest to match choose first". Both positives want the
    # negative at 2.6; whichever chooses first gets it.
    pos = np.array([[2.0], [3.0]])
    neg = np.array([[2.6], [-1.0], [-2.0], [0.0], [1.0]])
    ids = ["a", "b", "c", "d", "e"]
    prop = match_negatives(pos, ids, neg, method="propensity")
    assert (prop.matched_positions, prop.matched_ids) == ([0, 1], ["e", "a"])
    # Positive control: "nearest" goes in the positives' own order.
    near = match_negatives(pos, ids, neg)
    assert (near.matched_positions, near.matched_ids) == ([0, 1], ["a", "e"])


def test_match_result_selective_and_complete_mean_what_their_docstrings_say():
    pos = np.array([[0.0], [1.0]])
    whole = match_negatives(pos, ["x", "y"], np.array([[0.1], [0.9]]))
    assert (whole.complete, whole.selective) == (True, False)
    with pytest.raises(ValueError, match=r"^matching consumed the entire negative pool \(2 "):
        whole.require_selective()
    chose = match_negatives(pos, ["x", "y", "z"], np.array([[0.1], [0.9], [9.0]]))
    assert (chose.complete, chose.selective, chose.matched_ids) == (True, True, ["x", "y"])
    assert chose.require_selective() is chose and chose.require_complete() is chose


def test_balance_docstrings_constant_columns_binary_ratios_and_denominators():
    # standardized_mean_differences: "A confound with no spread gives 0.0 when
    # the means agree and inf when they do not".
    assert standardized_mean_differences([[1.0], [1.0]], [[1.0], [1.0]]) == [0.0]
    assert standardized_mean_differences([[1.0], [1.0]], [[2.0], [2.0]]) == [-np.inf]
    # "pooled" -- sqrt((var_pos + var_neg) / 2); "positives" -- the positives' SD.
    pos, neg = [[1.0], [2.0], [3.0], [4.0]], [[2.0], [4.0], [6.0], [8.0]]
    (pooled,) = standardized_mean_differences(pos, neg)
    (positives,) = standardized_mean_differences(pos, neg, denominator="positives")
    assert pooled == pytest.approx(-2.5 / np.sqrt((5 / 3 + 20 / 3) / 2), abs=1e-14)
    assert positives == pytest.approx(-2.5 / np.sqrt(5 / 3), abs=1e-14)
    # balance_report: "The variance ratio ... is nan for a 0/1 column".
    b = [[0.0], [1.0], [1.0], [1.0]]
    n = [[0.0], [0.0], [1.0], [0.0]]
    assert np.isnan(balance_report(b, n, b, n).variance_ratio_after[0])
    # Positive control: a continuous column gets var(pos) / var(neg).
    assert balance_report(pos, neg, pos, neg).variance_ratio_after == [0.25]


def test_shuffle_docstrings_counts_and_flanks_are_preserved():
    # dinucleotide_shuffle: "preserving exact dinucleotide counts";
    # knockout_span: "flanks stay byte-identical".
    changed = 0
    for s in range(20):
        out = dinucleotide_shuffle(SEQ, s)
        assert dinucleotide_counts(out.sequence) == dinucleotide_counts(SEQ)
        assert (out.sequence[0], out.sequence[-1]) == (SEQ[0], SEQ[-1])
        assert out.changed == (out.sequence != SEQ)
        changed += out.changed
        ko = knockout_span(SEQ, 5, 17, seed=s)
        assert (ko.sequence[:5], ko.sequence[17:]) == (SEQ[:5], SEQ[17:])
    assert changed >= 15  # positive control: the shuffle does change things


@pytest.mark.parametrize(
    "rng",
    [np.random.default_rng(0), np.random.RandomState(0), random.Random(0)],
    ids=["Generator", "RandomState", "random.Random"],
)
def test_control_span_upper_bound_is_inclusive_for_every_documented_rng(rng):
    # _draw_start: "Draw an integer in [lo, hi] INCLUSIVE, whichever PRNG
    # flavour was passed." With (0, 5) taken, 5 is the one legal start.
    assert sample_control_span(10, 5, [(0, 5)], rng) == cc.ControlSpan(5, 5, True)
    # Negative control: nothing fits, and the fallback says so.
    assert sample_control_span(10, 5, [(0, 10)], rng).disjoint is False


def test_paired_delta_underpowered_is_opt_in_as_documented():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(30, int), np.zeros(30, int)]
    base = y + rng.normal(0, 1.5, 60)
    aug = base + rng.normal(0, 0.5, 60)
    off = paired_delta_auroc(y, base, aug)
    assert off.verdict == cc.NO_EFFECT and not off.excludes_zero
    on = paired_delta_auroc(y, base, aug, max_ci_width=0.01)
    assert on.verdict == cc.UNDERPOWERED
    assert (on.lo, on.hi) == (off.lo, off.hi)


# ---------------------------------------------------------------------------
# Messages and behaviours the CHANGELOG quotes
# ---------------------------------------------------------------------------

_CHANGELOG_CASES = [
    (
        "start must be an integer, got float 2.0; positions and counts are not rounded or truncated",
        TypeError,
        lambda: knockout_span(SEQ, 2.0, 5, seed=0),
        lambda: knockout_span(SEQ, 2, 5, seed=0),
    ),
    (
        "n must be at least 1 resample, got 0",
        ValueError,
        lambda: grouped_delta_ci(_REAL, _KO, _FAMILY, n=0),
        lambda: grouped_delta_ci(_REAL, _KO, _FAMILY, n=1),
    ),
    (
        "neg_vecs has NaN or infinite values; a missing or infinite confound cannot be matched on",
        ValueError,
        lambda: match_negatives(
            [[0.0], [1.0]], [0, 1, 2], [[0.5], [np.nan], [2.0]], method="propensity"
        ),
        lambda: match_negatives(
            [[0.0], [1.0]], [0, 1, 2], [[0.5], [1.5], [-0.5]], method="propensity"
        ),
    ),
    (
        "pos_vecs and neg_vecs have no confound columns; there is nothing to match on",
        ValueError,
        lambda: match_negatives(np.zeros((2, 0)), [0, 1, 2], np.zeros((3, 0))),
        lambda: match_negatives(np.zeros((2, 1)), [0, 1, 2], np.zeros((3, 1))),
    ),
    (
        # The CHANGELOG's own example: an anchor given as a percentage.
        "anchor must be an AUROC, a finite number in [0, 1]; got 62.9.",
        ValueError,
        lambda: verdict(AurocCI(0.9, 0.85, 0.95), anchor=62.9),
        lambda: verdict(AurocCI(0.9, 0.85, 0.95), anchor=0.9),
    ),
    (
        "AurocCI needs finite values with lo <= hi; got ",
        ValueError,
        lambda: AurocCI(0.5, 0.60, 0.45),
        lambda: AurocCI(0.5, 0.45, 0.60),
    ),
    (
        "real has NaN or infinite values; ",
        ValueError,
        lambda: grouped_delta_ci([np.inf] + _REAL[1:], _KO, _FAMILY),
        lambda: grouped_delta_ci(_REAL, _KO, _FAMILY, n=10),
    ),
]


@pytest.mark.parametrize(
    "quoted, exc, bad, good", _CHANGELOG_CASES, ids=[c[0][:32] for c in _CHANGELOG_CASES]
)
def test_every_message_the_changelog_quotes_is_the_one_raised(quoted, exc, bad, good):
    assert quoted in _flat(CHANGELOG), quoted
    with pytest.raises(exc) as info:
        bad()
    assert str(info.value).startswith(quoted), str(info.value)
    good()  # positive control: the valid call goes through


def test_changelog_named_column_refusal_and_generator_columns():
    df, probs = _frame()
    # "an empty one raises `ValueError` ("`<name>`: no columns to match on;
    # there is nothing to control for")"
    quoted = '("`<name>`: no columns to match on; there is nothing to control for")'
    assert quoted in _flat(CHANGELOG)
    with pytest.raises(ValueError) as info:
        evaluate_confound(df, probs, [], 0.9, name="gc")
    assert str(info.value) == "gc: no columns to match on; there is nothing to control for"
    # "a generator of column names now evaluates exactly like the same names in a list"
    listed = evaluate_confound(df, probs, ["gc"], 0.9, name="gc")
    assert evaluate_confound(df, probs, (c for c in ["gc"]), 0.9, name="gc") == listed


def test_changelog_rng_type_error_names_the_three_supported_kinds():
    with pytest.raises(TypeError) as info:
        sample_control_span(10, 2, [], rng=object())
    msg = str(info.value)
    for kind in ("numpy.random.Generator", "numpy.random.RandomState", "random.Random"):
        assert kind in msg and f"`{kind}`" in CHANGELOG
    assert sample_control_span(10, 2, [], rng=random.Random(0)).disjoint


@pytest.mark.parametrize(
    "cell", [np.complex128, lambda v: complex(v, 0.0)], ids=["numpy-complex", "python-complex"]
)
def test_changelog_complex_cells_in_an_object_column_are_refused_by_name(cell):
    # "an object array holding numpy complex scalars ... was cast to its real
    # part with only a `ComplexWarning`, and one holding Python `complex` leaked
    # the cast's bare `TypeError`. They now look at each cell ... and raise
    # `ValueError: pos_vecs is complex; casting it to float would drop the
    # imaginary part`." The Python-complex case was a strict xfail in this file
    # until #45 fixed it.
    quoted = "pos_vecs is complex; casting it to float would drop the imaginary part"
    assert f"`ValueError: {quoted}`" in _flat(CHANGELOG)
    df, probs = _frame()
    complex_df = df.assign(gc=pd.Series([cell(v) for v in df["gc"]], dtype=object))
    with warnings.catch_warnings():
        warnings.simplefilter("error", _COMPLEX_WARNING)  # no silent real-part cast
        with pytest.raises(ValueError) as info:
            evaluate_confound(complex_df, probs, ["gc"], 0.9, name="gc")
    assert str(info.value) == quoted
    # Positive control: the same values as real floats in an object column work.
    real_df = df.assign(gc=pd.Series([float(v) for v in df["gc"]], dtype=object))
    assert evaluate_confound(real_df, probs, ["gc"], 0.9, name="gc").verdict == cc.ROBUST


def test_changelog_grouped_delta_refuses_a_purely_imaginary_effect():
    # "A knockout effect of `0.5j` on every row came back as
    # `mean = lo = hi = 0.0`, i.e. no effect. It now raises"
    assert "A knockout effect of `0.5j` on every row" in _flat(CHANGELOG)
    real = np.asarray(_REAL, dtype=float)
    with pytest.raises(ValueError, match=r"^real is complex; casting it to float"):
        grouped_delta_ci(real + 0.5j, real, _FAMILY)
    assert grouped_delta_ci(real + 0.5, real, _FAMILY) == GroupedDelta(0.5, 0.5, 0.5, 12)


# ---------------------------------------------------------------------------
# Docs-vs-code bugs: strict xfails while open, regression tests once fixed
# ---------------------------------------------------------------------------


class DocsDrift(AssertionError):
    """The one failure each test below raises on drift, and each xfail
    expects. A broken positive control raises a plain AssertionError, which
    `raises=DocsDrift` does not accept, so it fails the run instead of passing
    as the expected failure."""


def test_an_interval_entirely_below_chance_is_never_called_robust():
    # README's table: confound-robust needs "the interval clears chance";
    # inverted is "the interval clears chance from BELOW". CHANGELOG: a point
    # outside its interval is still accepted, "which a percentile bootstrap can
    # produce". Until #51, verdict() tested recovery(ci.point) and
    # excludes_chance (either side) before it looked at which side; this was a
    # strict xfail here until then.
    table = _verdict_table()
    assert "clears chance from BELOW" in table["inverted"]
    assert "a point estimate outside its interval" in _flat(CHANGELOG)
    # Positive controls: the point inside the interval is classified as documented.
    assert verdict(AurocCI(0.45, 0.40, 0.49), anchor=0.52) == cc.INVERTED
    assert verdict(AurocCI(0.52, 0.515, 0.53), anchor=0.52) == cc.ROBUST
    below = AurocCI(point=0.52, lo=0.40, hi=0.49)
    assert below.hi < 0.5 and below.excludes_chance
    got = verdict(below, anchor=0.52)
    if got != cc.INVERTED:
        raise DocsDrift(f"interval {below} entirely below chance read as {got!r}")


@pytest.mark.xfail(
    strict=True,
    raises=DocsDrift,
    reason="README verdict table offers inconclusive 'opt in via max_ci_width', but "
    "run_battery/evaluate_confound take no max_ci_width, so the battery can never return it",
)
def test_the_battery_can_opt_in_to_inconclusive_as_the_verdict_table_says():
    # battery.py:49-67 has no max_ci_width parameter and battery.py:178 calls
    # verdict(ci, anchor, recovery_threshold) without one; ablation_control and
    # incremental_validity both forward theirs.
    assert "opt in via `max_ci_width`" in _verdict_table()["inconclusive"]
    df, probs = _frame()
    anchor = bootstrap_auroc(df["label"], [probs[i] for i in df["id"]]).point
    # Positive control: without the opt-in the battery runs, and verdict()
    # itself turns this very interval inconclusive when asked.
    plain = run_battery(df, probs, {"gc": ["gc"]}, anchor)["gc"]
    assert plain.verdict == cc.ROBUST
    assert verdict(plain.ci, anchor, max_ci_width=0.001) == cc.INCONCLUSIVE
    try:
        opted = run_battery(df, probs, {"gc": ["gc"]}, anchor, max_ci_width=0.001)
    except TypeError as e:
        raise DocsDrift(f"run_battery cannot opt in to inconclusive: {e}") from e
    assert opted["gc"].verdict == cc.INCONCLUSIVE

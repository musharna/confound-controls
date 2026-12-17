"""Contract audit: what every public entry point documents versus what it does.

Three kinds of test live here.

- The public surface, pinned exactly: the names exported, each function's
  parameters (name, kind, default), each result type's fields, the Python
  types a real call puts in them, and the verdict vocabularies the README
  prints. A renamed keyword, a default that moves, a result field that starts
  carrying a numpy scalar, or a README that names a verdict or keyword the code
  does not have fails here.
- The README's own calls, parsed out of the README and bound against the real
  signatures, so a call the README shows cannot drift from the code.
- Strict xfails, one per defect found by this audit. Each reproduces the bug as
  a caller meets it and asserts the documented behaviour. Its positive control
  runs first and must pass, and the mark has `raises=AssertionError`, so an
  xfail can only be satisfied by the bug's own assertion failing -- not by a
  broken fixture or a crash elsewhere. When a bug is fixed the test XPASSes,
  strict turns that red, and the mark comes off.

The refusal-versus-leak classifier below is the one tests/test_properties.py
uses (a ValueError or TypeError raised by a `raise` line in this package is a
refusal; anything else is a leak), copied because that module is skipped where
Hypothesis is not installed.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.metadata
import inspect
import json
import linecache
import random
import re
import subprocess
import sys
import typing
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc
from confound_controls import ablation as _ablation

_ROOT = Path(__file__).resolve().parent.parent
_PACKAGE = Path(cc.__file__).resolve().parent
README = (_ROOT / "README.md").read_text(encoding="utf-8")

_REQ = inspect.Parameter.empty
_PK = inspect.Parameter.POSITIONAL_OR_KEYWORD
_KW = inspect.Parameter.KEYWORD_ONLY
_VARKW = inspect.Parameter.VAR_KEYWORD


# --- helpers ------------------------------------------------------------------


def _is_package_refusal(exc: BaseException) -> bool:
    """A ValueError or TypeError raised by a `raise` line inside this package."""
    if not isinstance(exc, (ValueError, TypeError)):
        return False
    tb = exc.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    path = Path(tb.tb_frame.f_code.co_filename).resolve()
    line = linecache.getline(str(path), tb.tb_lineno).strip()
    return path.parent == _PACKAGE and line.startswith("raise")


def _outcome(fn, *args, **kwargs):
    """("ok", result), ("refused", exc) or ("leaked", exc) -- never swallowed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return "ok", fn(*args, **kwargs)
        # Every error type a leak has taken in this package's history; anything
        # else propagates and fails the test outright, which is also correct.
        except (ValueError, TypeError, LookupError, AttributeError, ArithmeticError) as exc:
            return ("refused" if _is_package_refusal(exc) else "leaked"), exc


def test_the_outcome_classifier_tells_a_refusal_from_a_leak():
    # Positive control: the package's own refusal is a refusal.
    kind, exc = _outcome(cc.recovery, 0.6, 0.4)
    assert kind == "refused"
    assert str(exc).startswith("anchor must be above chance to divide by its signal; got 0.4.")
    # Negative controls: numpy's ValueError and a KeyError are leaks, not refusals.
    kind, exc = _outcome(np.max, np.array([]))
    assert (kind, type(exc)) == ("leaked", ValueError)
    kind, exc = _outcome({}.__getitem__, "x")
    assert (kind, type(exc)) == ("leaked", KeyError)
    assert _outcome(cc.recovery, 0.75, 1.0) == ("ok", 0.5)


def _small_frame():
    """20 positives, 60 negatives, one overlapping confound and a real signal."""
    rng = np.random.RandomState(7)
    n_pos, n_neg = 20, 60
    label = np.r_[np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)]
    gc = rng.uniform(0.3, 0.7, n_pos + n_neg)
    df = pd.DataFrame({"id": [f"g{i}" for i in range(n_pos + n_neg)], "label": label, "gc": gc})
    score = 0.35 * label + rng.uniform(0.0, 0.65, n_pos + n_neg)
    return df, dict(zip(df["id"], score))


# --- the exported surface -----------------------------------------------------

_EXPORTED = [
    "ABLATION_INCONCLUSIVE",
    "ADDS",
    "CONFIRMED",
    "DRIVEN",
    "HARMS",
    "INCONCLUSIVE",
    "INVERTED",
    "NOT_CONFIRMED",
    "NO_EFFECT",
    "PARTIAL",
    "ROBUST",
    "STRUCTURE_DEPENDENT",
    "STRUCTURE_INDEPENDENT",
    "UNDERPOWERED",
    "AblationResult",
    "AurocCI",
    "BalanceReport",
    "ConfoundResult",
    "ControlSpan",
    "DeltaResult",
    "GroupedDelta",
    "MatchResult",
    "ShuffleResult",
    "ablation_control",
    "assert_ablation_changed_input",
    "balance_report",
    "battery_passes",
    "bootstrap_auroc",
    "confirm_knockout",
    "dinucleotide_counts",
    "dinucleotide_shuffle",
    "evaluate_confound",
    "format_battery",
    "grouped_delta_ci",
    "incremental_validity",
    "knockout_span",
    "match_negatives",
    "paired_delta_auroc",
    "propensity_logit",
    "recovery",
    "run_battery",
    "sample_control_span",
    "standardized_mean_differences",
    "verdict",
]


def test_all_is_exactly_the_documented_surface_and_every_name_resolves():
    assert cc.__all__ == _EXPORTED
    # Positive control: every exported name is a real attribute of the package.
    missing = [n for n in cc.__all__ if not hasattr(cc, n)]
    assert missing == []
    # Negative control: internals stay internal.
    for internal in ("as_index", "METHODS", "_spread", "_draw_start", "_fit_predict"):
        assert internal not in cc.__all__


def test_a_star_import_in_a_fresh_interpreter_binds_exactly_all(tmp_path):
    # Real execution: a separate interpreter importing the installed package.
    code = (
        "import json; ns = {}; exec('from confound_controls import *', ns); "
        "print(json.dumps(sorted(k for k in ns if k != '__builtins__')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert json.loads(out.stdout) == sorted(_EXPORTED)
    # Negative control: a submodule attribute of the package is not star-exported.
    assert hasattr(cc, "matching") and "matching" not in json.loads(out.stdout)


def test_the_version_agrees_across_package_metadata_citation_and_changelog():
    installed = importlib.metadata.version("confound-controls")  # real dist metadata
    pyproject = re.search(
        r'^version = "([^"]+)"$', (_ROOT / "pyproject.toml").read_text(), flags=re.MULTILINE
    ).group(1)
    citation = re.search(
        r"^version:\s*(\S+)$", (_ROOT / "CITATION.cff").read_text(), flags=re.MULTILINE
    ).group(1)
    headings = re.findall(r"^## \[([^\]]+)\]", (_ROOT / "CHANGELOG.md").read_text(), re.MULTILINE)
    # Negative control: the first heading is the unreleased section, not a version,
    # so the comparison below is against the latest RELEASED heading.
    assert headings[0] == "Unreleased"
    released = next(h for h in headings if re.fullmatch(r"\d+\.\d+\.\d+", h))
    assert {cc.__version__, installed, pyproject, citation, released} == {cc.__version__}


# --- signatures ---------------------------------------------------------------

_SIGNATURES = {
    "ablation_control": [
        ("y", _PK, _REQ),
        ("p_real", _PK, _REQ),
        ("p_ablated", _PK, _REQ),
        ("n", _KW, 2000),
        ("seed", _KW, 42),
        ("max_ci_width", _KW, None),
    ],
    "assert_ablation_changed_input": [
        ("real", _PK, _REQ),
        ("ablated", _PK, _REQ),
        ("name", _KW, "ablation"),
    ],
    "balance_report": [
        ("pos", _PK, _REQ),
        ("neg", _PK, _REQ),
        ("matched_pos", _PK, _REQ),
        ("matched_neg", _PK, _REQ),
        ("columns", _KW, None),
        ("denominator", _KW, "pooled"),
    ],
    "battery_passes": [("results", _PK, _REQ)],
    "bootstrap_auroc": [("y", _PK, _REQ), ("p", _PK, _REQ), ("n", _PK, 2000), ("seed", _PK, 42)],
    "confirm_knockout": [("pooled", _PK, _REQ), ("control", _PK, _REQ)],
    "dinucleotide_counts": [("seq", _PK, _REQ)],
    "dinucleotide_shuffle": [("seq", _PK, _REQ), ("seed", _PK, _REQ), ("attempts", _PK, 50)],
    "evaluate_confound": [
        ("df", _PK, _REQ),
        ("prob_map", _PK, _REQ),
        ("columns", _PK, _REQ),
        ("anchor", _PK, _REQ),
        ("name", _KW, "confound"),
        ("id_column", _KW, "id"),
        ("label_column", _KW, "label"),
        ("recovery_threshold", _KW, 0.70),
        ("method", _KW, "nearest"),
        ("caliper", _KW, None),
        ("max_smd", _KW, 0.1),
        ("smd_denominator", _KW, "pooled"),
        ("require_complete_match", _KW, None),
        ("require_selective_match", _KW, True),
        ("bootstrap_n", _KW, 2000),
        ("seed", _KW, 42),
    ],
    "format_battery": [("results", _PK, _REQ), ("anchor", _PK, _REQ)],
    "grouped_delta_ci": [
        ("real", _PK, _REQ),
        ("ko", _PK, _REQ),
        ("groups", _PK, _REQ),
        ("n", _PK, 2000),
        ("seed", _PK, 42),
        ("min_groups", _PK, 5),
    ],
    "incremental_validity": [
        ("X_train_confounds", _PK, _REQ),
        ("X_test_confounds", _PK, _REQ),
        ("feature_train", _PK, _REQ),
        ("feature_test", _PK, _REQ),
        ("y_train", _PK, _REQ),
        ("y_test", _PK, _REQ),
        ("seed", _KW, 42),
        ("n", _KW, 2000),
        ("max_ci_width", _KW, None),
    ],
    "knockout_span": [
        ("seq", _PK, _REQ),
        ("start", _PK, _REQ),
        ("end", _PK, _REQ),
        ("seed", _PK, _REQ),
    ],
    "match_negatives": [
        ("pos_vecs", _PK, _REQ),
        ("neg_ids", _PK, _REQ),
        ("neg_vecs", _PK, _REQ),
        ("method", _KW, "nearest"),
        ("caliper", _KW, None),
    ],
    "paired_delta_auroc": [
        ("y", _PK, _REQ),
        ("p_base", _PK, _REQ),
        ("p_augmented", _PK, _REQ),
        ("n", _PK, 2000),
        ("seed", _PK, 42),
        ("max_ci_width", _PK, None),
    ],
    "propensity_logit": [("pos_vecs", _PK, _REQ), ("neg_vecs", _PK, _REQ)],
    "recovery": [("auroc", _PK, _REQ), ("anchor", _PK, _REQ)],
    "run_battery": [
        ("df", _PK, _REQ),
        ("prob_map", _PK, _REQ),
        ("spec", _PK, _REQ),
        ("anchor", _PK, _REQ),
        ("kwargs", _VARKW, _REQ),
    ],
    "sample_control_span": [
        ("length", _PK, _REQ),
        ("total", _PK, _REQ),
        ("spans", _PK, _REQ),
        ("rng", _PK, _REQ),
        ("attempts", _PK, 50),
    ],
    "standardized_mean_differences": [
        ("pos", _PK, _REQ),
        ("neg", _PK, _REQ),
        ("denominator", _KW, "pooled"),
        ("reference", _KW, None),
    ],
    "verdict": [
        ("ci", _PK, _REQ),
        ("anchor", _PK, _REQ),
        ("recovery_threshold", _PK, 0.70),
        ("max_ci_width", _PK, None),
    ],
}


def test_every_public_function_has_exactly_its_pinned_signature():
    functions = sorted(n for n in cc.__all__ if inspect.isfunction(getattr(cc, n)))
    # Positive control: the table covers every exported function and nothing else,
    # so a new or removed entry point cannot slip past it.
    assert functions == sorted(_SIGNATURES)
    actual = {
        n: [
            (p.name, p.kind, p.default)
            for p in inspect.signature(getattr(cc, n)).parameters.values()
        ]
        for n in functions
    }
    assert actual == _SIGNATURES
    # Negative control: the comparison sees a default that moved.
    moved = dict(
        _SIGNATURES,
        bootstrap_auroc=[("y", _PK, _REQ), ("p", _PK, _REQ), ("n", _PK, 1000), ("seed", _PK, 42)],
    )
    assert actual != moved


def _keyword_calls():
    """A cheap valid call for every function with keyword-only parameters."""
    df, probs = _small_frame()
    y = np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int)]
    p_real = np.linspace(0.0, 1.0, 20)
    p_other = p_real[::-1].copy()
    pos, neg = np.array([[0.0], [1.0]]), np.array([[0.0], [2.0], [1.1]])
    rng = np.random.RandomState(0)
    return {
        "ablation_control": ((y, p_real, p_other), {"n": 20, "seed": 1}, cc.AblationResult),
        "assert_ablation_changed_input": (([1, 2], [2, 1]), {"name": "x"}, type(None)),
        "balance_report": ((pos, neg, pos, neg[:2]), {"columns": ["a"]}, cc.BalanceReport),
        "evaluate_confound": (
            (df, probs, ["gc"], 0.8),
            {"name": "gc", "bootstrap_n": 50, "caliper": 0.5},
            cc.ConfoundResult,
        ),
        "incremental_validity": (
            (rng.normal(size=(20, 1)), rng.normal(size=(20, 1)), p_real, p_other, y, y),
            {"seed": 1, "n": 20},
            cc.DeltaResult,
        ),
        "match_negatives": ((pos, ["a", "b", "c"], neg), {"method": "nearest"}, cc.MatchResult),
        "standardized_mean_differences": ((pos, neg), {"denominator": "positives"}, list),
    }


@pytest.mark.parametrize("name", sorted(_keyword_calls()))
def test_keyword_only_parameters_refuse_a_positional_value(name):
    args, kwargs, result_type = _keyword_calls()[name]
    fn = getattr(cc, name)
    # Positive control: the documented keyword call runs and returns its type.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert type(fn(*args, **kwargs)) is result_type
    # The same first keyword's value, passed positionally, is refused by Python.
    first_kw = next(k for k, kind, _ in _SIGNATURES[name] if kind is _KW)
    extra = kwargs.get(first_kw, None)
    n = len(args)
    with pytest.raises(
        TypeError, match=rf"^{name}\(\) takes {n} positional arguments but {n + 1} were given$"
    ):
        fn(*args, extra)


def test_run_battery_takes_four_positionals_and_forwards_keywords_by_name():
    df, probs = _small_frame()
    # Positive control: a keyword reaches evaluate_confound.
    out = cc.run_battery(df, probs, {"gc": ["gc"]}, 0.8, bootstrap_n=50, caliper=0.5)
    assert list(out) == ["gc"] and out["gc"].name == "gc"
    with pytest.raises(
        TypeError, match=r"^run_battery\(\) takes 4 positional arguments but 5 were given$"
    ):
        cc.run_battery(df, probs, {"gc": ["gc"]}, 0.8, "gc")
    # Python 3.12+ appends a "Did you mean" hint, so the match stops at the name.
    with pytest.raises(TypeError, match=r"got an unexpected keyword argument 'bootstrapn'"):
        cc.run_battery(df, probs, {"gc": ["gc"]}, 0.8, bootstrapn=50)


# --- result types -------------------------------------------------------------

_FIELDS = {
    "AblationResult": (
        "auroc_real",
        "auroc_ablated",
        "delta",
        "delta_lo",
        "delta_hi",
        "ablated_lo",
        "ablated_hi",
        "verdict",
        "n_resamples_used",
    ),
    "AurocCI": ("point", "lo", "hi"),
    "BalanceReport": (
        "columns",
        "smd_before",
        "smd_after",
        "variance_ratio_after",
        "n_positives_after",
        "n_negatives_after",
        "denominator",
    ),
    "ConfoundResult": (
        "name",
        "ci",
        "recovery",
        "verdict",
        "n_positives",
        "n_matched_negatives",
        "match_complete",
        "match_selective",
        "unmatched_positions",
        "balance",
    ),
    "ControlSpan": ("start", "length", "disjoint"),
    "DeltaResult": (
        "auroc_base",
        "auroc_augmented",
        "delta",
        "lo",
        "hi",
        "p_delta_le_0",
        "verdict",
        "n_resamples_used",
    ),
    "GroupedDelta": ("mean", "lo", "hi", "n_groups"),
    "MatchResult": (
        "matched_ids",
        "unmatched_positions",
        "n_positives",
        "n_pool",
        "matched_positions",
        "distances",
        "caliper",
    ),
    "ShuffleResult": ("sequence", "changed", "attempts"),
}


def _real_results():
    """One instance of every result type, each from a real call."""
    df, probs = _small_frame()
    y = np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int)]
    p = np.linspace(0.0, 1.0, 20)
    q = np.r_[p[:10][::-1], p[10:][::-1]]
    pos, neg = np.array([[0.0], [1.0]]), np.array([[0.0], [2.0], [1.1]])
    rng = np.random.RandomState(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "AblationResult": cc.ablation_control(y, p, q, n=50),
            "AurocCI": cc.bootstrap_auroc(y, p, n=50),
            "BalanceReport": cc.balance_report(pos, neg, pos, neg[[0, 2]], columns=["a"]),
            "ConfoundResult": cc.evaluate_confound(
                df, probs, ["gc"], 0.8, name="gc", bootstrap_n=50, caliper=0.5
            ),
            "ControlSpan": cc.sample_control_span(30, 5, [(0, 10)], rng),
            "DeltaResult": cc.paired_delta_auroc(y, q, p, n=50),
            "GroupedDelta": cc.grouped_delta_ci(p, q, np.arange(20) // 4, n=50),
            "MatchResult": cc.match_negatives(pos, ["a", "b", "c"], neg, caliper=0.5),
            "ShuffleResult": cc.dinucleotide_shuffle("ACGGTCATTGCAAGCTTAGC", 0),
        }


def test_every_result_type_has_its_pinned_fields_in_order_and_is_frozen():
    results = _real_results()
    classes = sorted(n for n in cc.__all__ if dataclasses.is_dataclass(getattr(cc, n)))
    assert classes == sorted(_FIELDS) == sorted(results)
    for name, fields in _FIELDS.items():
        cls = getattr(cc, name)
        assert tuple(f.name for f in dataclasses.fields(cls)) == fields, name
        instance = results[name]
        assert type(instance) is cls
        # Negative control: a result cannot be edited after the fact.
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(instance, fields[0], getattr(instance, fields[0]))
        # Positive control: an edited copy is a new value, the original unchanged.
        assert dataclasses.replace(instance) == instance


# The Python type every field of a real result holds. A numpy scalar where a
# float is documented compares equal but serialises, hashes and prints
# differently (np.float64(0.5) in a repr, a json.dumps TypeError for np.int64).
_FIELD_TYPES = {
    "AblationResult": (float,) * 7 + (str, int),
    "AurocCI": (float, float, float),
    "BalanceReport": (list, list, list, list, int, int, str),
    "ConfoundResult": (str, cc.AurocCI, float, str, int, int, bool, bool, list, cc.BalanceReport),
    "ControlSpan": (int, int, bool),
    "DeltaResult": (float,) * 6 + (str, int),
    "GroupedDelta": (float, float, float, int),
    "MatchResult": (list, list, int, int, list, list, float),
    "ShuffleResult": (str, bool, int),
}


def test_every_result_field_holds_a_plain_python_value_of_its_documented_type():
    results = _real_results()
    for name, types in _FIELD_TYPES.items():
        r = results[name]
        got = tuple(type(getattr(r, f.name)) for f in dataclasses.fields(r))
        assert got == types, name
    m = results["MatchResult"]
    assert m == cc.MatchResult(
        matched_ids=["a", "c"],
        unmatched_positions=[],
        n_positives=2,
        n_pool=3,
        matched_positions=[0, 1],
        distances=[0.0, pytest.approx(0.13249973500079512, rel=1e-12)],
        caliper=0.5,
    )
    assert [type(v) for v in m.matched_positions + m.distances] == [int, int, float, float]
    b = results["BalanceReport"]
    assert {type(v) for v in b.smd_before + b.smd_after + b.variance_ratio_after} == {float}
    c = results["ConfoundResult"]
    assert type(c.unmatched_positions) is list
    assert all(type(v) is int for v in c.unmatched_positions)
    # The whole of every result serialises with the standard library alone.
    assert json.loads(json.dumps(dataclasses.asdict(c)))["name"] == "gc"
    # Negative control: a numpy scalar is what the check would catch.
    assert type(np.float64(0.5)) is not float and json.dumps(float(np.float64(0.5))) == "0.5"


# --- the README's vocabulary and calls ----------------------------------------


def test_the_readme_verdict_table_and_comments_name_exactly_the_exported_verdicts():
    table = re.findall(r"^\| `([a-z-]+)`\s+\|", README, flags=re.MULTILINE)
    assert table == [cc.ROBUST, cc.DRIVEN, cc.PARTIAL, cc.INCONCLUSIVE, cc.INVERTED]
    incremental, ablation = (
        [v.strip() for v in line.split("|")]
        for line in re.findall(r"^res\.verdict\s+#\s*(.+)$", README, flags=re.MULTILINE)
    )
    assert incremental == [cc.ADDS, cc.HARMS, cc.NO_EFFECT, cc.UNDERPOWERED]
    assert ablation == [
        cc.STRUCTURE_DEPENDENT,
        cc.STRUCTURE_INDEPENDENT,
        _ablation.PARTIAL,
        cc.ABLATION_INCONCLUSIVE,
    ]
    (knockout,) = re.findall(
        r"^confirm_knockout\(pooled, control\)\s+#\s*(.+)$", README, re.MULTILINE
    )
    assert [v.strip() for v in knockout.split("|")] == [cc.CONFIRMED, cc.NOT_CONFIRMED]
    # The exact strings, not just the names: a README quoting a renamed
    # constant would otherwise pass by comparing it with itself.
    assert (cc.ROBUST, cc.DRIVEN, cc.INVERTED) == ("confound-robust", "confound-driven", "inverted")
    assert (cc.ADDS, cc.HARMS, cc.NO_EFFECT, cc.UNDERPOWERED) == (
        "adds-signal",
        "harms",
        "no-added-signal",
        "underpowered",
    )
    # Negative control: a verdict no function returns is not in the table.
    assert "confound-free" not in table


def _python_blocks(text):
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.MULTILINE | re.DOTALL)


def _return_class(expr, bound):
    """The class a README expression evaluates to, if it is a public call's result."""
    if isinstance(expr, ast.Name):
        return bound.get(expr.id)
    if not isinstance(expr, ast.Call):
        return None
    if isinstance(expr.func, ast.Name) and expr.func.id in cc.__all__:
        hint = typing.get_type_hints(getattr(cc, expr.func.id)).get("return")
        return hint if isinstance(hint, type) else None
    if isinstance(expr.func, ast.Attribute):
        owner = _return_class(expr.func.value, bound)
        if owner is not None:
            hint = typing.get_type_hints(getattr(owner, expr.func.attr)).get("return")
            return hint if isinstance(hint, type) else None
    return None


def _has_attribute(cls, name):
    """A dataclass field without a default is not a class attribute, so ask both."""
    fields = {f.name for f in dataclasses.fields(cls)} if dataclasses.is_dataclass(cls) else set()
    return name in fields or hasattr(cls, name)


def _check_readme_code(blocks):
    """Bind every public call in `blocks`; resolve every attribute read off a result."""
    calls, attributes = [], []
    for block in blocks:
        bound = {}
        for stmt in ast.parse(block).body:
            for node in ast.walk(stmt):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id in cc.__all__
                ):
                    sig = inspect.signature(getattr(cc, node.func.id))
                    sig.bind(
                        *[object() for _ in node.args],
                        **{k.arg: object() for k in node.keywords},
                    )
                    calls.append(node.func.id)
                if isinstance(node, ast.Attribute):
                    owner = _return_class(node.value, bound)
                    if owner is not None:
                        assert _has_attribute(owner, node.attr), (owner.__name__, node.attr)
                        attributes.append((owner.__name__, node.attr))
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                cls = _return_class(stmt.value, bound)
                if cls is not None:
                    bound[stmt.targets[0].id] = cls
    return calls, attributes


def test_every_call_the_readme_shows_binds_to_the_real_signature():
    calls, attributes = _check_readme_code(_python_blocks(README))
    # Positive control: the walker found every documented entry point the README calls.
    assert sorted(set(calls)) == [
        "ablation_control",
        "assert_ablation_changed_input",
        "bootstrap_auroc",
        "confirm_knockout",
        "format_battery",
        "grouped_delta_ci",
        "incremental_validity",
        "knockout_span",
        "run_battery",
        "sample_control_span",
    ]
    assert sorted(set(attributes)) == [
        ("AblationResult", "verdict"),
        ("AurocCI", "point"),
        ("ControlSpan", "require_disjoint"),
        ("DeltaResult", "verdict"),
        ("ShuffleResult", "require_changed"),
    ]
    # Negative controls: the checker fails on a misspelled keyword, on a call
    # with one argument too many, and on an attribute the result does not have.
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'sed'"):
        _check_readme_code(["ko = knockout_span(seq, start, end, seed=1, sed=1)\n"])
    with pytest.raises(TypeError, match=r"missing a required argument: 'seed'"):
        _check_readme_code(["ko = knockout_span(seq, start, end)\n"])
    with pytest.raises(TypeError, match=r"too many positional arguments"):
        _check_readme_code(["confirm_knockout(pooled, control, extra)\n"])
    with pytest.raises(AssertionError, match=r"require_disjoint"):
        _check_readme_code(["knockout_span(seq, 1, 2, seed=1).require_disjoint()\n"])


def test_every_keyword_the_readme_tells_a_battery_user_to_pass_is_accepted():
    # Every `name=value` the README prose spells out is either a battery keyword
    # or a field the README says the result carries.
    prose = set(re.findall(r"`([a-z_]+)=[^`]+`", README))
    result_fields = {f.name for f in dataclasses.fields(cc.ConfoundResult)}
    assert prose & result_fields == {"match_selective"}
    keywords = prose - result_fields
    assert keywords == {"require_selective_match", "max_smd", "caliper", "method"}
    assert keywords <= set(inspect.signature(cc.evaluate_confound).parameters)
    # Positive control: each one, with the README's own value, runs end to end.
    df, probs = _small_frame()
    res = cc.run_battery(
        df,
        probs,
        {"gc": ["gc"]},
        0.8,
        require_selective_match=False,
        max_smd=None,
        caliper=0.2,
        method="propensity",
        bootstrap_n=50,
    )
    assert res["gc"].balance is not None and res["gc"].match_selective is True
    # Negative control: a keyword the README does not name is not silently taken.
    with pytest.raises(TypeError, match=r"unexpected keyword argument 'max_ci_width'"):
        cc.run_battery(df, probs, {"gc": ["gc"]}, 0.8, max_ci_width=0.2)


# --- defects found by this audit ---------------------------------------------
#
# Open defects are strict xfails. Defects master has since fixed keep their
# test, without the mark, as a regression test that pins the fix's refusal.


def _grouped_fixture():
    # Dyadic deltas, so every mean and percentile below is exact in float64.
    real = np.arange(12.0)
    ko = real - np.r_[np.full(10, 0.5), 3.0, 3.0]
    return real, ko


_FAMILIES = ["f0", "f0", "f1", "f1", "f2", "f2", "f3", "f3", "f4", "f4"]


_MISSING_LABEL_IN_STR_IDS = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="grouped_delta_ci leaks np.unique's sort TypeError on NaN/None among str group ids",
)


@pytest.mark.parametrize(
    "groups",
    [
        # Fixed on master: a float NaN label is now one group, as a real label is.
        pytest.param(np.r_[np.repeat(np.arange(5.0), 2), np.nan, np.nan], id="float-nan"),
        pytest.param(
            pd.Series([*_FAMILIES, np.nan, np.nan]).to_numpy(),
            id="pandas-object-nan",
            marks=_MISSING_LABEL_IN_STR_IDS,
        ),
        pytest.param(
            np.array([*_FAMILIES, None, None], dtype=object),
            id="object-none",
            marks=_MISSING_LABEL_IN_STR_IDS,
        ),
    ],
)
def test_grouped_delta_ci_answers_for_a_missing_group_label(groups):
    real, ko = _grouped_fixture()
    # Positive control: the same rows with the missing label replaced by a real one.
    labelled = np.r_[np.repeat(np.arange(5.0), 2), -1.0, -1.0]
    expected = cc.grouped_delta_ci(real, ko, labelled, n=300)
    assert expected == cc.GroupedDelta(mean=11 / 12, lo=0.5, hi=1.75, n_groups=6)
    # A missing family id (pandas' NaN in a float or object column, or None) is
    # what a caller holds after a merge with unmatched rows. It must be refused
    # by name, or be one group; it must not leak a dict KeyError or a sort error.
    kind, value = _outcome(cc.grouped_delta_ci, real, ko, groups, n=300)
    assert kind == "refused" or (kind == "ok" and value == expected), (kind, repr(value))


def test_dinucleotide_shuffle_refuses_a_negative_number_of_attempts():
    # Fixed on master (sequence.py:143): it returned ShuffleResult(seq, False, -1).
    seq = "ACGGTCATTGCAAGCTTAGC"
    # Positive control: the default makes one attempt and shuffles.
    assert cc.dinucleotide_shuffle(seq, 0) == cc.ShuffleResult("ACATGGCGTTAGCTTCAAGC", True, 1)
    # A count that cannot be a count is refused by the package, by name.
    kind, value = _outcome(cc.dinucleotide_shuffle, seq, 0, attempts=-1)
    assert kind == "refused", (kind, value)
    assert str(value) == "attempts must be 0 or more, got -1"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="assert_ablation_changed_input calls a full permutation of values < 1e-8 identical",
)
def test_a_permutation_of_small_values_is_not_called_identical():
    real = np.array([1e-9, 2e-9, 3e-9, 4e-9])  # e.g. nanomolar concentrations
    shuffled = real[::-1].copy()
    assert (real != shuffled).all()  # it differs at every position
    # Positive controls: an identical copy is refused, by the whole message...
    with pytest.raises(ValueError) as exc:
        cc.assert_ablation_changed_input(real, real.copy())
    assert str(exc.value) == (
        "ablation: the ablated input is identical to the real input, so the "
        "ablation did nothing. Every downstream comparison would report the model "
        "as surviving it -- the strongest possible result, obtained by doing nothing."
    )
    # ...and the same permutation in units a billion times larger is accepted.
    assert cc.assert_ablation_changed_input(real * 1e9, shuffled * 1e9) is None
    # allclose's absolute atol=1e-8 makes "did the ablation change anything"
    # depend on the units the input is written in.
    assert _outcome(cc.assert_ablation_changed_input, real, shuffled) == ("ok", None)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="AurocCI accepts values outside [0, 1]; excludes_chance is True for a percent CI",
)
def test_an_auroc_interval_outside_0_1_is_refused():
    # Positive controls: a proper interval, including both ends of the range.
    assert cc.verdict(cc.AurocCI(0.70, 0.65, 0.75), 0.72) == cc.ROBUST
    assert cc.AurocCI(1.0, 0.0, 1.0) == cc.AurocCI(1.0, 0.0, 1.0)
    # Fixed on master: verdict() now runs recovery() before the width cap, so a
    # percent interval is refused with or without max_ci_width (it returned
    # confound-robust, then inconclusive with a cap).
    for cap in (None, 0.5):
        with pytest.raises(ValueError) as exc:
            cc.verdict(cc.AurocCI(70.0, 10.0, 90.0), 0.72, max_ci_width=cap)
        assert str(exc.value) == (
            "auroc must be an AUROC, a finite number in [0, 1]; got 70.0. Recovery is a "
            "ratio of distances from chance, so NaN, an infinity or a percentage would "
            "rescale every verdict silently."
        )
    # Still open: the interval itself is built, and its own property answers
    # for it -- a percent interval "clears chance". What the caller sees:
    assert cc.AurocCI(70.0, 65.0, 75.0).excludes_chance is True
    # The interval type is where the [0, 1] invariant belongs (as lo <= hi does).
    kind, value = _outcome(cc.AurocCI, 70.0, 65.0, 75.0)
    assert kind == "refused", (kind, value)


def test_recovery_refuses_an_anchor_that_is_not_an_auroc():
    # Fixed on master by #45 (metrics.py:117); found independently by this
    # audit, kept as a regression test with the whole refusal pinned.
    # Positive controls: inside (0.5, 1] the ratio is the documented one, exactly.
    assert cc.recovery(0.6, 0.72) == (0.6 - 0.5) / (0.72 - 0.5)
    assert cc.recovery(0.75, 1.0) == 0.5
    # 72.0 is the anchor 0.72 copied from a table in percent.
    kind, value = _outcome(cc.recovery, 0.6, 72.0)
    assert kind == "refused", (kind, value)
    assert str(value) == (
        "anchor must be an AUROC, a finite number in [0, 1]; got 72.0. Recovery is a "
        "ratio of distances from chance, so NaN, an infinity or a percentage would "
        "rescale every verdict silently."
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="require_complete says the pool ran out when a caliper left negatives unused",
)
def test_require_complete_does_not_blame_the_pool_when_the_caliper_dropped_a_positive():
    # Positive control: two positives, one negative -- the pool really runs out.
    exhausted = cc.match_negatives([[0.0], [1.0]], ["a"], [[0.0]])
    with pytest.raises(ValueError) as exc:
        exhausted.require_complete()
    assert str(exc.value) == (
        "matched only 1 of 2 positives; the negative pool ran out. "
        "Unmatched positive positions: [1]"
    )
    # A caliper drops the far positive while two negatives sit unused.
    m = cc.match_negatives([[0.0], [10.0]], ["a", "b", "c"], [[0.0], [0.1], [0.2]], caliper=0.5)
    assert (m.n_matched, m.n_pool, m.unmatched_positions) == (1, 3, [1])
    with pytest.raises(ValueError) as exc:
        m.require_complete()
    assert "the negative pool ran out" not in str(exc.value), str(exc.value)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="propensity_logit leaks numpy's broadcast error on a 1-D (single-confound) input",
)
def test_propensity_logit_answers_for_one_confound_given_as_a_flat_vector():
    pos, neg = [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]
    # Positive control: as columns the fit has a closed form, log(n_pos/n_neg) per level.
    lp, ln = cc.propensity_logit(np.c_[pos], np.c_[neg])
    half, two = np.log(0.5), np.log(2.0)
    assert lp == pytest.approx([half, two, two], abs=1e-9)
    assert ln == pytest.approx([half, half, two], abs=1e-9)
    # standardized_mean_differences takes a flat vector as one column; the
    # propensity model must refuse it by name or fit it as that column.
    assert cc.standardized_mean_differences(pos, neg) == cc.standardized_mean_differences(
        np.c_[pos], np.c_[neg]
    )
    kind, value = _outcome(cc.propensity_logit, pos, neg)
    ok = kind == "ok" and np.allclose(value[0], lp) and np.allclose(value[1], ln)
    assert kind == "refused" or ok, (kind, value)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_negatives leaks Python's TypeError for a non-numeric caliper",
)
def test_match_negatives_refuses_a_non_numeric_caliper_by_name():
    pos, ids, neg = [[0.0], [1.0]], ["a", "b", "c"], [[0.0], [2.0], [1.1]]
    # Positive control: the numeric caliper.
    assert cc.match_negatives(pos, ids, neg, caliper=0.5).matched_ids == ["a", "c"]
    # A caliper read from a config file or a command line arrives as a str.
    kind, value = _outcome(cc.match_negatives, pos, ids, neg, caliper="0.5")
    assert kind == "refused" and "caliper" in str(value), (kind, value)


def test_incremental_validity_does_not_misreport_a_two_column_feature_as_twice_the_rows():
    rng = np.random.RandomState(3)
    x = rng.normal(size=(40, 1))
    f = rng.normal(size=(40, 1))
    y = np.r_[np.zeros(20, dtype=int), np.ones(20, dtype=int)]
    x_tr, x_te, f_tr, f_te, y_tr, y_te = x[:20], x[20:], f[:20], f[20:], y[::2], y[1::2]
    # Positive control: a one-column feature runs, and its fields agree.
    res = cc.incremental_validity(x_tr, x_te, f_tr, f_te, y_tr, y_te, n=50)
    assert res.n_resamples_used == 50 and res.delta == res.auroc_augmented - res.auroc_base
    # A 20-row, 2-column feature (an embedding, say): use it, or refuse it, but
    # do not say it has 40 rows.
    two = np.c_[f_tr, f_tr], np.c_[f_te, f_te]
    kind, value = _outcome(cc.incremental_validity, x_tr, x_te, two[0], two[1], y_tr, y_te, n=50)
    assert kind == "ok" or "feature=40" not in str(value), (kind, str(value))
    # Fixed on master (incremental.py:192-198): refused by its shape, by name.
    assert (kind, str(value)) == (
        "refused",
        (
            "feature_train must hold one value per row (a 1-D array, a single column "
            "or a single row); got shape (20, 2)"
        ),
    )


def test_the_xfail_controls_are_seeded_and_stable():
    # The xfails above pin exact results from seeded PRNGs; this pins the PRNGs
    # they rely on, so a numpy or Python change shows up here, not as an XPASS.
    assert np.random.RandomState(42).choice(6, 3).tolist() == [3, 4, 2]
    assert random.Random(0).random() == 0.8444218515250481
    # Negative control: a different seed gives a different draw.
    assert np.random.RandomState(43).choice(6, 3).tolist() != [3, 4, 2]

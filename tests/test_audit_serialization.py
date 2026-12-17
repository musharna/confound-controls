"""Serialization audit: results and inputs written out and read back.

Every result type is a frozen dataclass a caller will want to keep: pickle it,
dump it to JSON or YAML, store it in a database row, or rebuild it from a CSV.
Inputs come the other way -- frames read from CSV or SQLite, probability maps
from JSON, anchors from .npz files -- and arrive with the types those formats
hand back (str keys, NaN cells, None for NULL, numpy scalars). These tests
drive the real formats (csv, json, pickle, sqlite3, numpy .npz, pyyaml when
installed) rather than fixtures of them, and each pairs a refusal or an xfail
with the legitimate path succeeding in the same test.

Every `xfail(strict=True)` below is a bug reproduced on the current code; the
reason names it. The bench's own JSON/CSV writer and its --render-only reader
are checked against the committed bench/results.* files at the end.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import io
import json
import math
import pickle
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc
from confound_controls.balance import BalanceReport
from confound_controls.battery import ConfoundResult

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- helpers


def _frame(seed: int = 0, n_pos: int = 60, n_neg: int = 240):
    """Positives and a negative pool with gc twins for every positive.

    Unicode ids and a unicode column name, so every round trip below also
    carries non-ASCII text; `CpG‰` is a 0/1 confound, the case for which
    balance_report reports a NaN variance ratio.
    """
    rng = np.random.default_rng(seed)
    n_twin = n_neg // 3
    gc = np.r_[
        rng.normal(0.55, 0.05, n_pos),
        rng.normal(0.55, 0.05, n_twin),
        rng.normal(0.40, 0.04, n_neg - n_twin),
    ]
    label = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    flag = (rng.random(n_pos + n_neg) < 0.5).astype(int)
    ids = [f"gène_{i}_α" for i in range(n_pos + n_neg)]
    df = pd.DataFrame({"id": ids, "label": label, "gc": gc, "CpG‰": flag})
    probs = {i: float(v) for i, v in zip(ids, label + rng.normal(0, 0.6, len(ids)))}
    return df, probs


_EVAL = {"bootstrap_n": 200, "max_smd": None}


def _same(a, b) -> bool:
    """Exact structural equality that also treats NaN as equal to NaN.

    Types must match exactly, so a bool that came back as an int, or a list
    that came back as a str, is a difference.
    """
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return type(a) is type(b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _rebuild_confound_result(d: dict) -> ConfoundResult:
    return ConfoundResult(
        **{**d, "ci": cc.AurocCI(**d["ci"]), "balance": BalanceReport(**d["balance"])}
    )


# Before pandas 3.1 read_csv parses floats with its fast "high" precision parser
# by default, which can be one ulp off what to_csv wrote (CI, pandas 2.3.3 and
# 3.0.5 from uv.lock: 0.48704672339479405 read back as 0.487046723394794);
# "round_trip" is exact there. pandas 3.1 parses exactly by default and
# deprecates the option (Pandas4Warning). Measured on 2.3.3, 3.0.5 and 3.1.2.
_PANDAS_MINOR = tuple(int(p) for p in pd.__version__.split(".")[:2])
_EXACT_FLOATS = {"float_precision": "round_trip"} if _PANDAS_MINOR < (3, 1) else {}


def _csv_round_trip(df: pd.DataFrame, **read_kw) -> pd.DataFrame:
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return pd.read_csv(buf, **{**_EXACT_FLOATS, **read_kw})


def _results():
    """One instance of every result dataclass the package returns."""
    rng = np.random.default_rng(3)
    y = np.r_[np.zeros(40, int), np.ones(40, int)]
    p = y + rng.normal(0, 0.7, 80)
    p_other = y * 0.3 + rng.normal(0, 0.7, 80)
    real, ko = rng.normal(1, 1, 60), rng.normal(0, 1, 60)
    groups = np.repeat([f"famille_{c}" for c in "αβγδεζ"], 10)
    pos = rng.normal(0.55, 0.05, (10, 1))
    neg = rng.normal(0.50, 0.05, (30, 1))
    return {
        "AurocCI": cc.bootstrap_auroc(y, p, n=200),
        "AblationResult": cc.ablation_control(y, p, p_other, n=200),
        "DeltaResult": cc.paired_delta_auroc(y, p_other, p, n=200),
        "GroupedDelta": cc.grouped_delta_ci(real, ko, groups, n=200),
        "ShuffleResult": cc.dinucleotide_shuffle("ACGTTGCAACGTTA", seed=0),
        "ControlSpan": cc.sample_control_span(100, 10, [(0, 20)], np.random.default_rng(0)),
        "MatchResult": cc.match_negatives(pos, [f"nég_{i}" for i in range(30)], neg),
    }


# One field per type, changed to show that == actually discriminates.
_PERTURB = {
    "AurocCI": {"point": 0.123},
    "AblationResult": {"n_resamples_used": 1},
    "DeltaResult": {"verdict": "other"},
    "GroupedDelta": {"n_groups": 99},
    "ShuffleResult": {"attempts": 999},
    "ControlSpan": {"start": 1},
    "MatchResult": {"n_pool": 1},
}


# ------------------------------------------------- result objects: pickle, JSON, YAML


@pytest.mark.parametrize("kind", sorted(_PERTURB))
def test_every_result_type_survives_pickle_and_json(kind):
    obj = _results()[kind]

    via_pickle = pickle.loads(pickle.dumps(obj))
    assert via_pickle == obj
    assert type(via_pickle) is type(obj)

    d = dataclasses.asdict(obj)
    reloaded = json.loads(json.dumps(d, ensure_ascii=False))
    assert _same(reloaded, d)
    rebuilt = type(obj)(**reloaded)
    assert rebuilt == obj

    # Negative control: equality is not vacuously True.
    assert dataclasses.replace(obj, **_PERTURB[kind]) != obj


def test_auroc_ci_rebuilt_from_json_gives_the_same_verdict_and_bad_json_is_refused():
    y = np.r_[np.zeros(30, int), np.ones(30, int)]
    p = y + np.random.default_rng(1).normal(0, 0.5, 60)
    ci = cc.bootstrap_auroc(y, p, n=300)
    wire = json.dumps(dataclasses.asdict(ci))
    back = cc.AurocCI(**json.loads(wire))
    assert back == ci
    assert cc.verdict(back, 0.8) == cc.verdict(ci, 0.8)
    assert back.excludes_chance is ci.excludes_chance is True

    # A NaN written by json.dumps comes back as NaN, and is no measurement.
    with pytest.raises(ValueError, match="AurocCI needs finite values"):
        cc.AurocCI(**json.loads(wire.replace(repr(ci.point), "NaN")))
    # Bounds swapped somewhere along the way are refused, not read as INVERTED.
    with pytest.raises(ValueError, match="lo <= hi"):
        cc.AurocCI(**{**json.loads(wire), "lo": ci.hi, "hi": ci.lo})


def test_confound_result_json_round_trip_keeps_nan_inf_and_unicode_and_formats_identically():
    df, probs = _frame()
    r = cc.evaluate_confound(df, probs, ["gc", "CpG‰"], 0.8, name="gc+CpG‰", **_EVAL)
    # The 0/1 column's variance ratio is NaN by design; the continuous one is finite.
    assert math.isnan(r.balance.variance_ratio_after[1])
    assert math.isfinite(r.balance.variance_ratio_after[0])

    d = dataclasses.asdict(r)
    for ensure_ascii in (True, False):
        wire = json.dumps(d, ensure_ascii=ensure_ascii)
        assert ("CpG\\u2030" in wire) is ensure_ascii
        reloaded = json.loads(wire)
        assert _same(reloaded, d)
        rebuilt = _rebuild_confound_result(reloaded)
        assert rebuilt.balance.format() == r.balance.format()
        assert cc.format_battery({"gc+CpG‰": rebuilt}, 0.8) == cc.format_battery(
            {"gc+CpG‰": r}, 0.8
        )

    # An infinite SMD / variance ratio round-trips as inf, not as a string or null.
    report = BalanceReport(["x"], [float("inf")], [float("-inf")], [float("inf")], 3, 3)
    back = BalanceReport(**json.loads(json.dumps(dataclasses.asdict(report))))
    assert back == report
    assert back.format() == report.format()
    assert back.balanced() is False


def test_confound_result_yaml_round_trip():
    yaml = pytest.importorskip("yaml")
    df, probs = _frame()
    r = cc.evaluate_confound(df, probs, ["gc", "CpG‰"], 0.8, name="gc+CpG‰", **_EVAL)
    d = dataclasses.asdict(r)
    reloaded = yaml.safe_load(yaml.safe_dump(d, allow_unicode=True))
    assert _same(reloaded, d)
    assert _rebuild_confound_result(reloaded).balance.format() == r.balance.format()
    # Negative control: safe_dump refuses an object it cannot represent.
    with pytest.raises(yaml.representer.RepresenterError):
        yaml.safe_dump({"ci": r.ci})


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="BalanceReport stores a fresh float('nan') variance ratio for a 0/1 confound, "
    "so a ConfoundResult != its own deterministic rerun or its pickle round trip",
)
def test_confound_result_with_a_binary_confound_equals_its_rerun_and_its_pickle():
    df, probs = _frame()
    # Positive control: a continuous confound -- the idiom the suite already relies
    # on (`assert res == evaluate_confound(...)`) holds.
    a = cc.evaluate_confound(df, probs, ["gc"], 0.8, **_EVAL)
    assert a == cc.evaluate_confound(df, probs, ["gc"], 0.8, **_EVAL)
    assert pickle.loads(pickle.dumps(a)) == a

    r1 = cc.evaluate_confound(df, probs, ["gc", "CpG‰"], 0.8, **_EVAL)
    r2 = cc.evaluate_confound(df, probs, ["gc", "CpG‰"], 0.8, **_EVAL)
    # Every value is the same: the run is deterministic.
    assert _same(dataclasses.asdict(r1), dataclasses.asdict(r2))
    assert r1 == r2  # fails: [nan] == [nan] is False for two distinct NaN objects
    assert pickle.loads(pickle.dumps(r1)) == r1


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="recovery() returns the anchor's numpy scalar type: a float32 anchor gives a "
    "float32 ConfoundResult.recovery (float32 maths, json.dumps TypeError), a float64 "
    "one an np.float64 that yaml.safe_dump refuses",
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_recovery_is_a_python_float_when_the_anchor_is_read_back_from_npz(dtype, tmp_path):
    df, probs = _frame()
    # Positive control: a Python-float anchor gives a Python-float recovery.
    want = cc.evaluate_confound(df, probs, ["gc"], 0.8, **_EVAL)
    assert type(want.recovery) is float
    json.dumps(dataclasses.asdict(want))

    np.savez(tmp_path / "anchor.npz", anchor=np.array(0.8, dtype=dtype))
    with np.load(tmp_path / "anchor.npz") as z:
        anchor = z["anchor"][()]
    assert type(anchor) is np.dtype(dtype).type  # what the .npz round trip hands back

    got = cc.evaluate_confound(df, probs, ["gc"], anchor, **_EVAL)
    assert got.ci == want.ci
    # Compared as Python floats: numpy would compare a float32 in float32.
    # float32 fails here (float32 maths); float64 has the value but the wrong type.
    assert float(got.recovery) == (got.ci.point - 0.5) / (float(anchor) - 0.5)
    assert type(got.recovery) is float
    json.dumps(dataclasses.asdict(got))


# --------------------------------------------------- tabular inputs: CSV, SQLite, JSON


def test_evaluate_confound_is_identical_on_a_csv_round_tripped_frame():
    df, probs = _frame()
    want = cc.evaluate_confound(df, probs, ["gc", "CpG‰"], 0.8, **_EVAL)

    back = _csv_round_trip(df)
    assert list(back.columns) == ["id", "label", "gc", "CpG‰"]
    assert back["gc"].tolist() == df["gc"].tolist()  # float64 text round trip is exact
    got = cc.evaluate_confound(back, probs, ["gc", "CpG‰"], 0.8, **_EVAL)
    assert _same(dataclasses.asdict(got), dataclasses.asdict(want))

    # Negative control: labels read back as text are not 0/1, and are refused.
    as_text = _csv_round_trip(df, dtype=str)
    with pytest.raises(ValueError, match=r"300 row\(s\) of 'label' are neither 0 nor 1"):
        cc.evaluate_confound(as_text, probs, ["gc", "CpG‰"], 0.8, **_EVAL)


def test_evaluate_confound_is_identical_on_a_sqlite_round_tripped_frame():
    df, probs = _frame()
    want = cc.evaluate_confound(df, probs, ["gc"], 0.8, **_EVAL)
    con = sqlite3.connect(":memory:")
    try:
        df.to_sql("samples", con, index=False)
        back = pd.read_sql("SELECT * FROM samples", con)
        con.execute("CREATE TABLE probs (id TEXT PRIMARY KEY, p REAL)")
        con.executemany("INSERT INTO probs VALUES (?, ?)", probs.items())
        prob_rows = dict(con.execute("SELECT id, p FROM probs").fetchall())
    finally:
        con.close()
    assert prob_rows == probs
    got = cc.evaluate_confound(back, prob_rows, ["gc"], 0.8, **_EVAL)
    assert _same(dataclasses.asdict(got), dataclasses.asdict(want))

    # Negative control: a probability missing from the table is refused, not invented.
    missing = dict(prob_rows)
    del missing[got_first := back["id"][back["label"] == 1].iloc[0]]
    with pytest.raises(ValueError, match="evaluated ids have no probability"):
        cc.evaluate_confound(back, missing, ["gc"], 0.8, **_EVAL)
    assert got_first not in missing


def test_a_prob_map_reloaded_from_json_with_str_keys_is_refused_for_int_ids():
    df, probs = _frame()
    df = df.assign(id=range(len(df)))
    by_int = dict(zip(df["id"], probs.values()))
    want = cc.evaluate_confound(df, by_int, ["gc"], 0.8, **_EVAL)

    reloaded = json.loads(json.dumps(by_int))
    assert set(map(type, reloaded)) == {str}  # JSON object keys are always strings
    with pytest.raises(ValueError, match="evaluated ids have no probability"):
        cc.evaluate_confound(df, reloaded, ["gc"], 0.8, **_EVAL)

    # The legitimate path: convert the keys back, and the result is unchanged.
    fixed = {int(k): v for k, v in reloaded.items()}
    assert fixed == by_int
    got = cc.evaluate_confound(df, fixed, ["gc"], 0.8, **_EVAL)
    assert _same(dataclasses.asdict(got), dataclasses.asdict(want))


def test_a_prob_map_read_from_csv_as_a_series_matches_the_dict():
    df, probs = _frame()
    want = cc.evaluate_confound(df, probs, ["gc"], 0.8, **_EVAL)
    table = pd.DataFrame({"id": list(probs), "p": list(probs.values())})
    series = _csv_round_trip(table).set_index("id")["p"]
    got = cc.evaluate_confound(df, series, ["gc"], 0.8, **_EVAL)
    assert _same(dataclasses.asdict(got), dataclasses.asdict(want))

    # Negative control: a Series missing one evaluated id is refused.
    with pytest.raises(ValueError, match="evaluated ids have no probability"):
        cc.evaluate_confound(df, series.drop(df["id"].iloc[0]), ["gc"], 0.8, **_EVAL)


def test_scores_read_back_as_text_are_parsed_as_numbers_or_refused_never_ranked_as_text():
    # Numerically perfect separation; as text "10.0" < "9.0", so a lexicographic
    # ranking would put most positives below most negatives.
    y = np.r_[np.zeros(8, int), np.ones(8, int)]
    scores = np.r_[np.arange(2.0, 10.0), np.arange(10.0, 18.0)]
    numeric = cc.bootstrap_auroc(y, scores, n=100)
    assert numeric.point == 1.0
    assert numeric.hi == 1.0

    # What pandas hands back for a text column: an object array of str. Its
    # scores are read as the numbers they spell, so every result is unchanged.
    as_text = _csv_round_trip(pd.DataFrame({"p": scores}), dtype=str)["p"].to_numpy()
    assert as_text.dtype == object
    assert min(as_text) == "10.0"
    assert cc.bootstrap_auroc(y, as_text, n=100) == numeric
    assert cc.paired_delta_auroc(y, scores, as_text, n=100) == cc.paired_delta_auroc(
        y, scores, scores, n=100
    )
    assert cc.ablation_control(y, scores, as_text, n=100) == cc.ablation_control(
        y, scores, scores, n=100
    )

    # A fixed-width str array (np.loadtxt(dtype=str), a JSON list of strings) is refused.
    fixed_width = as_text.astype(str)
    assert fixed_width.dtype.kind == "U"
    with pytest.raises(ValueError, match="numeric"):
        cc.bootstrap_auroc(y, fixed_width, n=100)
    with pytest.raises(ValueError, match="numeric"):
        cc.paired_delta_auroc(y, scores, fixed_width, n=100)
    with pytest.raises(ValueError, match="numeric"):
        cc.ablation_control(y, scores, fixed_width, n=100)


def test_ablation_guard_on_columns_read_back_from_csv_with_missing_cells():
    real = pd.DataFrame({"seq": ["ACGT", None, "GGCÅ"], "x": [0.1, np.nan, 0.3]})
    a = _csv_round_trip(real)
    b = _csv_round_trip(real)
    assert a["seq"].isna().tolist() == [False, True, False]
    # Identical columns, each holding a missing cell, are the broken-pipeline case.
    for col in ("seq", "x"):
        with pytest.raises(ValueError, match="identical to the real input"):
            cc.assert_ablation_changed_input(a[col], b[col])
    # Positive control: one changed cell is accepted.
    changed = b.copy()
    changed.loc[0, "seq"] = "AGCT"
    changed.loc[0, "x"] = 0.2
    for col in ("seq", "x"):
        assert cc.assert_ablation_changed_input(a[col], changed[col]) is None


def _grouped_inputs():
    rng = np.random.default_rng(0)
    real, ko = rng.normal(1, 1, 60), rng.normal(0, 1, 60)
    family = [f"famille_{i // 10}" for i in range(60)]
    return real, ko, family


def test_grouped_delta_ci_is_identical_on_a_csv_round_trip_with_unicode_groups():
    real, ko, family = _grouped_inputs()
    want = cc.grouped_delta_ci(real, ko, np.array(family), n=300)
    assert want.n_groups == 6
    assert want.mean == float((real - ko).mean())

    back = _csv_round_trip(pd.DataFrame({"real": real, "ko": ko, "family": family}))
    got = cc.grouped_delta_ci(back["real"], back["ko"], back["family"], n=300)
    assert got == want

    # Negative control: too few groups is still refused after the round trip.
    with pytest.raises(ValueError, match="only 6 distinct group"):
        cc.grouped_delta_ci(back["real"], back["ko"], back["family"], n=300, min_groups=7)


def _refused_by_name_or_every_row_kept(real, ko, groups):
    """What a fixed grouped_delta_ci may do with a missing group label.

    Either refuse it by name, as it refuses a NaN score, or keep the missing
    label as one more group so that every row still counts. Not crash.
    """
    try:
        got = cc.grouped_delta_ci(real, ko, groups, n=300)
    except ValueError as exc:
        assert "groups" in str(exc)
    else:
        assert got.n_groups == 6
        assert got.mean == float((np.asarray(real) - np.asarray(ko)).mean())


def test_grouped_delta_ci_with_a_missing_numeric_group_label():
    # Was a strict xfail here (KeyError: nan); master's 1a6bf8f/70a09da fixed it by
    # taking families from np.unique, which makes every NaN label one family.
    real, ko, _ = _grouped_inputs()
    codes = [i // 10 for i in range(60)]
    # Positive control: complete integer group codes work.
    ok = cc.grouped_delta_ci(real, ko, np.array(codes), n=300)
    assert ok.n_groups == 6

    table = pd.DataFrame({"real": real, "ko": ko, "family": [c if c < 5 else None for c in codes]})
    back = _csv_round_trip(table)
    assert back["family"].dtype == np.float64
    assert int(back["family"].isna().sum()) == 10
    _refused_by_name_or_every_row_kept(back["real"], back["ko"], back["family"].to_numpy())


@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="grouped_delta_ci: a missing cell among str group labels (NaN/None from CSV) "
    "leaks np.unique's TypeError '<' not supported between float and str",
)
def test_grouped_delta_ci_with_a_missing_text_group_label():
    real, ko, family = _grouped_inputs()
    ok = cc.grouped_delta_ci(real, ko, np.array(family), n=300)
    assert ok.n_groups == 6

    table = pd.DataFrame({"real": real, "ko": ko, "family": family[:50] + [None] * 10})
    back = _csv_round_trip(table)
    assert int(back["family"].isna().sum()) == 10
    _refused_by_name_or_every_row_kept(back["real"], back["ko"], back["family"].to_numpy())


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="AurocCI/GroupedDelta: SQLite stores NaN as NULL, and the None read back leaks "
    "numpy's 'ufunc isfinite not supported' TypeError instead of the named refusal",
)
@pytest.mark.parametrize("cls", [cc.AurocCI, cc.GroupedDelta])
def test_an_interval_row_read_back_from_sqlite_with_a_nan(cls):
    extra = (6,) if cls is cc.GroupedDelta else ()
    con = sqlite3.connect(":memory:")
    try:
        con.execute("CREATE TABLE iv (point REAL, lo REAL, hi REAL)")
        con.executemany("INSERT INTO iv VALUES (?, ?, ?)", [(0.8, 0.7, 0.9), (0.8, math.nan, 0.9)])
        good, bad = con.execute("SELECT point, lo, hi FROM iv ORDER BY rowid").fetchall()
    finally:
        con.close()
    # Positive control: a finite row comes back exactly.
    assert cls(*good, *extra) == cls(0.8, 0.7, 0.9, *extra)
    # The NaN written is a NULL read back.
    assert bad == (0.8, None, 0.9)
    # NaN itself is refused by name; the None it became should be too.
    with pytest.raises(ValueError, match=f"{cls.__name__} needs finite values"):
        cls(0.8, math.nan, 0.9, *extra)
    with pytest.raises((TypeError, ValueError)) as info:
        cls(*bad, *extra)
    assert cls.__name__ in str(info.value)


# ---------------------------------------------------------- sequences and text


def test_a_unicode_sequence_shuffle_survives_utf8_and_json_and_its_seed_round_trips():
    seq = "ÅÇGT🧬ÅÇGT🧬ACGTTGCA"
    first = cc.dinucleotide_shuffle(seq, seed=3)
    assert first == cc.ShuffleResult("ÅÇGTGT🧬ÅÇGTT🧬ACGCA", True, 8)
    assert cc.dinucleotide_counts(first.sequence) == cc.dinucleotide_counts(seq)

    for ensure_ascii in (True, False):
        wire = json.dumps(dataclasses.asdict(first), ensure_ascii=ensure_ascii)
        assert cc.ShuffleResult(**json.loads(wire)) == first
    assert first.sequence.encode("utf-8").decode("utf-8") == first.sequence
    counts = cc.dinucleotide_counts(seq)
    assert json.loads(json.dumps(counts, ensure_ascii=False)) == counts

    seed = json.loads(json.dumps({"seed": 3}))["seed"]
    assert cc.dinucleotide_shuffle(seq, seed=seed) == first

    # Negative control: the same sequence read from a binary file is refused.
    with pytest.raises(TypeError, match="seq must be a str, got bytes"):
        cc.dinucleotide_shuffle(seq.encode("utf-8"), seed=3)


def test_span_bounds_from_json_ints_work_and_floats_are_refused_by_name():
    seq = "ACGTACGTAC" + "GGATCCATTGCA" + "TTTTACGTAA"
    bounds = json.loads(json.dumps({"start": 10, "end": 22}))
    ko = cc.knockout_span(seq, bounds["start"], bounds["end"], seed=1)
    assert ko.sequence[:10] == seq[:10]
    assert ko.sequence[22:] == seq[22:]
    assert cc.dinucleotide_counts(ko.sequence[10:22]) == cc.dinucleotide_counts(seq[10:22])

    # A JS client or a float CSV column hands the same bounds back as 10.0.
    as_float = json.loads('{"start": 10.0, "end": 22}')
    with pytest.raises(TypeError, match="start must be an integer, got float 10.0"):
        cc.knockout_span(seq, as_float["start"], as_float["end"], seed=1)


# ------------------------------------------------- bench: its own JSON/CSV wire format


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("bench_run_audit", ROOT / "bench" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _committed_results() -> dict:
    return json.loads((ROOT / "bench" / "results.json").read_text())


def test_bench_render_only_reproduces_the_committed_tables(bench):
    res = _committed_results()
    md = bench.render(res)
    assert md.rstrip("\n") + "\n" == (ROOT / "bench" / "results.md").read_text()
    doc = (ROOT / "BENCHMARK.md").read_text()
    block = doc.split(bench.BEGIN, 1)[1].split(bench.END, 1)[0]
    assert block == f"\n{md}\n"

    # Negative control: one changed number changes the tables.
    res["lalonde"][0]["max_abs_smd_after"] += 0.5
    assert bench.render(res) != md


def _run_bench_main(bench, monkeypatch, out_dir: Path, committed: dict) -> None:
    """Run bench/run.py's real main() with its tools stubbed to the committed rows.

    Only the measuring is stubbed (each task, `versions()` and `availability()`
    return what bench/results.json recorded); main() itself, including the
    results.json / results.md / results.csv writers, runs as shipped, into out_dir.
    """
    versions = {k: v for k, v in committed["versions"].items() if k != "mlconfound"}
    monkeypatch.setattr(bench, "BENCH", out_dir)
    monkeypatch.setattr(bench, "versions", lambda: dict(versions))
    monkeypatch.setattr(bench, "availability", lambda: dict(committed["availability"]))
    monkeypatch.setattr(
        bench,
        "task_classifier",
        lambda seeds, avail: (committed["classifier"], committed["versions"]["mlconfound"]),
    )
    monkeypatch.setattr(
        bench, "task_lalonde", lambda avail: (committed["lalonde"], committed["lalonde_meta"])
    )
    monkeypatch.setattr(
        bench,
        "task_shuffle",
        lambda avail, n_seeds, n_uniform: tuple(
            committed[k] for k in ("shuffle", "uniformity", "seed_pairs", "seed_pairs_expected")
        ),
    )
    monkeypatch.setattr(bench, "task_scaling", lambda avail, sizes, budget: committed["scaling"])
    seeds = len(committed["seeds"])
    assert committed["seeds"] == list(range(seeds))
    argv = ["--no-doc", "--seeds", str(seeds), "--budget", str(committed["budget"])]
    assert bench.main(argv) == 0


def test_bench_results_csv_is_what_main_writes_from_results_json(
    bench, monkeypatch, tmp_path, capsys
):
    committed = _committed_results()
    rows = committed["classifier"]
    with open(ROOT / "bench" / "results.csv", newline="") as fh:
        committed_csv = fh.read()

    # The real main() writer, not a copy of it: a change to its fieldnames or
    # options that is not followed by regenerating bench/results.csv fails here.
    _run_bench_main(bench, monkeypatch, tmp_path, committed)
    with open(tmp_path / "results.csv", newline="") as fh:
        assert fh.read() == committed_csv
    # The same run reproduces the other two files main() writes.
    assert (tmp_path / "results.json").read_text() == (ROOT / "bench" / "results.json").read_text()
    assert (tmp_path / "results.md").read_text() == (ROOT / "bench" / "results.md").read_text()

    # Reading it back: None was written as "", and every value is text.
    back = list(csv.DictReader(io.StringIO(committed_csv, newline="")))
    assert len(back) == len(rows)
    refused = next(r for r in rows if r["seconds"] is None)
    i = rows.index(refused)
    assert back[i]["seconds"] == ""
    assert back[i]["seed"] == str(refused["seed"])

    # Negative control: a changed answer is a different file.
    changed = tmp_path / "changed"
    changed.mkdir()
    committed["classifier"] = [{**rows[0], "answer": "inconclusive"}, *rows[1:]]
    _run_bench_main(bench, monkeypatch, changed, committed)
    with open(changed / "results.csv", newline="") as fh:
        assert fh.read() != committed_csv
    capsys.readouterr()  # main() prints the tables; keep them out of the report


def _non_json_native(obj, path="res"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if type(k) is not str:
                yield f"{path} key {k!r}"
            yield from _non_json_native(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _non_json_native(v, f"{path}[{i}]")
    elif type(obj) not in (str, int, float, bool, type(None)):
        yield f"{path}: {type(obj).__name__}"


def test_bench_live_rows_render_the_same_after_its_json_round_trip(bench):
    # Every external tool marked missing: only this package's own rows are produced,
    # live. The classifier task (tens of seconds) is taken from the committed file.
    avail = {k: "not installed (audit test)" for k in ("causalml", "psmpy", "ushuffle")}
    avail |= {"MatchIt": "not installed (audit test)", "mlconfound": "not installed (audit test)"}
    committed = _committed_results()
    res = {
        "versions": {"python": "3", "confound-controls": cc.__version__},
        "availability": avail,
        "budget": 30.0,
        "seeds": committed["seeds"],
        "classifier": committed["classifier"],
    }
    res["lalonde"], res["lalonde_meta"] = bench.task_lalonde(avail)
    (
        res["shuffle"],
        res["uniformity"],
        res["seed_pairs"],
        res["seed_pairs_expected"],
    ) = bench.task_shuffle(avail, 5, 200)
    res["scaling"] = bench.task_scaling(avail, [(30, 90)], 30.0)

    assert [r["tool"] for r in res["lalonde"]][:1] == ["confound-controls propensity, caliper=0.2"]
    assert list(_non_json_native(res)) == []
    wire = json.dumps(res, indent=1, default=str) + "\n"  # exactly as main() writes it
    assert _same(json.loads(wire), res)
    assert bench.render(json.loads(wire)) == bench.render(res)

    # Negative control: the type walk does flag what default=str would stringify.
    res["scaling"][0]["seconds"] = np.float32(0.25)
    assert list(_non_json_native(res)) == ["res.scaling[0].seconds: float32"]

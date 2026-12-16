"""Persistence and compatibility: what one run or version writes, another reads.

The package itself reads and writes nothing (battery.py says so), so its
persistence surface is what callers do around it and what `bench/` does on
disk:

* input frames that went through a file: CSV with pandas' default parsing,
  the nullable-dtype backend, ids that parsing collapses, labels and
  probabilities whose dtype drifted, batches appended from several files;
* results kept between runs: pickled, or written as JSON with
  `dataclasses.asdict`, and read back by a later run, a child process, or a
  later version of the package;
* bench/run.py's own files: results.json written by one run and re-rendered
  by `--render-only` in another, results.csv beside it, the generated block
  of BENCHMARK.md, the FASTA input, and the npz/JSON hand-off to the
  mlconfound worker process.

Each test asserts exact values and carries its control: the comparison that
a round trip preserved a result is shown to notice a lossy one, and every
refusal sits beside the legitimate path that must still pass. A strict xfail
is a defect reproduced on the current code; its reason names it.
"""

from __future__ import annotations

import csv
import dataclasses
import importlib.util
import io
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_battery import _frame

from confound_controls import (
    INVERTED,
    NOT_CONFIRMED,
    AurocCI,
    GroupedDelta,
    ablation_control,
    balance_report,
    bootstrap_auroc,
    confirm_knockout,
    dinucleotide_shuffle,
    evaluate_confound,
    format_battery,
    grouped_delta_ci,
    knockout_span,
    match_negatives,
    paired_delta_auroc,
    sample_control_span,
    verdict,
)

ROOT = Path(__file__).resolve().parent.parent
ANCHOR = 0.8


def _evaluate(df, probs, columns=("gc",), **kwargs):
    """evaluate_confound with a small bootstrap; max_smd=None so every frame here scores."""
    kwargs.setdefault("bootstrap_n", 200)
    kwargs.setdefault("max_smd", None)
    return evaluate_confound(df, probs, list(columns), ANCHOR, **kwargs)


@pytest.fixture(scope="module")
def small():
    """40 positives, 160 negatives, scores that track the label; ids are str."""
    return _frame(n_pos=40, n_neg=160, seed=1)


@pytest.fixture(scope="module")
def baseline(small):
    df, probs = small
    return _evaluate(df, probs)


def _csv(df, **to_csv_kwargs) -> io.StringIO:
    buf = io.StringIO()
    df.to_csv(buf, index=False, **to_csv_kwargs)
    buf.seek(0)
    return buf


def _default_csv_floats_are_exact() -> bool:
    """Does this pandas read back, bit for bit, the floats its to_csv wrote?

    Asked of the parser, not inferred from the version. pandas 2.3.3 and 3.0.5
    (both in uv.lock) parse with a fast parser that is not round-trip exact:
    48 of this module's 200 gc values come back 1 ULP off, which moves the
    SMDs in their last digits. pandas 3.1.2 reads them exactly and deprecates
    `float_precision`. A version cut at 3.0 got 3.0.5 wrong (#54's CI).
    """
    x = np.random.default_rng(0).random(1000)
    text = pd.DataFrame({"x": x}).to_csv(index=False)
    return np.array_equal(pd.read_csv(io.StringIO(text))["x"].to_numpy(), x)


_EXACT_FLOATS = {} if _default_csv_floats_are_exact() else {"float_precision": "round_trip"}


def _read_csv(buf, **kwargs) -> pd.DataFrame:
    return pd.read_csv(buf, **_EXACT_FLOATS, **kwargs)


# ----------------------------------------------------------- input frames from disk


def test_a_frame_read_back_from_csv_scores_exactly_as_the_frame_that_wrote_it(small, baseline):
    df, probs = small
    reread = _read_csv(_csv(df))
    assert reread["label"].dtype == np.int64
    assert reread["gc"].dtype == np.float64
    assert np.array_equal(reread["gc"].to_numpy(), df["gc"].to_numpy())
    assert _evaluate(reread, probs) == baseline

    # Control: the same comparison notices a lossy write. gc kept to 2
    # decimals collapses near-twins, so the match, and the result, change.
    lossy = _read_csv(_csv(df, float_format="%.2f"))
    assert not np.array_equal(lossy["gc"].to_numpy(), df["gc"].to_numpy())
    assert _evaluate(lossy, probs) != baseline


def test_the_nullable_dtype_backend_scores_the_same_and_refuses_a_missing_confound_by_name(
    small, baseline
):
    # read_csv(dtype_backend="numpy_nullable") is what a parquet or database
    # round trip hands back: Int64 labels, Float64 confounds, pd.NA for missing.
    df, probs = small
    nullable = _read_csv(_csv(df), dtype_backend="numpy_nullable")
    assert str(nullable["label"].dtype) == "Int64"
    assert str(nullable["gc"].dtype) == "Float64"
    assert _evaluate(nullable, probs) == baseline

    # A missing confound is pd.NA here, not NaN. It must get the same refusal a
    # NaN gets, not a TypeError from casting NA to float. Row 3 is a positive.
    assert nullable.loc[3, "label"] == 1
    holed = nullable.copy()
    holed.loc[3, "gc"] = pd.NA
    with pytest.raises(ValueError, match="^pos_vecs has NaN or infinite values; a missing"):
        _evaluate(holed, probs)
    as_nan = df.copy()
    as_nan.loc[3, "gc"] = np.nan
    with pytest.raises(ValueError, match="^pos_vecs has NaN or infinite values; a missing"):
        _evaluate(as_nan, probs)


@pytest.mark.parametrize("dtype", ["bool", "float64", "boolean", "Int8"])
def test_labels_persisted_in_another_dtype_score_identically(small, baseline, dtype):
    # 0/1 labels come back as True/False from a bool column, 1.0/0.0 from a
    # column that once held a NaN, boolean or Int8 from an arrow-typed file.
    df, probs = small
    drifted = df.assign(label=df["label"].astype(dtype))
    assert drifted["label"].dtype != df["label"].dtype
    assert _evaluate(drifted, probs) == baseline


def test_labels_persisted_as_text_are_refused_not_scored_as_one_class(small, baseline):
    df, probs = small
    # Positive control: the same frame with numeric labels scores.
    assert _evaluate(df, probs) == baseline
    # "1" and "0" are neither 1 nor 0, so every row is refused, by the label
    # check that names the offending values.
    as_text = df.assign(label=df["label"].astype(str))
    with pytest.raises(
        ValueError,
        match=r"^confound: 200 row\(s\) of 'label' are neither 0 nor 1 \(e\.g\. \['1', '0'\]\)\.",
    ):
        _evaluate(as_text, probs)


def test_ids_that_csv_parsing_collapses_are_refused_as_duplicates(small, baseline):
    # "0007" and "7" are two ids on disk. read_csv's default parse makes both
    # the integer 7, and a probability looked up by id would then belong to
    # either row. The duplicate-id guard is what catches it.
    df, probs = small
    ids = [f"{i:04d}" for i in range(len(df))]
    ids[100] = "7"  # beside "0007" at row 7
    renamed = df.assign(id=ids)
    by_id = dict(zip(ids, (probs[g] for g in df["id"])))
    text = _csv(renamed).getvalue()

    collapsed = _read_csv(io.StringIO(text))
    assert collapsed["id"].tolist().count(7) == 2
    with pytest.raises(ValueError, match=r"^confound: 1 duplicate id\(s\) in column 'id'"):
        _evaluate(collapsed, {int(k): v for k, v in by_id.items()})

    # Positive control: read as text, the ids stay distinct and the frame
    # scores exactly as the in-memory one.
    kept = _read_csv(io.StringIO(text), dtype={"id": str})
    assert kept["id"].tolist() == ids
    assert _evaluate(kept, by_id) == _evaluate(renamed, by_id)
    assert _evaluate(kept, by_id).ci == baseline.ci


def test_probabilities_from_json_keep_str_ids_and_refuse_int_ids_turned_into_str(small, baseline):
    df, probs = small
    # str ids survive a JSON round trip unchanged.
    assert _evaluate(df, json.loads(json.dumps(probs))) == baseline

    # int ids do not: JSON object keys are always strings, so every lookup
    # misses. That must be a refusal naming the cause, never a guess.
    int_df = df.assign(id=range(len(df)))
    int_probs = {i: probs[g] for i, g in zip(int_df["id"], df["id"])}
    from_json = json.loads(json.dumps(int_probs))
    assert set(from_json) == {str(i) for i in range(len(df))}
    with pytest.raises(
        ValueError,
        match=r"^confound: 80 evaluated ids have no probability \(e\.g\. \[0, 1, 2\]\)",
    ):
        _evaluate(int_df, from_json)
    # Positive control: the same probabilities re-keyed by int score exactly.
    assert _evaluate(int_df, {int(k): v for k, v in from_json.items()}).ci == baseline.ci


def test_batches_appended_from_separate_files_score_as_one_frame(small):
    # Two batch files, each holding positives and negatives and each read with
    # its own 0..99 index, appended without ignore_index: every index label
    # occurs twice, among the positives too. Nothing may be looked up by it.
    df, probs = small
    is_pos = df["label"] == 1
    first = pd.concat([df[is_pos].iloc[:20], df[~is_pos].iloc[:80]])
    second = pd.concat([df[is_pos].iloc[20:], df[~is_pos].iloc[80:]])
    appended = pd.concat(
        [
            _read_csv(_csv(first), dtype={"id": str}),
            _read_csv(_csv(second), dtype={"id": str}),
        ]
    )
    assert appended.index.tolist() == list(range(100)) * 2
    assert appended[appended["label"] == 1].index.tolist() == list(range(20)) * 2
    # The same rows in the same order under a fresh index: the only difference
    # is the duplicated labels.
    fresh = appended.reset_index(drop=True)
    result = _evaluate(appended, probs)
    assert result == _evaluate(fresh, probs)
    assert (result.n_positives, result.n_matched_negatives) == (40, 40)

    # Control: the same batch file appended twice is refused, not double-counted.
    twice = pd.concat([appended, _read_csv(_csv(second), dtype={"id": str})])
    with pytest.raises(ValueError, match=r"^confound: 100 duplicate id\(s\) in column 'id'"):
        _evaluate(twice, probs)


# ------------------------------------------------------------ results kept between runs


def _every_result_type(small):
    """One real instance of every frozen result type, from its own producer."""
    df, probs = small
    y = df["label"].to_numpy()
    p = np.array([probs[g] for g in df["id"]])
    rng = np.random.default_rng(0)
    p_other = p + rng.normal(0, 0.5, len(p))
    pos = df[df["label"] == 1][["gc", "other"]].to_numpy()
    neg = df[df["label"] == 0][["gc", "other"]].to_numpy()
    match = match_negatives(pos, list(range(len(neg))), neg, caliper=0.5)
    return {
        "AurocCI": bootstrap_auroc(y, p, n=200),
        "MatchResult": match,
        "BalanceReport": balance_report(
            pos, neg, pos[match.matched_positions], neg[match.matched_ids]
        ),
        "ConfoundResult": _evaluate(df, probs, ("gc", "other")),
        "AblationResult": ablation_control(y, p, p_other, n=200),
        "DeltaResult": paired_delta_auroc(y, p_other, p, n=200),
        "GroupedDelta": grouped_delta_ci(p, p_other, np.arange(len(p)) % 8, n=200),
        "ShuffleResult": dinucleotide_shuffle("ACGTACGTTGCAACGTTTGCAGGCATACG", 1),
        "ControlSpan": sample_control_span(100, 10, [(0, 50)], np.random.RandomState(0)),
    }


def test_every_result_type_survives_a_pickle_round_trip_field_for_field(small):
    results = _every_result_type(small)
    assert len(results) == 9
    for name, result in results.items():
        loaded = pickle.loads(pickle.dumps(result))
        assert type(loaded) is type(result), name
        assert loaded == result, name
        # Control: the equality used above sees a one-field change.
        first = dataclasses.fields(result)[0].name
        changed = dataclasses.replace(result, **{first: _another_value(getattr(result, first))})
        assert changed != result, name
    loaded = pickle.loads(pickle.dumps(results["ConfoundResult"]))
    assert format_battery({"gc+other": loaded}, ANCHOR) == format_battery(
        {"gc+other": results["ConfoundResult"]}, ANCHOR
    )


def _another_value(value):
    if isinstance(value, str):
        return value + "x"
    if isinstance(value, list):
        return [*value, None]
    return value + 1


def test_a_result_written_as_json_reads_back_and_a_corrupted_record_is_refused(baseline):
    record = dataclasses.asdict(baseline)
    # Every field is a plain Python value: strict JSON takes it without a
    # `default=` hook and without NaN or Infinity.
    text = json.dumps(record, allow_nan=False)
    back = json.loads(text)
    assert back == record
    assert AurocCI(**back["ci"]) == baseline.ci
    assert verdict(AurocCI(**back["ci"]), ANCHOR) == baseline.verdict

    # A record whose interval bounds were swapped on disk does not construct.
    corrupt = dict(back["ci"], lo=back["ci"]["hi"], hi=back["ci"]["lo"])
    assert corrupt["lo"] > corrupt["hi"]
    with pytest.raises(ValueError, match=r"^AurocCI needs finite values with lo <= hi"):
        AurocCI(**corrupt)


def _state_without_init(cls, **fields):
    """An instance carrying `fields` as its state, built without running __init__.

    Pickled, this is byte-for-byte what a version of the class without the
    __post_init__ check writes (0.3.x had none: #16, #42 added it), and what a
    cache file edited or damaged on disk holds: pickle stores the class by name
    and the instance __dict__.
    """
    obj = object.__new__(cls)
    for name, value in fields.items():
        object.__setattr__(obj, name, value)
    return obj


def test_valid_intervals_round_trip_through_pickle_and_swapped_ones_do_not_construct():
    # The controls for the two xfails below, kept out of their bodies: a strict
    # xfail passes on ANY failure of its raises= type, so a control inside one
    # that broke would read as the known defect.
    good = AurocCI(0.52, 0.45, 0.60)
    assert pickle.loads(pickle.dumps(good)) == good
    assert verdict(good, 0.7) != INVERTED
    knockout, control = GroupedDelta(0.2, -0.1, 0.4, 8), GroupedDelta(0.0, -0.05, 0.05, 8)
    assert pickle.loads(pickle.dumps(knockout)) == knockout
    assert confirm_knockout(knockout, control) == NOT_CONFIRMED
    # The same swapped values the xfails load are refused at construction.
    with pytest.raises(ValueError, match=r"^AurocCI needs finite values with lo <= hi"):
        AurocCI(0.52, 0.60, 0.45)
    with pytest.raises(ValueError, match=r"^GroupedDelta needs finite values with lo <= hi"):
        GroupedDelta(0.2, 0.4, -0.1, 8)


# raises=pytest.fail.Exception pins each of these to "DID NOT RAISE": loading
# succeeded. Any other exception (a fix raising another message, a TypeError
# from the load) fails the test instead of passing as the known defect.
@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason=(
        "AurocCI's finite/lo<=hi invariant (metrics.py:43) runs only in __init__; "
        "pickle.loads restores a swapped interval that verdict() then calls 'inverted'"
    ),
)
def test_a_pickled_auroc_interval_from_before_the_invariant_is_refused_on_load():
    swapped = pickle.dumps(_state_without_init(AurocCI, point=0.52, lo=0.60, hi=0.45))
    with pytest.raises(ValueError, match=r"^AurocCI needs finite values with lo <= hi"):
        pickle.loads(swapped)


@pytest.mark.xfail(
    strict=True,
    raises=pytest.fail.Exception,
    reason=(
        "GroupedDelta's finite/lo<=hi invariant (sequence.py:304) runs only in __init__; "
        "pickle.loads restores a swapped interval that confirm_knockout() confirms"
    ),
)
def test_a_pickled_grouped_delta_from_before_the_invariant_is_refused_on_load():
    swapped = pickle.dumps(_state_without_init(GroupedDelta, mean=0.2, lo=0.4, hi=-0.1, n_groups=8))
    with pytest.raises(ValueError, match=r"^GroupedDelta needs finite values with lo <= hi"):
        pickle.loads(swapped)


def test_a_result_with_only_continuous_confounds_equals_its_round_trip_and_its_rerun(small):
    # Control for the xfail below, kept out of its body (see above).
    df, probs = small
    continuous = _evaluate(df, probs, ("gc", "other"))
    assert pickle.loads(pickle.dumps(continuous)) == continuous
    assert _evaluate(df, probs, ("gc", "other")) == continuous
    assert _evaluate(df, probs, ("gc",)) != continuous


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "balance_report stores float('nan') as the variance ratio of a 0/1 confound "
        "(balance.py:220), so a ConfoundResult != its own pickle round trip or a rerun"
    ),
)
def test_a_result_with_a_binary_confound_equals_its_own_pickle_round_trip(small):
    # A cache check "is the stored result the one this run computes?" says no
    # for the identical computation, whether stored by pickle or recomputed.
    # No precondition on the NaN here: a fix that stores something else must
    # XPASS, not fail early and pass as this defect.
    df, probs = small
    with_flag = df.assign(cpg=(df["gc"] > 0.5).astype(int))
    result = _evaluate(with_flag, probs, ("gc", "cpg"))
    assert pickle.loads(pickle.dumps(result)) == result
    assert _evaluate(with_flag, probs, ("gc", "cpg")) == result


_CHILD = """
import pickle, sys
sys.path.insert(0, "."); sys.path.insert(0, "tests")
from test_battery import _frame
from confound_controls import evaluate_confound
df, probs = _frame(n_pos=40, n_neg=160, seed=1)
r = evaluate_confound(df, probs, ["gc", "other"], 0.8, bootstrap_n=200, max_smd=None)
with open(sys.argv[1], "wb") as fh:
    pickle.dump(r, fh)
"""


def test_a_result_pickled_by_another_process_equals_this_process_result(small, tmp_path):
    # ids are str, so anything iterating a set of them would order it by the
    # per-process hash seed. Two children with different seeds write to disk;
    # this process reads both back.
    df, probs = small
    here = _evaluate(df, probs, ("gc", "other"))
    loaded = []
    for hash_seed in ("1", "2"):
        out = tmp_path / f"result-{hash_seed}.pkl"
        subprocess.run(
            [sys.executable, "-c", _CHILD, str(out)],
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            check=True,
            capture_output=True,
        )
        loaded.append(pickle.loads(out.read_bytes()))
    assert loaded[0] == here
    assert loaded[1] == here
    # Control: the comparison is not vacuous; another confound set differs.
    assert loaded[0] != _evaluate(df, probs, ("other",))


def test_a_shuffle_seed_persisted_as_a_float_shuffles_as_the_int_it_was():
    # A seed written to JSON by another tool, or to a CSV column that also
    # holds a NaN, comes back as 7.0. random.Random hashes it to 7, and the
    # retry arithmetic (base + 7919 * k) must keep it there too. On this
    # input seed 4 shuffles on the first attempt and 1, 3, 7, 8 only after
    # retries; on "ACG"*40+"T" seed 1 exhausts all 50 attempts.
    seq = "ACGGTCAGTTGCAACGCTTGCAGGCAACGAGCAGCAGCAT"
    seeds = (4, 1, 3, 7, 8)
    assert [dinucleotide_shuffle(seq, s).attempts for s in seeds] == [1, 5, 4, 22, 6]
    for seed in seeds:
        as_int = dinucleotide_shuffle(seq, seed)
        assert as_int.changed, seed
        assert dinucleotide_shuffle(seq, float(seed)) == as_int, seed
        assert dinucleotide_shuffle(seq, np.float64(seed)) == as_int, seed
    assert dinucleotide_shuffle(seq, 7.0).sequence == "AACAATGCGTCAGCTTTGCAGCAGCGGGCGACACAGCAGT"
    exhausted = dinucleotide_shuffle("ACG" * 40 + "T", 1)
    assert (exhausted.changed, exhausted.attempts) == (False, 50)
    assert dinucleotide_shuffle("ACG" * 40 + "T", 1.0) == exhausted
    flanked = "TTTT" + seq + "GGGG"
    assert knockout_span(flanked, 4, 44, 7.0) == knockout_span(flanked, 4, 44, 7)
    # Control: a different seed is a different shuffle, so equality above means something.
    assert dinucleotide_shuffle(seq, 7.0).sequence != dinucleotide_shuffle(seq, 8).sequence


# --------------------------------------------------------------------- bench/ on disk

BENCH_RUN = ROOT / "bench" / "run.py"
needs_bench = pytest.mark.skipif(
    not BENCH_RUN.exists(),
    reason="bench/ is not in this tree (mutmut's mutants/ copies only the package and tests)",
)


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("_audit_bench_run", BENCH_RUN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_bench
def test_render_only_rebuilds_the_committed_tables_from_results_json(bench, tmp_path, monkeypatch):
    committed_json = (ROOT / "bench" / "results.json").read_text()
    committed_md = (ROOT / "bench" / "results.md").read_text()
    (tmp_path / "results.json").write_text(committed_json)
    monkeypatch.setattr(bench, "BENCH", tmp_path)  # nothing under the repo is written

    assert bench.main(["--render-only", "--no-doc"]) == 0
    assert (tmp_path / "results.md").read_text() == committed_md
    # BENCHMARK.md carries the same tables between its markers.
    md = bench.render(json.loads(committed_json))
    doc = (ROOT / "BENCHMARK.md").read_text()
    assert doc.count(bench.BEGIN) == 1 and doc.count(bench.END) == 1
    assert doc.split(bench.BEGIN)[1].split(bench.END)[0] == f"\n{md}\n"

    # A results.json cut short by an interrupted write is refused before
    # results.md is touched, so the last good tables survive.
    (tmp_path / "results.json").write_text(committed_json[: len(committed_json) // 2])
    with pytest.raises(json.JSONDecodeError):
        bench.main(["--render-only", "--no-doc"])
    assert (tmp_path / "results.md").read_text() == committed_md


@needs_bench
def test_results_csv_holds_exactly_the_classifier_rows_of_results_json():
    res = json.loads((ROOT / "bench" / "results.json").read_text())
    with open(ROOT / "bench" / "results.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    fields = ["scenario", "seed", "tool", "question", "answer", "score", "seconds"]
    assert list(rows[0]) == fields
    assert len(rows) == len(res["classifier"]) == 320
    expected = [{k: "" if r[k] is None else str(r[k]) for k in fields} for r in res["classifier"]]
    assert rows == expected
    # Control: the comparison sees a single changed answer.
    expected[0]["answer"] += "x"
    assert rows != expected


@needs_bench
def test_update_doc_rewrites_only_the_generated_block_and_refuses_a_doc_without_markers(
    bench, tmp_path, monkeypatch
):
    monkeypatch.setattr(bench, "ROOT", tmp_path)
    doc = tmp_path / "BENCHMARK.md"
    head, tail = "# Bench\n\nprose\n", "\n\n## After\nmore prose\n"
    doc.write_text(f"{head}{bench.BEGIN}\nold tables\n{bench.END}{tail}")

    bench.update_doc("| new | table |")
    want = f"{head}{bench.BEGIN}\n| new | table |\n{bench.END}{tail}"
    assert doc.read_text() == want
    bench.update_doc("| new | table |")  # a second run changes nothing
    assert doc.read_text() == want

    # A doc whose end marker was lost is refused, and not truncated.
    broken = f"{head}{bench.BEGIN}\nold tables\n{tail}"
    doc.write_text(broken)
    with pytest.raises(ValueError, match="not enough values to unpack"):
        bench.update_doc("| new | table |")
    assert doc.read_text() == broken


@needs_bench
def test_read_fasta_reads_the_committed_plasmid_and_crlf_files(bench, tmp_path):
    seq = bench.read_fasta(ROOT / "bench" / "data" / "NC_005816.fna")
    assert len(seq) == 9609
    assert set(seq) == set("ACGT")
    assert seq[:12] == "TGTAACGAACGG"

    (tmp_path / "crlf.fna").write_bytes(b">rec x\r\nACGT\r\nacgg\r\n")
    assert bench.read_fasta(tmp_path / "crlf.fna") == "ACGTACGG"
    # Control: a file with no header is read as all sequence.
    (tmp_path / "bare.fna").write_text("ACGT\nTT\n")
    assert bench.read_fasta(tmp_path / "bare.fna") == "ACGTTT"
    # Control for the BOM xfail below: the same file without a BOM.
    (tmp_path / "plain.fna").write_text(">rec x\nACGT\nacgt\n", encoding="utf-8")
    assert bench.read_fasta(tmp_path / "plain.fna") == "ACGTACGT"


@needs_bench
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "bench read_fasta (bench/run.py:591) keeps a UTF-8 BOM, so the header line "
        "of a BOM-prefixed FASTA is read as sequence"
    ),
)
def test_read_fasta_skips_the_header_of_a_file_saved_with_a_byte_order_mark(bench, tmp_path):
    bom = tmp_path / "bom.fna"
    bom.write_bytes(b"\xef\xbb\xbf>rec x\nACGT\nacgt\n")
    # Today: '\ufeff>REC XACGTACGT', header and all, handed to the shufflers.
    assert bench.read_fasta(bom) == "ACGTACGT"


@needs_bench
def test_mlconfound_jobs_reach_the_worker_and_come_back_in_order(bench, tmp_path, monkeypatch):
    # run_mlconfound writes jobs to an npz, starts mlconfound_worker.py in
    # another interpreter, and reads its JSON. The real mlconfound needs its own
    # venv (bench/setup.sh), so the worker runs in-process here with a stand-in
    # test that records what it was given; the files in between are real.
    spec = importlib.util.spec_from_file_location(
        "_audit_mlconfound_worker", ROOT / "bench" / "mlconfound_worker.py"
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    seen = []

    def partial_confound_test(y, yhat, c, *, random_state, **_):
        seen.append((y.copy(), yhat.copy(), c.copy(), random_state))
        return type("Result", (), {"p": float(yhat.sum())})()

    stats = type(sys)("mlconfound.stats")
    stats.partial_confound_test = partial_confound_test
    monkeypatch.setitem(sys.modules, "mlconfound", type(sys)("mlconfound"))
    monkeypatch.setitem(sys.modules, "mlconfound.stats", stats)
    monkeypatch.setattr(worker.metadata, "version", lambda dist: f"{dist} 0-standin")

    returncodes = []

    def run(argv, **_):
        assert argv[1:3] == ["-I", str(ROOT / "bench" / "mlconfound_worker.py")]
        code = returncodes.pop(0)
        if code == 0:
            worker.main(argv[3], argv[4])
        return subprocess.CompletedProcess(argv, code, "", "boom from the worker")

    monkeypatch.setattr(bench.subprocess, "run", run)

    rng = np.random.default_rng(3)
    jobs = [
        (rng.integers(0, 2, 30), rng.normal(size=30), rng.normal(size=30), 100 + k)
        for k in range(12)  # past 10: an npz enumerated by sorted name would give y_10 before y_2
    ]
    returncodes.append(0)
    out = bench.run_mlconfound(jobs)
    assert out["version"] == "mlconfound 0-standin"
    assert [r["p"] for r in out["results"]] == [float(j[1].sum()) for j in jobs]
    assert len(seen) == 12
    for (y, yhat, c, seed), (sy, syhat, sc, sseed) in zip(jobs, seen):
        assert np.array_equal(sy, y) and np.array_equal(syhat, yhat) and np.array_equal(sc, c)
        assert sseed == seed and type(sseed) is int

    # Control: a worker that exits non-zero is reported with its stderr.
    returncodes.append(1)
    with pytest.raises(RuntimeError, match="^mlconfound_worker failed: boom from the worker$"):
        bench.run_mlconfound(jobs[:1])

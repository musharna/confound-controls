"""Head-to-head benchmark: confound-controls against live alternatives.

Run `bash bench/run.sh` (it builds the environment, then calls this file). It
writes bench/results.json and bench/results.md and rewrites the generated block
of BENCHMARK.md. Nothing is cached from an earlier run: every number in the
tables comes from the tools as they are installed when this file runs.

Correctness is measured against an answer known before any tool runs:

* synthetic scenarios where the classifier score is built from the label, the
  confound, or both, so whether its signal survives a control for the confound
  -- and whether it depends on the confound at all -- is known by construction;
* the lalonde data with MatchIt's own output (tests/data), the reference
  implementation, re-checked here against MatchIt run live;
* dinucleotide shuffles, where the answer (exact dinucleotide counts, and a
  uniform draw over every sequence that has them) is computed by enumeration.

A tool that is missing is reported as missing with the reason, never scored.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import importlib
import itertools
import json
import multiprocessing
import os
import platform
import random
import shutil
import signal
import statistics
import subprocess  # nosec B404 - only Rscript and the bench venv python run; argv lists and no shell
import sys
import tempfile
import time
import warnings
from collections import Counter
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sstats
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
sys.path.insert(0, str(ROOT / "tests"))  # the repo's own fixtures, used as-is

from test_balance import COVARIATES, confounded_frame
from test_battery import _frame

import confound_controls as cc

ALPHA = 0.05
SURVIVES = {cc.ROBUST, cc.PARTIAL}
DRIVEN_LIKE = {cc.DRIVEN, cc.INVERTED}

# Truth, by construction, for the two questions a tool can answer:
#   survives:   does the classifier's signal survive a control for gc?
#   depends:    do the predictions depend on gc beyond what the label explains?
SCENARIOS = {
    "vacuous": {
        "about": "150 pos / 150 neg; score = gc only; gc separates classes",
        "survives": False,
        "depends": True,
    },
    "imbalance": {
        "about": "300 pos / 900 neg, gc shifted 2 SD; score = logistic(gc)",
        "survives": False,
        "depends": True,
    },
    "signal": {
        "about": "150 pos / 600 neg; score = label + noise, independent of gc",
        "survives": True,
        "depends": False,
    },
    "mixed": {
        "about": "150 pos / 600 neg; score = label + noise + gc term",
        "survives": True,
        "depends": True,
    },
}


def build_scenario(name: str, seed: int):
    """(frame, {id: score}, gc array) for one scenario and seed."""
    if name == "vacuous":
        df, probs = _frame(n_pos=150, n_neg=150, seed=seed, confound_drives=True)
    elif name == "imbalance":
        df, probs, _ = confounded_frame(seed=seed)
    elif name == "signal":
        df, probs = _frame(n_pos=150, n_neg=600, seed=seed, confound_drives=False)
    elif name == "mixed":
        df, _ = _frame(n_pos=150, n_neg=600, seed=seed, confound_drives=False)
        rng = np.random.default_rng(10_000 + seed)
        gc = df["gc"].to_numpy()
        score = df["label"].to_numpy() + rng.normal(0, 0.35, len(df)) + (gc - gc.mean()) / gc.std()
        probs = dict(zip(df["id"], score))
    else:
        raise ValueError(name)
    return df[["id", "label", "gc"]].copy(), probs


# --------------------------------------------------------------------------- tools


def versions() -> dict:
    out = {"python": platform.python_version()}
    for dist in (
        "confound-controls",
        "causalml",
        "psmpy",
        "ushuffle",
        "numpy",
        "scipy",
        "pandas",
        "scikit-learn",
    ):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    out["R"] = r_version()
    return out


def r_version() -> str | None:
    rscript = shutil.which("Rscript")
    if rscript is None:
        return None
    res = subprocess.run(  # nosec B603 - constant argv and no shell
        [
            rscript,
            "-e",
            (
                'cat(R.version$major, ".", R.version$minor, " (MatchIt ", '
                'as.character(packageVersion("MatchIt")), ")", sep = "")'
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else None


def availability() -> dict:
    """Which tool can run here; for one that cannot, why not."""
    out = {}
    for mod in ("causalml.match", "psmpy", "ushuffle"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                importlib.import_module(mod)
            out[mod.split(".")[0]] = None
        # Any exception, not only ImportError: an installed package can fail on
        # import with anything (a C extension built against another numpy raises
        # ValueError). Reported as the reason the tool was not run.
        except Exception as exc:  # noqa: BLE001 - an import may raise anything; each is reported
            out[mod.split(".")[0]] = f"import failed: {type(exc).__name__}: {exc}"
    out["MatchIt"] = None if r_version() else "Rscript or the MatchIt R package not found"
    out["mlconfound"] = (
        mlconfound_import_error()
        if MLCONFOUND_PY.exists()
        else f"{MLCONFOUND_PY.relative_to(ROOT)} not found; run bench/setup.sh"
    )
    return out


# What mlconfound_worker.py imports, run in the interpreter it runs in.
_MLCONFOUND_PROBE = (
    "import warnings; warnings.simplefilter('ignore'); "
    "from mlconfound.stats import partial_confound_test; "
    "from importlib import metadata; metadata.version('mlconfound')"
)


def mlconfound_import_error() -> str | None:
    """None if MLCONFOUND_PY can import what the worker needs; else why it cannot.

    The interpreter existing is not enough: bench/setup.sh creates the venv
    before installing into it, so a failed install leaves one without mlconfound."""
    try:
        res = subprocess.run(  # nosec B603 - argv built from repo paths and no shell
            [str(MLCONFOUND_PY), "-I", "-c", _MLCONFOUND_PROBE],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:  # exists but cannot be executed
        return f"cannot run {MLCONFOUND_PY.name}: {type(exc).__name__}: {exc}; run bench/setup.sh"
    if res.returncode == 0:
        return None
    last = (res.stderr.strip().splitlines() or [f"exit status {res.returncode}"])[-1]
    return f"import failed: {last}; run bench/setup.sh"


MLCONFOUND_PY = BENCH / ".venv-mlconfound" / "bin" / "python"


def run_mlconfound(jobs):
    """partial_confound_test on each (y, yhat, c, seed), in mlconfound's own environment."""
    with tempfile.TemporaryDirectory() as tmp:
        arrays = {}
        for k, (y, yhat, c, seed) in enumerate(jobs):
            arrays |= {f"y_{k}": y, f"yhat_{k}": yhat, f"c_{k}": c, f"seed_{k}": seed}
        np.savez(Path(tmp) / "jobs.npz", **arrays)
        out = Path(tmp) / "out.json"
        res = subprocess.run(  # nosec B603 - argv built from repo paths and no shell
            [
                str(MLCONFOUND_PY),
                "-I",
                str(BENCH / "mlconfound_worker.py"),
                str(Path(tmp) / "jobs.npz"),
                str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"mlconfound_worker failed: {res.stderr.strip()[-400:]}")
        return json.loads(out.read_text())


def run_matchit(df, treat, covs, caliper, distance="glm"):
    """One matchit() call in R. Returns pairs, distance, balance, warnings, seconds."""
    rscript = shutil.which("Rscript")
    with tempfile.TemporaryDirectory() as tmp:
        infile = Path(tmp) / "in.csv"
        df.to_csv(infile, index=False)
        prefix = str(Path(tmp) / "out")
        res = subprocess.run(  # nosec B603 - argv built from repo paths and no shell
            [
                rscript,
                str(BENCH / "matchit.R"),
                str(infile),
                prefix,
                treat,
                "none" if caliper is None else str(caliper),
                distance,
                *covs,  # one argument each: a name may hold any character, ',' included
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"matchit.R failed: {res.stderr.strip()[-400:]}")
        pairs = pd.read_csv(prefix + "_pairs.csv", dtype=str)
        dist = pd.read_csv(prefix + "_distance.csv")
        dist["id"] = dist["id"].astype(str)
        bal = pd.read_csv(prefix + "_balance.csv")
        warns = [w for w in Path(prefix + "_warnings.txt").read_text().splitlines() if w]
        seconds = float(Path(prefix + "_seconds.txt").read_text())
    pairs = pairs.dropna()
    return {
        "pairs": list(zip(pairs["treated"], pairs["control"])),
        "distance": dict(zip(dist["id"], dist["distance"])),
        "balance": dict(zip(bal["term"], bal["smd"])),
        "warnings": warns,
        "seconds": seconds,
    }


def causalml_match(df, treat, covs, seed, *, score=None, shuffle=True, caliper=0.2):
    """causalml's documented flow: compute_propensity_score, then NearestNeighborMatch.

    With `score` given (a column already in df) the propensity step is skipped,
    which isolates the matcher from the model."""
    from causalml.match import NearestNeighborMatch
    from causalml.propensity import compute_propensity_score

    data = df.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if score is None:
            np.random.seed(seed)
            pihat, _ = compute_propensity_score(
                X=data[covs].to_numpy(dtype=float), treatment=data[treat].to_numpy()
            )
            data["pihat"] = pihat
            score = "pihat"
        nnm = NearestNeighborMatch(
            caliper=caliper, replace=False, shuffle=shuffle, random_state=seed
        )
        matched = nnm.match(data=data, treatment_col=treat, score_cols=[score])
    pairs = [
        (data.loc[f, "id"], data.loc[t, "id"])
        for f, t in zip(nnm.matched_indexes_["from"], nnm.matched_indexes_["to"])
    ]
    return pairs, matched, data[score].to_numpy()


def psmpy_match(df, treat, covs, seed=0, *, caliper=None, logit=None):
    """psmpy's documented flow: PsmPy(...).logistic_ps(balance=True), kdtree_matched.

    With `logit` given ({id: value}) psmpy's own model is replaced by it after
    fitting, which isolates the matcher from the model."""
    from psmpy import PsmPy

    data = df[["id", treat, *covs]].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        psm = PsmPy(data, treatment=treat, indx="id", exclude=[], seed=seed)
        psm.logistic_ps(balance=True)
        if logit is not None:
            psm.predicted_data["propensity_logit"] = psm.predicted_data["id"].map(logit)
        psm.kdtree_matched(matcher="propensity_logit", replacement=False, caliper=caliper)
    m = psm.matched_ids
    pairs = [(a, b) for a, b in zip(m["id"], m["matched_ID"]) if isinstance(b, str)]
    own_logit = dict(zip(psm.predicted_data["id"], psm.predicted_data["propensity_logit"]))
    return pairs, own_logit


# --------------------------------------------------------------- shared scoring


def matched_answer(df, probs, pairs, anchor, seed):
    """The survives-question answer for a matched set, with this repo's verdict rule.

    Applying one rule to every tool's matched set isolates what differs between
    tools -- which pairs they chose -- from how an interval is read."""
    if not pairs:
        return {"answer": "no pairs", "auroc": None, "max_smd": None, "n_pairs": 0}
    ids = [i for pair in pairs for i in pair]
    sub = df.set_index("id").loc[ids]
    y = sub["label"].to_numpy()
    p = np.array([probs[i] for i in ids])
    ci = cc.bootstrap_auroc(y, p, n=2000, seed=seed)
    v = cc.verdict(ci, anchor)
    pos = df[df["label"] == 1][["gc"]].to_numpy()
    neg = df[df["label"] == 0][["gc"]].to_numpy()
    smd = cc.standardized_mean_differences(
        sub[sub["label"] == 1][["gc"]].to_numpy(),
        sub[sub["label"] == 0][["gc"]].to_numpy(),
        reference=(pos, neg),
    )
    return {
        "answer": v,
        "auroc": ci.point,
        "max_smd": float(np.max(np.abs(smd))),
        "n_pairs": len(pairs),
    }


def score_survives(answer: str, truth: bool) -> str:
    if answer.startswith("refused") or answer in {"no pairs", "error"}:
        return "no answer"
    if answer in SURVIVES:
        return "correct" if truth else "wrong"
    if answer in DRIVEN_LIKE:
        return "wrong" if truth else "correct"
    return "no answer"  # inconclusive


def timed(fn, *args, **kwargs):
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - t0


def attempt(fn, *args, **kwargs):
    """timed(), but a competitor's exception becomes a reported result, not a crash.

    Returns (output or None, seconds, error text or None)."""
    t0 = time.perf_counter()
    try:
        out = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - a competitor may raise anything; each is reported
        return None, time.perf_counter() - t0, f"{type(exc).__name__}: {str(exc)[:80]}"
    return out, time.perf_counter() - t0, None


# ------------------------------------------------------- task 1: classifier level


def record(rows, scen, seed, tool, question, answer, seconds, **extra):
    """Append one survives-question result, scored against the scenario's truth."""
    rows.append(
        {
            "scenario": scen,
            "seed": seed,
            "tool": tool,
            "question": question,
            "answer": answer,
            "score": score_survives(answer, SCENARIOS[scen]["survives"]),
            "seconds": seconds,
            **extra,
        }
    )


def task_classifier(seeds, avail):
    rows = []
    ml_jobs = []
    ml_version = None
    for scen, seed in itertools.product(SCENARIOS, seeds):
        df, probs = build_scenario(scen, seed)
        y = df["label"].to_numpy()
        p = np.array([probs[i] for i in df["id"]])
        anchor = float(roc_auc_score(y, p))
        add = functools.partial(record, rows, scen, seed)

        # Negative control for the scorer: no control at all. It must score
        # "wrong" wherever the truth is "does not survive", or the scoring
        # cannot tell a control from its absence.
        ci, secs = timed(cc.bootstrap_auroc, y, p, n=2000, seed=seed)
        add(
            "no control (unmatched AUROC)", "survives", cc.verdict(ci, anchor), secs, auroc=ci.point
        )

        for label, kw in (
            ("confound-controls default", {}),
            ("confound-controls caliper=0.2", {"caliper": 0.2}),
        ):
            try:
                res, secs = timed(cc.evaluate_confound, df, probs, ["gc"], anchor, name="gc", **kw)
                add(
                    label,
                    "survives",
                    res.verdict,
                    secs,
                    auroc=res.ci.point,
                    max_smd=res.balance.max_abs_smd_after,
                    n_pairs=res.n_positives,
                )
            except ValueError as exc:
                msg = str(exc)
                why = (
                    "vacuous match"
                    if "entire negative pool" in msg
                    else "imbalanced"
                    if "did not balance" in msg
                    else msg[:60]
                )
                add(label, "survives", f"refused ({why})", None)

        if avail["MatchIt"] is None:
            for label, cal in (("MatchIt default", None), ("MatchIt caliper=0.2", 0.2)):
                t0 = time.perf_counter()
                mi = run_matchit(df, "label", ["gc"], cal)
                wall = time.perf_counter() - t0
                ans, boot = timed(matched_answer, df, probs, mi["pairs"], anchor, seed)
                add(
                    label,
                    "survives",
                    ans.pop("answer"),
                    mi["seconds"] + boot,
                    wall_seconds=wall + boot,
                    warned=bool(mi["warnings"]),
                    **ans,
                )

        for tool, fn in (("causalml default", causalml_match), ("psmpy default", psmpy_match)):
            if avail[tool.split()[0]] is not None:
                continue
            out, secs, err = attempt(fn, df, "label", ["gc"], seed)
            if err:
                add(tool, "survives", "error", secs, error=err)
                continue
            ans, boot = timed(matched_answer, df, probs, out[0], anchor, seed)
            add(tool, "survives", ans.pop("answer"), secs + boot, **ans)

        ml_jobs.append((scen, seed, (y, p, df["gc"].to_numpy(), seed)))
        print(f"  classifier: {scen} seed {seed} done", flush=True)

    if avail["mlconfound"] is None:
        out = run_mlconfound([job for _, _, job in ml_jobs])
        ml_version = out["version"]
        for (scen, seed, _), r in zip(ml_jobs, out["results"]):
            depends = r["p"] < ALPHA
            rows.append(
                {
                    "scenario": scen,
                    "seed": seed,
                    "tool": "mlconfound partial_confound_test",
                    "question": "depends",
                    "answer": depends,
                    "score": "correct" if depends == SCENARIOS[scen]["depends"] else "wrong",
                    "seconds": r["seconds"],
                    "p_value": r["p"],
                }
            )
        print("  classifier: mlconfound done", flush=True)
    return rows, ml_version


# ---------------------------------------------------------------- task 2: lalonde


def task_lalonde(avail):
    df = pd.read_csv(ROOT / "tests" / "data" / "lalonde.csv")
    ref_pairs = pd.read_csv(ROOT / "tests" / "data" / "lalonde_matchit_pairs.csv").dropna()
    ref = dict(zip(ref_pairs["treated"], ref_pairs["control"]))
    ref_logit = (
        pd.read_csv(ROOT / "tests" / "data" / "lalonde_matchit_logit.csv")
        .set_index("id")["logit"]
        .to_dict()
    )
    pos, neg = df[df.treat == 1], df[df.treat == 0]
    # MatchIt's summary() for this call (tests/test_balance.py, copied from R).
    from test_balance import MATCHIT_SMD_MATCHED

    def describe(tool, pairs, seconds, logit=None, note=""):
        got = dict(pairs)
        same = sum(1 for t, c in ref.items() if got.get(t) == c)
        cov = {i: tuple(row) for i, row in zip(df["id"], df[COVARIATES].to_numpy())}
        tied = sum(1 for t, c in ref.items() if t in got and cov[got[t]] == cov[c])
        ids_t = [t for t, _ in pairs]
        ids_c = [c for _, c in pairs]
        by = df.set_index("id")
        smd = cc.standardized_mean_differences(
            by.loc[ids_t, COVARIATES].to_numpy(),
            by.loc[ids_c, COVARIATES].to_numpy(),
            denominator="positives",
            reference=(pos[COVARIATES].to_numpy(), neg[COVARIATES].to_numpy()),
        )
        row = {
            "tool": tool,
            "n_pairs": len(pairs),
            "pairs_same_as_matchit": same,
            "pairs_same_or_tied": tied,
            "max_abs_smd_after": float(np.max(np.abs(smd))),
            "seconds": seconds,
            "note": note,
        }
        if logit is not None:
            ids = list(ref_logit)
            row["max_logit_diff_vs_matchit"] = float(
                np.max(
                    np.abs(
                        np.array([logit[i] for i in ids]) - np.array([ref_logit[i] for i in ids])
                    )
                )
            )
        return row

    rows = []
    if avail["MatchIt"] is None:
        mi = run_matchit(df, "treat", COVARIATES, 0.2)
        r = describe("MatchIt (live)", mi["pairs"], mi["seconds"], mi["distance"])
        r["smd_vs_matchit_summary"] = float(
            np.max(np.abs(np.array([mi["balance"][c] for c in COVARIATES]) - MATCHIT_SMD_MATCHED))
        )
        rows.append(r)

    (pl, nl), secs_logit = timed(
        cc.propensity_logit, pos[COVARIATES].to_numpy(), neg[COVARIATES].to_numpy()
    )
    logit = dict(zip(list(pos["id"]) + list(neg["id"]), np.r_[pl, nl]))
    res, secs = timed(
        cc.match_negatives,
        pos[COVARIATES].to_numpy(),
        neg["id"].tolist(),
        neg[COVARIATES].to_numpy(),
        method="propensity",
        caliper=0.2,
    )
    pairs = [(pos["id"].iloc[i], c) for i, c in zip(res.matched_positions, res.matched_ids)]
    r = describe("confound-controls propensity, caliper=0.2", pairs, secs, logit)
    rep = cc.balance_report(
        pos[COVARIATES].to_numpy(),
        neg[COVARIATES].to_numpy(),
        df.set_index("id").loc[[t for t, _ in pairs], COVARIATES].to_numpy(),
        df.set_index("id").loc[[c for _, c in pairs], COVARIATES].to_numpy(),
        denominator="positives",
    )
    r["smd_vs_matchit_summary"] = float(
        np.max(np.abs(np.array(rep.smd_after) - MATCHIT_SMD_MATCHED))
    )
    rows.append(r)

    if avail["causalml"] is None:
        (pairs, matched, pihat), secs = timed(causalml_match, df, "treat", COVARIATES, 0)
        own = dict(zip(df["id"], np.log(pihat / (1 - pihat))))
        r = describe("causalml default (own propensity model)", pairs, secs, own)
        from causalml.match import smd as cml_smd

        own_smd = [abs(cml_smd(matched[c], matched["treat"])) for c in COVARIATES]
        r["tool_reported_max_smd"] = float(max(own_smd))
        rows.append(r)
        # Same matcher fed MatchIt's logit, hardest positives first, no shuffle.
        srt = df.assign(logit=df["id"].map(ref_logit)).sort_values("logit", ascending=False)
        (pairs, _, _), secs = timed(
            causalml_match, srt, "treat", COVARIATES, 0, score="logit", shuffle=False
        )
        rows.append(
            describe(
                "causalml matcher on MatchIt's logit",
                pairs,
                secs,
                note="caliper is 0.2 x SD (ddof=0) of the logit",
            )
        )

    if avail["psmpy"] is None:
        (pairs, own), secs = timed(psmpy_match, df, "treat", COVARIATES)
        rows.append(describe("psmpy default (own model, no caliper)", pairs, secs, own))
        sd = float(np.std(list(ref_logit.values()), ddof=1))
        srt = df.assign(logit=df["id"].map(ref_logit)).sort_values("logit", ascending=False)
        (pairs, _), secs = timed(
            psmpy_match, srt, "treat", COVARIATES, caliper=0.2 * sd, logit=ref_logit
        )
        rows.append(
            describe(
                "psmpy matcher on MatchIt's logit, caliper=0.2 SD",
                pairs,
                secs,
                note="caliper passed in absolute units",
            )
        )
    return rows, {"reference_pairs": len(ref), "logit_seconds_confound_controls": secs_logit}


# ---------------------------------------------------------------- task 3: shuffle


def read_fasta(path: Path) -> str:
    # utf-8-sig: a byte order mark (Windows editors write one) is not part of line 1.
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return "".join(x.strip().upper() for x in lines if not x.startswith(">"))


def eulerian_sequences(seq: str) -> set:
    """Every sequence with seq's first base and exact dinucleotide counts.

    Depth-first over the dinucleotide multigraph: the known answer for the
    uniformity check, computed without either shuffler."""
    edges = Counter(seq[i : i + 2] for i in range(len(seq) - 1))
    out = set()

    def walk(cur, path, left):
        if left == 0:
            out.add("".join(path))
            return
        for e in [e for e in edges if e[0] == cur and edges[e] > 0]:
            edges[e] -= 1
            path.append(e[1])
            walk(e[1], path, left - 1)
            path.pop()
            edges[e] += 1

    walk(seq[0], [seq[0]], len(seq) - 1)
    return out


def cc_shuffle(seq, seed):
    r = cc.dinucleotide_shuffle(seq, seed)
    return r.sequence, r.changed


def ushuffle_shuffle(seq, seed):
    import ushuffle

    ushuffle.set_seed(seed + 1)  # uShuffle treats seed 0 as "seed from the clock"
    out = ushuffle.shuffle(seq.encode(), 2).decode()
    return out, None  # no changed flag: an unchanged result is not reported


def task_shuffle(avail, n_seeds, n_uniform):
    tools = {"confound-controls": cc_shuffle}
    if avail["ushuffle"] is None:
        tools["ushuffle (k=2)"] = ushuffle_shuffle
    seq29 = "ACGTACGTTGCAACGTTTGCAGGCATACG"  # tests/test_sequence.py SEQ
    inputs = {
        "29-mer (repo fixture)": seq29,
        "12-mer span [8:20] of it": seq29[8:20],
        '"ACG"*40+"T" (repo fixture)': "ACG" * 40 + "T",
        "pPCP1 plasmid NC_005816.1 (public)": read_fasta(BENCH / "data" / "NC_005816.fna"),
    }
    rows = []
    for (iname, seq), (tname, fn) in itertools.product(inputs.items(), tools.items()):
        want = cc.dinucleotide_counts(seq)
        kept = changed = flagged = ends = 0
        times = []
        for seed in range(n_seeds):
            t0 = time.perf_counter()
            out, flag = fn(seq, seed)
            times.append(time.perf_counter() - t0)
            kept += cc.dinucleotide_counts(out) == want
            ends += out[0] == seq[0] and out[-1] == seq[-1]
            changed += out != seq
            flagged += flag is False
        rows.append(
            {
                "input": iname,
                "length": len(seq),
                "tool": tname,
                "runs": n_seeds,
                "counts_preserved": kept,
                "ends_preserved": ends,
                "changed": changed,
                "unchanged_and_reported": flagged,
                "median_ms": 1000 * statistics.median(times),
            }
        )

    # Uniformity: every valid output, enumerated, then a chi-square over draws.
    useq = "ACGTTGCAACGTTA"
    space = eulerian_sequences(useq)
    uni = []
    # Far-apart seeds: a prime stride, so no seed is one confound-controls 0.4.0
    # retried another with (s + 7919 k, k <= 50), and small enough that every seed fits the C int
    # ushuffle.set_seed takes.
    stride = 100_003
    if n_uniform * stride + 1 >= 2**31:
        raise ValueError(f"--uniform-draws {n_uniform} is too many for a C-int seed")
    seedings = {
        "0, 1, 2, ...": range(n_uniform),
        f"0, {stride}, {2 * stride}, ...": range(0, n_uniform * stride, stride),
    }
    # confound-controls redraws a walk that rebuilds the input while another
    # walk exists, so the input is not among the outputs it should draw.
    targets = {"confound-controls": sorted(set(space) - {useq})}
    for (tname, fn), (sname, seeds) in itertools.product(tools.items(), seedings.items()):
        target = targets.get(tname, sorted(space))
        draws = Counter(fn(useq, s)[0] for s in seeds)
        invalid = sum(n for s, n in draws.items() if s not in target)
        obs = np.array([draws.get(s, 0) for s in target])
        chi = sstats.chisquare(obs)
        uni.append(
            {
                "tool": tname,
                "sequence": useq,
                "seeds": sname,
                "valid_outputs": len(target),
                "draws": n_uniform,
                "outputs_outside_valid_set": invalid,
                "valid_outputs_seen": int((obs > 0).sum()),
                "chi2_p_uniform": float(chi.pvalue),
            }
        )
    # Independence across seeds: how often do seeds s and s+d give the same
    # output? For independent uniform draws, about 1 / len(space) for every d.
    # 7919 is the stride confound-controls 0.4.0 added to a seed when it retried.
    pairs = []
    n_pair = min(n_uniform, 5000)
    for tname, fn in tools.items():
        for d in (1, 7919):
            same = np.mean([fn(useq, s)[0] == fn(useq, s + d)[0] for s in range(n_pair)])
            pairs.append({"tool": tname, "offset": d, "pairs": n_pair, "same_output": float(same)})
    return rows, uni, pairs, 1 / len(space)


# ---------------------------------------------------------------- task 4: scaling


STOP_GRACE = 2.0  # seconds a stopped job gets to run its own cleanup before SIGKILL


def _stopped(signum, _frame):
    sys.exit(128 + signum)  # SystemExit unwinds the job's with/finally blocks


def _child(fn, conn, scratch):
    # Lead a process group, so whatever the job starts (Rscript) is stopped with
    # it, and keep its temp files in `scratch`, which the parent removes.
    os.setpgid(0, 0)
    signal.signal(signal.SIGTERM, _stopped)
    tempfile.tempdir = os.environ["TMPDIR"] = scratch
    out, secs, err = attempt(fn)
    if isinstance(out, dict) and "seconds" in out:  # MatchIt: time inside matchit()
        secs = out["seconds"]
    conn.send((secs, err))
    conn.close()


def _stop(proc):
    """Stop proc and its process group: SIGTERM so the job cleans up, SIGKILL if it will not."""
    for sig, wait in ((signal.SIGTERM, STOP_GRACE), (signal.SIGKILL, None)):
        if proc.exitcode is not None:
            return
        with contextlib.suppress(ProcessLookupError):  # the group has already gone
            os.killpg(proc.pid, sig)
        proc.join(wait)


def _exit_text(code):
    return f"killed by {signal.Signals(-code).name}" if code < 0 else f"exit code {code}"


def with_timeout(fn, budget):
    """(seconds, error) for fn() run in a forked child, stopped after `budget` seconds.

    The child, the processes it starts and the temp files it writes are all
    gone when this returns or raises: on overrun, on a child that answered but
    lingers, on one that died without answering, and on an interrupt here."""
    ctx = multiprocessing.get_context("fork")
    deadline = time.monotonic() + budget
    scratch = tempfile.mkdtemp(prefix="bench-job-")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(fn, send, scratch))
    try:
        proc.start()
        os.setpgid(proc.pid, proc.pid)  # also here, so the group exists before any kill
        send.close()
        if not recv.poll(budget):
            return None, f"timeout: killed after {budget:.0f} s"
        try:
            secs, err = recv.recv()
        except EOFError:  # the child exited, or was killed, without answering
            proc.join(max(0.0, deadline - time.monotonic()))
            _stop(proc)
            return None, f"died before reporting: {_exit_text(proc.exitcode)}"
        proc.join(max(0.0, deadline - time.monotonic()))
        return secs, err
    finally:
        if proc.pid is not None:
            _stop(proc)
        recv.close()
        send.close()
        shutil.rmtree(scratch, ignore_errors=True)


def task_scaling(avail, sizes, budget):
    rows = []
    over = set()
    for n_pos, n_neg in sizes:
        df, _probs, _ = confounded_frame(n_pos=n_pos, n_neg=n_neg, seed=0)
        pos, neg = df[df.label == 1], df[df.label == 0]

        def cc_nearest(pos=pos, neg=neg):
            return cc.match_negatives(
                pos[["gc"]].to_numpy(), neg["id"].tolist(), neg[["gc"]].to_numpy(), caliper=0.2
            )

        def cc_prop(pos=pos, neg=neg):
            return cc.match_negatives(
                pos[["gc"]].to_numpy(),
                neg["id"].tolist(),
                neg[["gc"]].to_numpy(),
                method="propensity",
                caliper=0.2,
            )

        jobs = {
            "confound-controls nearest": cc_nearest,
            "confound-controls propensity": cc_prop,
        }
        if avail["MatchIt"] is None:
            jobs["MatchIt (inside matchit())"] = lambda df=df: run_matchit(df, "label", ["gc"], 0.2)
        if avail["causalml"] is None:
            jobs["causalml"] = lambda df=df: causalml_match(df, "label", ["gc"], 0)
        if avail["psmpy"] is None:
            jobs["psmpy"] = lambda df=df: psmpy_match(df, "label", ["gc"], caliper=0.2)
        for name, fn in jobs.items():
            if name in over:
                rows.append({"tool": name, "n_pos": n_pos, "n_neg": n_neg, "seconds": None})
                continue
            secs, err = with_timeout(fn, budget)
            rows.append(
                {"tool": name, "n_pos": n_pos, "n_neg": n_neg, "seconds": secs, "error": err}
            )
            if err:
                over.add(name)
        print(f"  scaling: {n_pos}/{n_neg} done", flush=True)
    return rows


# ---------------------------------------------------------------- report


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def summarise_classifier(rows, seeds):
    lines = []
    tools = list(dict.fromkeys(r["tool"] for r in rows))
    for scen, spec in SCENARIOS.items():
        lines.append(
            f"\n\n**{scen}** - {spec['about']}. Truth: signal survives control = "
            f"{'yes' if spec['survives'] else 'no'}; predictions depend on gc = "
            f"{'yes' if spec['depends'] else 'no'}.\n"
        )
        body = []
        for tool in tools:
            rs = [r for r in rows if r["scenario"] == scen and r["tool"] == tool]
            if not rs:
                continue
            c = Counter(r["score"] for r in rs)
            answers = Counter(str(r["answer"]) for r in rs)
            secs = [r["seconds"] for r in rs if r["seconds"] is not None]
            smd = [r.get("max_smd") for r in rs if r.get("max_smd") is not None]
            au = [r.get("auroc") for r in rs if r.get("auroc") is not None]
            body.append(
                [
                    tool,
                    rs[0]["question"],
                    f"{c['correct']}/{len(rs)}",
                    f"{c['wrong']}/{len(rs)}",
                    f"{c['no answer']}/{len(rs)}",
                    ", ".join(f"{a} x{n}" for a, n in answers.most_common()),
                    statistics.median(au) if au else None,
                    statistics.median(smd) if smd else None,
                    statistics.median(secs) if secs else None,
                ]
            )
        lines.append(
            table(
                [
                    "tool",
                    "question",
                    "correct",
                    "wrong",
                    "no answer",
                    "answers",
                    "median AUROC",
                    "median max SMD",
                    "median s",
                ],
                body,
            )
        )
    return "\n".join(lines)


def render(res) -> str:
    v = res["versions"]
    parts = ["### Environment\n\n"]
    parts.append(", ".join(f"{k} {val}" for k, val in v.items() if val))
    missing = {k: why for k, why in res["availability"].items() if why}
    if missing:
        parts.append("\n\nNot run: " + "; ".join(f"{k} ({why})" for k, why in missing.items()))
    parts.append(
        f"\n\n### 1. Classifier level: does the signal survive a control for gc?\n\n"
        f"Seeds {res['seeds'][0]}-{res['seeds'][-1]} ({len(res['seeds'])} runs per row). "
        f"Matchers other than confound-controls are scored by applying this repo's "
        f"`verdict()` to a 2000-resample bootstrap AUROC on the pairs each tool chose; "
        f"`median max SMD` is |SMD| of gc after matching, against the unmatched spread. "
        f"mlconfound answers a different question (dependence on gc given the label, "
        f"1000 permutations, p < {ALPHA}) and is scored against that truth. `median s` is "
        f"end to end: match plus the same bootstrap for every matcher (MatchIt's share is "
        f"time inside `matchit()`, without R start-up); one core."
    )
    parts.append(summarise_classifier(res["classifier"], res["seeds"]))
    parts.append("\n\n### 2. lalonde (public data) against MatchIt\n\n")
    parts.append(
        f"Reference: MatchIt 4.5.5 output in tests/data ({res['lalonde_meta']['reference_pairs']}"
        " pairs; propensity glm, caliper 0.2 SD of the logit, largest first). "
        "`SMD` uses the treated-group SD of the unmatched sample, as MatchIt's `summary()` "
        "does; MatchIt's own after-matching max abs(SMD) is 0.116. A pair counts as tied when "
        "the tool's control and MatchIt's have identical covariate rows (lalonde has "
        "duplicate rows), so either is the nearest.\n\n"
    )
    parts.append(
        table(
            [
                "tool",
                "pairs",
                "pairs identical to MatchIt",
                "identical or tied",
                "max abs(logit diff) vs MatchIt",
                "max abs(SMD) after",
                "max abs(SMD diff) vs MatchIt summary()",
                "tool's own max SMD",
                "s",
                "note",
            ],
            [
                [
                    r["tool"],
                    r["n_pairs"],
                    r["pairs_same_as_matchit"],
                    r["pairs_same_or_tied"],
                    r.get("max_logit_diff_vs_matchit"),
                    r["max_abs_smd_after"],
                    r.get("smd_vs_matchit_summary"),
                    r.get("tool_reported_max_smd"),
                    r["seconds"],
                    r["note"],
                ]
                for r in res["lalonde"]
            ],
        )
    )
    parts.append("\n\n### 3. Dinucleotide shuffle\n\n")
    parts.append(
        table(
            [
                "input",
                "length",
                "tool",
                "runs",
                "counts preserved",
                "first+last base kept",
                "changed",
                "unchanged and reported",
                "median ms",
            ],
            [
                [
                    r["input"],
                    r["length"],
                    r["tool"],
                    r["runs"],
                    r["counts_preserved"],
                    r["ends_preserved"],
                    r["changed"],
                    r["unchanged_and_reported"],
                    r["median_ms"],
                ]
                for r in res["shuffle"]
            ],
        )
    )
    parts.append(
        "\n\nUniformity: every sequence with the input's first base and dinucleotide counts "
        "is enumerated, then each tool's draws (one per seed) are tested against a uniform "
        "distribution over that set: once with consecutive seeds, as a caller looping over "
        "replicates would pass them, once with seeds far apart.\n\n"
    )
    parts.append(
        table(
            [
                "tool",
                "sequence",
                "seeds",
                "valid sequences",
                "draws",
                "draws outside the valid set",
                "valid sequences seen",
                "chi-square p (uniform)",
            ],
            [
                [
                    r["tool"],
                    r["sequence"],
                    r["seeds"],
                    r["valid_outputs"],
                    r["draws"],
                    r["outputs_outside_valid_set"],
                    r["valid_outputs_seen"],
                    r["chi2_p_uniform"],
                ]
                for r in res["uniformity"]
            ],
        )
    )
    parts.append(
        f"\n\nIndependence across seeds: share of seeds s for which seed s and seed s + offset "
        f"return the same sequence. Independent uniform draws give about "
        f"{res['seed_pairs_expected']:.3f} at every offset.\n\n"
    )
    parts.append(
        table(
            ["tool", "offset", "seed pairs", "same output"],
            [[r["tool"], r["offset"], r["pairs"], r["same_output"]] for r in res["seed_pairs"]],
        )
    )
    parts.append("\n\n### 4. Matching time by size (one confound, caliper 0.2)\n\n")
    sizes = list(dict.fromkeys((r["n_pos"], r["n_neg"]) for r in res["scaling"]))
    tools = list(dict.fromkeys(r["tool"] for r in res["scaling"]))
    get = {
        (r["tool"], r["n_pos"], r["n_neg"]): (
            f"error ({r['error']})" if r.get("error") else r["seconds"]
        )
        for r in res["scaling"]
    }
    parts.append(
        table(
            ["tool"] + [f"{a} pos / {b} neg (s)" for a, b in sizes],
            [[t] + [get.get((t, a, b)) for a, b in sizes] for t in tools],
        )
    )
    parts.append(
        f"\n\nEach run is killed after {res['budget']:.0f} s; `-` = not run because the "
        f"tool failed or was killed at a smaller size. causalml and psmpy times include "
        f"fitting their own propensity model; confound-controls nearest matches on gc "
        f"directly.\n"
    )
    return "".join(parts)


BEGIN, END = "<!-- bench:begin -->", "<!-- bench:end -->"


def update_doc(md: str) -> None:
    doc = ROOT / "BENCHMARK.md"
    text = doc.read_text()
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    doc.write_text(f"{head}{BEGIN}\n{md}\n{END}{tail}")


def seed_count(text: str) -> int:
    """argparse type for --seeds: an int of at least 1 (0 seeds has no first or last seed)."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid int value: {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=seed_count, default=10, help="seeds per classifier scenario")
    ap.add_argument("--shuffle-seeds", type=int, default=200)
    ap.add_argument("--uniform-draws", type=int, default=20000)
    ap.add_argument("--budget", type=float, default=60.0, help="seconds before a size is skipped")
    ap.add_argument("--quick", action="store_true", help="2 seeds, small sizes; for smoke tests")
    ap.add_argument("--no-doc", action="store_true", help="do not rewrite BENCHMARK.md")
    ap.add_argument(
        "--render-only",
        action="store_true",
        help="rebuild the tables from bench/results.json without running any tool",
    )
    a = ap.parse_args(argv)
    if a.render_only:
        md = render(json.loads((BENCH / "results.json").read_text()))
        (BENCH / "results.md").write_text(md.rstrip("\n") + "\n")
        if not a.no_doc:
            update_doc(md)
        print(md)
        return 0
    if a.quick:
        a.seeds, a.shuffle_seeds, a.uniform_draws = 2, 20, 2000
    sizes = [(300, 900), (1000, 3000), (3000, 9000)]
    if a.quick:
        sizes = sizes[:1]

    random.seed(0)
    avail = availability()
    print("availability:", json.dumps(avail), flush=True)
    res = {"versions": versions(), "availability": avail, "budget": a.budget}
    res["seeds"] = list(range(a.seeds))
    print("task 1: classifier scenarios", flush=True)
    res["classifier"], res["versions"]["mlconfound"] = task_classifier(res["seeds"], avail)
    print("task 2: lalonde", flush=True)
    res["lalonde"], res["lalonde_meta"] = task_lalonde(avail)
    print("task 3: shuffle", flush=True)
    (
        res["shuffle"],
        res["uniformity"],
        res["seed_pairs"],
        res["seed_pairs_expected"],
    ) = task_shuffle(avail, a.shuffle_seeds, a.uniform_draws)
    print("task 4: scaling", flush=True)
    res["scaling"] = task_scaling(avail, sizes, a.budget)

    md = render(res)
    (BENCH / "results.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    (BENCH / "results.md").write_text(md.rstrip("\n") + "\n")
    with open(BENCH / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["scenario", "seed", "tool", "question", "answer", "score", "seconds"],
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(res["classifier"])
    if not a.no_doc:
        update_doc(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

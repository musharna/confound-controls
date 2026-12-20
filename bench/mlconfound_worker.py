"""Run mlconfound's partial confounder test on a batch of jobs, in its own environment.

mlconfound needs scipy<1.14 (through its pygam==0.8.0 pin) and causalml needs
scipy>=1.16, so bench/run.py calls this file with the interpreter of
bench/.venv-mlconfound:

    python bench/mlconfound_worker.py JOBS.npz OUT.json

JOBS.npz holds, for job k, arrays y_k, yhat_k, c_k and an int seed_k. OUT.json
gets one record per job: the p-value and the seconds the test took.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from importlib import metadata

import numpy as np


def main(jobs_path: str, out_path: str) -> int:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from mlconfound.stats import partial_confound_test

    jobs = np.load(jobs_path)
    n = len([k for k in jobs.files if k.startswith("y_")])
    out = {"version": metadata.version("mlconfound"), "results": []}
    for k in range(n):
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = partial_confound_test(
                jobs[f"y_{k}"],
                jobs[f"yhat_{k}"],
                jobs[f"c_{k}"],
                cat_y=True,
                num_perms=1000,
                random_state=int(jobs[f"seed_{k}"]),
                progress=False,
                n_jobs=1,
            )
        out["results"].append({"p": float(res.p), "seconds": time.perf_counter() - t0})
    with open(out_path, "w") as fh:
        json.dump(out, fh)
    return 0


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Run mlconfound's partial confounder test.")
    ap.add_argument("jobs_path", metavar="JOBS.npz")
    ap.add_argument("out_path", metavar="OUT.json")
    args = ap.parse_args(argv)
    return main(args.jobs_path, args.out_path)


if __name__ == "__main__":
    sys.exit(_cli())

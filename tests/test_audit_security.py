"""Security audit: subprocess and argument construction, deserialization, error text.

The package itself does no I/O. Its security surface is the benchmark harness
(bench/run.py runs Rscript and a second interpreter on files it writes),
bench/mlconfound_worker.py (loads an .npz another process wrote), the
house-rule hook scripts/guardrails-hooks.py (the gate for the defusedxml
rule), and the refusal messages, which echo caller data.

Each test drives the real thing: Rscript with MatchIt, a real child
interpreter running the real worker, the hook as pre-commit runs it. Tests
that need R and MatchIt skip without them (bench/setup.sh: they are optional).

Tests marked xfail(strict=True) reproduce a bug present on this commit; each
reason names it. Strict, so a fix turns them red until the marker is removed.
"""

from __future__ import annotations

import functools
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import venv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_battery import _frame

from confound_controls import ConfoundResult, bootstrap_auroc, evaluate_confound

ROOT = Path(__file__).resolve().parent.parent
HOOK = ROOT / "scripts" / "guardrails-hooks.py"


@functools.cache
def _bench():
    """bench/run.py as a module (it is a script, not part of the package)."""
    spec = importlib.util.spec_from_file_location("bench_run", ROOT / "bench" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@functools.cache
def _have_matchit() -> bool:
    rscript = shutil.which("Rscript")
    if rscript is None:
        return False
    res = subprocess.run(
        [rscript, "-e", "suppressPackageStartupMessages(library(MatchIt))"],
        capture_output=True,
        check=False,
    )
    return res.returncode == 0


# mutmut runs this suite inside its mutants/ copy, which holds the package and
# tests/ but not bench/ or scripts/; there these tests have nothing to run.
needs_bench = pytest.mark.skipif(
    not (ROOT / "bench" / "run.py").exists(), reason="bench/ is not in this copy of the tree"
)
needs_hook = pytest.mark.skipif(
    not HOOK.exists(), reason="scripts/ is not in this copy of the tree"
)
needs_matchit = pytest.mark.skipif(
    not _have_matchit(), reason="Rscript with the MatchIt package is not installed"
)
needs_proc = pytest.mark.skipif(
    not Path("/proc/self/cmdline").exists(), reason="process scan reads /proc"
)


def _matchit_frame(n_treated=20, n_control=40, seed=0):
    rng = np.random.default_rng(seed)
    n = n_treated + n_control
    return pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(n)],
            "t": np.r_[np.ones(n_treated, int), np.zeros(n_control, int)],
            "gc": rng.normal(size=n),
        }
    )


def _live_pids_mentioning(token: str) -> list[int]:
    """Pids of live (not zombie) processes whose argv contains `token`."""
    out = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            argv = (proc / "cmdline").read_bytes().split(b"\0")
            state = (proc / "stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:  # exited while we looked
            continue
        if state not in {"Z", "X"} and any(token.encode() in a for a in argv):
            out.append(int(proc.name))
    return out


def _kill_all(token: str) -> None:
    for pid in _live_pids_mentioning(token):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _survivors(token: str, settle: float = 5.0) -> list[int]:
    """Processes still alive `settle` s after a kill; a killed one is gone well before."""
    deadline = time.monotonic() + settle
    while (pids := _live_pids_mentioning(token)) and time.monotonic() < deadline:
        time.sleep(0.1)
    return pids


# --------------------------------------------------------------------------
# bench/run.py -> Rscript bench/matchit.R


@needs_bench
@needs_matchit
def test_run_matchit_passes_paths_as_argv_without_a_shell(tmp_path, monkeypatch):
    """Temp paths full of shell syntax reach R intact and run nothing."""
    weird = tmp_path / """a $(touch PWNED1) ; `touch PWNED2` 'q' "d" """.strip()
    weird.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(weird))
    monkeypatch.chdir(tmp_path)
    out = _bench().run_matchit(_matchit_frame(), "t", ["gc"], None)
    # The call worked: every treated row matched once, on the one covariate asked for.
    assert len(out["pairs"]) == 20
    assert len({t for t, _ in out["pairs"]}) == 20
    assert sorted(out["balance"]) == ["distance", "gc"]
    assert out["warnings"] == []
    # Nothing ran (no PWNED*) and the temp dir holding the input CSV is gone.
    assert sorted(p.name for p in tmp_path.iterdir()) == [weird.name]
    assert list(weird.iterdir()) == []


@needs_bench
@needs_matchit
@pytest.mark.xfail(
    strict=True,
    reason="bench/run.py:211-212 hand treat/covariate names to matchit.R, whose "
    "reformulate() (matchit.R:25) parses them as R code: a column name runs code in Rscript",
)
@pytest.mark.parametrize("role", ["covariate", "treatment"])
def test_run_matchit_never_evaluates_a_column_name_as_r_code(tmp_path, role):
    df = _matchit_frame()
    # Positive control: the plain call works.
    plain = _bench().run_matchit(df, "t", ["gc"], None)
    assert len(plain["pairs"]) == 20
    assert sorted(plain["balance"]) == ["distance", "gc"]

    marker = tmp_path / "evaluated-by-R"
    if role == "covariate":
        name = f'I(gc + 0 * file.create("{marker}"))'
        df[name] = df["gc"]
        treat, covs = "t", [name]
    else:
        name = f't + 0 * file.create("{marker}")'
        df[name] = df["t"]
        treat, covs = name, ["gc"]
    try:
        _bench().run_matchit(df, treat, covs, None)
    except ValueError:
        pass  # refusing a name that is not a plain R symbol is one valid fix
    assert not marker.exists(), f"R evaluated the {role} name {name!r} as code"


@needs_bench
@needs_matchit
@pytest.mark.xfail(
    strict=True,
    reason="bench/run.py:212 joins covariates with ',' and matchit.R:19 splits on ',': "
    "a covariate named 'a,b' is silently matched as the two columns 'a' and 'b'",
)
def test_run_matchit_matches_on_exactly_the_covariates_named():
    df = _matchit_frame()
    rng = np.random.default_rng(1)
    df["a,b"] = df["gc"]
    df["a"] = rng.normal(size=len(df))
    df["b"] = rng.normal(size=len(df))
    # Positive control: a plain name is matched on that column alone.
    assert sorted(_bench().run_matchit(df, "t", ["a"], None)["balance"]) == ["a", "distance"]
    try:
        out = _bench().run_matchit(df, "t", ["a,b"], None)
    except ValueError as exc:  # refusing the name is one valid fix
        assert "'a,b'" in str(exc)
        return
    assert sorted(out["balance"]) == ["a,b", "distance"]


# --------------------------------------------------------------------------
# bench/run.py with_timeout: a timed-out job's subprocesses


@needs_bench
@needs_proc
@pytest.mark.xfail(
    strict=True,
    reason="bench/run.py:735 with_timeout SIGKILLs only the forked child, so a "
    "subprocess the job started (Rscript) survives the timeout as an orphan",
)
def test_with_timeout_leaves_no_subprocess_of_the_killed_job_running(tmp_path):
    bench = _bench()
    # Positive controls: a job that returns, and one that raises, are reported.
    secs, err = bench.with_timeout(lambda: 7, 30)
    assert err is None
    assert isinstance(secs, float) and secs >= 0
    secs, err = bench.with_timeout(lambda: 1 / 0, 30)
    assert err == "ZeroDivisionError: division by zero"

    token = str(tmp_path / "orphan-probe")

    def job():
        subprocess.run([sys.executable, "-c", "import time; time.sleep(120)", token], check=False)

    try:
        assert bench.with_timeout(job, 2.0) == (None, "timeout: killed after 2 s")
        assert _survivors(token) == []
    finally:
        _kill_all(token)


@needs_bench
@needs_matchit
@needs_proc
@pytest.mark.xfail(
    strict=True,
    reason="bench/run.py:735 with_timeout kills the forked child but not its Rscript, "
    "which runs on and leaves run_matchit's temp dir (with in.csv) behind",
)
def test_with_timeout_on_matchit_kills_rscript_and_removes_its_temp_dir(tmp_path, monkeypatch):
    bench = _bench()
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp))  # inherited by the forked child
    # Positive control: a small match inside the budget returns and cleans up.
    secs, err = bench.with_timeout(
        lambda: bench.run_matchit(_matchit_frame(), "t", ["gc"], None), 60
    )
    assert err is None
    assert isinstance(secs, float) and secs >= 0
    assert list(tmp.iterdir()) == []
    # 15,000 treated vs 45,000 controls takes MatchIt ~24 s here, 8x the budget.
    big = _matchit_frame(n_treated=15_000, n_control=45_000)
    try:
        secs, err = bench.with_timeout(lambda: bench.run_matchit(big, "t", ["gc"], None), 3.0)
        assert (secs, err) == (None, "timeout: killed after 3 s")
        assert _survivors(str(tmp)) == []
        assert list(tmp.iterdir()) == []
    finally:
        _kill_all(str(tmp))


# --------------------------------------------------------------------------
# bench/run.py -> bench/mlconfound_worker.py in another interpreter

_FAKE_STATS = """\
from types import SimpleNamespace

import numpy as np


def partial_confound_test(y, yhat, c, *, cat_y, num_perms, random_state, progress, n_jobs):
    assert (cat_y, num_perms, progress, n_jobs) == (True, 1000, False, 1)
    return SimpleNamespace(p=float(np.sum(y) + np.sum(yhat) + np.sum(c) + random_state))
"""


@pytest.fixture(scope="module")
def stand_in_python(tmp_path_factory):
    """A real separate interpreter like bench/.venv-mlconfound, with a stand-in mlconfound.

    The real worker runs in it unchanged; only the statistic is replaced, by
    one whose answer is known (a sum), so a result can be checked exactly.
    """
    root = tmp_path_factory.mktemp("mlconfound-env")
    pkgs = root / "pkgs"
    (pkgs / "mlconfound").mkdir(parents=True)
    (pkgs / "mlconfound" / "__init__.py").write_text("")
    (pkgs / "mlconfound" / "stats.py").write_text(_FAKE_STATS)
    dist = pkgs / "mlconfound-0.0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: mlconfound\nVersion: 0.0.1\n")
    venv.create(root / "venv", with_pip=False, symlinks=True)  # as `python -m venv` on POSIX
    python = root / "venv" / "bin" / "python"
    purelib = subprocess.run(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    numpy_home = Path(np.__file__).resolve().parent.parent
    # .pth files are read in isolated (-I) mode too, as in the real bench venv.
    (Path(purelib) / "deps.pth").write_text(f"{pkgs}\n{numpy_home}\n")
    return python


def _job(seed=4):
    return (np.array([0, 1, 1]), np.array([0.5, 0.25, 0.25]), np.array([1.0, 2.0, 3.0]), seed)


class _OpensAFileWhenUnpickled:
    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return (open, (self.path, "w"))


@needs_bench
def test_worker_refuses_a_pickled_payload_and_never_runs_it(stand_in_python, tmp_path, monkeypatch):
    bench = _bench()
    monkeypatch.setattr(bench, "MLCONFOUND_PY", stand_in_python)
    # Positive control: a numeric job round-trips with the known answer, 2 + 1 + 6 + 4.
    assert bench.run_mlconfound([_job()]) == {
        "version": "0.0.1",
        "results": [{"p": 13.0, "seconds": pytest.approx(0, abs=60)}],
    }

    marker = tmp_path / "unpickled"
    _y, yhat, c, seed = _job()
    payload = np.empty(1, dtype=object)
    payload[0] = _OpensAFileWhenUnpickled(marker)
    with pytest.raises(RuntimeError) as exc:
        bench.run_mlconfound([(payload, yhat, c, seed)])
    assert not marker.exists(), "the worker unpickled the payload"
    assert str(exc.value).startswith("mlconfound_worker failed: ")
    assert str(exc.value).endswith(
        "ValueError: Object arrays cannot be loaded when allow_pickle=False"
    )


@needs_bench
def test_worker_does_not_import_modules_planted_beside_it(stand_in_python, tmp_path, monkeypatch):
    """`-I` keeps the worker's own directory off sys.path in the child."""
    bench = _bench()
    beside = tmp_path / "bench"
    beside.mkdir()
    shutil.copy(ROOT / "bench" / "mlconfound_worker.py", beside / "mlconfound_worker.py")
    marker = tmp_path / "planted-json-imported"
    (beside / "json.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    monkeypatch.setattr(bench, "MLCONFOUND_PY", stand_in_python)
    monkeypatch.setattr(bench, "BENCH", beside)
    out = bench.run_mlconfound([_job(seed=0), _job(seed=10)])
    assert [r["p"] for r in out["results"]] == [9.0, 19.0]
    assert out["version"] == "0.0.1"
    assert not marker.exists()


# --------------------------------------------------------------------------
# scripts/guardrails-hooks.py: the defusedxml rule, run as pre-commit runs it


def _hook(tmp_path, source):
    f = tmp_path / "mod.py"
    f.write_text(source)
    res = subprocess.run(
        [sys.executable, str(HOOK), str(f)], capture_output=True, text=True, check=False
    )
    return res.returncode, res.stdout.replace(str(f), "mod.py")


_HIT = (
    "mod.py:7: except ParseError with defusedxml imported: DefusedXmlException is a "
    "ValueError, not a ParseError; the attack path escapes unwrapped\n"
)
_LOADER = """\
import defusedxml.ElementTree as ET
{imp}

def load(text):
    try:
        return ET.fromstring(text)
    except {exc}:
        return None
"""


@needs_hook
@pytest.mark.xfail(
    strict=True,
    reason="scripts/guardrails-hooks.py:56-63 matches the caught name literally, so "
    "`from xml.etree.ElementTree import ParseError as E; except E:` is not flagged",
)
def test_defusedxml_hook_flags_parseerror_under_an_alias(tmp_path):
    # Positive controls: the plain spelling is flagged, a handler that covers
    # DefusedXmlException is not.
    assert _hook(tmp_path, _LOADER.format(imp="", exc="ET.ParseError")) == (1, _HIT)
    assert _hook(tmp_path, _LOADER.format(imp="", exc="(ET.ParseError, ValueError)")) == (0, "")
    aliased = _LOADER.format(
        imp="from xml.etree.ElementTree import ParseError as XMLSyntaxError", exc="XMLSyntaxError"
    )
    assert _hook(tmp_path, aliased) == (1, _HIT)


# --------------------------------------------------------------------------
# Refusals name at most three ids: sample ids can identify people


def _anchor(df, probs):
    return bootstrap_auroc(df["label"], [probs[i] for i in df["id"]]).point


def test_duplicate_id_refusal_names_three_ids_not_all():
    df, probs = _frame()
    anchor = _anchor(df, probs)
    # Positive control: the clean frame is evaluated.
    assert isinstance(evaluate_confound(df, probs, ["gc"], anchor, name="gc"), ConfoundResult)
    dup = df.copy()
    pos_ids = list(df.loc[df["label"] == 1, "id"])
    dup.loc[dup.index[-5:], "id"] = pos_ids[:5]  # five negatives reuse positive ids
    with pytest.raises(ValueError) as exc:
        evaluate_confound(dup, probs, ["gc"], anchor, name="gc")
    assert str(exc.value) == (
        f"gc: 5 duplicate id(s) in column 'id' (e.g. {pos_ids[:3]}). An id must name "
        "exactly one row: probabilities are looked up by id and the evaluated set is "
        "rebuilt by id, so a duplicate silently drags its twin into the evaluation and "
        "the reported 1:1 design is not 1:1."
    )
    for hidden in pos_ids[3:5]:
        assert repr(hidden) not in str(exc.value)


def test_missing_probability_refusal_names_three_ids_not_all():
    df, probs = _frame()
    anchor = _anchor(df, probs)
    pos_ids = list(df.loc[df["label"] == 1, "id"])
    # Every positive is matched (complete match is required), so all five are evaluated.
    partial = {k: v for k, v in probs.items() if k not in set(pos_ids[:5])}
    # Positive control: with every probability present the same call is evaluated.
    assert isinstance(evaluate_confound(df, probs, ["gc"], anchor, name="gc"), ConfoundResult)
    with pytest.raises(ValueError) as exc:
        evaluate_confound(df, partial, ["gc"], anchor, name="gc")
    assert str(exc.value) == (
        f"gc: 5 evaluated ids have no probability (e.g. {pos_ids[:3]}). "
        "Scoring them as anything would invent data."
    )
    for hidden in pos_ids[3:5]:
        assert repr(hidden) not in str(exc.value)

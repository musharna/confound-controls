"""Resource-leak audit: files, fds, child processes, threads and temp dirs.

The package itself opens nothing: no file, socket, subprocess, thread or temp
file appears anywhere under confound_controls/. Its tests here are regression
guards that it stays that way on both the success and the error path. The
code that does own OS resources is bench/run.py (Rscript and the mlconfound
interpreter as subprocesses, TemporaryDirectory, a forked child per scaling
run) and bench/mlconfound_worker.py; that is where the bugs are.

Every probe here reads the kernel's view (/proc), not a fixture of it, and
`test_the_probes_see_a_leak` shows each probe reporting a leak it was handed,
so a pass below is a measurement, not a probe that cannot fail.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import multiprocessing
import os
import signal
import subprocess  # nosec B404 - runs only an executable this test writes; argv list, no shell
import sys
import tempfile
import threading
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(
    not Path("/proc/self/fd").is_dir(), reason="reads fds and children from Linux /proc"
)


# ------------------------------------------------------------------ probes


def _fds() -> set[int]:
    """Open fds, minus the one listdir held on /proc/self/fd while listing it."""
    out = set()
    for x in os.listdir("/proc/self/fd"):
        try:
            os.readlink(f"/proc/self/fd/{x}")
        except OSError:  # listdir's own directory fd, closed by the time we look
            continue
        out.add(int(x))
    return out


def _stat(pid: int) -> list[str] | None:
    """Fields of /proc/pid/stat after the command name, or None if pid is gone."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    return raw.rsplit(")", 1)[1].split()


def _children() -> list[tuple[int, str]]:
    """(pid, state) of every process whose parent is this one, zombies included."""
    me = os.getpid()
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit() and (st := _stat(int(d))) is not None and int(st[1]) == me:
            out.append((int(d), st[0]))
    return sorted(out)


def _new_children(before: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """_children() minus the processes already in `before`.

    A child another module started can outlive its test by design:
    multiprocessing's resource tracker, started by the first spawn-context pool
    (test_audit_concurrency), runs until pytest exits. It is not this test's
    leak, so every child check here is relative to the children at its start.
    """
    old = {pid for pid, _ in before}
    return [child for child in _children() if child[0] not in old]


def _running(pid: int) -> bool:
    """True if pid exists and is not a zombie."""
    st = _stat(pid)
    return st is not None and st[0] != "Z"


class _Unraisable:
    """Collects what __del__ would print as 'Exception ignored' (ResourceWarning lands here)."""

    def __init__(self):
        self.seen: list[str] = []

    def __call__(self, u):
        self.seen.append(f"{type(u.exc_value).__name__}: {u.exc_value}")


@pytest.fixture
def unraisable(monkeypatch):
    # Garbage an earlier test left is closed here, before the hook and the fd
    # baseline, not inside the probe. pytest keeps the last failed or xfailed
    # test's exception in sys.last_traceback until this test's call phase, so a
    # pipe its frames hold (test_audit_concurrency's EOFError xfails) only
    # becomes garbage then; drop that reference first.
    for name in ("last_type", "last_value", "last_traceback", "last_exc"):
        monkeypatch.delattr(sys, name, raising=False)
    gc.collect()
    hook = _Unraisable()
    monkeypatch.setattr(sys, "unraisablehook", hook)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        yield hook
        gc.collect()


def _reap():
    """Join every multiprocessing child this test left, so the next test starts clean."""
    multiprocessing.active_children()
    for pid, _ in _children():
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass


def test_the_probes_see_a_leak(unraisable, tmp_path):
    """Each probe, handed a real leak, reports exactly that leak."""
    before = _fds()
    fh = open(tmp_path / "x", "w")  # noqa: SIM115 - the leak under test
    assert _fds() - before == {fh.fileno()}
    del fh
    gc.collect()
    assert _fds() == before
    assert len(unraisable.seen) == 1 and unraisable.seen[0].startswith("ResourceWarning: unclosed")

    kids = _children()
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    deadline = time.monotonic() + 10
    while _new_children(kids) != [(pid, "Z")] and time.monotonic() < deadline:
        time.sleep(0.01)
    assert _new_children(kids) == [(pid, "Z")]
    assert not _running(pid)
    os.waitpid(pid, 0)
    assert _new_children(kids) == []
    assert _running(os.getpid())


# ------------------------------------------------- confound_controls package


def _data(seed=0, n=200):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    gc_ = np.r_[rng.normal(0.55, 0.05, n // 2), rng.normal(0.45, 0.05, n // 2)]
    p = y + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"id": [f"g{i}" for i in range(n)], "label": y, "gc": gc_})
    return df, dict(zip(df["id"], p)), y, p, gc_


def _exercise_package():
    """Every resource-heavy public path once, success and error; returns pinned values."""
    df, probs, y, p, gc_ = _data()
    rng = np.random.default_rng(1)
    out = {}
    res = cc.evaluate_confound(df, probs, ["gc"], 0.9, caliper=0.2, bootstrap_n=200)
    out["confound"] = (res.n_matched_negatives, res.verdict)
    out["matched"] = len(
        cc.match_negatives(gc_[:100, None], list(range(100)), gc_[100:, None]).matched_ids
    )
    with pytest.raises(ValueError, match="both classes"):
        cc.bootstrap_auroc(np.ones(10), np.arange(10.0), n=10)
    d = cc.incremental_validity(
        gc_[::2, None], gc_[1::2, None], p[::2, None], p[1::2, None], y[::2], y[1::2], n=200
    )
    out["incremental"] = d.verdict
    a = cc.ablation_control(y, p, rng.permutation(p), n=200)
    out["ablation"] = a.verdict
    with pytest.raises(ValueError, match="lengths differ"):
        cc.ablation_control(y, p, p[:-1], n=10)
    s = cc.dinucleotide_shuffle("ACGTACGTTGCAACGTTTGCAGGCATACG", 0)
    out["shuffle_kept"] = cc.dinucleotide_counts(s.sequence) == cc.dinucleotide_counts(
        "ACGTACGTTGCAACGTTTGCAGGCATACG"
    )
    g = cc.grouped_delta_ci(p + 1.0, p, np.arange(len(p)) % 20, n=200)
    out["grouped"] = g.excludes_zero
    return out


PINNED = {
    "confound": (30, cc.ROBUST),
    "matched": 100,
    "incremental": cc.ADDS,
    "ablation": cc.STRUCTURE_DEPENDENT,
    "shuffle_kept": True,
    "grouped": True,
}


def test_package_leaves_no_fd_thread_child_or_resourcewarning(unraisable):
    """Success and error paths across the public API hold nothing open afterwards."""
    _exercise_package()  # warm imports and lazily built module state
    gc.collect()
    fds, threads, kids = _fds(), set(threading.enumerate()), _children()
    out = _exercise_package()
    gc.collect()
    # Positive control: the paths ran and produced their known answers.
    assert out == PINNED
    assert (_fds() - fds, set(threading.enumerate()) - threads, _children()) == (set(), set(), kids)
    assert unraisable.seen == []


_CALLS = 300
# A retained object costs >= 56 bytes (the smallest numpy scalar or a 2-char
# str), so one kept per call is >= 16.8 KB over _CALLS. Measured without a leak:
# growth per window of 150 calls fell 6.1, 4.0, 2.0, 0.9 KB -- an allocator and
# scipy cKDTree pool filling (it is attributed to matching.py's `cKDTree(neg_s)`
# line and a bare cKDTree does the same), not memory kept per call. Hence a
# traced warm-up window before the measured one.
_GROWTH_BOUND = 12_000


def _retained_bytes(fn, files) -> int:
    """Bytes still allocated from `files` after _CALLS calls of fn, past a traced warm-up."""
    keep = [tracemalloc.Filter(True, f) for f in files]
    tracemalloc.start(1)
    try:
        for _ in range(_CALLS // 2):
            fn()
        gc.collect()
        before = tracemalloc.take_snapshot().filter_traces(keep)
        for _ in range(_CALLS):
            fn()
        gc.collect()
        after = tracemalloc.take_snapshot().filter_traces(keep)
    finally:
        tracemalloc.stop()
    return sum(s.size_diff for s in after.compare_to(before, "filename"))


@pytest.mark.skipif(
    os.environ.get("MUTANT_UNDER_TEST", "") not in ("", "stats", "fail", "list_all_tests"),
    reason="~15 s under tracemalloc per mutant run; its value assertions duplicate faster tests",
)
def test_package_retains_no_memory_per_call():
    """tracemalloc: memory held from package code does not grow with the call count."""
    rng = np.random.default_rng(0)
    pos, neg = rng.normal(size=(20, 1)), rng.normal(size=(30, 1))
    y, p = np.r_[np.ones(10, int), np.zeros(10, int)], rng.normal(size=20)
    ref_ci = cc.bootstrap_auroc(y, p, n=3, seed=1)
    answers = set()  # a set: equal answers do not accumulate, so the probe holds nothing

    def calls():
        m = cc.match_negatives(pos, list(range(30)), neg)
        s = cc.dinucleotide_shuffle("ACGTACGTTGCAACGTTTGCAGGCATACG", 3)
        ci = cc.bootstrap_auroc(y, p, n=3, seed=1)
        smd = cc.standardized_mean_differences(pos, neg)
        try:
            cc.bootstrap_auroc(np.ones(4), np.arange(4.0), n=5)
        except ValueError:
            pass
        answers.add((len(m.matched_ids), s.changed, ci == ref_ci, len(smd)))

    # This file as tracemalloc knows it: mutmut copies pytest's cached bytecode too,
    # and in its copy that still names the original, not __file__.
    here = _retained_bytes.__code__.co_filename
    files = [str(ROOT / "confound_controls" / "*"), here]
    held = _retained_bytes(calls, files)
    # Positive control: each call gave the same answer, so the paths really ran.
    assert answers == {(20, True, True, 1)}
    answers.clear()
    assert held < _GROWTH_BOUND, f"{held} bytes retained over {_CALLS} calls"

    # Negative control: the same probe, on a call that keeps one small array
    # (the smallest leak there is), reports it, so the bound above can fail.
    kept = []
    assert _retained_bytes(lambda: kept.append(np.empty(0)), files) > _GROWTH_BOUND


# ------------------------------------------------------------- bench/run.py


def _bench_file(name: str) -> Path:
    path = ROOT / "bench" / name
    if not path.exists():
        # mutmut copies only the package, tests/ and [tool.mutmut] also_copy into
        # mutants/; bench/ is not mutated there, so there is nothing to test.
        pytest.skip(f"bench/{name} is not in this tree (mutmut's mutants/ copy)")
    return path


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location("_bench_run_audit", _bench_file("run.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def isolated_tmp(tmp_path, monkeypatch):
    """tempfile's root moved under tmp_path, so a TemporaryDirectory left behind is visible."""
    import tempfile

    root = tmp_path / "tmproot"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def _fake_exe(directory: Path, name: str, body: str) -> Path:
    directory.mkdir(exist_ok=True)
    exe = directory / name
    exe.write_text("#!/bin/sh\n" + body)
    exe.chmod(0o755)
    return exe


def _fake_rscript(tmp_path, monkeypatch, body: str) -> Path:
    """A real executable named Rscript first on PATH; it logs its pid to $LEAK_PIDS."""
    bindir = tmp_path / "bin"
    _fake_exe(bindir, "Rscript", 'echo "$$" >> "$LEAK_PIDS"\n' + body)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    log = tmp_path / "pids"
    monkeypatch.setenv("LEAK_PIDS", str(log))
    return log


# matchit.R's argv: script infile prefix treat caliper distance covs... -> $3 is the prefix.
_MATCHIT_OK = """p="$3"
printf 'treated,control\\na,b\\n' > "${p}_pairs.csv"
printf 'id,distance\\na,0.75\\nb,0.25\\n' > "${p}_distance.csv"
printf 'term,smd\\ngc,0.05\\n' > "${p}_balance.csv"
printf 'w1\\n\\n' > "${p}_warnings.txt"
printf '0.125' > "${p}_seconds.txt"
"""
_FRAME = pd.DataFrame({"id": ["a", "b"], "label": [1, 0], "gc": [0.5, 0.4]})


def test_run_matchit_removes_its_temp_dir_on_success_and_on_failure(
    bench, tmp_path, monkeypatch, isolated_tmp
):
    log = _fake_rscript(tmp_path, monkeypatch, _MATCHIT_OK + 'test -n "$FAIL" && exit 3\nexit 0\n')
    fds, kids = _fds(), _children()
    got = bench.run_matchit(_FRAME, "label", ["gc"], 0.2)
    assert got == {
        "pairs": [("a", "b")],
        "distance": {"a": 0.75, "b": 0.25},
        "balance": {"gc": 0.05},
        "warnings": ["w1"],
        "seconds": 0.125,
    }
    assert (os.listdir(isolated_tmp), _fds() - fds, _children()) == ([], set(), kids)

    monkeypatch.setenv("FAIL", "1")
    with pytest.raises(RuntimeError, match=r"^matchit\.R failed: $"):
        bench.run_matchit(_FRAME, "label", ["gc"], 0.2)
    assert (os.listdir(isolated_tmp), _fds() - fds, _children()) == ([], set(), kids)
    assert not any(_running(int(x)) for x in log.read_text().split())


def test_run_mlconfound_removes_its_temp_dir_on_success_and_on_failure(
    bench, tmp_path, monkeypatch, isolated_tmp
):
    """The real worker, in a real child interpreter, with mlconfound stubbed inside it."""
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import importlib.metadata as md, runpy, sys, types\n"
        "stats = types.ModuleType('mlconfound.stats')\n"
        "stats.partial_confound_test = lambda y, yhat, c, **kw: types.SimpleNamespace(\n"
        "    p=float(kw['random_state']) / 100)\n"
        "sys.modules['mlconfound'] = types.ModuleType('mlconfound')\n"
        "sys.modules['mlconfound.stats'] = stats\n"
        "real = md.version\n"
        "md.version = lambda d: '9.9-stub' if d == 'mlconfound' else real(d)\n"
        "sys.argv = sys.argv[2:]\n"  # drop driver.py and -I: argv = worker jobs out
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    fake = _fake_exe(
        tmp_path / "venv",
        "python",
        f'test -n "$FAIL" && {{ echo boom >&2; exit 3; }}\nexec "{sys.executable}" "{driver}" "$@"\n',
    )
    monkeypatch.setattr(bench, "MLCONFOUND_PY", fake)
    jobs = [(np.array([0, 1]), np.array([0.2, 0.8]), np.array([1.0, 2.0]), s) for s in (7, 25)]
    fds, kids = _fds(), _children()
    got = bench.run_mlconfound(jobs)
    assert got["version"] == "9.9-stub"
    assert [r["p"] for r in got["results"]] == [0.07, 0.25]
    assert (os.listdir(isolated_tmp), _fds() - fds, _children()) == ([], set(), kids)

    monkeypatch.setenv("FAIL", "1")
    with pytest.raises(RuntimeError, match=r"^mlconfound_worker failed: boom$"):
        bench.run_mlconfound(jobs)
    assert (os.listdir(isolated_tmp), _fds() - fds, _children()) == ([], set(), kids)


def test_mlconfound_worker_closes_the_jobs_file(tmp_path, monkeypatch, unraisable):
    """main() in-process: the npz it opens is closed on return and on a bad job file."""
    import importlib.metadata as md
    import types

    stats = types.ModuleType("mlconfound.stats")
    stats.partial_confound_test = lambda y, yhat, c, **kw: types.SimpleNamespace(p=0.5)
    monkeypatch.setitem(sys.modules, "mlconfound", types.ModuleType("mlconfound"))
    monkeypatch.setitem(sys.modules, "mlconfound.stats", stats)
    real = md.version
    monkeypatch.setattr(md, "version", lambda d: "9.9-stub" if d == "mlconfound" else real(d))
    spec = importlib.util.spec_from_file_location(
        "_mlconfound_worker_audit", _bench_file("mlconfound_worker.py")
    )
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    good, bad = tmp_path / "good.npz", tmp_path / "bad.npz"
    np.savez(good, y_0=[0, 1], yhat_0=[0.1, 0.9], c_0=[1.0, 2.0], seed_0=3)
    np.savez(bad, y_0=[0, 1], yhat_0=[0.1, 0.9], c_0=[1.0, 2.0])  # no seed_0
    fds = _fds()
    assert worker.main(str(good), str(tmp_path / "out.json")) == 0
    assert json.loads((tmp_path / "out.json").read_text())["results"][0]["p"] == 0.5
    assert _fds() == fds
    with pytest.raises(KeyError, match="seed_0 is not a file in the archive"):
        worker.main(str(bad), str(tmp_path / "out2.json"))
    gc.collect()
    assert (_fds() - fds, (tmp_path / "out2.json").exists(), unraisable.seen) == (set(), False, [])


def test_with_timeout_releases_child_and_fds_on_success_error_and_timeout(bench):
    _reap()
    fds, kids = _fds(), _children()
    try:
        secs, err = bench.with_timeout(lambda: sum(range(10)), 30)
        assert (type(secs), err, _new_children(kids), _fds() - fds) == (float, None, [], set())

        def boom():
            raise OSError("disk full")

        secs, err = bench.with_timeout(boom, 30)
        assert (type(secs), err, _new_children(kids), _fds() - fds) == (
            float,
            "OSError: disk full",
            [],
            set(),
        )

        secs, err = bench.with_timeout(lambda: time.sleep(60), 1)
        assert (secs, err, _new_children(kids), _fds() - fds) == (
            None,
            "timeout: killed after 1 s",
            [],
            set(),
        )
    finally:
        _reap()


def test_with_timeout_child_dying_without_a_result_is_reported_and_reaped(bench):
    _reap()
    kids = _children()
    try:
        # Positive control: an ordinary run reports and is reaped.
        secs, err = bench.with_timeout(lambda: 7, 30)
        assert (err, _new_children(kids)) == (None, [])

        # The OOM killer's SIGKILL, from inside the child, before it sends anything.
        try:
            secs, err = bench.with_timeout(lambda: os.kill(os.getpid(), signal.SIGKILL), 30)
            outcome = ("returned", secs, type(err))
        except EOFError:
            outcome = ("EOFError", None, None)
        left = [state for _, state in _new_children(kids)]
        assert (outcome, left) == (("returned", None, str), [])
    finally:
        _reap()


def test_with_timeout_on_timeout_also_stops_the_subprocess_its_child_started(
    bench, tmp_path, monkeypatch, isolated_tmp
):
    log = _fake_rscript(
        tmp_path, monkeypatch, 'test -n "$SLOW" && exec sleep 60\necho boom >&2\nexit 1\n'
    )
    pids: list[int] = []
    try:
        # Positive control: a run that ends inside the budget leaves no Rscript behind.
        secs, err = bench.with_timeout(lambda: bench.run_matchit(_FRAME, "label", ["gc"], 0.2), 30)
        assert (type(secs), err) == (float, "RuntimeError: matchit.R failed: boom")
        pids = [int(x) for x in log.read_text().split()]
        assert [_running(p) for p in pids] == [False]

        monkeypatch.setenv("SLOW", "1")
        secs, err = bench.with_timeout(lambda: bench.run_matchit(_FRAME, "label", ["gc"], 0.2), 2)
        assert (secs, err) == (None, "timeout: killed after 2 s")
        pids = [int(x) for x in log.read_text().split()]
        assert len(pids) == 2
        time.sleep(0.2)
        assert [_running(p) for p in pids] == [False, False]
    finally:
        for p in pids:
            if _running(p):
                os.kill(p, signal.SIGKILL)
        _reap()


def test_with_timeout_on_timeout_leaves_no_temp_dir(bench, tmp_path, monkeypatch, isolated_tmp):
    log = _fake_rscript(
        tmp_path, monkeypatch, 'test -n "$SLOW" && exec sleep 60\necho boom >&2\nexit 1\n'
    )
    try:
        # Positive control: the run that ends inside the budget removes its directory.
        secs, err = bench.with_timeout(lambda: bench.run_matchit(_FRAME, "label", ["gc"], 0.2), 30)
        assert (err, os.listdir(isolated_tmp)) == ("RuntimeError: matchit.R failed: boom", [])

        monkeypatch.setenv("SLOW", "1")
        secs, err = bench.with_timeout(lambda: bench.run_matchit(_FRAME, "label", ["gc"], 0.2), 2)
        assert (secs, err) == (None, "timeout: killed after 2 s")
        assert os.listdir(isolated_tmp) == []
    finally:
        for p in (int(x) for x in log.read_text().split()):
            if _running(p):
                os.kill(p, signal.SIGKILL)
        _reap()


def test_with_timeout_stops_a_job_deaf_to_sigterm_and_removes_its_temp_files(
    bench, tmp_path, isolated_tmp
):
    """The SIGKILL fallback: a job that ignores SIGTERM cannot run its own cleanup,
    so its subprocess must die with it and its temp files must go anyway."""
    deaf = _fake_exe(tmp_path / "bin", "deaf", 'trap "" TERM\necho "$$" >> "$1"\nexec sleep "$2"\n')
    log = tmp_path / "pids"

    def job(seconds):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "in.csv").write_text("id\n")
            subprocess.run([str(deaf), str(log), seconds], check=True)  # nosec B603 - test's own exe

    pids: list[int] = []
    try:
        # Positive control: the same deaf job, done inside its budget, is reported.
        secs, err = bench.with_timeout(lambda: job("0"), 30)
        assert (type(secs), err, os.listdir(isolated_tmp)) == (float, None, [])

        secs, err = bench.with_timeout(lambda: job("60"), 1)
        assert (secs, err) == (None, "timeout: killed after 1 s")
        pids = [int(x) for x in log.read_text().split()]
        time.sleep(0.2)
        assert ([_running(p) for p in pids], os.listdir(isolated_tmp)) == ([False, False], [])
    finally:
        for p in pids:
            if _running(p):
                os.kill(p, signal.SIGKILL)
        _reap()

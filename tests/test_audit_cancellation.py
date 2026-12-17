"""Cancellation audit: interrupts, timeouts, killed children, and what is left behind.

Two surfaces can be cancelled mid-operation.

1. The package itself. It does no I/O and starts no process, so cancelling it
   means a KeyboardInterrupt (a real SIGINT, or one raised from a callback the
   caller passed in) landing inside a long resampling or matching loop. The
   contract checked here: the interrupt reaches the caller as itself, and it
   leaves nothing behind. Global RNG state and the caller's inputs are
   unchanged, and the next call returns exactly what an uninterrupted call
   returns.

2. `bench/run.py:with_timeout`, the one place in the repo that forks, pipes,
   waits and kills. It promises "(seconds, error) for fn() run in a forked
   child, killed after `budget` seconds". The tests marked xfail(strict=True)
   reproduce real defects in that promise. Each one would XPASS, and so fail
   the suite, once the defect is fixed.

Everything that sends a signal or forks runs in a child interpreter (real
processes and real signals, not mocks). A stray SIGINT or fork then cannot
reach the pytest process.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

ROOT = Path(__file__).resolve().parents[1]
BENCH_RUN = ROOT / "bench" / "run.py"

# A harness guard, not a measurement: every child below finishes in seconds
# when the code is right. It exists so that a hang fails instead of blocking CI.
HARNESS_TIMEOUT = 120


class HarnessError(RuntimeError):
    """The child interpreter itself failed, not the property under test.

    Raised instead of AssertionError so that a strict xfail declared with
    `raises=AssertionError` cannot be satisfied by a broken harness.
    """


def _python(code: str, *args: str, env: dict | None = None) -> dict:
    """Run `code` in a fresh interpreter and return the JSON on its last stdout line."""
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code), str(ROOT), *args],
        capture_output=True,
        text=True,
        timeout=HARNESS_TIMEOUT,
        env=env,
        check=False,
    )
    if res.returncode != 0 or not res.stdout.strip():
        raise HarnessError(f"child exited {res.returncode}\n{res.stderr[-2000:]}")
    return json.loads(res.stdout.strip().splitlines()[-1])


def _wait_for_file(path: Path, proc: subprocess.Popen) -> None:
    deadline = time.monotonic() + HARNESS_TIMEOUT
    while not (path.exists() and path.read_text().strip()):
        if proc.poll() is not None:
            raise HarnessError(f"child exited {proc.returncode} before writing {path.name}")
        if time.monotonic() > deadline:
            proc.kill()
            raise HarnessError(f"{path.name} never appeared")
        time.sleep(0.02)


def _kill_if_alive(pidfile: Path) -> None:
    """Cleanup: never leave a process from this test running, whatever happened."""
    try:
        os.kill(int(pidfile.read_text()), signal.SIGKILL)
    except (FileNotFoundError, ValueError, ProcessLookupError):
        pass


# --------------------------------------------------------------------------
# 1. The package: a KeyboardInterrupt mid-operation leaves nothing behind.
# --------------------------------------------------------------------------

# Where the SIGINT lands matters. Sent from outside when the call starts, it
# often arrived during the argument checks, before the loop. The interrupted
# call had then touched nothing, and a call that seeded the global RNG still
# passed. So the child sends the real SIGINT to itself from a probe that the
# loop body itself calls: the 50th call of the loop's own `roc_auc_score`, of
# its KD-tree `query`, or of grouped_delta_ci's per-resample `rng.choice`
# (#46 indexes families once by np.unique codes, so the resample loop no longer
# hashes a label; a `__hash__` probe never fired there, and 10**8 resamples ran
# into the harness timeout). The probe only counts and passes the call through. Every long call would run for minutes
# if left alone (10**7 resamples, 200 000 positives to match). A call that
# returned anyway is reported as "returned", and the test fails on it.
_INTERRUPT_CHILD = r"""
import json, os, random, signal, sys, types
sys.path.insert(0, sys.argv[1])
import numpy as np
from sklearn.metrics import roc_auc_score
import confound_controls as cc
from confound_controls import ablation, incremental, matching, metrics, sequence

PROBE = {"armed": False, "calls": 0, "fired": False}

def tick():
    if PROBE["armed"]:
        PROBE["calls"] += 1
        if PROBE["calls"] == 50:
            PROBE["fired"] = True
            os.kill(os.getpid(), signal.SIGINT)

for mod in (metrics, incremental, ablation):
    def counted(*args, _real=mod.roc_auc_score, **kwargs):
        out = _real(*args, **kwargs)
        tick()
        return out
    mod.roc_auc_score = counted

class CountedTree(matching.cKDTree):
    def query(self, *args, **kwargs):
        out = super().query(*args, **kwargs)
        tick()
        return out
matching.cKDTree = CountedTree

# grouped_delta_ci draws each resample's families with its own RandomState's
# `choice`. Rebind numpy in `sequence` only, so no other module's RNG is touched.
class CountedRandomState(np.random.RandomState):
    def choice(self, *args, **kwargs):
        out = super().choice(*args, **kwargs)
        tick()
        return out
_random = types.ModuleType("numpy_random_counted")
_random.__dict__.update(np.random.__dict__)
_random.RandomState = CountedRandomState
_np = types.ModuleType("numpy_counted")
_np.__dict__.update(np.__dict__)
_np.random = _random
sequence.np = _np

class Group:
    # A caller's own group label object, beside the plain integers below.
    def __init__(self, v): self.v = v
    def __hash__(self): return hash(self.v)
    def __eq__(self, other): return isinstance(other, Group) and self.v == other.v
    def __lt__(self, other): return self.v < other.v
    def __repr__(self): return f"Group({self.v})"

rs = np.random.RandomState(0)
y = np.r_[np.ones(40, int), np.zeros(60, int)]
p1 = y + rs.normal(0, 1.0, 100)
p2 = y + rs.normal(0, 1.5, 100)
int_groups = np.repeat(np.arange(20), 5)
groups = np.array([Group(int(g)) for g in int_groups], dtype=object)
big_pos = rs.normal(0.6, 0.1, (200_000, 1))
big_neg = rs.normal(0.5, 0.1, (400_000, 1))
small_pos, small_neg = big_pos[:30], big_neg[:90]
neg_ids = [f"n{i}" for i in range(400_000)]

def boot(n): return cc.bootstrap_auroc(y, p1, n=n, seed=3)
def paired(n): return cc.paired_delta_auroc(y, p1, p2, n=n, seed=3)
def ablation(n): return cc.ablation_control(y, p1, p2, n=n, seed=3)
def grouped(n): return cc.grouped_delta_ci(p1, p2, groups, n=n, seed=3)
def match(big):
    if big:
        return cc.match_negatives(big_pos, neg_ids, big_neg)
    return cc.match_negatives(small_pos, neg_ids[:90], small_neg)

CASES = {
    "bootstrap_auroc": (lambda: boot(10**7), lambda: boot(200)),
    "paired_delta_auroc": (lambda: paired(10**7), lambda: paired(200)),
    "ablation_control": (lambda: ablation(10**7), lambda: ablation(200)),
    "grouped_delta_ci": (lambda: grouped(10**8), lambda: grouped(500)),
    "match_negatives": (lambda: match(True), lambda: match(False)),
}
INPUTS = {"y": y, "p1": p1, "p2": p2, "groups": groups, "big_pos": big_pos, "big_neg": big_neg}

def np_state_equal(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]

out = {
    "auroc_point": float(roc_auc_score(y, p1)),
    "label_objects_change_nothing": repr(grouped(500))
    == repr(cc.grouped_delta_ci(p1, p2, int_groups, n=500, seed=3)),
}
for name, (long_call, short_call) in CASES.items():
    reference = short_call()
    copies = {k: v.copy() for k, v in INPUTS.items()}
    ids_copy = list(neg_ids)
    np_before, py_before = np.random.get_state(), random.getstate()
    PROBE.update(armed=True, calls=0, fired=False)
    try:
        long_call()
        outcome = "returned"
    except KeyboardInterrupt:
        outcome = "KeyboardInterrupt"
    except BaseException as exc:
        outcome = type(exc).__name__
    PROBE["armed"] = False
    # Read what the interrupt left BEFORE the rerun, which could reseed or
    # rewrite it back: a global np.random.seed(3) in the rerun restores
    # exactly the state the interrupted call's own seed(3) had disturbed.
    out[name] = {
        "outcome": outcome,
        "interrupted_in_loop": PROBE["fired"],
        "global_numpy_rng_unchanged": bool(np_state_equal(np_before, np.random.get_state())),
        "global_random_rng_unchanged": py_before == random.getstate(),
        "changed_inputs": sorted(
            k for k, v in INPUTS.items() if not np.array_equal(v, copies[k])
        ) + ([] if neg_ids == ids_copy else ["neg_ids"]),
    }
    rerun = short_call()
    out[name]["rerun_equals_reference"] = repr(rerun) == repr(reference)
    out[name]["reference"] = repr(reference)
print(json.dumps(out), flush=True)
"""

_CASES = (
    "bootstrap_auroc",
    "paired_delta_auroc",
    "ablation_control",
    "grouped_delta_ci",
    "match_negatives",
)


@pytest.fixture(scope="module")
def interrupted():
    """Each long call in a child interpreter, interrupted mid-loop by a real SIGINT."""
    return _python(_INTERRUPT_CHILD)


@pytest.mark.parametrize("case", _CASES)
def test_sigint_mid_loop_propagates_and_leaves_no_state(interrupted, case):
    """SIGINT in a 10**7-resample loop (or a 200 000-positive match) leaves nothing behind.

    It must reach the caller as KeyboardInterrupt: not swallowed, not turned
    into a ValueError, and not answered with a partial interval. Nothing it
    leaves may change the next answer either. That rules out a global
    `np.random.seed`, a cached module-level RNG continuing its stream, and
    an input reordered in place and only restored on normal exit.
    """
    got = interrupted[case]
    assert got["interrupted_in_loop"] is True, got
    assert got["outcome"] == "KeyboardInterrupt", got
    assert got["global_numpy_rng_unchanged"] is True, got
    assert got["global_random_rng_unchanged"] is True, got
    assert got["changed_inputs"] == [], got
    # Positive control: the same call, uninterrupted, before and after the
    # interrupted one, gives the same bits.
    assert got["rerun_equals_reference"] is True, got


def test_the_interrupt_child_computed_real_answers(interrupted):
    """Positive control for the fixture: the uninterrupted calls really ran.

    Without it, a child whose short calls all raised would leave the reprs
    equal to each other and the test above would pass on nothing.
    """
    point = interrupted["auroc_point"]
    assert interrupted["bootstrap_auroc"]["reference"].startswith(f"AurocCI(point={point!r}, ")
    # The probing group labels give the same interval as the plain integers.
    assert interrupted["label_objects_change_nothing"] is True
    assert interrupted["match_negatives"]["reference"].startswith("MatchResult(matched_ids=['n")
    assert "n_positives=30, n_pool=90" in interrupted["match_negatives"]["reference"]


def _confounded_frame():
    rs = np.random.RandomState(1)
    n_pos, n_neg = 60, 240
    gc = np.r_[
        rs.normal(0.55, 0.05, n_pos),
        rs.normal(0.55, 0.05, n_neg // 2),
        rs.normal(0.45, 0.05, n_neg // 2),
    ]
    label = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    df = pd.DataFrame({"id": [f"s{i}" for i in range(len(gc))], "label": label, "gc": gc})
    probs = dict(zip(df["id"], label + rs.normal(0, 0.8, len(gc))))
    return df, probs


class _InterruptingMap(dict):
    """A prob_map whose lookup is interrupted part-way through the evaluated ids."""

    def __init__(self, data, after: int):
        super().__init__(data)
        self.lookups = 0
        self.after = after

    def __getitem__(self, key):
        self.lookups += 1
        if self.lookups > self.after:
            raise KeyboardInterrupt
        return super().__getitem__(key)


def test_keyboardinterrupt_from_prob_map_propagates_and_leaves_the_frame_untouched():
    df, probs = _confounded_frame()
    frame_before = df.copy(deep=True)
    kwargs = {"name": "gc", "max_smd": None, "bootstrap_n": 200, "seed": 5}

    # Positive control: the same evaluation with a plain dict succeeds.
    ref = cc.evaluate_confound(df, probs, ["gc"], 0.9, **kwargs)
    assert ref.n_positives == 60
    assert ref.n_matched_negatives == 60

    bad = _InterruptingMap(probs, after=37)
    with pytest.raises(KeyboardInterrupt) as info:
        cc.evaluate_confound(df, bad, ["gc"], 0.9, **kwargs)
    assert type(info.value) is KeyboardInterrupt  # itself, not a ValueError wrapping it
    assert bad.lookups == 38  # interrupted mid-way through the 120 lookups
    pd.testing.assert_frame_equal(df, frame_before, check_exact=True)
    assert dict(bad) == probs

    # Nothing left behind changes the next answer.
    assert repr(cc.evaluate_confound(df, probs, ["gc"], 0.9, **kwargs)) == repr(ref)


class _Count:
    """An integer-like count whose `__index__` can be interrupted."""

    def __init__(self, value, interrupt: bool):
        self.value, self.interrupt = value, interrupt

    def __index__(self):
        if self.interrupt:
            raise KeyboardInterrupt
        return self.value


def test_keyboardinterrupt_in_an_index_hook_is_not_rewrapped_as_typeerror():
    """`as_index` catches TypeError to name the argument; an interrupt is not one."""
    y = np.r_[np.ones(20, int), np.zeros(20, int)]
    p = y + np.random.RandomState(2).normal(0, 1, 40)
    # Positive control: an integer-like count is taken as the plain int it says.
    assert cc.bootstrap_auroc(y, p, n=_Count(50, False)) == cc.bootstrap_auroc(y, p, n=50)
    for call in (
        lambda n: cc.bootstrap_auroc(y, p, n=n),
        lambda n: cc.grouped_delta_ci(p, p - 0.1, np.arange(40) % 8, n=n),
        lambda n: cc.dinucleotide_shuffle("ACGTTGCAAGCT", 1, attempts=n),
    ):
        with pytest.raises(KeyboardInterrupt) as info:
            call(_Count(50, True))
        assert type(info.value) is KeyboardInterrupt
        assert info.value.__context__ is None


# --------------------------------------------------------------------------
# 2. bench/run.py:with_timeout -- fork, pipe, wait, kill.
# --------------------------------------------------------------------------

# mutmut runs the suite inside its mutants/ copy, which holds the package and
# tests but not bench/ (pyproject [tool.mutmut]). There, and only there, the
# bench tests are skipped: they test code mutmut does not mutate, while the
# package tests above still run against every mutant. A checkout without
# bench/run.py fails instead of skipping.
_IN_MUTMUT_SANDBOX = not BENCH_RUN.exists() and ROOT.name == "mutants"


def bench_test(fn):
    fn = pytest.mark.skipif(
        _IN_MUTMUT_SANDBOX, reason="bench/ is not copied into mutmut's sandbox"
    )(fn)
    return pytest.mark.skipif(
        sys.platform != "linux", reason="with_timeout uses the fork start method"
    )(fn)


_BENCH_PRELUDE = """
import json, os, signal, sys, threading, time
sys.path.insert(0, sys.argv[1])
sys.path.insert(0, os.path.join(sys.argv[1], "bench"))
import run as bench
"""

_CHILD_DIES = {
    # The OOM killer, or a competitor's C extension segfaulting, mid-operation.
    "killed by SIGKILL": "lambda: os.kill(os.getpid(), signal.SIGKILL)",
    "os._exit": "lambda: os._exit(3)",
    # attempt() reports `Exception`s; SystemExit is a BaseException.
    "sys.exit": "lambda: sys.exit(2)",
}


@pytest.fixture(scope="module")
def child_dies():
    cases = {
        "returns": "lambda: 7",
        "raises": "lambda: 1 / 0",
        **_CHILD_DIES,
    }
    body = "\n".join(
        f"""
try:
    out[{name!r}] = {{"returned": list(bench.with_timeout({fn}, 60))}}
except BaseException as exc:
    out[{name!r}] = {{"raised": type(exc).__name__}}"""
        for name, fn in cases.items()
    )
    return _python(_BENCH_PRELUDE + "out = {}\n" + body + "\nprint(json.dumps(out))")


@bench_test
def test_with_timeout_reports_a_child_that_returns_or_raises(child_dies):
    """Positive control for the xfails below: the paths with_timeout does handle."""
    secs, err = child_dies["returns"]["returned"]
    assert isinstance(secs, float) and err is None
    secs, err = child_dies["raises"]["returned"]
    assert isinstance(secs, float)
    assert err == "ZeroDivisionError: division by zero"


@bench_test
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="bench/run.py:732 with_timeout raises EOFError when the child dies without "
    "reporting (killed, os._exit, SystemExit) instead of returning (None, error)",
)
@pytest.mark.parametrize("how", list(_CHILD_DIES))
def test_with_timeout_reports_a_child_that_dies_before_reporting(child_dies, how):
    """A killed competitor is a result for the scaling table, not a crash of the run.

    When the child dies without sending, the parent's pipe hits EOF. `poll`
    says readable, and `recv()` raises EOFError out of with_timeout, through
    task_scaling, and out of main() before any result file is written. Hours of
    finished tasks are lost to one competitor that segfaulted.
    """
    got = child_dies[how]
    assert "raised" not in got, f"with_timeout raised {got.get('raised')} for a child that died"
    secs, err = got["returned"]
    assert secs is None
    assert isinstance(err, str) and err


@bench_test
def test_with_timeout_kills_and_reaps_a_child_that_overruns_its_budget(tmp_path):
    """Positive control for the budget: an overrun is killed, reported and reaped."""
    pidfile = tmp_path / "child.pid"
    try:
        got = _python(
            _BENCH_PRELUDE
            + """
pidfile = sys.argv[2]
def fn():
    open(pidfile, "w").write(str(os.getpid()))
    time.sleep(600)
res = bench.with_timeout(fn, 1)
pid = int(open(pidfile).read())
try:
    state = "alive" if os.waitpid(pid, os.WNOHANG) == (0, 0) else "zombie"
except ChildProcessError:
    state = "reaped"
print(json.dumps({"result": list(res), "child": state}))
""",
            str(pidfile),
        )
    finally:
        _kill_if_alive(pidfile)
    assert got == {"result": [None, "timeout: killed after 1 s"], "child": "reaped"}


@bench_test
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="bench/run.py:731 a KeyboardInterrupt while with_timeout waits leaves its forked "
    "child running, and interpreter exit then joins it, so Ctrl-C blocks until it ends",
)
def test_sigint_to_the_parent_while_it_waits_does_not_leave_the_child_running(tmp_path):
    """Ctrl-C (SIGINT to the bench process only) while a competitor runs under its budget.

    The KeyboardInterrupt leaves `recv.poll(budget)` and skips the kill. The
    forked child is non-daemon, so multiprocessing's exit handler joins it. The
    interrupted run then does not exit until the competitor finishes, and for a
    hung competitor (the case the budget exists for) it never does.
    """
    pidfile = tmp_path / "child.pid"
    script = (
        _BENCH_PRELUDE
        + """
pidfile = sys.argv[2]
out = {"before": list(bench.with_timeout(lambda: 5, 60))}
def fn():
    open(pidfile + ".tmp", "w").write(str(os.getpid()))
    os.replace(pidfile + ".tmp", pidfile)
    time.sleep(600)
try:
    bench.with_timeout(fn, 300)
    out["raised"] = None
except BaseException as exc:
    out["raised"] = type(exc).__name__
pid = int(open(pidfile).read())
try:
    out["child"] = "alive" if os.waitpid(pid, os.WNOHANG) == (0, 0) else "zombie"
except ChildProcessError:
    out["child"] = "reaped"
if out["child"] == "alive":
    os.kill(pid, signal.SIGKILL)  # so this test leaves nothing running either way
print(json.dumps(out), flush=True)
"""
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(ROOT), str(pidfile)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_file(pidfile, proc)
        proc.send_signal(signal.SIGINT)  # the parent only, as `kill -INT` does
        stdout, stderr = proc.communicate(timeout=HARNESS_TIMEOUT)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        _kill_if_alive(pidfile)
    if proc.returncode != 0:
        raise HarnessError(f"child exited {proc.returncode}\n{stderr[-2000:]}")
    got = json.loads(stdout.strip().splitlines()[-1])
    # Positive controls: the normal path works, and the interrupt reaches the
    # caller as itself.
    assert got["before"][1] is None
    assert got["raised"] == "KeyboardInterrupt"
    assert got["child"] == "reaped", "the forked child was left running after Ctrl-C"


def _stub_rscript(tmp_path: Path) -> dict:
    """An `Rscript` that hangs, as a slow matchit() does at the largest scaling size."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    stub = bindir / "Rscript"
    stub.write_text('#!/bin/sh\necho $$ > "$GRANDCHILD_PIDFILE"\nexec sleep 600\n')
    stub.chmod(0o755)
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    return {
        **os.environ,
        "PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', '')}",
        "TMPDIR": str(tmpdir),
        "GRANDCHILD_PIDFILE": str(tmp_path / "rscript.pid"),
    }


_MATCHIT_UNDER_BUDGET = (
    _BENCH_PRELUDE
    + """
import pandas as pd
df = pd.DataFrame({"id": list("abcdef"), "label": [1, 0, 0, 1, 0, 0], "gc": [.1, .2, .3, .4, .5, .6]})
# The exact job task_scaling builds for MatchIt.
res = bench.with_timeout(lambda: bench.run_matchit(df, "label", ["gc"], 0.2), 2)
pid = int(open(os.environ["GRANDCHILD_PIDFILE"]).read())
try:
    os.kill(pid, 0)
    alive = True
except ProcessLookupError:
    alive = False
print(json.dumps({
    "result": list(res),
    "rscript_alive": alive,
    "tmp_left": sorted(os.listdir(os.environ["TMPDIR"])),
}))
"""
)


@pytest.fixture
def matchit_timeout(tmp_path):
    env = _stub_rscript(tmp_path)
    try:
        yield _python(_MATCHIT_UNDER_BUDGET, env=env)
    finally:
        _kill_if_alive(Path(env["GRANDCHILD_PIDFILE"]))


@bench_test
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="bench/run.py:735 the budget kill SIGKILLs the forked child only, so the "
    "Rscript it started keeps running alongside every later timing",
)
def test_budget_kill_also_stops_the_rscript_the_child_started(matchit_timeout):
    # Positive control: the overrun is detected and reported as such.
    assert matchit_timeout["result"] == [None, "timeout: killed after 2 s"]
    assert matchit_timeout["rscript_alive"] is False, "Rscript outlived the budget kill"


@bench_test
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="bench/run.py:735 the budget kill is a SIGKILL, so run_matchit's "
    "TemporaryDirectory (with the input CSV) is never removed",
)
def test_budget_kill_leaves_no_temporary_directory_behind(matchit_timeout):
    assert matchit_timeout["result"] == [None, "timeout: killed after 2 s"]
    assert matchit_timeout["tmp_left"] == [], "run_matchit's temp dir survived the kill"


@bench_test
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="bench/run.py:733 after the result arrives with_timeout joins the child with no "
    "timeout, so a child that lingers (a non-daemon thread) holds it past the budget",
)
def test_with_timeout_does_not_wait_past_its_budget_for_a_lingering_child(tmp_path):
    """A competitor that returns but leaves a non-daemon worker thread behind.

    The child has sent its result, but the process will not exit until the
    thread ends, and the unbounded `proc.join()` waits for it. No wall clock
    is read: the thread writes a marker when it ends, four seconds after a
    0.5 s budget, and the question is whether with_timeout returned first.
    """
    marker = tmp_path / "thread-finished"
    got = _python(
        _BENCH_PRELUDE
        + """
marker = sys.argv[2]
def fn():
    def worker():
        time.sleep(4)
        open(marker, "w").write("done")
    threading.Thread(target=worker).start()
    return 1
res = bench.with_timeout(fn, 0.5)
print(json.dumps({"result": list(res), "waited_for_thread": os.path.exists(marker)}))
""",
        str(marker),
    )
    # Positive control: the result itself was delivered.
    assert isinstance(got["result"][0], float) and got["result"][1] is None
    assert got["waited_for_thread"] is False, "with_timeout blocked until the child's thread ended"

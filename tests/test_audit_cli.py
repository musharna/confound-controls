"""Command-line audit: exit codes, stdout vs stderr, --help, bad flags, missing args.

The package itself has no command line (no console script, no __main__). The
commands a person or CI runs are:

* scripts/guardrails-hooks.py  - the AST house-rule hook pre-commit runs on .py files;
* bench/run.py                 - the benchmark (argparse), documented in BENCHMARK.md;
* bench/mlconfound_worker.py   - the child bench/run.py runs in mlconfound's own venv.

Every check here drives the real script in a child process, or the real
bench/run.py main() with only the slow competitor tasks replaced by the
committed bench/results.json. Nothing writes inside the checkout: bench runs
happen in a copy under tmp_path.

Tests marked xfail(strict=True) reproduce a bug that is still in the code; each
one passes its positive control first, so it fails on the stated defect only.
"""

from __future__ import annotations

import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
HOOKS = ROOT / "scripts" / "guardrails-hooks.py"
RUN = ROOT / "bench" / "run.py"
WORKER = ROOT / "bench" / "mlconfound_worker.py"

_SUBJECTS = (HOOKS, RUN, WORKER)
if not all(p.exists() for p in _SUBJECTS):
    # mutmut copies only confound_controls/, tests/ and README.md into mutants/
    # (pyproject [tool.mutmut]); these scripts are not under mutation and are not
    # in that copy. Anywhere else a missing script is a real failure, not a skip.
    if ROOT.name == "mutants":
        pytest.skip("bench/ and scripts/ are not in mutmut's copy", allow_module_level=True)
    raise FileNotFoundError([str(p) for p in _SUBJECTS if not p.exists()])

REPLACE_MSG = "bare str.replace() discards its result (silent no-op)"
DEFUSED_MSG = (
    "except ParseError with defusedxml imported: DefusedXmlException is a "
    "ValueError, not a ParseError; the attack path escapes unwrapped"
)


def _py(*argv, cwd=None, env=None):
    return subprocess.run(
        [sys.executable, *map(str, argv)],
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
        check=False,
    )


def _hook(tmp_path, *names):
    return _py(HOOKS, *names, cwd=tmp_path)


def _write(tmp_path, name, content):
    p = tmp_path / name
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")
    return p


def _python_compiles(path):
    """Python's own verdict on a source file: compile its bytes as the importer does."""
    prog = "import sys; compile(open(sys.argv[1], 'rb').read(), sys.argv[1], 'exec')"
    return _py("-c", prog, path).returncode == 0


# ------------------------------------------------------------ guardrails-hooks.py


def test_hook_violation_on_stdout_with_exit_1_clean_file_exit_0(tmp_path):
    _write(tmp_path, "bad.py", 'x = 1\ns.replace("a", "b")\n')
    _write(tmp_path, "good.py", 's = s.replace("a", "b")\nos.replace(tmp, path)\n')

    ok = _hook(tmp_path, "good.py")
    assert (ok.returncode, ok.stdout, ok.stderr) == (0, "", "")

    hit = _hook(tmp_path, "good.py", "bad.py")
    assert hit.returncode == 1
    assert hit.stdout == f"bad.py:2: {REPLACE_MSG}\n"
    assert hit.stderr == ""


def test_hook_with_no_file_arguments_exits_0_silently(tmp_path):
    # pre-commit passes no file when none of the staged files is Python.
    none = _hook(tmp_path)
    assert (none.returncode, none.stdout, none.stderr) == (0, "", "")
    # Positive control: an argument IS read and can fail the run.
    _write(tmp_path, "bad.py", 's.replace("a", "b")\n')
    assert _hook(tmp_path, "bad.py").returncode == 1


def test_hook_defused_parseerror_exact_report(tmp_path):
    body = "try:\n    ET.fromstring(x)\nexcept {}:\n    pass\n"
    _write(
        tmp_path, "leak.py", "import defusedxml.ElementTree as ET\n" + body.format("ET.ParseError")
    )
    _write(
        tmp_path,
        "covered.py",
        "from defusedxml import ElementTree as ET\n" + body.format("(ET.ParseError, ValueError)"),
    )
    _write(
        tmp_path, "stdlib.py", "import xml.etree.ElementTree as ET\n" + body.format("ET.ParseError")
    )

    ok = _hook(tmp_path, "covered.py", "stdlib.py")
    assert (ok.returncode, ok.stdout, ok.stderr) == (0, "", "")

    hit = _hook(tmp_path, "covered.py", "leak.py", "stdlib.py")
    assert hit.returncode == 1
    assert hit.stdout == f"leak.py:4: {DEFUSED_MSG}\n"
    assert hit.stderr == ""


def test_hook_syntax_error_goes_to_stderr_and_does_not_mask_other_files(tmp_path):
    _write(tmp_path, "broken.py", "def (:\n")
    _write(tmp_path, "bad.py", 's.replace("a", "b")\n')

    alone = _hook(tmp_path, "broken.py")
    assert alone.returncode == 0  # ruff reports syntax; the hook must not double-report
    assert alone.stdout == ""
    assert alone.stderr.startswith("broken.py: skipped (SyntaxError: ")
    assert alone.stderr.endswith(")\n")

    both = _hook(tmp_path, "broken.py", "bad.py")
    assert both.returncode == 1
    assert both.stdout == f"bad.py:1: {REPLACE_MSG}\n"
    assert both.stderr.startswith("broken.py: skipped (SyntaxError: ")


def test_hook_unreadable_path_fails_closed(tmp_path):
    _write(tmp_path, "good.py", "x = 1\n")
    assert _hook(tmp_path, "good.py").returncode == 0
    gone = _hook(tmp_path, "good.py", "missing.py")
    assert gone.returncode == 1  # never a silent pass on a file it did not read
    assert gone.stdout == ""
    assert "FileNotFoundError" in gone.stderr
    assert "missing.py" in gone.stderr


@pytest.mark.xfail(
    strict=True,
    reason="guardrails-hooks.py:87 reads UTF-8 with the BOM kept; ast.parse rejects U+FEFF, "
    "so a BOM-prefixed .py is 'skipped' and its violations pass with exit 0",
)
def test_hook_checks_a_utf8_bom_file(tmp_path):
    bom = _write(tmp_path, "bom.py", b'\xef\xbb\xbfs.replace("a", "b")\n')
    plain = _write(tmp_path, "plain.py", 's.replace("a", "b")\n')
    assert _python_compiles(bom) and _python_compiles(plain)  # both are valid Python
    assert _hook(tmp_path, plain.name).stdout == f"plain.py:1: {REPLACE_MSG}\n"

    res = _hook(tmp_path, bom.name)
    assert res.stdout == f"bom.py:1: {REPLACE_MSG}\n", res.stderr
    assert res.returncode == 1


@pytest.mark.xfail(
    strict=True,
    reason="guardrails-hooks.py:87 forces encoding='utf-8', ignoring a PEP 263 coding "
    "cookie, so a valid latin-1 .py crashes the hook with UnicodeDecodeError",
)
def test_hook_honours_a_pep263_coding_cookie(tmp_path):
    src = b'# -*- coding: latin-1 -*-\nname = "caf\xe9"\ns.replace("a", "b")\n'
    latin = _write(tmp_path, "latin.py", src)
    utf8 = _write(tmp_path, "utf8.py", src.decode("latin-1").encode("utf-8"))
    assert _python_compiles(latin) and _python_compiles(utf8)
    assert _hook(tmp_path, utf8.name).stdout == f"utf8.py:3: {REPLACE_MSG}\n"

    res = _hook(tmp_path, latin.name)
    assert res.stderr == ""
    assert res.stdout == f"latin.py:3: {REPLACE_MSG}\n"
    assert res.returncode == 1


@pytest.mark.xfail(
    strict=True,
    reason="guardrails-hooks.py:37-38 flags any .replace with two str-literal args, so a "
    "real rename or an in-place DataFrame.replace is rejected as a 'silent no-op'",
)
@pytest.mark.parametrize(
    "legit",
    [
        'import os\nos.replace("results.tmp", "results.json")\n',
        'import pandas as pd\ndf = pd.DataFrame({"a": ["NA"]})\ndf.replace("NA", "", inplace=True)\n',
    ],
    ids=["os.replace-literal-paths", "DataFrame.replace-inplace"],
)
def test_hook_does_not_flag_a_replace_that_has_an_effect(tmp_path, legit):
    _write(tmp_path, "noop.py", 's.replace("a", "b")\n')
    assert _hook(tmp_path, "noop.py").returncode == 1  # the rule still fires on a no-op

    _write(tmp_path, "legit.py", legit)
    res = _hook(tmp_path, "legit.py")
    assert res.stdout == ""
    assert res.returncode == 0


# ------------------------------------------------------------------ bench/run.py


def _flags_in_docs():
    """Every --flag the docs tell a reader to pass to bench/run.sh or bench/run.py."""
    lines = (ROOT / "BENCHMARK.md").read_text(encoding="utf-8").splitlines()
    lines += (ROOT / "bench" / "run.sh").read_text(encoding="utf-8").splitlines()
    found = set()
    for line in lines:
        if "run.sh" in line or "run.py" in line or line.startswith("# "):
            found |= set(re.findall(r"(?<![\w-])--[a-z][a-z-]*", line))
    return found


def test_run_help_exits_0_on_stdout_and_lists_every_documented_flag():
    documented = _flags_in_docs()
    assert documented == {"--quick", "--no-doc", "--render-only"}  # the extraction works

    res = _py(RUN, "--help")
    assert res.returncode == 0
    assert res.stderr == ""
    assert res.stdout.startswith("usage: run.py ")
    assert "Head-to-head benchmark: confound-controls against live alternatives." in res.stdout
    for flag in sorted(documented | {"--seeds", "--shuffle-seeds", "--uniform-draws", "--budget"}):
        assert re.search(rf"^\s+{re.escape(flag)}\b", res.stdout, re.MULTILINE), flag


@pytest.mark.parametrize(
    ("argv", "err"),
    [
        (["--bogus"], "run.py: error: unrecognized arguments: --bogus\n"),
        (["--seeds", "x"], "run.py: error: argument --seeds: invalid int value: 'x'\n"),
        (["--budget", "soon"], "run.py: error: argument --budget: invalid float value: 'soon'\n"),
        (["--seeds"], "run.py: error: argument --seeds: expected one argument\n"),
    ],
    ids=["unknown-flag", "bad-int", "bad-float", "missing-value"],
)
def test_run_bad_flag_exits_2_with_usage_on_stderr(argv, err):
    bad = _py(RUN, *argv)
    assert bad.returncode == 2
    assert bad.stdout == ""
    assert bad.stderr.startswith("usage: run.py ")
    assert bad.stderr.endswith(err)
    # Positive control: the same flag with a valid value parses (--help then exits 0).
    good = [a for a in argv if a.startswith("--") and a != "--bogus"]
    fixed = {"--seeds": ["--seeds", "3"], "--budget": ["--budget", "1.5"]}
    ok = _py(RUN, *(fixed.get(good[0], []) if good else []), "--help")
    assert (ok.returncode, ok.stderr) == (0, "")


def _bench_copy(tmp_path):
    """A tree run.py treats as ROOT: its own file, its fixtures, results.json, BENCHMARK.md."""
    (tmp_path / "bench").mkdir()
    (tmp_path / "tests").mkdir()
    shutil.copy(RUN, tmp_path / "bench" / "run.py")
    shutil.copy(ROOT / "bench" / "results.json", tmp_path / "bench" / "results.json")
    for name in ("test_balance.py", "test_battery.py"):
        shutil.copy(ROOT / "tests" / name, tmp_path / "tests" / name)
    shutil.copy(ROOT / "BENCHMARK.md", tmp_path / "BENCHMARK.md")
    return tmp_path


def test_render_only_rebuilds_the_committed_tables_and_no_doc_is_honoured(tmp_path):
    tree = _bench_copy(tmp_path)
    committed_md = (ROOT / "bench" / "results.md").read_text(encoding="utf-8")
    doc = tree / "BENCHMARK.md"
    begin, end = "<!-- bench:begin -->", "<!-- bench:end -->"
    head, rest = doc.read_text(encoding="utf-8").split(begin, 1)
    stale = f"{head}{begin}\nSTALE\n{end}{rest.split(end, 1)[1]}"
    doc.write_text(stale, encoding="utf-8")

    res = _py(tree / "bench" / "run.py", "--render-only", "--no-doc", cwd=tree)
    assert res.returncode == 0, res.stderr
    assert res.stderr == ""
    assert (tree / "bench" / "results.md").read_text(encoding="utf-8") == committed_md
    assert res.stdout.rstrip("\n") == committed_md.rstrip("\n")
    assert doc.read_text(encoding="utf-8") == stale  # --no-doc: BENCHMARK.md untouched

    res = _py(tree / "bench" / "run.py", "--render-only", cwd=tree)
    assert res.returncode == 0, res.stderr
    assert doc.read_bytes() == (ROOT / "BENCHMARK.md").read_bytes()


@pytest.fixture
def bench_run(tmp_path, monkeypatch):
    """bench/run.py imported, writing into tmp_path, with the slow competitor tasks
    replaced by the committed results.json. task_classifier/lalonde/shuffle/scaling
    each record their call so a test can tell whether any work started."""
    spec = importlib.util.spec_from_file_location("_audit_bench_run", RUN)
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    saved = json.loads((ROOT / "bench" / "results.json").read_text(encoding="utf-8"))
    calls = []

    def stub(name, value):
        def f(*args):
            calls.append(name)
            return value

        return f

    vers = {k: v for k, v in saved["versions"].items() if k != "mlconfound"}
    monkeypatch.setattr(run, "BENCH", tmp_path)
    monkeypatch.setattr(run, "versions", lambda: dict(vers))
    monkeypatch.setattr(run, "availability", lambda: dict(saved["availability"]))
    ml = saved["versions"]["mlconfound"]
    monkeypatch.setattr(run, "task_classifier", stub("classifier", (saved["classifier"], ml)))
    lal = (saved["lalonde"], saved["lalonde_meta"])
    monkeypatch.setattr(run, "task_lalonde", stub("lalonde", lal))
    shuf = tuple(saved[k] for k in ("shuffle", "uniformity", "seed_pairs", "seed_pairs_expected"))
    monkeypatch.setattr(run, "task_shuffle", stub("shuffle", shuf))
    monkeypatch.setattr(run, "task_scaling", stub("scaling", saved["scaling"]))
    state = random.getstate()  # main() calls random.seed(0)
    yield run, calls
    random.setstate(state)


def test_main_writes_the_committed_results_from_the_committed_task_outputs(bench_run, tmp_path):
    run, calls = bench_run
    assert run.main(["--seeds", "10", "--budget", "60", "--no-doc"]) == 0
    assert calls == ["classifier", "lalonde", "shuffle", "scaling"]
    assert (tmp_path / "results.json").read_bytes() == (
        ROOT / "bench" / "results.json"
    ).read_bytes()
    assert (tmp_path / "results.md").read_bytes() == (ROOT / "bench" / "results.md").read_bytes()
    assert (tmp_path / "results.csv").read_text().splitlines()[0] == (
        "scenario,seed,tool,question,answer,score,seconds"
    )


@pytest.mark.xfail(
    strict=True,
    raises=IndexError,
    reason="bench/run.py:1023 accepts --seeds 0 (or negative); every task runs, then "
    "render() at :862 indexes res['seeds'][0] and the run dies before results.json is written",
)
def test_run_rejects_a_zero_seed_count_before_any_task_runs(bench_run, tmp_path, capsys):
    run, calls = bench_run
    assert run.main(["--seeds", "1", "--no-doc"]) == 0  # positive control: 1 seed completes
    assert (tmp_path / "results.json").exists()
    (tmp_path / "results.json").unlink()
    calls.clear()

    with pytest.raises(SystemExit) as exc:
        run.main(["--seeds", "0", "--no-doc"])
    assert exc.value.code == 2
    assert calls == []
    assert "--seeds" in capsys.readouterr().err


# ---------------------------------------------- bench/mlconfound_worker.py contract

FAKE_STATS = """
import json, os
from types import SimpleNamespace

def partial_confound_test(y, yhat, c, *, cat_y, num_perms, random_state, progress, n_jobs):
    with open(os.environ["FAKE_LOG"], "a") as fh:
        fh.write(json.dumps({"n": len(y), "seed_type": type(random_state).__name__,
                             "cat_y": cat_y, "num_perms": num_perms, "progress": progress,
                             "n_jobs": n_jobs, "c0": float(c[0])}) + "\\n")
    return SimpleNamespace(p=random_state / 1000 + len(y))
"""


def _fake_mlconfound(tmp_path):
    site = tmp_path / "fake-site"
    (site / "mlconfound").mkdir(parents=True)
    (site / "mlconfound" / "__init__.py").write_text("")
    (site / "mlconfound" / "stats.py").write_text(FAKE_STATS)
    dist = site / "mlconfound-9.9.9.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: mlconfound\nVersion: 9.9.9\n")
    return site


def _jobs():
    return [
        (np.array([0, 1, 1]), np.array([0.1, 0.9, 0.8]), np.array([5.0, 6.0, 7.0]), 7),
        (np.array([1, 0, 1, 0, 1]), np.linspace(0, 1, 5), np.array([2.5] * 5), 123),
    ]


def test_run_mlconfound_round_trips_through_the_real_worker(bench_run, tmp_path, monkeypatch):
    run, _ = bench_run
    shutil.copy(WORKER, tmp_path / WORKER.name)  # run.BENCH is tmp_path in this fixture
    site = _fake_mlconfound(tmp_path)
    log = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_LOG", str(log))
    # run.py launches the venv python with -I, which drops PYTHONPATH; this stand-in
    # interpreter keeps every other argument and adds the fake mlconfound to the path.
    shim = tmp_path / "python"
    shim.write_text(
        f'#!/bin/sh\n[ "$1" = "-I" ] || exit 64\nshift\n'
        f'PYTHONPATH="{site}" exec "{sys.executable}" "$@"\n'
    )
    shim.chmod(0o755)
    monkeypatch.setattr(run, "MLCONFOUND_PY", shim)

    out = run.run_mlconfound(_jobs())
    assert out["version"] == "9.9.9"
    assert [r["p"] for r in out["results"]] == [7 / 1000 + 3, 123 / 1000 + 5]
    assert all(isinstance(r["seconds"], float) and r["seconds"] >= 0 for r in out["results"])
    logged = [json.loads(x) for x in log.read_text().splitlines()]
    fixed = {"seed_type": "int", "cat_y": True, "num_perms": 1000, "progress": False, "n_jobs": 1}
    assert logged == [{"n": 3, **fixed, "c0": 5.0}, {"n": 5, **fixed, "c0": 2.5}]

    # Negative: a worker that exits non-zero is reported with its stderr, never parsed.
    dead = tmp_path / "dead-python"
    dead.write_text('#!/bin/sh\necho "worker blew up" >&2\nexit 3\n')
    dead.chmod(0o755)
    monkeypatch.setattr(run, "MLCONFOUND_PY", dead)
    with pytest.raises(RuntimeError, match=r"^mlconfound_worker failed: worker blew up$"):
        run.run_mlconfound(_jobs())


@pytest.mark.xfail(
    strict=True,
    reason="bench/mlconfound_worker.py:53 splats argv into main(); a missing argument is a "
    "TypeError traceback (exit 1) naming main()'s parameters, not a usage error (exit 2)",
)
def test_worker_missing_arguments_is_a_usage_error(tmp_path, monkeypatch):
    site = _fake_mlconfound(tmp_path)
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "calls.jsonl"))
    env = {"PYTHONPATH": str(site), "FAKE_LOG": str(tmp_path / "calls.jsonl"), "PATH": ""}
    y, yhat, c, seed = _jobs()[0]
    np.savez(tmp_path / "jobs.npz", y_0=y, yhat_0=yhat, c_0=c, seed_0=seed)
    ok = _py(WORKER, tmp_path / "jobs.npz", tmp_path / "out.json", env=env)
    assert (ok.returncode, ok.stderr) == (0, "")  # positive control: the documented call
    assert json.loads((tmp_path / "out.json").read_text())["results"][0]["p"] == 3.007

    for argv in ([], [tmp_path / "jobs.npz"]):
        res = _py(WORKER, *argv, env=env)
        assert res.returncode == 2, res.stderr
        assert "usage:" in res.stderr.lower()

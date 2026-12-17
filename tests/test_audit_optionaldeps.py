"""Audit: behaviour when an optional package, an external binary or a file is absent.

The package itself has no optional dependency: numpy, scipy, scikit-learn and
pandas are declared and imported at module level. Everything optional lives
around it:

- hypothesis, which tests/test_properties.py needs and the `[test]` extra does
  not install (CI's tests.yml runs `pytest -q` without it);
- bench/run.py's competitors: causalml, psmpy and ushuffle (Python imports),
  MatchIt (an `Rscript` on PATH with the R package installed), and mlconfound
  (a separate interpreter at bench/.venv-mlconfound/bin/python).

bench/run.py promises "A tool that is missing is reported as missing with the
reason, never scored", and `availability()` is "Which tool can run here; for
one that cannot, why not." The tests below drive the real import system, a
real `Rscript` lookup on PATH, a real interpreter in a real venv and a real
pytest run, each with the tool absent and, as the positive control, present.

Absence is simulated by a meta-path finder that raises the same
ModuleNotFoundError Python raises for a package that is not installed, so the
tests give the same answer on a machine that has the bench environment.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from importlib.abc import MetaPathFinder
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"

posix_only = pytest.mark.skipif(os.name != "posix", reason="stub Rscript is a /bin/sh script")


# --------------------------------------------------------------------- helpers


class _Absent(MetaPathFinder):
    """Make packages (and their submodules) import as if they were not installed."""

    def __init__(self, names):
        self.names = set(names)

    def find_spec(self, name, path=None, target=None):
        for gone in self.names:
            if name == gone or name.startswith(gone + "."):
                raise ModuleNotFoundError(f"No module named {gone!r}", name=name)


# The same finder, as source for a child interpreter.
_ABSENT_SRC = textwrap.dedent(
    """
    import sys
    from importlib.abc import MetaPathFinder
    class _Absent(MetaPathFinder):
        def __init__(self, names):
            self.names = set(names)
        def find_spec(self, name, path=None, target=None):
            for gone in self.names:
                if name == gone or name.startswith(gone + "."):
                    raise ModuleNotFoundError(f"No module named {gone!r}", name=name)
            return None
    """
)


def _child(code: str, absent: list[str], cwd: Path) -> subprocess.CompletedProcess:
    """Run `code` in a fresh, isolated interpreter that sees `absent` as uninstalled."""
    prog = (
        _ABSENT_SRC
        + f"sys.meta_path.insert(0, _Absent({absent!r}))\n"
        + f"sys.path.insert(0, {str(ROOT)!r})\n"
        + textwrap.dedent(code)
    )
    return subprocess.run(
        [sys.executable, "-I", "-c", prog],
        capture_output=True,
        text=True,
        cwd=cwd,
        check=False,
        timeout=300,
    )


@pytest.fixture(scope="module")
def bench():
    """bench/run.py as a module, loaded from the checkout without running main()."""
    spec = importlib.util.spec_from_file_location("_audit_bench_run", BENCH / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def tools_absent(monkeypatch):
    """The three Python competitors absent, and the stubs this test adds forgotten after."""
    names = ("causalml", "psmpy", "ushuffle")
    for name in list(sys.modules):
        if name.partition(".")[0] in names:
            monkeypatch.delitem(sys.modules, name)
    finder = _Absent(names)
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    yield finder
    for name in list(sys.modules):
        if name.partition(".")[0] in names:
            del sys.modules[name]
    importlib.invalidate_caches()


def _stub_package(where: Path, name: str, body: str) -> None:
    pkg = where / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(body)


def _stub_rscript(bindir: Path, *, stdout: str = "", stderr: str = "", code: int = 0) -> None:
    """An `Rscript` that answers r_version()'s one call: `Rscript -e <expr>`."""
    bindir.mkdir(parents=True, exist_ok=True)
    script = bindir / "Rscript"
    script.write_text(
        "#!/bin/sh\n"
        '[ "$1" = "-e" ] || { echo "unexpected argv: $*" >&2; exit 64; }\n'
        f"printf '%s' '{stdout}'\n"
        f"printf '%s\\n' '{stderr}' >&2\n"
        f"exit {code}\n"
    )
    script.chmod(0o755)


# ------------------------------------------------- the package and its own deps


# Every third-party module the package calls into, top-level packages first.
# The submodules are listed on their own because sklearn imports scipy itself:
# with all of scipy absent sklearn fails first, so only blocking the submodule
# shows where the package's own import of it happens. (scipy.spatial and
# sklearn.preprocessing are also imported by sklearn.metrics, so for those two
# the answer cannot depend on where this package imports them; for
# sklearn.linear_model it can.) pandas is left out on purpose: battery.py
# imports it for annotations only and never calls it, so whether its absence
# fails the import is not a promise worth pinning.
HARD_DEPS = (
    "numpy",
    "scipy",
    "sklearn",
    "scipy.spatial",
    "sklearn.metrics",
    "sklearn.linear_model",
    "sklearn.preprocessing",
)
# Test-only and bench-only packages: the library must never need one.
NOT_DEPS = (
    "hypothesis",
    "pytest",
    "causalml",
    "psmpy",
    "ushuffle",
    "mlconfound",
    "matplotlib",
    "statsmodels",
    "rpy2",
)


def test_a_missing_hard_dependency_fails_at_import_and_an_optional_one_is_never_needed(
    tmp_path,
):
    # Positive control: with every test-only and bench-only package absent the
    # package imports and its public functions give their exact answers. A
    # library function that reached for one lazily would fail here.
    ok = _child(
        textwrap.dedent(
            """
        import confound_controls as cc
        print(repr(sorted(cc.dinucleotide_counts("ACGTAC").items())))
        print(repr(cc.bootstrap_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n=10, seed=0)))
        m = cc.match_negatives([[0.0]], ["near", "far"], [[0.1], [5.0]])
        print(repr((m.matched_ids, m.unmatched_positions, m.n_pool)))
        """
        )
        + f"print(sorted(n for n in sys.modules if n.partition('.')[0] in {NOT_DEPS!r}))\n",
        list(NOT_DEPS),
        tmp_path,
    )
    assert ok.returncode == 0, ok.stderr
    assert ok.stdout.splitlines() == [
        "[('AC', 2), ('CG', 1), ('GT', 1), ('TA', 1)]",
        "AurocCI(point=1.0, lo=1.0, hi=1.0)",
        "(['near'], [], 2)",
        "[]",
    ]

    # A declared dependency that is missing is refused by `import
    # confound_controls` itself, naming the package -- not at the first call
    # that happens to need it, deep inside a matcher or a bootstrap.
    for dep in HARD_DEPS:
        res = _child("import confound_controls\nprint('imported')", [dep], tmp_path)
        assert res.returncode == 1, (dep, res.stdout, res.stderr)
        assert res.stdout == ""
        assert res.stderr.splitlines()[-1] == f"ModuleNotFoundError: No module named '{dep}'"
        assert f"{os.sep}confound_controls{os.sep}__init__.py" in res.stderr


def test_the_property_tests_skip_without_hypothesis_instead_of_breaking_collection(tmp_path):
    # tests.yml installs `.[test]`, which does not include hypothesis, and runs
    # `pytest -q`. test_properties.py must then be reported as skipped with
    # the reason, not fail collection (exit 2) and take the suite red.
    # Entry-point plugins off: hypothesis ships one, which would import the
    # package this run is pretending is absent before any test module does.
    env = {**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}

    def pytest_child(targets: list[Path], absent: list[str]) -> subprocess.CompletedProcess:
        # pytest runs inside the child, after the finder is installed, so the
        # test module's import sees the package as not installed.
        args = ["-q", "-rs", "-p", "no:cacheprovider", *map(str, targets)]
        boot = (
            _ABSENT_SRC
            + f"sys.meta_path.insert(0, _Absent({absent!r}))\n"
            + "import pytest\n"
            + f"sys.exit(pytest.main({args!r}))\n"
        )
        return subprocess.run(
            [sys.executable, "-c", boot],
            capture_output=True,
            text=True,
            cwd=ROOT,
            env=env,
            check=False,
            timeout=300,
        )

    properties = ROOT / "tests" / "test_properties.py"
    # Positive control first: the same harness, on a module whose optional
    # import IS there, runs its test rather than skipping it -- so a skip
    # below is the missing package, not the harness.
    probe = tmp_path / "test_probe_optional.py"
    probe.write_text(
        "import pytest\n"
        "json = pytest.importorskip('json')\n"
        "def test_runs():\n"
        "    assert json.loads('[1]') == [1]\n"
    )
    ran = pytest_child([probe], ["hypothesis"])
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert ran.stdout.splitlines()[-1].startswith("1 passed in "), ran.stdout

    # Alone, the module is skipped whole: nothing is collected (exit 5), and
    # in particular it is not a collection error (exit 2).
    alone = pytest_child([properties], ["hypothesis"])
    assert alone.returncode == pytest.ExitCode.NO_TESTS_COLLECTED, alone.stdout + alone.stderr
    lines = alone.stdout.splitlines()
    reason = [ln for ln in lines if ln.startswith("SKIPPED [1] ")]
    assert len(reason) == 1, alone.stdout
    assert reason[0].startswith("SKIPPED [1] tests/test_properties.py:"), reason[0]
    assert reason[0].endswith(": could not import 'hypothesis': No module named 'hypothesis'"), (
        reason[0]
    )
    assert lines[-1].startswith("1 skipped in "), lines[-1]

    # Beside other tests, as in CI's `pytest -q`, the run is green.
    both = pytest_child([properties, probe], ["hypothesis"])
    assert both.returncode == pytest.ExitCode.OK, both.stdout + both.stderr
    assert both.stdout.splitlines()[-1].startswith("1 passed, 1 skipped in "), both.stdout


# ---------------------------------------------- bench/run.py: absent competitors


@posix_only
def test_bench_reports_every_absent_tool_by_name_and_runs_the_present_ones(
    bench, tools_absent, tmp_path, monkeypatch
):
    absent_venv = BENCH / ".venv-audit-absent" / "bin" / "python"
    assert not absent_venv.exists()
    monkeypatch.setattr(bench, "MLCONFOUND_PY", absent_venv)
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    # Nothing installed: each tool is named with the reason it cannot run.
    nothing = bench.availability()
    assert nothing == {
        "causalml": "import failed: ModuleNotFoundError: No module named 'causalml'",
        "psmpy": "import failed: ModuleNotFoundError: No module named 'psmpy'",
        "ushuffle": "import failed: ModuleNotFoundError: No module named 'ushuffle'",
        "MatchIt": "Rscript or the MatchIt R package not found",
        "mlconfound": "bench/.venv-audit-absent/bin/python not found; run bench/setup.sh",
    }
    assert bench.r_version() is None

    # R installed, MatchIt not: Rscript exits 1, and that is "not found", not
    # a CalledProcessError or an empty version string reported as available.
    bindir = tmp_path / "r-without-matchit"
    _stub_rscript(bindir, stderr="there is no package called 'MatchIt'", code=1)
    monkeypatch.setenv("PATH", str(bindir))
    assert bench.r_version() is None
    assert bench.availability()["MatchIt"] == "Rscript or the MatchIt R package not found"

    # Positive control: ushuffle importable and R with MatchIt on PATH are
    # reported available (None), while the still-absent tools keep their reason.
    sitedir = tmp_path / "site"
    _stub_package(sitedir, "ushuffle", "def shuffle(seq, k):\n    return seq\n")
    monkeypatch.syspath_prepend(str(sitedir))
    tools_absent.names.discard("ushuffle")
    importlib.invalidate_caches()
    bindir = tmp_path / "r-with-matchit"
    _stub_rscript(bindir, stdout="4.4.1 (MatchIt 4.5.5)")
    monkeypatch.setenv("PATH", str(bindir))
    assert bench.r_version() == "4.4.1 (MatchIt 4.5.5)"
    some = bench.availability()
    assert some == {**nothing, "ushuffle": None, "MatchIt": None}

    # And the report says which tools did not run and why, in one line.
    res = json.loads((BENCH / "results.json").read_text())
    res["availability"] = nothing
    not_run = [ln for ln in bench.render(res).splitlines() if ln.startswith("Not run")]
    assert not_run == [
        (
            "Not run: causalml (import failed: ModuleNotFoundError: No module named 'causalml'); "
            "psmpy (import failed: ModuleNotFoundError: No module named 'psmpy'); "
            "ushuffle (import failed: ModuleNotFoundError: No module named 'ushuffle'); "
            "MatchIt (Rscript or the MatchIt R package not found); "
            "mlconfound (bench/.venv-audit-absent/bin/python not found; run bench/setup.sh)"
        )
    ]
    res["availability"] = {k: None for k in nothing}
    assert "Not run:" not in bench.render(res)


@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason=(
        "bench/run.py availability() catches only ImportError, so a competitor that is "
        "installed but raises anything else on import (numpy ABI ValueError) aborts the "
        "whole benchmark instead of being reported as not run"
    ),
)
def test_bench_reports_a_tool_that_breaks_on_import_instead_of_aborting(
    bench, tools_absent, tmp_path, monkeypatch
):
    monkeypatch.setattr(bench, "MLCONFOUND_PY", BENCH / ".venv-audit-absent" / "bin" / "python")
    monkeypatch.setenv("PATH", str(tmp_path))
    sitedir = tmp_path / "site"
    monkeypatch.syspath_prepend(str(sitedir))

    # Positive control: an installed package whose import fails with
    # ImportError (a missing transitive dependency) is reported, not raised.
    _stub_package(sitedir, "causalml", "import a_transitive_dependency_that_is_not_installed\n")
    tools_absent.names.discard("causalml")
    importlib.invalidate_caches()
    got = bench.availability()
    if got["causalml"] != (
        "import failed: ModuleNotFoundError: "
        "No module named 'a_transitive_dependency_that_is_not_installed'"
    ):
        pytest.fail(f"positive control: an ImportError was not reported: {got!r}")

    # The bug: a C extension built against a different numpy raises
    # ValueError at import. availability() lets it escape, so main() dies on
    # its first line, before any tool -- this repo's own included -- has run.
    abi = "numpy.dtype size changed, may indicate binary incompatibility"
    _stub_package(sitedir, "psmpy", f"raise ValueError({abi!r})\n")
    tools_absent.names.discard("psmpy")
    importlib.invalidate_caches()
    got = bench.availability()
    assert got["psmpy"] == f"import failed: ValueError: {abi}"
    assert got["causalml"].startswith("import failed: ModuleNotFoundError: ")


# ---------------------------------------- bench/run.py: the mlconfound interpreter


def _venv(where: Path) -> tuple[Path, Path]:
    """A real venv whose interpreter can import this environment's numpy and nothing else."""
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(where)], check=True, timeout=300
    )
    python = where / "bin" / "python"
    purelib = subprocess.run(
        [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    site = Path(purelib)
    # bench/mlconfound_worker.py needs numpy; give the venv this one.
    (site / "_audit_numpy.pth").write_text(str(Path(np.__file__).resolve().parent.parent) + "\n")
    return python, site


def _install_stub_mlconfound(site: Path) -> None:
    _stub_package(site, "mlconfound", "")
    (site / "mlconfound" / "stats.py").write_text(
        "from types import SimpleNamespace\n"
        "def partial_confound_test(y, yhat, c, **kw):\n"
        "    return SimpleNamespace(p=len(y) / 100 + kw['random_state'] / 1000)\n"
    )
    dist = site / "mlconfound-0.0.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: mlconfound\nVersion: 0.0.0\n")


_JOBS = [
    (np.array([0, 1, 0, 1]), np.array([0.1, 0.9, 0.2, 0.8]), np.array([1.0, 2.0, 3.0, 4.0]), 7),
    (np.array([0, 1] * 5), np.linspace(0, 1, 10), np.arange(10.0), 3),
]


@posix_only
def test_bench_runs_mlconfound_in_its_own_interpreter_and_says_why_when_it_cannot(
    bench, tmp_path, monkeypatch
):
    python, site = _venv(tmp_path / "venv")
    monkeypatch.setattr(bench, "MLCONFOUND_PY", python)

    # Positive control: mlconfound importable in that interpreter -> available,
    # and the worker's answers come back job by job.
    _install_stub_mlconfound(site)
    assert bench.availability()["mlconfound"] is None
    out = bench.run_mlconfound(_JOBS)
    assert out["version"] == "0.0.0"
    assert [r["p"] for r in out["results"]] == [0.04 + 0.007, 0.10 + 0.003]

    # The same interpreter without mlconfound: the worker fails, and the
    # caller is told why in a RuntimeError that carries the child's error.
    shutil.rmtree(site / "mlconfound")
    with pytest.raises(RuntimeError) as exc:
        bench.run_mlconfound(_JOBS)
    msg = str(exc.value)
    assert msg.startswith("mlconfound_worker failed: ")
    assert msg.splitlines()[-1] == "ModuleNotFoundError: No module named 'mlconfound'"


@posix_only
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "bench/run.py availability() calls mlconfound available whenever "
        "bench/.venv-mlconfound/bin/python exists, without importing mlconfound there, so "
        "a venv whose install failed is scored and main() dies with RuntimeError after task 1"
    ),
)
def test_bench_reports_a_mlconfound_venv_without_mlconfound_as_not_run(
    bench, tmp_path, monkeypatch
):
    python, site = _venv(tmp_path / "venv")
    monkeypatch.setattr(bench, "MLCONFOUND_PY", python)

    # Positive control: with mlconfound installed the worker runs to the end.
    _install_stub_mlconfound(site)
    if bench.run_mlconfound(_JOBS[:1])["results"][0]["p"] != 0.04 + 0.007:
        pytest.fail("positive control: the worker did not run in the stub venv")
    if bench.availability()["mlconfound"] is not None:
        pytest.fail("positive control: an installed mlconfound was reported missing")

    # setup.sh made the venv, then its `uv pip install` failed (offline, a
    # resolver conflict -- requirements-mlconfound.txt documents two): the
    # interpreter exists and mlconfound does not. The child really cannot
    # import it ...
    shutil.rmtree(site / "mlconfound")
    probe = subprocess.run(
        [str(python), "-I", "-c", "import mlconfound"], capture_output=True, text=True, check=False
    )
    if probe.returncode != 1 or not probe.stderr.rstrip().endswith("No module named 'mlconfound'"):
        pytest.fail(f"precondition: mlconfound still importable: {probe.stderr!r}")
    # ... so availability() must say so, as it does for every other tool.
    reason = bench.availability()["mlconfound"]
    assert reason is not None, "mlconfound reported available in a venv that cannot import it"
    assert "mlconfound" in reason

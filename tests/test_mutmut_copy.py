"""mutmut runs the suite inside its own copy of the repository, ``mutants/``.

That copy holds only ``source_paths``, ``also_copy`` and the few files mutmut
copies by itself. A test that reads a top-level entry the copy lacks fails
there, and the nightly then checks no new mutant. ``CHANGELOG.md`` was missing, and
no nightly passed after 2026-12-16. So anything git tracks at the top level must
reach the copy.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

try:
    import tomllib
except ImportError:  # Python 3.10: pytest itself depends on tomli there
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]

# mutmut 3.x copies these by itself (mutmut/configuration.py, ``also_copy``
# defaults), on top of ``source_paths``.
MUTMUT_DEFAULT_COPIES = {
    "tests",
    "test",
    "setup.cfg",
    "pyproject.toml",
    "uv.lock",
    "poetry.lock",
    "Pipfile.lock",
    "pdm.lock",
}

# Left out on purpose: nothing in them is mutated, and the tests of them skip in
# the copy.
LEFT_OUT = {"bench", "scripts"}


def _tracked_top_level() -> set[str]:
    if not (ROOT / ".git").exists():
        # Inside mutmut's copy there is no .git, and git would answer for the
        # enclosing checkout instead. The rule is about that checkout's config.
        pytest.skip("not a git checkout (mutmut's mutants/ copy has no .git)")
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    listed = subprocess.run(  # nosec B603, B607 - fixed argv, git from PATH, no shell
        ["git", "-C", str(ROOT), "ls-files", "-z"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout
    return {path.split("/", 1)[0] for path in listed.split("\0") if path}


def _carried() -> set[str]:
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    mutmut = config["tool"]["mutmut"]
    named = [*mutmut["also_copy"], *mutmut["source_paths"]]
    return {Path(p).parts[0] for p in named} | MUTMUT_DEFAULT_COPIES


def test_every_tracked_top_level_entry_reaches_mutmuts_copy() -> None:
    tracked = _tracked_top_level()
    # Positive control: the listing holds the entries the suite is known to
    # read, so an empty or wrong listing cannot pass as "nothing missing".
    assert {"confound_controls", "tests", "README.md"} <= tracked, tracked
    missing = sorted(tracked - _carried() - LEFT_OUT)
    assert not missing, (
        f"{missing} are tracked but not copied into mutmut's mutants/ tree: add them to "
        "[tool.mutmut] also_copy in pyproject.toml, or a test that reads them fails to "
        "collect there and the nightly checks 0 mutants"
    )


def test_no_test_has_a_name_mutmut_cannot_find_again(request) -> None:
    """mutmut records test names in one pytest session and runs them by name in a
    later one. pytest escapes a name given with ``ids=`` once more in each session of
    a process, so one with a backslash changes; a memory address changes too. The
    mutants such a test covers then get no true verdict."""
    changing = [
        item.nodeid
        for item in request.session.items
        if " at 0x" in item.nodeid
        or (
            "\\" in item.nodeid and any("ids" in m.kwargs for m in item.iter_markers("parametrize"))
        )
    ]
    assert not changing, changing[:5]

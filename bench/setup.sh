#!/usr/bin/env bash
# Build the two benchmark environments. Idempotent; re-run after editing a
# requirements file. Needs uv and a system python3.12. R and MatchIt are
# optional: without them bench/run.py reports MatchIt as not run.
#
#   bench/.venv             this repo (editable) + bench/requirements.txt
#   bench/.venv-mlconfound  bench/requirements-mlconfound.txt
#
# On Debian/Ubuntu, R and MatchIt 4.5.5 come from apt:
#   sudo apt-get install -y r-base-core r-cran-matchit
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname "$here")"
py="${BENCH_PYTHON:-python3.12}"

uv venv --allow-existing -q -p "$py" "$here/.venv"
VIRTUAL_ENV="$here/.venv" uv pip install -q -e "$root" -r "$here/requirements.txt"

uv venv --allow-existing -q -p "$py" "$here/.venv-mlconfound"
VIRTUAL_ENV="$here/.venv-mlconfound" uv pip install -q -r "$here/requirements-mlconfound.txt"

if command -v Rscript >/dev/null && Rscript -e 'library(MatchIt)' >/dev/null 2>&1; then
  echo "R + MatchIt: found"
else
  echo "R + MatchIt: not found (MatchIt rows will be reported as not run)"
fi

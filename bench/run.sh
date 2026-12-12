#!/usr/bin/env bash
# One command: build the environments if needed, run every task, rewrite the
# tables in BENCHMARK.md and bench/results.{md,json,csv}. Extra arguments go to
# bench/run.py (e.g. --quick for a smoke run, --no-doc to leave BENCHMARK.md).
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$here/setup.sh"
PYTHONWARNINGS=ignore "$here/.venv/bin/python" "$here/run.py" "$@"

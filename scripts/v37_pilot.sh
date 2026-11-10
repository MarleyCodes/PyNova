#!/usr/bin/env bash
# v0.37 quick entry point; no candidate automatically approved or run.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
PY="$HOME/projects/autokernel/.venv/bin/python"
[[ -x "$PY" ]] || PY=".venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Missing AutoKernel Python environment" >&2
  exit 2
fi
MODE="${1:---prepare}"
case "$MODE" in
  --tests)
    "$PY" -m pytest -q \
      tests/test_v37_general_correctness.py \
      tests/test_v36_general_validation.py \
      tests/test_v35_compare.py tests/test_v35_score.py
    ;;
  --prepare)
    "$PY" -m pytest -q \
      tests/test_v37_general_correctness.py \
      tests/test_v36_general_validation.py \
      tests/test_v35_compare.py tests/test_v35_score.py
    "$PY" -m training.v37_pilot prepare
    "$PY" -m training.v37_pilot next
    ;;
  --status)
    "$PY" -m training.v37_pilot status
    ;;
  --next)
    "$PY" -m training.v37_pilot next
    ;;
  --report)
    "$PY" -m training.v37_pilot report
    ;;
  *)
    echo "Usage: bash scripts/v37_pilot.sh [--prepare|--tests|--status|--next|--report]" >&2
    exit 2
    ;;
esac

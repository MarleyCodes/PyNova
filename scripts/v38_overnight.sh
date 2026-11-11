#!/usr/bin/env bash
# v0.38 on-policy GPU MODEL training. Generated source is never executed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="$HOME/projects/autokernel/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  PY=".venv/bin/python"
fi
if [[ ! -x "$PY" ]]; then
  echo "Missing local AutoKernel .venv Python" >&2
  exit 2
fi
MODE="${1:---plan}"
shift || true
case "$MODE" in
  --plan)
    "$PY" -m training.v38_overnight plan "$@"
    ;;
  --tests)
    "$PY" -m pytest -q tests/test_v38_overnight.py \
      tests/test_v37_general_correctness.py \
      tests/test_v36_general_validation.py
    ;;
  --run)
    # User-visible operator action, not an autonomous scheduled task.
    # Only local model-generation and gradient evaluation get GPU access.
    "$PY" -u -m training.v38_overnight run "$@"
    ;;
  --status)
    "$PY" -m training.v38_overnight status "$@"
    ;;
  *)
    echo "Usage: bash scripts/v38_overnight.sh --plan|--tests|--run|--status [extra flags]" >&2
    exit 2
    ;;
esac

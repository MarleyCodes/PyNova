#!/usr/bin/env bash
# v0.39 CPU corpus audit + QLoRA training + on-policy RL.
# NEVER runs downloaded/generated Triton/CUDA candidate programs.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -n "${AUTOKERNEL_PYTHON:-}" ]]; then
  PY="$AUTOKERNEL_PYTHON"
elif [[ -x .venv/bin/python ]]; then
  PY=".venv/bin/python"
else
  PY="$HOME/projects/autokernel/.venv/bin/python"
fi
[[ -x "$PY" ]] || {
  echo "Missing AutoKernel Python venv. Set AUTOKERNEL_PYTHON to its Python executable." >&2
  exit 2
}
MODE="${1:---audit}"
if (( $# )); then shift; fi
case "$MODE" in
  --audit)
    "$PY" -m training.v39_corpus audit "$@"
    ;;
  --prepare)
    mkdir -p training/v39-corpus
    STAMP="$(date -u +%Y%m%dT%H%M%S%N)"
    "$PY" -m training.v39_corpus prepare \
      --output "training/v39-corpus/corpus-$STAMP" "$@"
    ;;
  --tests)
    "$PY" -m pytest -q \
      tests/test_v39_full_corpus.py \
      tests/test_v38_overnight.py \
      tests/test_v37_general_correctness.py \
      tests/test_v36_general_validation.py \
      tests/test_v35_compare.py
    ;;
  --start)
    "$PY" -u -m training.v39_overnight run "$@"
    ;;
  --status)
    "$PY" -m training.v39_overnight status "$@"
    ;;
  *)
    echo "Usage: bash scripts/v39_overnight.sh --audit|--prepare|--tests|--start|--status [args]" >&2
    echo "Example: bash scripts/v39_overnight.sh --start --hours 10 --acknowledge-unverified-data" >&2
    exit 2
    ;;
esac

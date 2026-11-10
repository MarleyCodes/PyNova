#!/usr/bin/env bash
# v0.32: Fixed, bounded unattended warp/tile sweep; no arbitrary model code.
set -euo pipefail

if [[ "$#" -ne 1 || "$1" != "--acknowledge-gpu-container-risk" ]]; then
  echo "Usage: bash scripts/v32_warp_overnight.sh --acknowledge-gpu-container-risk" >&2
  exit 2
fi

HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$HERE/.."
PY=".venv/bin/python"
WORKSPACE="training/v31-baseline-seeds"
STUDIES="training/v32-warp-studies"
REPORT="$STUDIES/report-v32.json"

if [[ ! -x "$PY" ]]; then
  echo "Missing .venv Python" >&2
  exit 2
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "flock required" >&2
  exit 2
fi

mkdir -p training
# Use the SAME advisory lock as v0.31 so the GPU studies do not overlap.
exec 9>training/.v31_runner.lock
if ! flock -n 9; then
  echo "A v0.31 or v0.32 GPU experiment is already active; refusing concurrent launch" >&2
  exit 3
fi

finish() {
  rc=$?
  if (( rc == 0 )); then
    echo "V32 STATUS: COMPLETED eligible work; see $REPORT"
  else
    echo "V32 STATUS: STOPPED (exit $rc). No automatic retries."
    if [[ -d "$STUDIES" ]]; then
      "$PY" -m autokernel.v32_warp_study report \
        --workspace "$WORKSPACE" --study-root "$STUDIES" \
        --output "$STUDIES/report-v32-partial.json" || true
    fi
  fi
}
trap finish EXIT

echo "v0.32 preregistered trusted-template warp/tile study"
echo "Scope: five train tasks, 256/4 baseline, six alternative (block,warp) configs."
echo "Maximum 100 paired evaluations (10 controls + 90 candidates)."
echo "Exact-source verification, fresh session checks, and pre-registered plan hashes."
echo "Candidate-only noise is retained/excluded, not silently retried."
echo "Failed/noisy controls, source changes, correctness or container errors STOP."
echo "No new AI-generated Python runs. Docker GPU is NOT a security VM."
echo
echo "Checking existing v0.31 baseline evidence and preparing v0.32 candidates..."
"$PY" -m autokernel.v32_warp_study prepare \
  --workspace "$WORKSPACE" --study-root "$STUDIES" \
  --runs-dir autokernel_runs

echo
echo "Launching up to 100 reviewed paired GPU sessions unattended..."
"$PY" -m autokernel.v32_warp_study run \
  --workspace "$WORKSPACE" --study-root "$STUDIES" \
  --max-batch 24 --acknowledge-gpu-container-risk

echo
echo "Generating report from validated, recorded paired sessions..."
"$PY" -m autokernel.v32_warp_study report \
  --workspace "$WORKSPACE" --study-root "$STUDIES" \
  --output "$REPORT"

echo "Training-eligible=false. Optimization-verified=false."

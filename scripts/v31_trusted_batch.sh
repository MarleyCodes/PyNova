#!/usr/bin/env bash
# AutoKernel v0.31: one-entry-point trusted fixed-template experiment.
#
# Does not claim human source review. Python verifies exact canonical sources.
# Guided mode asks for GPU confirmation per batch.
# Explicit overnight mode delegates bounded GPU batches without repeated prompts.
# Both modes fail fast and never retry erroneous or noisy evaluations.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$HERE/.."

PY=".venv/bin/python"
WORKSPACE="training/v31-baseline-seeds"
STUDIES="training/v31-studies"
RUNS="autokernel_runs"
MAX_RUNS="$(printenv AK_MAX_RUNS || printf '24')"
MODE="guided"

if [[ "$#" -gt 0 ]]; then
  if [[ "$#" -ne 2 || "$1" != "--overnight" || "$2" != "--acknowledge-gpu-container-risk" ]]; then
    echo "Usage: bash scripts/v31_trusted_batch.sh [--overnight --acknowledge-gpu-container-risk]" >&2
    exit 2
  fi
  MODE="overnight"
fi

if [[ ! -x "$PY" ]]; then
  echo "Missing AutoKernel virtualenv Python: $PY" >&2
  exit 2
fi
if ! [[ "$MAX_RUNS" =~ ^[0-9]+$ ]] || (( 10#$MAX_RUNS < 1 || 10#$MAX_RUNS > 24 )); then
  echo "AK_MAX_RUNS must be an integer between 1 and 24" >&2
  exit 2
fi

mkdir -p training

if ! command -v flock >/dev/null 2>&1; then
  echo "flock is required to prevent overlapping benchmark runs" >&2
  exit 2
fi
exec 9>training/.v31_runner.lock
if ! flock -n 9; then
  echo "Another AutoKernel v0.31 batch process holds the experiment lock; refusing to overlap." >&2
  exit 3
fi

on_exit() {
  result=$?
  if [[ "$MODE" == "overnight" ]]; then
    if (( result == 0 )); then
      echo "OVERNIGHT STATUS: COMPLETED SUCCESSFULLY"
    else
      echo "OVERNIGHT STATUS: STOPPED (exit $result), no automatic retries."
      if [[ -d "$STUDIES" ]]; then
        "$PY" -m autokernel.batch_workflow report-studies \
          --study-root "$STUDIES" >"$STUDIES/report-v31-partial.json" 2>/dev/null || true
        echo "Available partial report: $STUDIES/report-v31-partial.json"
      fi
    fi
  fi
}
trap on_exit EXIT

echo "AutoKernel v0.31 fixed-template experiment; no human per-source review."
echo "Sources are checked automatically against exact canonical templates."
if [[ "$MODE" == "overnight" ]]; then
  echo "OVERNIGHT AUTHORIZATION ENABLED: up to 5 baseline and 55 paired GPU runs."
  echo "Scope: 5 allowlisted fixed-template training tasks, 3 launch configs each."
  echo "Bounded batches continue automatically without additional prompts."
  echo "A failed/noisy run stops the workflow; no automatic retries."
else
  echo "Every GPU batch requires a separate, explicit terminal confirmation."
fi
echo "GPU Docker does NOT provide a complete security boundary."
echo
echo "Running CPU-only tests before experiment setup..."
"$PY" -m pytest -q tests/test_v31_trusted_template_verification.py
"$PY" -m pytest -q

if [[ -e "$WORKSPACE" || -L "$WORKSPACE" ]]; then
  echo "Resuming fixed-template baseline workspace..."
  "$PY" -m autokernel.batch_workflow authorize-seeds --workspace "$WORKSPACE"
else
  "$PY" -m autokernel.batch_workflow bootstrap \
    --output "$WORKSPACE" --runs-dir "$RUNS"
fi

echo
if [[ "$MODE" == "overnight" ]]; then
  "$PY" -m autokernel.overnight_guard baselines --workspace "$WORKSPACE"
  baseline_hash="$("$PY" -m autokernel.batch_workflow baseline-plan \
    --workspace "$WORKSPACE" | "$PY" -c \
    'import json,sys; p=json.load(sys.stdin); assert not p["blocked"], p["blocked"]; print(p["plan_sha256"])')"
  echo "Running preauthorized bounded baseline GPU batch (at most 5)..."
  "$PY" -m autokernel.batch_workflow run-baselines \
    --workspace "$WORKSPACE" --plan-sha256 "$baseline_hash" --max-runs 5 \
    --execute-reviewed-batch --acknowledge-gpu-container-risk
else
  echo "Baseline GPU batch: explicit authorization required."
  "$PY" -m autokernel.batch_workflow run-baselines-guided \
    --workspace "$WORKSPACE" --max-runs 5
fi

if [[ -e "$STUDIES" || -L "$STUDIES" ]]; then
  echo "Resuming existing exact-template studies..."
  "$PY" -m autokernel.batch_workflow authorize-studies --study-root "$STUDIES"
else
  "$PY" -m autokernel.batch_workflow expand \
    --workspace "$WORKSPACE" --output-root "$STUDIES" --runs-dir "$RUNS" \
    --config 128:4 --config 512:4 --config 1024:4
fi

echo
echo "Starting paired GPU batches. Close games and GPU-intensive software."
echo "Completed results are retained; no automatic retry of failures."
if [[ "$MODE" == "overnight" ]]; then
  "$PY" -m autokernel.overnight_guard studies \
    --workspace "$WORKSPACE" --study-root "$STUDIES"
fi
while :; do
  read -r remaining study_hash <<< "$("$PY" -m autokernel.batch_workflow study-plan \
    --study-root "$STUDIES" | "$PY" -c \
    'import json,sys; p=json.load(sys.stdin); assert not p["blocked"], p["blocked"]; print(p["planned_gpu_runs"], p["plan_sha256"])')"
  if [[ "$remaining" == "0" ]]; then
    break
  fi
  echo
  echo "Pending verified paired GPU sessions: $remaining"
  if [[ "$MODE" == "overnight" ]]; then
    "$PY" -m autokernel.overnight_guard studies \
      --workspace "$WORKSPACE" --study-root "$STUDIES"
    "$PY" -m autokernel.batch_workflow run-studies \
      --study-root "$STUDIES" --plan-sha256 "$study_hash" --max-runs "$MAX_RUNS" \
      --execute-reviewed-batch --acknowledge-gpu-container-risk
  else
    "$PY" -m autokernel.batch_workflow run-studies-guided \
      --study-root "$STUDIES" --max-runs "$MAX_RUNS"
  fi
done

echo
echo "All eligible paired sessions processed; noisy candidates were excluded, not retried."
echo "Reporting observational results (incomplete/noisy variants remain explicitly marked)."
"$PY" -m autokernel.batch_workflow report-studies \
  --study-root "$STUDIES" | tee "$STUDIES/report-v31.json"
echo "Report written to $STUDIES/report-v31.json"
echo "Training reward eligibility remains FALSE; no model optimization verified."

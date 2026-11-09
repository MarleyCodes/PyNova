#!/usr/bin/env bash
# AutoKernel v0.31: one-entry-point trusted fixed-template experiment.
#
# Does not claim human source review. Python verifies exact canonical sources.
# GPU execution needs an interactive confirmation for EACH bounded batch.
# Fail fast; do not automatically retry erroneous or noisy evaluations.
set -euo pipefail

HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$HERE/.."

PY=".venv/bin/python"
WORKSPACE="training/v31-baseline-seeds"
STUDIES="training/v31-studies"
RUNS="autokernel_runs"
MAX_RUNS="$(printenv AK_MAX_RUNS || printf '24')"

if [[ ! -x "$PY" ]]; then
  echo "Missing AutoKernel virtualenv Python: $PY" >&2
  exit 2
fi
if ! [[ "$MAX_RUNS" =~ ^[0-9]+$ ]] || (( MAX_RUNS < 1 || MAX_RUNS > 24 )); then
  echo "AK_MAX_RUNS must be an integer between 1 and 24" >&2
  exit 2
fi

echo "AutoKernel v0.31 fixed-template experiment; no human per-source review."
echo "Sources are checked automatically against exact canonical templates."
echo "Every GPU batch requires a separate, explicit terminal confirmation."
echo "GPU Docker does NOT provide a complete security boundary."
echo
echo "Running CPU-only tests before experiment setup..."
"$PY" -m pytest -q tests/test_v31_trusted_template_verification.py
"$PY" -m pytest -q

mkdir -p training

if [[ -e "$WORKSPACE" || -L "$WORKSPACE" ]]; then
  echo "Resuming fixed-template baseline workspace..."
  "$PY" -m autokernel.batch_workflow authorize-seeds --workspace "$WORKSPACE"
else
  "$PY" -m autokernel.batch_workflow bootstrap \
    --output "$WORKSPACE" --runs-dir "$RUNS"
fi

echo
echo "Baseline GPU batch: explicit authorization required."
"$PY" -m autokernel.batch_workflow run-baselines-guided \
  --workspace "$WORKSPACE" --max-runs 5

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
echo "Use Ctrl+C to stop; completed results remain recorded."
while :; do
  remaining="$("$PY" -m autokernel.batch_workflow study-plan \
    --study-root "$STUDIES" | "$PY" -c \
    'import json,sys; print(json.load(sys.stdin)["planned_gpu_runs"])')"
  if [[ "$remaining" == "0" ]]; then
    break
  fi
  echo
  echo "Pending reviewed paired GPU sessions: $remaining"
  "$PY" -m autokernel.batch_workflow run-studies-guided \
    --study-root "$STUDIES" --max-runs "$MAX_RUNS"
done

echo
echo "All paired sessions complete; reporting observational results."
"$PY" -m autokernel.batch_workflow report-studies \
  --study-root "$STUDIES" | tee "$STUDIES/report-v31.json"
echo "Report written to $STUDIES/report-v31.json"
echo "Training reward eligibility remains FALSE; no model optimization verified."

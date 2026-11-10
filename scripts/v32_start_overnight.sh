#!/usr/bin/env bash
# Launch an explicit, fixed-scope v0.32 experiment in a detached WSL process.
# Only fixed, integrity-checked, trusted-template Python is evaluated.
set -euo pipefail

if [[ "$#" -ne 1 || "$1" != "--acknowledge-gpu-container-risk" ]]; then
  echo "Usage: bash scripts/v32_start_overnight.sh --acknowledge-gpu-container-risk" >&2
  echo "Permits exactly the preregistered 5-task × 6-variant warp/tile study." >&2
  exit 2
fi

HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$HERE/.."

if [[ ! -x .venv/bin/python ]]; then
  echo "Missing AutoKernel .venv Python" >&2
  exit 2
fi
if [[ ! -d training/v31-baseline-seeds ]]; then
  echo "Missing v0.31 baseline workspace. Run v0.31 first." >&2
  exit 2
fi

# Reject a second GPU runner while v0.31 or v0.32 is active.
mkdir -p training
if ! command -v flock >/dev/null 2>&1; then
  echo "flock required" >&2
  exit 2
fi
exec 8>training/.v31_runner.lock
if ! flock -n 8; then
  echo "Another v0.31/v0.32 GPU runner is already active" >&2
  exit 3
fi

# Never run the CPU test suite against an active paired GPU benchmark.
echo "Preflight: running CPU-only test suite before overnight launch."
.venv/bin/python -m pytest -q
echo "Tests passed."

# Fail BEFORE detaching if local baseline history, source provenance,
# preregistration, controls or pending GPU plan cannot be validated.
# This is CPU-only: it never calls the GPU evaluator.
echo "Preflight: preparing/resuming exact six-configuration studies and validating existing evidence..."
.venv/bin/python -m autokernel.v32_warp_study prepare \
  --workspace training/v31-baseline-seeds \
  --study-root training/v32-warp-studies \
  --runs-dir autokernel_runs | .venv/bin/python -c '
import json, sys
scope = json.load(sys.stdin)
if scope["blocked"]:
    raise SystemExit("Refusing detached run: " + "; ".join(scope["blocked"]))
assert scope["max_paired_gpu_sessions"] == 100
assert len(scope["task_ids"]) == 5 and len(scope["configs"]) == 6
print("Source and evidence preflight passed; " +
      str(scope["planned_paired_gpu_sessions"]) + " paired GPU sessions remain.")
'

LOG="training/v32-overnight-$(date -u +%Y%m%dT%H%M%SZ).log"
if [[ -e "$LOG" || -L "$LOG" ]]; then
  echo "Log exists; refusing overwrite: $LOG" >&2
  exit 2
fi

# Release the launcher's lock before starting the detached worker, otherwise
# the worker would fail its own lock preflight.
flock -u 8
exec 8>&-

echo "Starting up to 100 NEW paired GPU evaluations, no repeated prompts."
echo "Scope: only five trusted training tasks, six fixed warp/tile variants."
echo "Stops on failed controls, incorrect candidates, source mismatches or Docker errors."
echo "No unattended arbitrary AI-generated code. Docker is NOT a full security VM."
echo "Your Windows PC must remain awake on AC power with unobstructed cooling."
nohup bash scripts/v32_warp_overnight.sh \
  --acknowledge-gpu-container-risk > "$LOG" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > training/v32-overnight.pid

echo "Background PID: $pid"
echo "Log: $LOG"
echo "Monitor later with: tail -n 80 $LOG"
echo "Final report: training/v32-warp-studies/report-v32.json"
echo "Partial report (if stopped): training/v32-warp-studies/report-v32-partial.json"

#!/usr/bin/env bash
# Detached launcher for the exact fixed-template v0.31 experiment.
# The explicit CLI flag is one-time authorization for the bounded overnight
# GPU workload; no human per-source review is claimed. Docker is NOT a VM.
set -euo pipefail

if [[ "$#" -ne 1 || "$1" != "--acknowledge-gpu-container-risk" ]]; then
  echo "Usage: bash scripts/v31_start_overnight.sh --acknowledge-gpu-container-risk" >&2
  echo "Runs up to five fixed-template baseline GPU evaluations and 55 paired GPU evaluations unattended." >&2
  exit 2
fi

HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$HERE/.."

if [[ ! -x .venv/bin/python ]]; then
  echo "Missing AutoKernel Python virtual environment" >&2
  exit 2
fi

# Do not send the user to bed if we can detect test failures up front.
echo "Preflight: running the entire CPU test suite BEFORE detaching the GPU job..."
.venv/bin/python -m pytest -q
echo "Preflight passed; starting the unattended runner."

mkdir -p training

PIDFILE="training/v31-overnight.pid"
if [[ -f "$PIDFILE" && ! -L "$PIDFILE" ]]; then
  previous="$(cat "$PIDFILE")"
  if [[ "$previous" =~ ^[0-9]+$ ]] && kill -0 "$previous" 2>/dev/null; then
    echo "Previous overnight process is still running (PID $previous); refusing duplicate launch." >&2
    exit 3
  fi
fi

LOG="training/v31-overnight-$(date -u +%Y%m%dT%H%M%SZ).log"
if [[ -e "$LOG" || -L "$LOG" ]]; then
  echo "Refusing to overwrite existing run log: $LOG" >&2
  exit 2
fi

echo "Starting DETACHED AutoKernel overnight benchmark."
echo "Permission scope: exactly five trusted-template training tasks and three"
echo "preregistered block-size variants each, at most 5 + 55 GPU sessions."
echo "All sources and hash-pinned plans are checked; no unrestricted AI Python."
echo "No per-batch prompt. Stops on correctness, benchmark noise or execution failure."
echo "GPU Docker is NOT a complete security sandbox."
echo "Windows must be configured NOT to sleep while plugged in."

nohup bash scripts/v31_trusted_batch.sh --overnight \
  --acknowledge-gpu-container-risk > "$LOG" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$PIDFILE"

echo "Launched PID $pid"
echo "Log file: $LOG"
echo "Afterward: tail -n 60 $LOG"
echo "Completed report (if all tasks finish): training/v31-studies/report-v31.json"
echo "Partial report on failure: training/v31-studies/report-v31-partial.json"

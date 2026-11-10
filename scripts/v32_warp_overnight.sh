#!/usr/bin/env bash
# Fixed, bounded unattended warp/tile sweep using canonical trusted templates.
set -euo pipefail

usage() {
  echo "Usage: bash scripts/v32_start_overnight.sh --acknowledge-gpu-container-risk [--attempt NAME]" >&2
  exit 2
}

detach=false
if [[ "${1:-}" == "--detach" ]]; then
  detach=true
  shift
fi
[[ "${1:-}" == "--acknowledge-gpu-container-risk" ]] || usage
shift
worker_args=(--acknowledge-gpu-container-risk)
STUDIES="training/v32-warp-studies"
if (( $# )); then
  [[ $# == 2 && "$1" == "--attempt" && "$2" =~ ^[a-z0-9][a-z0-9-]{0,39}$ ]] || usage
  STUDIES+="-$2"
  worker_args+=("$@")
fi

HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$HERE/.."
PY=".venv/bin/python"
WORKSPACE="training/v31-baseline-seeds"
REPORT="$STUDIES/report-v32.json"
PARTIAL="$STUDIES/report-v32-partial.json"
LOCK="training/.v31_runner.lock"

if [[ ! -x "$PY" || ! -d "$WORKSPACE" ]]; then
  echo "The AutoKernel virtual environment and evaluated v0.31 baseline workspace are required." >&2
  exit 2
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "flock is required to isolate paired GPU timings." >&2
  exit 2
fi

# nohup inherits the same open file description. Taking the lock on that
# descriptor again succeeds without leaving a gap between tests and timings.
if [[ ! /proc/self/fd/9 -ef "$LOCK" ]]; then
  exec 9>>"$LOCK"
fi
if ! flock -n 9; then
  echo "A v0.31 or v0.32 GPU experiment is already active." >&2
  exit 3
fi

scope_args=(--workspace "$WORKSPACE" --study-root "$STUDIES")
prepare() {
  "$PY" -m autokernel.v32_warp_study prepare "${scope_args[@]}" --runs-dir autokernel_runs
}

if $detach; then
  echo "Preflight: running the CPU test suite."
  "$PY" -m pytest -q tests
  echo "Preflight: validating the fixed plan and recorded evidence in $STUDIES."
  remaining="$(prepare | "$PY" -c '
import json, sys
scope = json.load(sys.stdin)
if scope["blocked"]:
    raise SystemExit("Study blocked: " + "; ".join(scope["blocked"]))
if (scope["max_paired_gpu_sessions"] != 100
        or len(scope["task_ids"]) != 5 or len(scope["configs"]) != 6):
    raise SystemExit("Unexpected v0.32 experiment scope")
print(scope["planned_paired_gpu_sessions"])
')"
  if (( remaining == 0 )); then
    echo "All eligible sessions are already recorded. Regenerating the report."
    exec "$PY" -m autokernel.v32_warp_study report "${scope_args[@]}" --output "$REPORT"
  fi

  if ! "$PY" -c 'from autokernel.container_runner import _image_id; _image_id()'; then
    echo "The AutoKernel GPU image is unavailable. Check Docker and rerun the same command." >&2
    exit 2
  fi
  LOG="$(mktemp "training/v32-overnight-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.log")"
  nohup bash "$HERE/v32_warp_overnight.sh" "${worker_args[@]}" > "$LOG" 2>&1 < /dev/null &
  pid=$!
  echo "Background PID: $pid. Up to $remaining paired sessions remain."
  if [[ ! -L training/v32-overnight.pid ]]; then
    printf '%s\n' "$pid" > training/v32-overnight.pid
  fi
  echo "Log: $LOG"
  echo "Final report: $REPORT"
  echo "Partial report: $PARTIAL"
  exit 0
fi

finish() {
  rc=$?
  if (( rc == 0 )); then
    echo "V32 STATUS: COMPLETED eligible work. Report: $REPORT"
  else
    echo "V32 STATUS: STOPPED (exit $rc). Recorded evidence is preserved."
    if [[ -d "$STUDIES" ]]; then
      "$PY" -m autokernel.v32_warp_study report "${scope_args[@]}" --output "$PARTIAL" || true
    fi
  fi
}
trap finish EXIT

echo "v0.32 fixed trusted-template warp/tile study in $STUDIES"
echo "Up to 100 paired sessions across five tasks. Training eligibility and optimization verification are false."
prepare
"$PY" -m autokernel.v32_warp_study run "${scope_args[@]}" --max-batch 24 --acknowledge-gpu-container-risk
"$PY" -m autokernel.v32_warp_study report "${scope_args[@]}" --output "$REPORT"

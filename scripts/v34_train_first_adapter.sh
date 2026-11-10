#!/usr/bin/env bash
# QLoRA: short terminal output, full logs saved; no GPU code from dataset executed.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
cd "$HERE/.."
PY="$HOME/projects/autokernel/.venv/bin/python"
[[ -x "$PY" ]] || PY=".venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Missing model-training CUDA Python environment" >&2
  exit 2
fi
MODE="--start"
if (( $# )); then MODE="$1"; fi

if [[ "$MODE" == "--status" ]]; then
  "$PY" - <<'PY'
import json
from pathlib import Path
runs = sorted(Path("training/sft-runs").glob("v34-*/report.json"),
              key=lambda p: p.stat().st_mtime, reverse=True)
if not runs:
    print("No v0.34 report yet.")
    logs = sorted(Path("training/sft-logs").glob("v34-*.log"),
                  key=lambda x: x.stat().st_mtime, reverse=True)
    if logs:
        import os
        pidfile = Path("training/sft-runs/latest.pid")
        live = False
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), 0)
                live = True
            except (ValueError, PermissionError, ProcessLookupError):
                pass
        print("Worker:", "running" if live else "stopped or not started")
        print("Log:", logs[0])
        if not live:
            print("Last output:",
                  " | ".join(logs[0].read_text(errors="replace").splitlines()[-2:])[-320:])
else:
    p = runs[0]
    r = json.loads(p.read_text())
    print("Run:", p.parent)
    import os
    status = r.get("status")
    pid_file = Path("training/sft-runs/latest.pid")
    active = False
    if pid_file.exists():
        try:
            os.kill(int(pid_file.read_text()), 0)
            active = True
        except (ProcessLookupError, ValueError, PermissionError):
            pass
    if status == "running" and not active:
        status = "STOPPED before completion; inspect last log"
    print("Status:", status)
    if status == "STOPPED before completion; inspect last log":
        logs = sorted(Path("training/sft-logs").glob("v34-*.log"),
                      key=lambda x: x.stat().st_mtime, reverse=True)
        if logs:
            lines = logs[0].read_text(errors="replace").splitlines()
            print("Last error:", " | ".join(lines[-2:])[-320:])
            print("Log:", logs[0])
    print("Examples:", r.get("train_samples"), "train /",
          r.get("validation_samples"), "validation")
    if "base_val_nll" in r:
        print("Base validation NLL:", round(r["base_val_nll"], 4))
    if "adapted_val_nll" in r:
        print("Adapted validation NLL:", round(r["adapted_val_nll"], 4))
    if r.get("status") == "complete":
        print("Adapter:", p.parent / "adapter")
PY
  exit 0
fi

if [[ "$MODE" != "--start" && "$MODE" != "--audit" && "$MODE" != "--worker" ]]; then
  echo "Usage: bash scripts/v34_train_first_adapter.sh [--audit|--start|--status]" >&2
  exit 2
fi

# Must use the FULL download, not the 100-example smoke-test data.
shopt -s nullglob
datasets=(training/datasets/v34---full-*/manifest.json)
if (( 0 == ${#datasets[@]} )); then
  echo "Full curated dataset missing in training/datasets/" >&2
  echo "Use bash scripts/v34_curate_data.sh --full first" >&2
  exit 2
fi
LATEST="$(ls -t "${datasets[@]}" | head -n 1)"
DATASET="$(dirname -- "$LATEST")"
mkdir -p training/sft-runs training/sft-logs
if [[ "$MODE" == "--audit" ]]; then
  "$PY" -m training.v34_sft_train --dataset "$DATASET" --audit-only
  exit 0
fi

if [[ "$MODE" == "--start" ]]; then
  if [[ -f training/sft-runs/latest.pid ]] && kill -0 "$(cat training/sft-runs/latest.pid)" 2>/dev/null; then
    echo "An earlier QLoRA run is still active; refusing to start another." >&2
    exit 3
  fi
  echo "Checking downloaded dataset hashes and eligible Triton examples."
  "$PY" -m training.v34_sft_train --dataset "$DATASET" --audit-only
  "$PY" -c 'import torch, transformers, peft, bitsandbytes; assert torch.cuda.is_available(), "CUDA unavailable"'
  STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
  OUT="training/sft-runs/v34-$STAMP"
  LOG="training/sft-logs/v34-$STAMP.log"
  if [[ -e "$OUT" || -e "$LOG" ]]; then
    echo "Refusing to overwrite an existing experiment" >&2
    exit 3
  fi
  nohup bash scripts/v34_train_first_adapter.sh --worker "$DATASET" "$OUT" \
    >"$LOG" 2>&1 </dev/null &
  printf '%s\n' "$!" > training/sft-runs/latest.pid
  echo "QLoRA started. PID: $!"
  echo "Full log: $LOG"
  echo "Results: $OUT/report.json"
  echo "Check: bash scripts/v34_train_first_adapter.sh --status"
  exit 0
fi

if [[ "$MODE" == "--worker" ]]; then
  DATASET="$2"
  OUT="$3"
  LOCK="$HOME/projects/autokernel/training/.v31_runner.lock"
  mkdir -p "$(dirname -- "$LOCK")"
  exec 9>"$LOCK"
  if ! flock -n 9; then
    echo "Another benchmark/training job owns the shared GPU lock" >&2
    exit 3
  fi
  "$PY" -m training.v34_sft_train \
    --dataset "$DATASET" --output "$OUT" \
    --steps 60 --accum 4 --max-tokens 2048 --max-train 600 --max-eval 12
  echo "Training completed. Adapter saved."
fi

#!/usr/bin/env bash
# v0.35: matched Qwen base-versus-adapter generation. No code execution.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
PY="$HOME/projects/autokernel/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "CUDA Python not found: $PY" >&2
  exit 2
fi
MODE="--pilot"
if (( $# )); then MODE="$1"; fi
mkdir -p training/v35-runs training/v35-logs

if [[ "$MODE" == "--status" ]]; then
  "$PY" - <<'PY'
import json
from pathlib import Path
import os
paths = sorted(Path("training/v35-runs").glob("*/experiment/manifest.json"),
               key=lambda p:p.stat().st_mtime, reverse=True)
if not paths:
    print("No v0.35 inference runs yet.")
else:
    parent = paths[0].parent
    manifest = json.loads(paths[0].read_text())
    summary = parent / "summary.json"
    pidfile = parent.parent / "worker.pid"
    active = False
    if pidfile.exists():
        try:
            os.kill(int(pidfile.read_text()),0)
            active = True
        except (ProcessLookupError,PermissionError,ValueError):
            pass
    data = json.loads(summary.read_text()) if summary.exists() else {}
    models = data.get("models",{})
    generated = sum(x.get("generated",0) for x in models.values())
    expected = 2 * len(manifest["task_ids"])
    state = ("COMPLETE: generated both model responses for every task"
             if generated == expected else
             "RUNNING" if active else
             "STOPPED EARLY: check logged error")
    print("Run:",parent)
    print("Status:",state)
    print("Outputs:",generated,"/",expected)
    if summary.exists():
        for name,x in models.items():
            print(name+":", x["generated"],"generated,",
                  x["python_syntax"],"Python-parseable,",
                  x["legacy_gate_accepted"],"eligible for review")
    log = parent.parent / "worker.log"
    if not active and generated < expected and log.is_file():
        lines = log.read_text(errors="replace").splitlines()
        if lines:
            print("Last log lines:"," | ".join(lines[-3:])[-500:])
    print("GPU correctness / performance: NOT TESTED")
    print("Full log:",log)
PY
  exit
fi
if [[ "$MODE" == "--score" ]]; then
  LATEST="$(find training/v35-runs -path '*/experiment/manifest.json' -type f -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
  if [[ -z "$LATEST" ]]; then
    echo "No v0.35 experiment to score" >&2
    exit 2
  fi
  "$PY" -m training.v35_score "$(dirname "$LATEST")"
  exit 0
fi
if [[ "$MODE" != "--pilot" && "$MODE" != "--expanded" && "$MODE" != "--audit" ]]; then
  echo "Usage: bash scripts/v35_run_comparison.sh [--audit|--pilot|--expanded|--status|--score]" >&2
  exit 2
fi

REPORT="$("$PY" - <<'PY'
import json
from pathlib import Path
root = Path.home() / "projects" / "autokernel-data" / "training" / "sft-runs"
runs = sorted(root.glob("v34-*/report.json"),
              key=lambda x:x.stat().st_mtime,reverse=True)
for p in runs:
    try:
        data=json.loads(p.read_text())
        weights=p.parent / "adapter" / "adapter_model.safetensors"
        if data.get("status")=="complete" and weights.is_file():
            print(p.resolve())
            break
    except (OSError,ValueError):
        pass
else:
    raise SystemExit("No completed v0.34 QLoRA run found at "+str(root))
PY
)"
if [[ "$MODE" == "--audit" ]]; then
  "$PY" -m training.v35_compare audit --training-report "$REPORT"
  exit
fi
"$PY" -m training.v35_compare audit --training-report "$REPORT"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUT="training/v35-runs/$STAMP-$MODE"
if [[ -e "$OUT" ]]; then
  echo "Run directory already exists; refusing overwrite" >&2
  exit 3
fi
mkdir "$OUT"
# Worker generation owns its own new nested experiment directory.
GEN="$OUT/experiment"
LOG="$OUT/worker.log"
PREF="pilot"
if [[ "$MODE" == "--expanded" ]]; then PREF="expanded"; fi
# No generated source is imported/compiled/run by this program.
nohup "$PY" -m training.v35_compare generate \
  --training-report "$REPORT" \
  --preset "$PREF" \
  --max-new-tokens 1536 \
  --output "$GEN" >"$LOG" 2>&1 </dev/null &
printf '%s\n' "$!" > "$OUT/worker.pid"
# Copy-only metadata is safe, but the actual manifest is created by Python.
echo "Comparison started. PID: $!"
echo "Outputs and log: $OUT"
echo "Check progress: bash scripts/v35_run_comparison.sh --status"

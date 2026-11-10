#!/usr/bin/env bash
# Dedicated, CPU-only SFT dataset ingestion with short operator output.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
MODE="${1:---full}"
if [[ "$MODE" != "--full" && "$MODE" != "--smoke" ]]; then
  echo "Usage: bash scripts/v34_curate_data.sh [--full|--smoke]" >&2
  exit 2
fi
command -v python3 >/dev/null || { echo "Missing python3" >&2; exit 2; }
mkdir -p training/curation-logs training/datasets
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="training/curation-logs/v34-$STAMP.log"
OUT="training/datasets/v34-$MODE-$STAMP"
{
  if [[ ! -x .venv-dataset/bin/python ]]; then
    python3 -m venv .venv-dataset
  fi
  if ! .venv-dataset/bin/python -c 'import datasets, pyarrow, huggingface_hub' >/dev/null 2>&1; then
    .venv-dataset/bin/python -m pip install --disable-pip-version-check --quiet \
      "datasets>=4,<5" "huggingface_hub>=1,<2" "pyarrow>=17"
  fi
  echo "Running CPU-only corpus curation. No source Python or CUDA is executed."
  if [[ "$MODE" == "--smoke" ]]; then
    .venv-dataset/bin/python -m autokernel.data_curation \
      --output "$OUT" --limit-per-source 100
  else
    .venv-dataset/bin/python -m autokernel.data_curation --output "$OUT"
  fi
} >"$LOG" 2>&1 || {
  echo "v0.34 curation stopped. Last 12 log lines:"
  tail -n 12 "$LOG"
  echo "Full log: $LOG"
  exit 1
}
echo "v0.34 curation completed."
echo "Dataset: $OUT"
echo "Manifest: $OUT/manifest.json"
echo "Full log: $LOG"
.venv-dataset/bin/python - "$OUT/manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
print("Raw source records:",
      sum(v for k, v in m["source_counts"].items() if k.endswith(":raw")))
print("Retained examples:", m["retained_after_dedup_and_cap"])
for k, v in m["splits"].items():
    print(f"  {k}: {v['examples']} examples / {v['task_groups']} task groups")
print("Training remains gated on corpus/license audit.")
PY

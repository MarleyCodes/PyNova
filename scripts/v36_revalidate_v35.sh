#!/usr/bin/env bash
# Re-audit existing frozen v0.35 outputs; NEVER run or approve generated code.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
PY="$HOME/projects/autokernel/.venv/bin/python"
[[ -x "$PY" ]] || PY=".venv/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Missing Python environment" >&2
  exit 2
fi
MODE="${1:---audit}"
if [[ "$MODE" != "--audit" && "$MODE" != "--prepare-review" ]]; then
  echo "Usage: bash scripts/v36_revalidate_v35.sh [--audit|--prepare-review]" >&2
  exit 2
fi
# v35 code is in the sibling worktree by default. Can override the
# exact experiment directory, e.g. V35_EXPERIMENT=/path/to/experiment.
if [[ -n "${V35_EXPERIMENT:-}" ]]; then
  SOURCE="$V35_EXPERIMENT"
else
  SOURCE="$(find "$HOME/projects/autokernel-v35/training/v35-runs" \
    -path '*/experiment/manifest.json' -type f -printf '%T@ %p\n' \
    | sort -nr | head -1 | cut -d' ' -f2-)"
  [[ -n "$SOURCE" ]] || {
    echo "Cannot locate v0.35 experiment; set V35_EXPERIMENT=/absolute/experiment/path" >&2
    exit 3
  }
  SOURCE="$(dirname "$SOURCE")"
fi
if [[ "$MODE" == "--prepare-review" ]]; then
  "$PY" -m training.v36_revalidate "$SOURCE" --prepare-review
else
  "$PY" -m training.v36_revalidate "$SOURCE"
fi

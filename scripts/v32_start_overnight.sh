#!/usr/bin/env bash
# Start the fixed v0.32 study after synchronous preflight.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "$0")" && pwd)"
exec bash "$HERE/v32_warp_overnight.sh" --detach "$@"

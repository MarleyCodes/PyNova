#!/usr/bin/env bash
# Start a finite unattended experiment in Docker Desktop without replacing or
# reapproving source. This program refuses candidates without an audited prior
# evaluation under the current harness and exact pinned local Docker image.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

RUN="drkernel-runs/poly-clean-benchmark-20261113-v1"
TAG="pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime"
EXPECTED="11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da"
HOURS="${PYNOVA_BENCH_HOURS:-8}"
INTERVAL_MINUTES="${PYNOVA_BENCH_INTERVAL_MINUTES:-10}"
MAX_CYCLES="${PYNOVA_BENCH_MAX_CYCLES:-48}"
# Refuse competing experiments on the same GPU; their timing evidence would
# be confounded. Results in stopped containers remain preserved.
if docker ps --format '{{.Names}}' | grep -q '^pynova-night-poly-'; then
  echo "Another PyNova overnight GPU benchmark is running. Stop it before starting a second one." >&2
  exit 3
fi
if [[ ! -f "$RUN/candidate.py" || ! -f "$RUN/native_result.json" ]]; then
  echo "Missing previously audited native run: $RUN" >&2
  exit 2
fi
IMAGE_ID=$(docker image inspect --format '{{.Id}}' "$TAG")
ACTUAL=$(sha256sum "$RUN/candidate.py" | cut -d' ' -f1)
if [[ "$ACTUAL" != "$EXPECTED" ]]; then
  echo "REFUSED: candidate changed since review" >&2
  exit 2
fi

# Local Python reads only trusted harness/evidence records, never imports source.
AK_RUN="$RUN" AK_IMAGE="$IMAGE_ID" AK_SHA="$EXPECTED" python - <<'PY'
import os
from pathlib import Path
from autokernel.native_runner import audit

run = Path(os.environ["AK_RUN"])
result = audit(run)
approval = result["approval"]
assert result["status"] == "correctness_passed", "No successful audit"
assert result["correctness"] is True, "No audited correctness"
assert approval["task"] == "polynomial", "Wrong trusted task"
assert approval["source_sha256"] == os.environ["AK_SHA"], "Source changed"
assert approval["image_id"] == os.environ["AK_IMAGE"], "Docker image changed"
cases = result["rounds"][0]["candidate"]["cases"]
assert len(cases) == 12, "Unexpected tested contract"
assert sum(x["triton_launches"] for x in cases) >= 10, "Missing Triton launch evidence"
print("AUDIT PASSED: same image, 12 cases, candidate-defined Triton evidence")
PY

NAME="pynova-night-poly-$(date -u +%Y%m%dT%H%M%SZ)-$$"
OUT="experiments/$NAME"
mkdir -p experiments
mkdir "$OUT"
cp "$RUN/native_approval.json" "$OUT/prior_approval.json"
cp "$RUN/native_result.json" "$OUT/prior_result.json"
printf '%s\n' "$EXPECTED" > "$OUT/approved_source_sha256.txt"
printf '%s\n' "$IMAGE_ID" > "$OUT/docker_image_id.txt"
printf '%s\n' "$(sha256sum training/native_overnight_bench.py)" > "$OUT/trusted_bench_sha256.txt"

echo "Launching up to ${HOURS}h; max ${MAX_CYCLES} cycles; interval ${INTERVAL_MINUTES} minutes."
echo "12 benchmark profiles and 24 exploratory fuzz cases per point."
echo "No new AI-generated source will be executed."
echo "Logs/results: $OUT"
echo "Note: restricted GPU Docker is not a security VM."
CID=$(docker run -d --pull=never --name "$NAME" \
  --gpus all --network none --read-only \
  --cap-drop ALL --security-opt no-new-privileges:true \
  --pids-limit 256 --memory 10g --cpus 4 --shm-size 512m \
  --init --user "$(id -u):$(id -g)" \
  --tmpfs /tmp:rw,exec,nosuid,nodev,size=2g,mode=1777 \
  -e HOME=/tmp -e TRITON_CACHE_DIR=/tmp/triton \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor \
  -e TRITON_DEFAULT_FP_FUSION=1 \
  --mount "type=bind,src=$(realpath "$RUN/candidate.py"),dst=/work/candidate.py,readonly" \
  --mount "type=bind,src=$(realpath training/native_overnight_bench.py),dst=/work/native_overnight_bench.py,readonly" \
  --mount "type=bind,src=$(realpath autokernel/native_backend_trace.py),dst=/work/autokernel/native_backend_trace.py,readonly" \
  --mount "type=bind,src=$(realpath autokernel/__init__.py),dst=/work/autokernel/__init__.py,readonly" \
  --mount "type=bind,src=$(realpath "$OUT"),dst=/results" \
  --workdir /tmp --entrypoint python "$IMAGE_ID" \
  -I -B /work/native_overnight_bench.py \
  --source /work/candidate.py --output /results \
  --expected-sha "$EXPECTED" --hours "$HOURS" \
  --interval-minutes "$INTERVAL_MINUTES" --max-cycles "$MAX_CYCLES")
printf '%s\n' "$CID" > "$OUT/container_id.txt"
printf '%s\n' "$NAME" > "$OUT/container_name.txt"
echo "Container: $NAME"
echo "Status: $(docker inspect --format '{{.State.Status}}' "$NAME")"
echo "Check during run: docker logs --tail 25 $NAME"
echo "Stop if needed: docker stop $NAME"
echo "After completion: cat $OUT/summary.json"

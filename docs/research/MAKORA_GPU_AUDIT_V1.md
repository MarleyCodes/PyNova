# Makora frozen-200 GPU correctness audit — experimental implementation

Branch: \`feat/makora-modelnew-gpu-audit-v1\`, stacked on
\`feat/makora-only-training-release-v1\` (PR #57).
Source-of-truth remains the user's **existing** immutable corpus:
\`~/pynova-corpus-v1/releases/makora-only-v1/\` and
\`~/pynova-corpus-v1/releases/makora-only-v1-audit-handoff/\`.
Do NOT re-ingest Makora, resample the 200, modify the two frozen manifests,
or put DrKernel coldstart/RL samples in the training export.

## Evidence boundaries

- 200 candidate source pairs, 200 distinct original parents. All source
  hashes have been checked before handoff. **No candidate was launched by
  the repository changes, tests, or CI.**
- \`training.makora_gpu_audit stage\`: packages all 200 original references and
  ModelNew sources into exact-SHA cases and runs conservative, inert AST
  source checks. Does not import candidate programs, run Docker, execute GPU,
  approve any source, alter original release, or create correctness labels.
- \`inspect\`: operator views both complete original source files.
- \`approve\`: one index, explicit operator attestation **after actual exact
  source review**; binds ref/target SHA, worker source SHA, case and stage
  manifest SHA. Statically risky files are **not** approvable. Does not run GPU.
- \`run\`: only approved case, independently acknowledged GPU container risk,
  pinned Docker image ID, separate networkless and read-only root
  reference/candidate containers, user code never imported on the host.
  Reference container creates input/expected-result fixtures through the
  upstream original \`Model/get_inputs/get_init_inputs\` (stored only in an
  isolated ephemeral mount); candidate container sees only those fixtures
  (read-only) plus the candidate source. Compare original values, shapes,
  dtype, input and state mutations. Successful ModelNew cases require
  successful Triton JIT \`run\` observation, CUDA profiler GPU events,
  synchronization and numerical agreement.
- \`reject-static\`: source-bound static safety failure **without** execution.
  Do not use it for arbitrary failures or unknowns.
- \`collect\`: refuses to declare complete if any of 200 cases remain
  unreviewed/unevaluated; verifies exact SHA identity, review approvals and
  original worker log receipts. Emits \`pynova_makora_dataset_audited_batch_v1\`
  shaped report consumed by \`training.makora_sft\`.
- Every result is separate, immutable and restartable; no automatic
  approvals or all-source GPU runs exist.

**Crucial limitation:** the reference Model and input helpers originate
from the Makora upstream data, **not from independently authored trusted
semantics**, so correctness is only *measured agreement with the upstream
reference on three seeded helper-generated inputs*. Do not claim clean
KernelBench generalization or independent semantic proof. The CUDA
profiler + JIT API correlation is stronger than detecting merely an
unused \`@triton.jit\` declaration, but it is not a GPU microarchitectural
proof of the exact kernel's identity. Infrastructure failure is not
candidate incorrectness. Docker GPU access is containment **not a VM**,
and malicious GPU code can still harm the host.

\`get_inputs()\`/constructor behavior and parameter/state transfer
vary between programs. If the generic worker cannot transport or match
these, label the case an **infrastructure/reference failure**, don't
mark a positive SFT target disproven.

## Commands (WSL)

You can run **stage** while gaming; it uses CPU only.
The later \`run\` needs an uncontended RTX 5080 (close games first).

\`\`\`bash
(
set -euo pipefail

source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
cd ~/projects/pynova-makora-release-v1

git diff --quiet
git diff --cached --quiet

git fetch origin feat/makora-modelnew-gpu-audit-v1
git worktree add ~/projects/pynova-makora-gpu-audit-v1 \
    origin/feat/makora-modelnew-gpu-audit-v1

cd ~/projects/pynova-makora-gpu-audit-v1
python -m pytest -q tests/test_makora_gpu_audit.py tests/test_makora_audit_handoff.py

RELEASE="$HOME/pynova-corpus-v1/releases/makora-only-v1"
HANDOFF="$HOME/pynova-corpus-v1/releases/makora-only-v1-audit-handoff"
STAGE="$HOME/pynova-corpus-v1/releases/makora-200-gpu-stage-v1"
test ! -e "$STAGE"

python -m training.makora_gpu_audit stage \
    --release "$RELEASE" --handoff "$HANDOFF" \
    --output "$STAGE"

python - "$STAGE" <<'PY'
import json,sys
from pathlib import Path
from collections import Counter
root=Path(sys.argv[1])
screen=Counter()
safe=[]
for p in sorted((root/"cases").iterdir()):
    row=json.loads((p/"case.json").read_text())
    status="static_blocked" if row["reference_risks"] or row["candidate_risks"] else "review_required"
    screen[status]+=1
    if status=="review_required":
        safe.append(row["audit_index"])
print("SCREEN:",dict(screen))
print("First 12 review-eligible indexes:",safe[:12])
print("No GPU candidate executed or approved.")
PY
)
\`\`\`

Then inspect **the actual first safe case** using its reported
index (replace N), read *both full sources* and hashes, and approve
only that exact source if you personally reviewed and accepted the
sandbox risk:

\`\`\`bash
cd ~/projects/pynova-makora-gpu-audit-v1
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
STAGE="$HOME/pynova-corpus-v1/releases/makora-200-gpu-stage-v1"
N=0   # REPLACE with an index listed as review_required

python -m training.makora_gpu_audit inspect \
    --stage "$STAGE" --index "$N" --show-source

# Only after reviewing both original full sources:
REF_SHA="$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["reference_sha256"])' \
  "$STAGE/cases/$(printf '%03d' "$N")/case.json")"
CAND_SHA="$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["target_sha256"])' \
  "$STAGE/cases/$(printf '%03d' "$N")/case.json")"

python -m training.makora_gpu_audit approve \
    --stage "$STAGE" --index "$N" \
    --reference-sha256 "$REF_SHA" --target-sha256 "$CAND_SHA" \
    --reviewed-exact-sources
\`\`\`

When not gaming, launch **only that reviewed case**, not all 200:

\`\`\`bash
cd ~/projects/pynova-makora-gpu-audit-v1
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate

STAGE="$HOME/pynova-corpus-v1/releases/makora-200-gpu-stage-v1"
N=0  # SAME approved index

IMAGE_ID="$(docker image inspect --format '{{.Id}}' \
    pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime)"

python -m training.makora_gpu_audit run \
    --stage "$STAGE" --index "$N" \
    --image-id "$IMAGE_ID" --timeout 180 \
    --acknowledge-gpu-container-risk
\`\`\`

Check per-case \`result.json\`, \`reference.log\`, \`candidate.log\`.
The first live run is a **general evaluator bring-up**; it's not a
one-example *model improvement* study. Only after checking that real
source/worker receipts behave correctly should approved cases be run
as a large correctness cohort. Approval may never be claimed from a
static AST scan alone.

Once all 200 are evaluated or explicitly safety-rejected, an immutable
report can be collected:

\`\`\`bash
python -m training.makora_gpu_audit collect \
    --stage "$STAGE" \
    --release "$HOME/pynova-corpus-v1/releases/makora-only-v1" \
    --output "$HOME/pynova-corpus-v1/releases/makora-200-gpu-audit-result-v1.json"
\`\`\`

A partial report is useful for progress but **does not clear**
\`training.makora_sft train\`'s \`batch_status=complete\` gate.
Do not confuse 2060 SFT examples with 2060 independent tasks: only
207 train parent groups, 9 DEV, 6 FINAL in the current version.
Outstanding exposure checks: DrKernel RL, validation, existing evaluation.

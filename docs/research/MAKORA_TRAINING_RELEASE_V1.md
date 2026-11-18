# Makora-only new training release — Training integration v1

**Decision:** source \`makora-ai/triton-gpu-latency\` only; do not retrain
on DrKernel coldstart/RL data. Historical DrKernel sources are used solely
for contamination checks. Dataset is responsible for acquiring the source
and its independent GPU audit. Training does not call Hugging Face, download
Parquet, restart the active ingestion, import generated Python or launch
unreviewed kernels.

## What is verified vs unknown today

Official Makora dataset card at
https://huggingface.co/datasets/makora-ai/triton-gpu-latency states:

- upstream TRAIN = **544,028 candidate programs**, of which 363,620 have a
  measured (non-null) \`y\`;
- upstream TEST = **57,024 candidate programs**, of which 35,417 have
  measured \`y\`;
- each \`x\` combines reference \`Model\`, \`get_inputs\`,
  \`get_init_inputs\` with candidate Triton \`ModelNew\`;
- \`y\` refers to an upstream benchmark with unspecified GPU, timing units,
  compiler and measurement procedure. It is NOT an RTX5080 reward or an
  independently replayed local correctness certificate.

Previous Dataset conversation reports an **active import past 140,000 rows**
on 2026-11-18. Local path advertised: \`~/pynova-corpus-v1/\`.
Expected layout (not verified remotely):
\`\`\`
~/pynova-corpus-v1/
  raw/
  index.sqlite
  processed/sources/makora/
  processed/train/sft_direct.jsonl
  processed/train/sft_repair_targets.jsonl
  processed/train/rl_tasks.jsonl
  processed/train/evaluation_exclusions.jsonl
  processed/train/stratified_audit_queue.jsonl
  manifest.json
  quality_audit_report.json
  HANDOFF.md
  events/{rollout,review,comparison,execution,repair}/
\`\`\`

**Current local counts, acceptance, independent GPU correctness and
completion state CANNOT be established from GitHub.** This branch has
not accessed or changed any user WSL paths. Do not assume 140k means
the import completed. Ask the user to run the read-only inventory below,
then consume Dataset's *finished and pinned* local Makora train/test artifacts;
do not download or rebuild Dataset's importer.

## Code delivered

\`training.makora_release inspect\`:
read-only inspection of the current Dataset root, exact existing file sizes,
top-level manifest state and JSONL row field names. No DB writes, no
download, no candidate execution, no model load.

\`training.makora_release build\`:
takes **existing separate local full Makora train and test** Parquet or JSONL
files, plus hashes and an exact pinned upstream revision. The file bytes
are checked before and after use; exact expected upstream row counts
are verified, preserving the test partition outside training. It extracts
reference and candidate by Python AST top-level definitions; does NOT
split at the first \`import triton\`; requires original \`Model\`,
\`get_inputs\`, \`get_init_inputs\`, unique \`ModelNew.forward\`, and an
actual source-level \`@triton.jit\` launch reachable from \`forward\`.
This source test is only syntax-level, not actual GPU execution proof.
It writes immutable files into a **new empty directory**:

- \`sft_train.jsonl\` — pinned prompt plus complete target, exact upstream
  source identity, evidence \`upstream_latency_unverified\`; 10 distinct
  solutions maximum per exact reference, best upstream \`y\` *within* each
  reference, no cross-reference speed assumption;
- \`rl_train_tasks.jsonl\` — distinct original source with input/constructor
  helpers and a **pending** Dataset-owned execution contract; no fake
  \`contract.sha256\` or incorrectly asserted verified correctness;
- \`candidate_evidence.jsonl\` — every source row, upstream latency/success,
  parse/extraction rejection reason, overlap flags and provenance;
- \`known_overlap_candidates.jsonl\` — excluded known matches and links;
- \`audit_selection.jsonl\` — hash-deterministic, parent-aware and
  operation-family-stratified selection, max 200, frozen before outcomes;
- \`makora_train_dev_reference_tasks.jsonl\`,
  \`makora_train_final_reference_tasks.jsonl\` — DEV and FINAL reserved
  parent ancestries from upstream TRAIN only, with near-duplicate groups
  together. The upstream TEST file is never used as SFT input;
- \`manifest.json\` — exact source SHA, file hashes and counts, token
  stats from the **actual pinned released DrKernel-8B tokenizer**,
  upstream-success and uniqueness counts, operation distribution,
  overlap reports, exclusions and unverified label status.

If any required source has missing dependencies, no unique complete code
or token overflow, it is rejected from positive SFT. Such exclusions remain
in the evidence. The objective is credible pairs, not hitting a quota.

Current overlap support: \`--overlap coldstart=/path.jsonl\`,
\`--overlap drkernel_rl=/path.jsonl\`,
\`--overlap existing_eval=/path.jsonl\`,
\`--overlap validation=/path.jsonl\`. Unprovided corpora must be reported
as **unresolved exposure**, never "clean". AST identity checks can detect
some matches but cannot prove novelty against a released checkpoint.

\`training.makora_sft audit/train\`: consumes only this versioned Makora
release, retains original reviewer/RL integration separate, reuses
released DrKernel NF4/QLoRA and assistant-only chat-template target masking
from PR #56. Training is blocked until the quality audit is complete and
source-attested; SFT report does not mislabel upstream-only targets as
locally GPU verified. This update path is implemented but **not** executed
against a substantial corpus in this PR.

## Actual next commands — no import restart

\`\`\`bash
(
set -e
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
cd ~/projects/pynova-drkernel8b-poc
git fetch origin feat/makora-only-training-release-v1
git worktree add ~/projects/pynova-makora-release-v1 \
  origin/feat/makora-only-training-release-v1
cd ~/projects/pynova-makora-release-v1

python -m pytest -q tests/test_makora_release.py
python -m training.makora_release inspect \
  --dataset-root "$HOME/pynova-corpus-v1"

echo "=== Dataset importer state, existing files; no download ==="
ps -eo pid,etime,cmd | grep -E \
  'pynova.corpus|makora|ingest' | grep -v grep || true
find "$HOME/pynova-corpus-v1" -maxdepth 5 -type f \
  \\( -name '*.parquet' -o -name '*.jsonl' -o -name 'HANDOFF.md' \\) \
  -printf '%p (%s bytes)\n' | head -80
)
\`\`\`

A full release build is **not authorized while Dataset still imports**
or before a complete, SHA-pinned upstream TRAIN and TEST pair is located.
Once the local exact source paths, hashes and revision are known, build:

\`\`\`bash
# Only AFTER the Dataset handoff confirms import finished and data complete.
cd ~/projects/pynova-makora-release-v1
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate

TRAIN_SOURCE="/exact/finished/Dataset/path/to/train.parquet"
TEST_SOURCE="/exact/finished/Dataset/path/to/test.parquet"
REVISION="EXACT_40_HEX_UPSTREAM_REVISION"
mkdir -p "$HOME/pynova-corpus-v1/releases"
python -m training.makora_release build \
  --train-input "$TRAIN_SOURCE" --test-input "$TEST_SOURCE" \
  --train-sha256 "$(sha256sum "$TRAIN_SOURCE" | cut -d' ' -f1)" \
  --test-sha256 "$(sha256sum "$TEST_SOURCE" | cut -d' ' -f1)" \
  --source-revision "$REVISION" \
  --overlap coldstart="$HOME/projects/autokernel-v40/training/v40-references/recovered-20261111/references.jsonl" \
  --output "$HOME/pynova-corpus-v1/releases/makora-only-v1"
\`\`\`

**Those paths and revision are placeholders, not an instruction to guess
where the active importer writes.** If Dataset's full candidate inventory
is a different schema, adapt the read-only Training consumer after
inspecting the actual row keys. Do not rebuild/re-download the importer.

The audit queue has no locally executed results until Dataset's worker
finishes independently verified checks. Data evidence needs compilation,
runtime, numerical correctness, intended Triton launches, and
infrastructure failures **separated**. A source with only \`y != null\`
is labelled upstream-eligible, not GPU-verified. Dataset must return
\`pynova_makora_dataset_audited_batch_v1\` results bound to the exact
release/audit queue hashes; Training's checker never replays them as
independent proof. Exclude locally disproven sources before SFT.

\`\`\`bash
python -m training.makora_sft audit \
  --release "$HOME/pynova-corpus-v1/releases/makora-only-v1"
\`\`\`

Actual model training requires the completed Dataset audit and an
explicit acknowledgement that unsampled upstream labels are not
independently verified. **Never run until that audit and the source
count/diversity review are complete**:

\`\`\`bash
# NOT YET: requires Dataset-owned completed local verification.
python -m training.makora_sft train \
  --release "$HOME/pynova-corpus-v1/releases/makora-only-v1" \
  --audit-report /exact/path/to/completed-audit.json \
  --output experiments/makora-sft/full-cohort-v1 \
  --epochs 1 --accum 2 --max-tokens 8192 \
  --acknowledge-upstream-only-targets
\`\`\`

No reward mixture, reviewer replacement or new ModelNew format is
introduced. v46 detailed review, within-parent RLOO and PR #10 execution
reward remain distinct, with PR #45 audited in-context repair preserved.
Makora old candidates are historical SFT/reviewer-calibration examples;
fresh DrKernel sampled token IDs/checkpoint are mandatory for policy
gradient. Local worker rewards use **local** performance, never the
unscaled Makora \`y\`.


## 2026-11-18: full Makora release exists — freeze source-bound audit handoff

Operator's first completed Makora release inspection confirms:
- \`token_lengths.count = 2,205\` complete prompt-plus-target sequences
  (includes admitted train/dev/final; **not** a count of independently
  verified training targets);
- token lengths min 693, median 2,380, p90 4,336, p99 6,309,
  max 8,116 (8,192 maximum; no truncation);
- \`audit_selection.jsonl\` SHA-256
  \`ced35e3a95a4ce06bf63ae52fb58058279c288de8bcf63bb05e803bb212c1f\`,
  **200 distinct candidates from 200 distinct parent tasks**.
- Audit family distribution: activation 33, convolution 19,
  elementwise 1, matmul 34, normalization 17, other 67,
  reduction 18, softmax 11.
- Frozen \`sft_train.jsonl\` SHA-256
  \`03e8d345000567027d928b6bcb12afdc396585c1a807a0a89dfbb2c8dee7480b\`;
  \`rl_train_tasks.jsonl\` SHA-256
  \`8757d97996fe907a52dd0552847a23777b1504c83560ac93f164d455d570ca5c\`;
  \`candidate_evidence.jsonl\` SHA-256
  \`9f44004e8643511144be00973e6ad614287d5a7548d2c029ad0a17280b3fdf33\`;
  \`known_overlap_candidates.jsonl\` SHA-256
  \`8f8dc6c051bdb9cb26417d78f6534e7005150ecf96861bdfbccb2c754f06aad9\`.

Actual \`accepted_train_pairs\`, \`accepted_train_parent_groups\`,
full exclusion histogram, and unresolved overlap audit list remain to be
read from the local \`manifest.json\`, not guessed from token count.

New \`training.makora_audit_handoff\` joins the **existing** frozen release
to 200 source-complete, immutable, hash-verified audit inputs with original
\`Model\`/helpers and full \`ModelNew\` implementation. It never regenerates
the queue, imports source or runs CUDA, and it fails closed if release files
differ from original frozen manifest.

### Commands: next useful CPU handoff (no new import)

\`\`\`bash
(
set -euo pipefail
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
cd ~/projects/pynova-makora-release-v1
git diff --quiet
git diff --cached --quiet
git fetch origin feat/makora-only-training-release-v1
git merge --ff-only FETCH_HEAD
python -m pytest -q tests/test_makora_release.py tests/test_makora_audit_handoff.py

RELEASE="$HOME/pynova-corpus-v1/releases/makora-only-v1"
HANDOFF="$HOME/pynova-corpus-v1/releases/makora-only-v1-audit-handoff"

test -f "$RELEASE/manifest.json"
test ! -e "$HANDOFF"
python -m training.makora_audit_handoff \
 --release "$RELEASE" --output "$HANDOFF"

python - "$RELEASE" "$HANDOFF" <<'PY'
import json,sys
from pathlib import Path
root,hand=map(Path,sys.argv[1:])
m=json.loads((root/"manifest.json").read_text())
a=json.loads((hand/"audit_handoff_manifest.json").read_text())
print("Accepted TRAIN pairs:",m["accepted_train_pairs"])
print("Accepted TRAIN parent groups:",m["accepted_train_parent_groups"])
print("Reserved DEV / FINAL:",
      m["reserved_dev_groups"],m["reserved_final_groups"])
print("Overlap audits missing:",m["overlap_audits_missing"])
print("Full exclusion histogram:",m["exclusion_reasons"])
print("AUDIT INPUTS:",hand/"audit_inputs.jsonl")
print("AUDIT INPUT SHA:",a["audit_inputs_sha256"])
print("AUDIT CANDIDATES:",a["candidate_count"])
print("AUDIT UNIQUE PARENTS:",a["distinct_parent_count"])
PY
)
\`\`\`

### Dataset-owned execution handoff contract

Dataset should consume **only** the sealed
\`makora-only-v1-audit-handoff/audit_inputs.jsonl\` candidate identities
and frozen companion manifest (not rerun an independent sampler); for each
candidate, generate explicit trusted worker contract + original input
helpers and source-bound approval, inspect source risks, run only approved
code in isolation, prove actual Triton launches and correctness against
reference, distinguish compilation/runtime/numerical/infra results.
Measure local speed only for correct launched candidates. Retain raw
logs and SHA, candidate and contract identity, worker image/source.
Save a separate immutable audit result; do NOT edit the frozen release
or audit-handoff input.

The current Dataset runner has only a small number of task contracts,
so a **general ModelNew harness** and verified backend launch trace is
a substantive prerequisite. Do not run generated code outside that
harness or claim 200 executions from merely creating source bundles.

The old DrKernel coldstart and RL data remain contamination-only;
the v46 nuanced review, RLOO, local execution reward v2 and PR #45
in-context repair remain separate and unchanged. There has been no
new model update, paid judging, candidate execution or performance
measurement in this release-handoff step.

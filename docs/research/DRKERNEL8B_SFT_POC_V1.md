# PY//NOVA — minimal DrKernel-8B QLoRA before/after POC (Training-owned)

**Goal**: Demonstrate on independently held-out, GPU-verified tasks whether
ONE bounded SFT/QLoRA update improves single-generation executable correctness.
No RL, no performance benchmark, no polynomial/handwritten repair promotion.

## Repository checkpoint and readiness facts (2026-11-17)

* Actual target model: `hkust-nlp/drkernel-8b`, pinned HF revision
  `990fe42cd4970686b50d9e84f25043270618ed7f`, Qwen3-8B
  (`Qwen3ForCausalLM`), BF16 base weights. Inference/training: NF4 4-bit
  double quantization, BF16 computation, 16 GiB RTX 5080.
* Input: code-to-code PyTorch `Model` + `forward`, optionally
  `get_inputs/get_init_inputs`. Output: Python/Triton `ModelNew`
  `torch.nn.Module` with `forward`; **no native CUDA C++**.
* The v47 audit found 8,920 recovered PyTorch references (8,076 train /
  405 validation / 439 test) and 8,071 eligible but **unpaired TRAIN prompts**.
  That audited export contained **zero independently verified, curated
  DrKernel optimized Triton targets**. The 20 old catalog suite passes and
  historical source-reported optimizations are not equivalent to such targets.
  The number of *currently accessible verified* training pairs is therefore
  0 in the documented export; any newer Dataset-owned material must be
  counted from its actual, hash-bound manifest before changing the number.
* Earlier `training/v34_sft_train.py`, `training/v39_sft.py` and
  `training/qlora_smoke.py` provide QLoRA pieces, but use Qwen2.5-7B
  checkpoint defaults, unverified source-reported labels and/or skip
  overlong targets; they do not establish this checkpoint+prompt+target
  interface or fully verified save/reload. They are **not** reused as-is.
* The v47 original 256 matched generation A/B experiment on *this exact*
  DrKernel model (NF4, greedy) had 150/256 vs 188/256 structurally
  complete outputs; B uses explicit layout/numerical guidance. This is
  structural evidence only, not a GPU correctness result. We fix **B**
  for *both* base and adapter evaluation arms and for SFT prompts.
  The official model card's 1-shot prompt is a separate possible future
  design, not an additional tuning arm for this one-configuration POC.

## ONE shared Dataset manifest: actual PR #53 delivery

**Dataset's clean PR #55 supersedes PR #53, retaining its frozen 1/1/2 manifest.**
Training parses its existing files directly, using
`training.drkernel_poc_dataset53.load_dataset53` and the
`training.drkernel_poc_contract.load` dispatcher:

- `datasets/drkernel-modelnew-poc-v1/manifest.json`:
  `pynova_modelnew_correctness_sft_delivery_v1`, exact paths, SHA-256s
  and counts **1 verified train, 1 development, 2 final**.
- `train.jsonl` and byte-identical `train_verified_batch_001.jsonl`:
  one two-message `user` → `assistant` SFT example, complete exact
  handwritten Triton `ModelNew` source, source SHA
  `d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484`,
  87 approved GPU cases.
- `development_tasks.jsonl`: one target-free DrKernel 7665 NaN-mask
  parent; `final_tasks.jsonl`: target-free native stateful-affine and
  DrKernel 5520 top-k/Softplus parents. Both use existing named
  native `ModelNew` correctness contracts.
- `parent_splits.json`: disjoint train/dev/final parent families,
  unchanged. All polynomial variants remain TRAIN, never final.
- `correctness_sft_curation_policy.json`: narrow, exact-source
  correctness-only promotion. Original experiment records retain
  historical `training_eligible=false`; Dataset's new SFT
  curation record is distinct.

Training reconstructs the identical tested **prompt B** from each
reference (including the reference code block in Dataset's training
user message) for supervised updates and both inference arms. That
does not alter the frozen parent/task or GPU correctness contracts.
Dataset's own `python -m training.drkernel_modelnew_poc audit` on
the PR #53 worktree is the authoritative SHA and full raw-binary
validation; Training additionally checks exact manifest/source
identities and SHA binds to the native worker/contract source files.
Neither audit imports candidate code.

**The current 1/1/2 cohort cannot establish generalizable improvement.**
CLI flag `--feasibility` explicitly permits this tiny run while
labeled as an exploratory data/plumbing diagnostic. The ordinary
100/20/50 portfolio path still fails closed until Dataset supplies
a larger verified, parent/template-group-disjoint cohort. No
synthetic shape variants count as independent training or test tasks.
Native CUDA C++ and polynomial performance benchmarking remain
outside scope.

Evaluation receipt handoff has not yet been implemented by Dataset:
after raw response generation, Dataset must use the three existing
native test contracts to independently verify both arms with identical
fixtures and return SHA-bound per-candidate statuses. Training's
`pynova_dataset_candidate_evaluation_v1` receipt import format
is a **proposed interchange**, not existing Dataset output; see
below for required fields. Do not claim GPU correctness merely from
structural source or SFT loss.

## One bounded, immutable training configuration

The training module `training.drkernel_poc_train` has three commands:
`audit` (CPU only), `smoke` (one real GPU optimizer update) and `train`
(one bounded real QLoRA run). Default SFT: **rank-8 LoRA over a 4-bit NF4 base**, alpha 16, dropout 0.05, all-linear, AdamW
lr 1e-4, seed 20261117, gradient accumulation 2, full-target context
limit 3072 tokens, at most 50 steps and 180 minutes. The fixed TRAIN
cohort must fit **without dropping any examples**. Overlong target
means the run refuses before model load; increase context **as a
declared configuration change**, recording all such attempts. The smoke
uses one example and one optimizer step; neither smoke nor training loads
DEV or FINAL targets (they do not exist).

The trainer checks full chat-template assistant prefix, all target labels
unmasked and user-prefix labels all -100; no truncation/target clipping.
It verifies an actual nonzero LoRA-B update, saves safetensors, destroys
the in-memory trainer, reloads a new pinned quantized base plus adapter,
and requires exact equality for **every** adapter tensor. A test failure
stops the run. Loss alone is never called capability improvement.

The fully trained run must have `trained_full_cohort` status for paired
evaluation; a partial/OOM run cannot be silently evaluated as the
declared one-pass pilot.

## Identical BEFORE/AFTER held-out evaluation

`training.drkernel_poc_eval generate` loads one arm at a time, in
fresh processes, to fit 16 GB. Frozen model and adapter:
same prompt B, HF tokenizer/chat-template, model revision, NF4 quantization,
BF16 compute, context=8192, greedy decoding with 4096 new tokens
and seed 20261117. Saves exact prompt/response SHA, raw inert text,
token counts, syntax/length status. **No generated code executes in
Training.** Generate DEV first for both arms.

Dataset independently evaluates all DEV candidates with the fixed
correctness contract. Supply a directory with `results.jsonl` and
hash-linked per-candidate evaluation receipts. Each JSONL record:
`task_id`, `arm`, `response_sha256`, `prompt_sha256`,
`evaluation_contract_sha256`, `status` (one of `passed`,
`compile_failure`, `incorrect_output`, `runtime_failure`),
`receipt_file`, `receipt_sha256`.

Each receipt schema: `pynova_dataset_candidate_evaluation_v1`,
`split`, `task_id`, `arm`, `raw_response_sha256`,
`extracted_candidate_sha256` (can differ for fenced responses),
`approved_candidate_sha256` (same as extracted),
`evaluation_contract_sha256`, `status`, `cases_attempted` (>0),
`cases_failed` (zero when passed), `worker_sha256` and
`worker_execution_sha256`. The Dataset runner must enforce
approved exact candidate and case execution; Training merely
cross-checks the handoff. A generated response with no executable
candidate must be recorded as a compile failure, not a fabricated pass.

The analyzer computes paired per-task wins, regressions, both-pass,
both-fail, compile failures, wrong outputs and runtime failures;
single-generation executable correctness rates, exact McNemar p and
a fixed-seed paired task-bootstrap 95% interval. It **does not**
use a structural proxy or speed. On DEV, a single predeclared rule
selects the adapter only if wins > regressions, else base, and writes
`dev_selection.json`. No further tuning on FINAL.

Only after DEV selection, generate both arms on FINAL and ask Dataset
for analogous frozen test receipts. `analyze --split final` requires
the existing DEV-only selection and reports paired correctness and all
attempted configurations. It does not select checkpoints from final.

## Copyable WSL setup NOW (does not require Dataset and runs no GPU)

```bash
cd ~/projects/pynova-sft39
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
git fetch origin feat/drkernel8b-qlora-heldout-poc
BENCH="$HOME/projects/pynova-drkernel8b-poc"
test ! -e "$BENCH" || { echo "POC worktree already exists"; exit 1; }
git worktree add --detach "$BENCH" origin/feat/drkernel8b-qlora-heldout-poc
cd "$BENCH"
python -m pytest -q tests/test_drkernel_poc.py
python -m py_compile training/drkernel_poc_contract.py \
    training/drkernel_poc_train.py training/drkernel_poc_eval.py
python -m pip check
```

## Real model smoke possible before Dataset examples exist

`training.drkernel_poc_smoke` uses a deliberately synthetic, handwritten
Triton/PyTorch **text-only** training pair to exercise the **actual pinned
DrKernel-8B checkpoint** and exact prompt-B Qwen3 chat template. It verifies
full assistant-target masking, complete tokenization, a real 1-step QLoRA
update, adapter safetensors save and **fresh** 4-bit base + adapter reload.
The Python snippet is never executed; **no Dataset example is claimed**
and its adapter is unsuitable for the before/after POC comparison.

After setting up the separate worktree and passing CPU tests:

```bash
cd ~/projects/pynova-drkernel8b-poc
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m training.drkernel_poc_smoke \
  --check-only --output /tmp/pynova-drkernel-smoke-check
mkdir -p experiments/drkernel-sft-poc
python -m training.drkernel_poc_smoke \
  --output "experiments/drkernel-sft-poc/synthetic-smoke-$(date -u +%Y%m%dT%H%M%S%NZ)"
```

If the checkpoint is not present locally at pinned revision, this refuses
offline rather than silently downloading/migrating another checkpoint.
If the Qwen3 chat template changes the assistant prefix or an example
exceeds the full-token limit, it fails rather than dropping labels.
This is **model plumbing only**, never capability evidence.

## Immediate real 1/1/2 Dataset feasibility run

Check out Dataset PR #53 in a separate clean worktree. Preserve
existing worktrees and all polynomial benchmark artifacts:

```bash
cd ~/projects/pynova-sft39
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
git fetch origin feat/pynova-sft-dataset-poc-v1
DATAREPO="$HOME/projects/pynova-dataset53"
test ! -e "$DATAREPO" || { echo "Dataset worktree exists; inspect it instead"; exit 1; }
git worktree add --detach "$DATAREPO" origin/feat/pynova-sft-dataset-poc-v1
cd "$DATAREPO"
python -m pytest -q tests/test_drkernel_modelnew_poc_v1.py
python -m training.drkernel_modelnew_poc audit
```

Then use the separate Training POC checkout created in the setup
above, and **this one actual Dataset-owned manifest**:

```bash
cd ~/projects/pynova-drkernel8b-poc
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
DATASET="$HOME/projects/pynova-dataset53/datasets/drkernel-modelnew-poc-v1"
python -m training.drkernel_poc_train audit --dataset "$DATASET"
mkdir -p experiments/drkernel-sft-poc
SMOKE="experiments/drkernel-sft-poc/verified-smoke-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -m training.drkernel_poc_train smoke --dataset "$DATASET" \
  --feasibility --output "$SMOKE"
TRAIN="experiments/drkernel-sft-poc/verified-pilot-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -m training.drkernel_poc_train train --dataset "$DATASET" \
  --feasibility --output "$TRAIN"
cat "$TRAIN/report.json"
```

The real 1-example update/save/reload does not imply the adapter will
improve performance on the three independent heldout parents.
Use the following inert matched generation protocol:

```bash
cd ~/projects/pynova-drkernel8b-poc
python -m training.drkernel_poc_eval generate --feasibility \
  --dataset "$DATASET" --trained-run "$TRAIN" \
  --split dev --arm base --output "$TRAIN/dev-base"
python -m training.drkernel_poc_eval generate --feasibility \
  --dataset "$DATASET" --trained-run "$TRAIN" \
  --split dev --arm adapter --output "$TRAIN/dev-adapter"
```

After Dataset provides the actual SHA-linked DEV GPU verification
receipts for the same native contract:

```bash
python -m training.drkernel_poc_eval analyze --feasibility \
  --dataset "$DATASET" --trained-run "$TRAIN" --split dev \
  --base "$TRAIN/dev-base" --adapter "$TRAIN/dev-adapter" \
  --evidence "$HOME/projects/pynova-evaluations/REPLACE_WITH_DEV_RECEIPT_FOLDER" \
  --output "$TRAIN/dev-comparison.json"
```

Only after DEV selection, generate both arms of FINAL with
`--feasibility --dev-selection "$TRAIN/dev_selection.json"` and
request Dataset's same-contract final GPU verdicts, then analyze
with `--split final`. The complete target of ~100/20/50
requires additional independent verified labels and contracts.
No post-hoc upweighting from the observed final results is permitted.

## Once Dataset delivers a verified cohort

Set `DATASET` to the **actual** local Dataset-owned package directory.
Commands refuse missing inputs rather than inventing data:

```bash
cd ~/projects/pynova-drkernel8b-poc
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
DATASET="$HOME/projects/pynova-evaluations/REPLACE_WITH_DATASET_DIRECTORY"
python -m training.drkernel_poc_train audit --dataset "$DATASET"

mkdir -p experiments/drkernel-sft-poc
SMOKE="experiments/drkernel-sft-poc/smoke-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -m training.drkernel_poc_train smoke --dataset "$DATASET" --output "$SMOKE"

TRAIN="experiments/drkernel-sft-poc/train-$(date -u +%Y%m%dT%H%M%S%NZ)"
python -m training.drkernel_poc_train train --dataset "$DATASET" --output "$TRAIN"
cat "$TRAIN/report.json"
```

Frozen DEV generation (both arms same flags, separate model sessions):

```bash
cd ~/projects/pynova-drkernel8b-poc
python -m training.drkernel_poc_eval generate \
  --dataset "$DATASET" --trained-run "$TRAIN" --split dev \
  --arm base --output "$TRAIN/dev-base"
python -m training.drkernel_poc_eval generate \
  --dataset "$DATASET" --trained-run "$TRAIN" --split dev \
  --arm adapter --output "$TRAIN/dev-adapter"
```

After Dataset produces the actual DEV GPU evaluation receipt bundle:

```bash
python -m training.drkernel_poc_eval analyze \
  --dataset "$DATASET" --trained-run "$TRAIN" --split dev \
  --base "$TRAIN/dev-base" --adapter "$TRAIN/dev-adapter" \
  --evidence "$HOME/projects/pynova-evaluations/REPLACE_WITH_DEV_RESULTS" \
  --output "$TRAIN/dev-comparison.json"
```

FINAL is locked until the above DEV analysis has completed:

```bash
SELECT="$TRAIN/dev_selection.json"
python -m training.drkernel_poc_eval generate \
  --dataset "$DATASET" --trained-run "$TRAIN" --split final \
  --dev-selection "$SELECT" --arm base --output "$TRAIN/final-base"
python -m training.drkernel_poc_eval generate \
  --dataset "$DATASET" --trained-run "$TRAIN" --split final \
  --dev-selection "$SELECT" --arm adapter --output "$TRAIN/final-adapter"
python -m training.drkernel_poc_eval analyze \
  --dataset "$DATASET" --trained-run "$TRAIN" --split final \
  --dev-selection "$SELECT" \
  --base "$TRAIN/final-base" --adapter "$TRAIN/final-adapter" \
  --evidence "$HOME/projects/pynova-evaluations/REPLACE_WITH_FINAL_RESULTS" \
  --output "$TRAIN/final-comparison.json"
```

Every original training run, response and receipt must be preserved;
never overwrite or merge training and final evidence. The Dataset
handoff is the substantive blocker; no saved adapter or before/after
GPU table can honestly exist until it is supplied and the GPU steps
are actually completed.

## Direct dev candidate staging into the existing native ModelNew evaluator

Training's `training.drkernel_poc_stage` is a **CPU-only source-extraction
bridge**, not a second correctness evaluator. It re-audits the saved model
generation manifest and immutable response hashes, requires static
`structural_pass`, extracts either exact raw Python or one complete
Python fence, checks a unique `ModelNew.forward`, and writes new source
and origin-SHA files without executing/importing candidate Python.

Run from the detached POC worktree; preserving all existing evidence:

```bash
cd ~/projects/pynova-drkernel8b-poc
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
TRAIN="experiments/drkernel-sft-poc/train-20261118T010420717384091Z"
DATASET="$HOME/projects/pynova-dataset53/datasets/drkernel-modelnew-poc-v1"

for ARM in base adapter; do
  python -m training.drkernel_poc_stage \
    --feasibility --dataset "$DATASET" --trained-run "$TRAIN" \
    --generations "$TRAIN/dev-$ARM" --split dev \
    --arm "$ARM" --task-id drkernel_7665_nanmask \
    --output "$TRAIN/dev-$ARM-native"
done
```

Use the Dataset worktree's existing `autokernel.native_runner` to **inspect**
each source-bound approval identity, after verifying the pinned image
availability. Do not use Training's older native verification code:

```bash
POC="$HOME/projects/pynova-drkernel8b-poc"
RUN="$POC/experiments/drkernel-sft-poc/train-20261118T010420717384091Z"
IMAGE="sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5"

docker image inspect "$IMAGE" --format '{{.Id}}'
cd ~/projects/pynova-dataset53
python -m autokernel.native_runner inspect "$RUN/dev-base-native" \
  --task drkernel_7665_nanmask --image-id "$IMAGE"
python -m autokernel.native_runner inspect "$RUN/dev-adapter-native" \
  --task drkernel_7665_nanmask --image-id "$IMAGE"

# Review full exact source and the trusted worker/controller before approval:
less -N "$RUN/dev-base-native/candidate.py"
less -N "$RUN/dev-adapter-native/candidate.py"
less -N autokernel/native_runner.py
less -N autokernel/_native_worker.py
```

The **two new candidate source hashes** need two source-specific
approvals; the earlier polynomial or Dataset approvals are not
transferable. On operator acceptance of the exact source, the
existing native approval/evaluation commands are:

```bash
cd ~/projects/pynova-dataset53
for ARM in base adapter; do
  CAND="$RUN/dev-$ARM-native"
  SHA=$(sha256sum "$CAND/candidate.py" | cut -d' ' -f1)
  python -m autokernel.native_runner approve "$CAND" \
    --task drkernel_7665_nanmask --image-id "$IMAGE" \
    --sha256 "$SHA" --reviewed-exact-source
done

# Execute correctness only; NO --benchmark.
# Run each independently so an incorrect candidate is retained as
# scientific evidence, not hidden by an early shell exit.
python -m autokernel.native_runner evaluate "$RUN/dev-base-native" \
  --acknowledge-gpu-container-risk --timeout 300
python -m autokernel.native_runner evaluate "$RUN/dev-adapter-native" \
  --acknowledge-gpu-container-risk --timeout 300
```

A nonzero exit code from native evaluation may mean candidate
incorrectness or infrastructure failure; **never assume it means
compile failure without checking the worker logs**. Run Dataset's
native source/evidence audit for each saved result; the original
logs and comparison receipts remain in the staged run folder.
Training's paired result importer still requires an exact
source-/test-contract-linked Dataset-owned receipt handoff.
No model improvement or SFT eligibility is inferred from static
validity or a source hash alone.


## DEV safety-veto outcome and locked selection (first pilot)

The operator generated **exactly one** DEV completion per arm using identical
pinned DrKernel-8B settings. Both returned Python/Triton ModelNew code with
\`structural_pass\`. The source review found a deterministic out-of-bounds
CUDA pointer expression in **both** candidates for the native contract's
multidimensional [2,3] input:

- Baseline original response SHA:
  \`54993a6a3145cf46aa571947dc48a94173d7937f8a2b346e47b35b5679fb1459\`
  and exact extracted candidate SHA
  \`e8a0a03e7aebfe8f57be19d0d61a598b745a97f04c690849a4a2f734ade9aa0a\`.
- Adapter original response SHA:
  \`9498e002fd4be157cb35732dd2b3da30e8b410ad5ff961bf1ffd2088a6f49fc8\`
  and exact extracted candidate SHA
  \`68a4e6b618c0cfefe94928e1f72550e7895a008417ea91703044576f10040c2a\`.
- Both kernels use \`idx = offs * x_stride\`, \`tl.load(x_ptr + idx)\`,
  and pass \`x.stride(0)\` (or \`x.contiguous().stride(0)\`) while
  looping over flattened \`offs\`. For contiguous shape [2,3],
  stride(0)=3, n=6, so logical offs=5 produces pointer index 15,
  outside the 6-element input. The mask is only \`offs<n\`.
  Calling \`x.contiguous()\` does not flatten a multidimensional tensor.

**Do not run or approve these known unsafe GPU candidates.** They have not
compiled or executed in a GPU container. Neither is a measured correctness
pass, GPU failure, or compile failure. The correct classification is
\`static_safety_rejection\` with zero attempted GPU cases per arm.

Training's \`training.drkernel_poc_static_veto\` is a narrowly scoped,
CPU-only source-review witness. It requires *exact* user-shared source
SHAs, the archived original responses and staging receipts, and independently
re-checks the relevant Triton JIT AST pattern. It writes a new immutable
hash-bound local receipt bundle under Training ownership. This is **not**
Dataset's independent GPU evidence, and MUST NOT be described as such.
The paired evaluator independently rechecks both receipt sources and the
witness when importing static rejection outcomes. No new source is executed
or repaired.

Run from the existing Training POC checkout, preserving immutable outputs:

\`\`\`bash
cd ~/projects/pynova-drkernel8b-poc
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
DATASET="$HOME/projects/pynova-dataset53/datasets/drkernel-modelnew-poc-v1"
TRAIN="experiments/drkernel-sft-poc/train-20261118T010420717384091Z"
python -m training.drkernel_poc_static_veto \
  --dataset "$DATASET" --trained-run "$TRAIN" \
  --base "$TRAIN/dev-base" --adapter "$TRAIN/dev-adapter" \
  --stage-base "$TRAIN/dev-base-native" \
  --stage-adapter "$TRAIN/dev-adapter-native" \
  --output "$TRAIN/dev-static-veto-v1"

python -m training.drkernel_poc_eval analyze --feasibility \
  --dataset "$DATASET" --trained-run "$TRAIN" --split dev \
  --base "$TRAIN/dev-base" --adapter "$TRAIN/dev-adapter" \
  --stage-base "$TRAIN/dev-base-native" \
  --stage-adapter "$TRAIN/dev-adapter-native" \
  --evidence "$TRAIN/dev-static-veto-v1" \
  --output "$TRAIN/dev-comparison.json"

cat "$TRAIN/dev_selection.json"
\`\`\`

The predefined checkpoint selection rule uses DEV only:
\`adapter\` if DEV wins > regressions; otherwise \`base\`.
Here both are static vetoes, so wins=regressions=0 and **base wins the
tie**. This is *not evidence that base is superior*, just a default
model-selection decision with no demonstrated improvement. The final
tasks remain sealed until the above evidence and selection report
are actually written and hash-rechecked.

After DEV selection is recorded, only then run the existing
\`training.drkernel_poc_eval generate --feasibility\` on \`--split final\`
with \`--dev-selection "$TRAIN/dev_selection.json"\` for both arms and
new separate output directories. Final GPU safety review/correctness
evaluation remains Dataset-owned. A later Dataset receipt contract
may add static-review attestations, but this TRAINING pre-execution
source review is not a substitute for independent GPU execution logs.
The first experiment is 1/1/2 and feasibility-only, not a generalizable
evidence claim.


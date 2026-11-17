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

## One shared Dataset manifest (proposed, awaiting Dataset signoff)

Training's parser is `training/drkernel_poc_contract.py`, schema
`pynova_drkernel_sft_poc_dataset_v1`. Dataset owns all source/target
rows, grouping decisions, source hashes, correctness contracts and approvals.
Do not quietly manufacture source-reported positives.

A Dataset package directory contains `manifest.json`, `train.jsonl`,
`dev.jsonl`, `final.jsonl`, plus `evidence/*.json` and
`contracts/*.json`. The manifest is:

```json
{
  "schema_version": "pynova_drkernel_sft_poc_dataset_v1",
  "owner": "Dataset",
  "checkpoint": {
    "model": "hkust-nlp/drkernel-8b",
    "revision": "990fe42cd4970686b50d9e84f25043270618ed7f"
  },
  "target_language_interface": "triton_python_ModelNew",
  "prompt_policy": "v47_prompt_B",
  "split_policy": "parent_and_template_group_disjoint",
  "correctness_evidence_policy": "dataset_verified_gpu_only",
  "splits": {
    "train": {"file": "train.jsonl", "sha256": "<sha256>", "count": 100},
    "dev": {"file": "dev.jsonl", "sha256": "<sha256>", "count": 20},
    "final": {"file": "final.jsonl", "sha256": "<sha256>", "count": 50}
  }
}
```

**Placeholders above are illustrative, not a real valid manifest.** Actual
counts are read from the bytes and must be declared truthfully. A strict
pilot accepts counts between 80–120 TRAIN, 15–25 DEV and 40–60 FINAL,
never assumes those examples already exist. Group by **both** original
`parent_task_id` and `template_group_id`; source bytes cannot cross
splits either. Task IDs are unique and split-specific.

All JSONL rows include:
`task_id` (`drkernel:NNN` or `drkernel:NNN:turnN`),
`parent_task_id`, `template_group_id`, `reference_source`, and
`reference_sha256` for the exact UTF-8 bytes. Source must contain a
parseable PyTorch `Model.forward`. TRAIN additionally includes
`target_source` (complete **pure Python** Triton `ModelNew.forward`
with a `triton.jit` kernel), `target_sha256`, and a `verification`
object:

```json
{
  "status": "gpu_correctness_passed",
  "candidate_sha256": "<same sha as target_source>",
  "receipt_file": "evidence/task-001.json",
  "receipt_sha256": "<sha256>"
}
```

A TRAIN receipt must have schema `pynova_dataset_gpu_target_receipt_v1`,
the exact `task_id`, `reference_sha256`, `candidate_sha256`,
`status="correctness_passed"`, `tested_cases>0`, `failed_cases=0`
and SHA identities `trusted_contract_sha256`,
`approved_source_sha256`, `worker_receipt_sha256`. **Dataset is
responsible for independently auditing the worker output and approval**;
Training checks receipt identities but does not claim to re-execute evidence.

DEV and FINAL **must contain no assistant target, target hash or training
verification object**. Each includes `evaluation_contract_file` and
`evaluation_contract_sha256` for a Dataset-owned JSON contract with schema
`pynova_dataset_gpu_eval_contract_v1`, matching `task_id`,
`reference_sha256`, and `training_eligible=false`. Both evaluation
arms use *the same* frozen task-specific test contract.

Dataset must provide an actual GPU execution path for these 70 tasks.
The existing native verifier supports only some named contracts, not
automatically this entire held-out cohort; do not pretend otherwise.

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

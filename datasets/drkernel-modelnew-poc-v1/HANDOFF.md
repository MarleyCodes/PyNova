# PY//NOVA → DrKernel training: correctness-only SFT dataset v1

**Owner:** DATASET DELIVERY AND CORRECTNESS EVIDENCE (this PR).
**PyNova owner:** DrKernel-8B adapter training and paired before/after generation
and correctness evaluation.

## Deliverable available immediately

| File | Rows | Purpose |
| --- | ---: | --- |
| `datasets/drkernel-modelnew-poc-v1/train.jsonl` | **1** | Direct, nonempty chat-SFT training input |
| `datasets/drkernel-modelnew-poc-v1/train_verified_batch_001.jsonl` | **1** | Byte-identical immutable first-batch snapshot; not a second independent task |
| `datasets/drkernel-modelnew-poc-v1/development_tasks.jsonl` | **1** | Frozen target-free development prompt + native ModelNew contract |
| `datasets/drkernel-modelnew-poc-v1/final_tasks.jsonl` | **2** | Frozen target-free final prompts + native ModelNew contracts |
| `datasets/drkernel-modelnew-poc-v1/parent_splits.json` | **4 groups** | Disjoint parent groups fixed *before* example variants |
| `datasets/drkernel-modelnew-poc-v1/inventory.json` | audit | All actually available sources and exclusions |
| `datasets/drkernel-modelnew-poc-v1/manifest.json` | manifest | Exact paths, hashes, counts and limitations |
| `datasets/drkernel-modelnew-poc-v1/correctness_sft_curation_policy.json` | policy | Narrow correctness-only offline curation change |

These are **one** independent train parent, **one** development parent and
**two** final parents, not 87 or 1,888,867 training examples. All numerical
cases remain fixtures within one parent task.

## Frozen interface negotiated for the training pipeline

- **Language:** complete Python module with Triton `@triton.jit` kernels;
  **no CUDA C++** in this pilot.
- **Task interface:** exactly one `ModelNew(torch.nn.Module)`, retaining
  the reference `Model` constructor parameters, named parameters/buffers
  and `forward` inputs and outputs. Other module-level helper functions
  and imports are permitted. Do not switch to `candidate(x)`.
- **Format:** one JSON object per line, with exactly two chat messages in
  `messages` (`user`, then `assistant`). The assistant content is the
  **complete raw Python source**, not a code fence. `metadata` carries
  `task_id`, `parent_task_id`, `task_group_id`, `split`,
  `language`, exact source SHA-256 and correctness provenance.
  DrKernel's ChatML-compatible tokenizer can consume the two-message
  structure; PyNova owns token budgets, adapter configuration and training.
- **SFT label:** correctness under the frozen contract only. Do not
  require torch.compile competitiveness, GPU timing, universal bitwise
  equality or full algorithmic novelty. The polynomial happens to be
  bitwise equal over its recorded test suite; other contracts may use
  justified fixed dtype tolerances. No post-hoc loosening.
- **Runtime:** source text is untrusted until separately reviewed and
  approved. Do not import training assistant source during dataset audits
  or train-time loading.

## Training target and source lineage

The source is the handwritten repaired polynomial kernel, SHA-256
`d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484`,
identical to `training/polynomial_repair_v1/candidate.py`.
Pinned RTX 5080 GPU correctness replay at commit
`f992085ac22d0b9300a9a4acd4c8ee19a010cba8`:
**87/87** cases passed, **1,888,867** output values equal bitwise,
reference and candidate raw input/output bytes identical, no benchmark
credit and no performance requirement. The original source experiment's
`training_eligible: false` flag stays **unchanged**. The new
`correctness_sft_curation_policy.json` permits one specifically
reviewed *offline* correctness-only SFT example, not a generic bypass
of `training/native_dataset.py` or any GPU approval.

The historical incorrect polynomial candidate had **5,248** mismatching
elements in six cases. All polynomial versions are treated as
**train-family only**, never final test data.

## Source inventory and blocker to 100 / 20 / 50

- One proven `ModelNew` source with matching committed full GPU binary
  evidence is immediately eligible.
- Eight distinct older training catalog tasks have `suite_passed:true`
  in `experiments/2026-11-08/training/qlora-smoke-0zb4zj7j/training_data.jsonl`.
  They are complete Triton `candidate(x)` sources with reported local
  GPU correctness but **not** verified `ModelNew` modules. They also
  have known previous local QLoRA exposure. They remain train-family
  candidates after *reviewed* wrapper adaptation and independent
  ModelNew GPU validation. Raw reviewed native receipts for those eight
  were not committed in this repository.
- 60 v43 static-only candidates cover **32** distinct task IDs, none
  GPU-verified. Static syntax is not correctness.
- Recovered upstream DrKernel Python references are available as a
  **local WSL workflow**, not committed complete texts here.
  References without working Triton targets are **not pairs**.
- The current native `ModelNew` verifier has four registered task
  contracts. One belongs to training, leaving **1 dev / 2 final** tasks
  available without extending the verifier. There are no 20/50
  supported held-out parent tasks yet. The new test definitions are
  intentionally **without assistant targets**.

**Shortfall:** verified SFT training examples: **1/100**; development
parents **1/20**; final parents **2/50**. The bottleneck is not a lack
of random seeds or tensor shapes. It is a lack of independently verified
Triton `ModelNew` solutions and curated, supported independent
`ModelNew` task contracts. Do **not** fabricate 100 examples from
tensor-shape variants.

## Known upstream exposure / validity

Pinned intended generator checkpoint:
`hkust-nlp/drkernel-8b@990fe42cd4970686b50d9e84f25043270618ed7f`.
The local project has used
`hkust-nlp/drkernel-coldstart-8k` and teacher-generated solution
histories for earlier experimentation. The full checkpoint pretraining
corpus has **not** been audited. A local holdout means
**excluded from the new SFT update**, NOT provably unseen during
pretraining. DrKernel task IDs 7665/5520 may already have been exposed.
Before any public distribution, confirm the derivative checkpoint and
dataset redistribution licenses; the project's pinned model profile
notes the derivative license was unspecified.

The final task count of two cannot support a convincing general model
reliability inference. PyNova should use the development task for
pipeline tuning, freeze sampling and prompt normalization in advance,
then assess final tasks only once per baseline/trained adapter (with
predeclared repeated generation seeds if desired). Report individual
pass/fail trials, not inflated independent task counts or a generic
percent improvement claim.

## Preserve the locally completed v1 benchmark before changing checkout

From the original WSL worktree, confirm the current HEAD is the original
benchmark-v1 commit (`1063c6c`) before pushing its results onto
`feat/pynova-repair-benchmark-v1`. If HEAD differs, do not blindly
push a detached branch to the v1 remote.

```bash
cd ~/projects/pynova-gpu-pilot-7665
git log -1 --format='%h %s'
EXPECTED_V1=1063c6ca57aed3d6a23a1971f8b8067c59dde347
test "$(git rev-parse HEAD)" = "$EXPECTED_V1" || {
  echo "Not on the original benchmark-v1 commit. Preserve the run on its own branch before pushing."
  exit 1
}
RUN_V1="docs/research/polynomial-benchmark-v1/rtx5080-v1"
test -f "$RUN_V1/execution/summary.json" || { echo "No v1 evidence here"; exit 1; }
git add -- "$RUN_V1"
git diff --cached --stat
git commit -m "Preserve exploratory benchmark v1 and Dynamo compiled-baseline limitation"
git push origin HEAD:refs/heads/feat/pynova-repair-benchmark-v1
```

The last push is valid only from the intended v1 HEAD/history.
Do not delete or reuse the v1 run directory. The dataset branch is
stacked elsewhere and does not require rebasing for the raw evidence
to exist on PR #51.

## User's WSL checkout — audit the first batch without GPU execution

```bash
cd ~/projects/pynova-gpu-pilot-7665
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
git status --short
git fetch origin feat/pynova-sft-dataset-poc-v1-clean
git switch --detach FETCH_HEAD

python -m pytest -q tests/test_drkernel_modelnew_poc_v1.py
python -m training.drkernel_modelnew_poc audit

wc -l datasets/drkernel-modelnew-poc-v1/{train.jsonl,development_tasks.jsonl,final_tasks.jsonl}
sha256sum datasets/drkernel-modelnew-poc-v1/{train.jsonl,development_tasks.jsonl,final_tasks.jsonl}
```

**Immediately usable by PyNova**:

```bash
TRAIN_FILE=~/projects/pynova-gpu-pilot-7665/datasets/drkernel-modelnew-poc-v1/train.jsonl
DEV_TASKS=~/projects/pynova-gpu-pilot-7665/datasets/drkernel-modelnew-poc-v1/development_tasks.jsonl
FINAL_TASKS=~/projects/pynova-gpu-pilot-7665/datasets/drkernel-modelnew-poc-v1/final_tasks.jsonl
```

PyNova owns training, the exact DrKernel tokenizer/model checkpoint and
before/after inference scripts. This delivery creates no model adapter,
performs no training run and **does not execute benchmark v2**.

## Next curation wave (separate, no general-purpose verifier rewrite)

1. Inspect the existing recovered reference inventory on WSL before
   choosing more parents. Search for `references.jsonl` alongside its
   immutable `manifest.json`, and verify the SHA-256 in the manifest.
   Only *source text* is admitted; do not execute upstream code.
2. Identify DrKernel-compatible tasks within the **existing four
   native contracts** first. Adapt only a small number of previously
   suite-passed Triton sources to `ModelNew`, manually review the
   exact source and run the existing independent native correctness
   worker with `benchmark=False`. Do not promote to training until
   it passes and is recorded.
3. Freeze any *new* held-out parent identities **before** writing
   targets/variants, checking both grouped train/test overlap and
   original DrKernel coldstart exposure. Expansion beyond the current
   four contracts needs a separately justified small verifier task
   addition, not a new general framework.
4. Append only eligible positive targets to a **new immutable batch**;
   do not rewrite the first batch or silently change its SHA.

## Preserved research evidence

- Polynomial numerical failure replay: PR #48; 5,248 errors reproduced.
- Polynomial repair: PR #50; full 87-case correctness evidence.
- Benchmark v1: PR #51 includes the protocol/runner. The user's WSL
  execution reports 18 repair correctness passes, eight comparisons and
  ten compiled-baseline failures with Dynamo `recompile_limit`
  warnings. **The raw execution directory is not yet committed to
  the remote branch** (verified 2026-11-17); preserve and commit it
  separately before changing checkout. Not a reliable full speed claim.
- Benchmark v2: PR #52; **execution paused**. Stride/performance
  optimization paused. Neither is a dependency of correctness-only SFT.

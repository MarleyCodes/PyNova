# AutoKernel v0.39 — full downloaded corpus, provenance audit, QLoRA and on-policy proxy RL

## Actual data and experimental question

This is **not** the 50-task AutoKernel v0.38 toy training catalog.
v0.39 consumes every row of the locally curated **full** v0.34 download
before filtering eligible training targets. The exact record counts are
generated from local file hashes, not invented from the upstream "8k" name.

Two external corpora were downloaded and curated in v0.34:
- `hkust-nlp/drkernel-coldstart-8k`: Triton/Python conversation trajectories,
  **reported** `final_speedup`, task-group hashes.
- `SakanaAI/AI-CUDA-Engineer-Archive`: CUDA C++ programs and **reported**
  correctness/runtime. A different output language from the Triton goal.

**Both sources are audited and partitioned, but ONLY DR.Kernel is used
for Qwen Triton Python training.** Mixing CUDA C++ reference answers into
a Triton Python SFT objective would be a confounder. Future work may support
a deliberately mixed-language curriculum.

All downloaded assistant solutions are untrusted source-reported results.
**They are NOT independently tested on your RTX 5080.** The v0.34 curation
preserved the task-group SHA-256 of `original_python_code`, but *did not*
retain the original Python reference implementation text. Thus v0.39
cannot legally or scientifically construct a reliable executable GPU
correctness oracle for arbitrary DR.Kernel tasks from the existing JSONLs.
The upstream pinned original reference bodies would need to be retrieved,
validated and aligned first. Do not infer reference correctness from a hash.

## Stage 1 — complete-corpus audit and new splits (CPU only)

`training.v39_corpus`:
1. Locates the *full* `training/datasets/v34---full-*/` export.
2. Validates every old JSONL file against its original SHA-256 manifest.
3. Counts records and original task groups, upstream sources, major operation
   families (approximate keyword labels), source-reported speedups,
   parseable Triton candidates, and locally verified records.
4. Deduplicates across original task group SHA, normalized first user prompt,
   and normalized assistant source. Also joins highly similar first-user
   prompts using a cheap LSH candidate index followed by exact 5-gram
   Jaccard >= 0.90. This is an **approximate heuristic**, not semantic proof.
5. Assigns **connected groups as a unit** to a deterministic new 85/10/5
   train/validation/test split. Re-checks that no exact task hash/prompt
   crosses splits and writes immutable SHA-bound JSONLs.
6. Reports references *not* retained, unknown external benchmark leakage,
   original provenance and license claims.

The user must review upstream attribution and applicable license terms.
The code does not claim the original corpus to be training-ready without review.

## Stage 2 — optional supervised warm-up on DR.Kernel only

`training.v39_sft` uses only TRAIN DR.Kernel examples that contain
parseable Triton/Python source with a finite, **source-reported**
speedup >= 1.0. No external code is executed. It trains Qwen2.5-Coder-7B
4-bit NF4 QLoRA, with a newly initialized rank-8 `q_proj/v_proj` adapter.
Assistant response token NLL is optimized; user prompts are loss-masked.

Defaults: up to 2000 optimizer steps, accumulation 4, at most 2048 tokens
per example, and a 6.5-hour SFT time budget within a ten-hour total.
If there are fewer than 8000 eligible token-compatible examples, a
single pass ends sooner. If time runs out before one complete pass, the
report **explicitly** records a partial model and the fraction seen.
Checkpoints are saved every 100 optimizer steps.

SFT training loss and held-out teacher-forced validation NLL can show
that the model learned to predict reference text more easily. They do
**not** establish it writes correct or faster GPU kernels.

## Stage 3 — new on-policy RL from the downloaded corpus prompts

`training.v39_rl` loads the saved SFT adapter, samples **fresh**
stochastic solutions for distinct eligible TRAIN DR.Kernel prompts,
and computes per-prompt centered, AST-deduplicated REINFORCE advantages.
The default prompt cap covers the full local eligible pool. Reports track
prompts selected and visited separately, since the time budget can stop the pass early.
One policy update may occur per five-task batch. New rollouts are generated
only after prior policy updates; original teacher completions are not
misrepresented as on-policy samples.

`training.v39_reward` is an explicit evidence-tiered **static proxy**.
It penalizes invalid Python, missing `candidate`, absent JIT and several
high-confidence Triton mistakes, including `triton.tid`,
`tl.sync_mem`, tensor subscript assignment inside JIT,
and invalid bare `@triton.autotune` usage. It returns:

- `static_proxy_reward`: a structural penalty of -1 to 0.
- `gpu_correctness: null`: **not measured**.
- `gpu_performance: null`: **not measured**.
- `training_reward_is_verified_correctness: false`.

**No generated kernel source is imported, compiled, launched, approved,
or executed.** The RTX 5080 only runs the Qwen policy and LoRA gradients.
An arbitrary caller-supplied "GPU receipt" is explicitly NOT promoted
to a verified reward. Verified correctness for unseen tasks remains blocked
until trusted executable references and real hardened sandbox evaluation
exist. GPU-enabled Docker is not a strong adversarial isolation boundary.

## Stage 4 — matched held-out structural comparison

Three independently loaded policies generate greedy completions for the same
selected DR.Kernel validation and test prompts:
original base, supervised adapter, and subsequent RL adapter. This
evaluates structural feedback **only**, never GPU correctness.

All measured metrics have their evidence tier and dataset membership
recorded. No positive quality claim is made merely because a structural
pass rate or supervised NLL changes. This is an exploratory single-seed
experiment; repeated seeds and a trusted oracle are future work.

## Run on your RTX 5080

Stop any previous audit with Ctrl+C in its original terminal. In the
existing v0.39 WSL worktree, update the branch and start the complete
sequence if you accept the upstream data and provenance limitations.
Leave Windows awake and the WSL terminal open.

```bash
cd ~/projects/autokernel-v39 &&
git fetch origin &&
git switch feat/v39-full-corpus-training &&
git merge --ff-only origin/feat/v39-full-corpus-training &&
bash scripts/v39_overnight.sh --start --hours 10 --acknowledge-unverified-data
```

The orchestrator:
- Creates `training/v39-runs/full-<UTC>/`.
- Finds the full download across registered Git worktrees and the WSL
  projects directory, rechecks its hashes, and writes the audit and splits.
- Caches normalized prompt features and shingle hashes, bounds SimHash
  candidate work, and reports progress every 1,000 records and at stage end.
- Trains the supervised adapter with an approximate 65% wall-budget ceiling.
- Starts fresh on-policy REINFORCE using the rest of the budget less a
  held-out generation reserve sized for the selected prompts and three arms,
  plus finalization time. The 10-hour default reserves about 107 minutes
  for comparison.
- Saves `sft/report.json`, intermediate SFT checkpoints, every RL
  exact generated completion/reward and LoRA adapter, plus held-out
  three-arm `heldout/summary.json` after successful generation.
- Preserves prior work after timeout/failure, reports partial progress
  honestly, and does **not** attempt unattended GPU execution of kernels.

Detailed output:

```bash
tail -f training/v39-runs/full-*/night.log
```

Inspect status by selecting your exact run directory:

```bash
bash scripts/v39_overnight.sh --status \
  --run-dir training/v39-runs/full-EXACT_UTC_ID
```

Run the audit alone with no GPU before launch:

```bash
bash scripts/v39_overnight.sh --audit
```

### Failure and reproducibility notes

- SFT source rows with unparseable Python, missing task data, missing or
  unfavorable source-reported speedups, or too-long token sequences are
  explicitly counted as excluded. This is not full **training coverage**
  of every downloaded record. The full **audit** sees all records.
- Original source revisions, input SHA-256, new split SHA-256, pinned model
  checkpoint, input adapters and generated-source hashes are written.
- A mid-training process crash may leave the last checkpoint and logs,
  but exact optimizer-state resume has *not* been implemented. Do not
  claim a resumed run is bit-for-bit equivalent.
- If CUDA memory is insufficient, reduce `--sft-max-tokens` to
  `1536` at the cost of filtering more long examples.
- If the local v0.34 full corpus does not exist, run
  `bash scripts/v34_curate_data.sh --full` first; this fetches public
  dataset snapshots and may require the separate `.venv-dataset` environment.
- Upstream dataset license/attribution checks are the operator's
  responsibility. MIT and CC-BY-4.0 in v0.34 are **recorded upstream
  claims**, not a legal opinion.

## Future: true correctness RL

Recover the exact pinned `original_python_code` PyTorch references
and task-test contracts for each DR.Kernel problem; verify and sandbox
them independently; construct immutable case manifests; run representative
test cases under actual trusted GPU worker isolation after source review.
Only independently verified, exact-task-aligned receipts should ever
become actual correctness or performance rewards. This release does not
automate unreviewed GPU execution.

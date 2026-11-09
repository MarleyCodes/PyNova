# v0.25: Did the first 14B RL update improve code structure?

This is a **static-only paired held-out experiment**, not a GPU-kernel
correctness or speed benchmark. It reuses the exact pinned Hugging Face
Qwen2.5-Coder-14B-Instruct checkpoint from the successful v0.23 14B training
run and compares:

- **Baseline**: the frozen pre-update \`initial_adapter\`
- **Trained**: the frozen post-update \`updated_adapter\`

Each arm independently generates **5 samples per task**, for **3 frozen
held-out tasks** (15 generated candidates per arm, 30 total). The heldouts are
\`elementwise_clamp_004\`, \`reduction_max_003\`, and
\`reduction_variance_004\`. They are explicitly excluded from the RL train
split allowlist, despite having catalog split \`train\`.

For each task/trial pair, both arms use the **identical task prompt**, RNG
seed, sampling settings and token budget. The two models load sequentially;
only one 14B model is in VRAM per process. Saved records include the source
text, its SHA-256, the adapter SHA-256 and the AST-based static reward.
Neither arm executes candidate kernels.

## Install after the current RL update has ended

This branch includes the progress bar from v0.24 (PR #15) and is based on its
branch. Keep any uncommitted local work; check \`git status --short\` before
switching, and do not use \`git reset --hard\` or \`git clean\`.

\`\`\`bash
cd ~/projects/autokernel
git status --short
git fetch origin
git switch --track origin/feat/qlora-14b-heldout-eval-v25

.venv/bin/python -m pytest -q tests/test_v25_heldout_qlora_eval.py
\`\`\`

If you already created the tracking branch, use \`git switch
feat/qlora-14b-heldout-eval-v25\` and \`git pull --ff-only\`.

## Run the original (baseline) adapter

\`\`\`bash
cd ~/projects/autokernel
set -o pipefail
.venv-training/bin/python -m training.heldout_qlora_eval run \
  --training-run training/rl-pilot-14b-all50-v23 \
  --checkpoint training/local_checkpoints/qwen25-coder-14b.json \
  --output training/heldout-14b-v25 \
  --arm baseline \
  --trials 5 \
  --seed 20261110 \
  --max-new-tokens 1024 \
  2>&1 | tee training/heldout-14b-baseline-v25.log
\`\`\`

## Run the trained adapter

Run this as a separate command after the baseline process exits to avoid
loading both large models at once:

\`\`\`bash
set -o pipefail
.venv-training/bin/python -m training.heldout_qlora_eval run \
  --training-run training/rl-pilot-14b-all50-v23 \
  --checkpoint training/local_checkpoints/qwen25-coder-14b.json \
  --output training/heldout-14b-v25 \
  --arm trained \
  --trials 5 \
  --seed 20261110 \
  --max-new-tokens 1024 \
  2>&1 | tee training/heldout-14b-trained-v25.log
\`\`\`

Each completed sample is recorded as an individually committed, immutable
\`<task_id>-<trial>.json\`. An interrupted run can be restarted with the
same command: the script verifies and skips previously completed records.
Changing the seed, trials, model checkpoint, prompts, training weights or
other plan fields is refused for an existing output directory.

## Produce a verified paired report (CPU only)

\`\`\`bash
.venv/bin/python -m training.heldout_qlora_eval report \
  --training-run training/rl-pilot-14b-all50-v23 \
  --checkpoint training/local_checkpoints/qwen25-coder-14b.json \
  --output training/heldout-14b-v25 \
  | tee training/heldout-14b-report-v25.log
\`\`\`

The immutable report is \`training/heldout-14b-v25/evaluation_report.json\`.
It includes baseline/trained static passes, rates, percentage-point difference,
per-task breakdown and paired discordances:
- \`trained_only_pass\`: RL model passes a seed/task where baseline fails.
- \`baseline_only_pass\`: baseline passes where RL model fails.

### How to interpret

A positive static-validity difference **may indicate an improvement in the
structural objective**, not GPU correctness or speed. Static passes may still
be wrong or even unsafe to execute without further review. Three frozen
tasks are far too few to generalize confidently to the full kernel-task
distribution; five stochastic completions within one task do **not** count
as five independent tasks. The report deliberately avoids claims that GPU
quality or speed improved.

**Do not train on these holdout outcomes.** For iterative development,
create new training/validation tasks and preserve frozen test data.

All generated source remains **inert text**. No generated candidates are
imported, compiled or executed by this comparison tool.

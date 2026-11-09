# v0.23 — 14B QLoRA feasibility + full 50-task RL experiment

This branch adds immutable, explicit Hugging Face checkpoint selection to
the existing multi-task **static-reward** on-policy REINFORCE pilot. It does not
run generated kernels, produce GPU correctness rewards, or demonstrate an
improvement in code quality.

## Why this branch

The previous pilot always loaded Qwen2.5-Coder-7B from
`training/base_checkpoint.json`, even after Ollama showed that 14B coding
inference was promising. The Ollama 9 GB model **cannot** be used as an
on-policy QLoRA checkpoint. HF model weights must be downloaded separately
(approximately 30 GB before 4-bit quantization). 4-bit *inference* fitting in
16 GB does not establish that REINFORCE *backpropagation* will fit.

## Step 1: unit tests (no GPU required)

```bash
cd ~/projects/autokernel
source .venv/bin/activate
python -m pytest -q tests/test_v23_qlora_checkpoint.py
python -m pytest -q
```

## Step 2: explicitly pin the 14B Hugging Face model (network + large download)

This resolves `main` to a full 40-character commit SHA, downloads its
unquantized weight shards to the normal Hugging Face cache, and records the
immutable snapshot. The command refuses to overwrite an existing config.

```bash
.venv-training/bin/python -m training.model_preflight pin \
  --model Qwen/Qwen2.5-Coder-14B-Instruct \
  --output training/local_checkpoints/qwen25-coder-14b.json
```

This is an *explicit* external download. `rollout`, `update`, and
`check` work only from cached files and never fetch weights implicitly.

## Step 3: check actual forward/backward/optimizer VRAM use (NO generated kernels)

Close other GPU-intensive applications, particularly Ollama-loaded models
(`ollama ps`, then `ollama stop <model>` if necessary), and run:

```bash
.venv-training/bin/python -m training.model_preflight check \
  --checkpoint training/local_checkpoints/qwen25-coder-14b.json \
  --tokens 1536 \
  --output training/qlora-smoke-14b-v23.json
```

This loads the 4-bit NF4 base, creates a fresh LoRA adapter, performs a
teacher-forced 1536-token forward/backward and a clipped AdamW update. A
success report captures peak CUDA allocated/reserved memory, device total,
gradient norm, and evidence that an adapter tensor actually changed.
It uses **synthetic token IDs**, not generated kernel code; this is a
memory/gradient feasibility check, not a representative speed test.

If it OOMs, report the error and VRAM reading; do not launch the full batch.
A trial at fewer tokens only proves feasibility at that shorter sequence
length. No guarantee that the full multi-task rollout will fit.

## Step 4: plan all 50 eligible training tasks (no model load)

```bash
python -m training.multitask_rl_static plan \
  --limit 50 --per-task 3 --seed 20261109
```

The frozen RL holdouts are excluded. Plan should list 50 distinct tasks and
150 trajectories.

## Step 5: full-data static-reward pilot, ONLY after successful preflight

```bash
.venv-training/bin/python -m training.multitask_rl_static rollout \
  --limit 50 --per-task 3 --seed 20261109 \
  --max-new-tokens 1024 \
  --checkpoint training/local_checkpoints/qwen25-coder-14b.json \
  --output training/rl-pilot-14b-all50-v23

python -m training.multitask_rl_static score \
  --output training/rl-pilot-14b-all50-v23
```

Do **not** perform `update` until reviewing `scores.json`. Structural
reward is zero for passes (even incorrect Triton programs). If all outputs
pass, or within-task reward contrast is insufficient, `weight_plan` will
be `skipped`; that is a meaningful diagnosis, not grounds to force a
gradient step. Given 14B's high static pass rate in previous runs, this
is a serious possibility.

Only when `scores.json` reports `weight_plan.status == "ready"`,
run one on-policy update using the *same* pinned checkpoint:

```bash
.venv-training/bin/python -m training.multitask_rl_static update \
  --checkpoint training/local_checkpoints/qwen25-coder-14b.json \
  --output training/rl-pilot-14b-all50-v23
```

The update will verify the checkpoint against the rollout **before** model
allocation. A different checkpoint cannot silently train the wrong model.
A fresh update iteration must use `--adapter` pointing to the previous
`updated_adapter` and a NEW output directory.

## What needs to follow

1. Frozen, independent held-out evaluation of untrained vs trained model.
2. Human-approved, task-specific GPU correctness evaluations. Structural
   pass rate alone already proved misleading in the 14B/9B comparison.
3. Noise-controlled paired benchmarks for performance reward, rejecting
   incorrect kernels and abstaining when measurements are unreliable.
4. Multiple on-policy updates with baseline or KL regularization; one
   update is only an infrastructure demonstration.
5. Training scale must be adjusted to measured VRAM headroom, not guesses.

The 14B model is a **feasibility candidate**, not yet a verified
better-learning policy than Qwen3.5-9B.

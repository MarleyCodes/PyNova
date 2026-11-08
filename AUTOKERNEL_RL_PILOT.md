# Experimental reinforcement-learning pilot

## Implemented scope

A bounded, single-step REINFORCE update for Qwen2.5-Coder-7B using a 4-bit base
and rank-8 LoRA adapter. This is a small RL prototype, not GRPO/PPO, an unattended
scheduler, or evidence of improved kernel quality. No existing benchmark or
policy records are relabeled as verified training data.

The phases preserve raw sampled token IDs, exact extracted-source hashes,
initial policy weights, reward version, evidence hashes, and an adapter-update
report. The update checks behavior-policy likelihood against the reloaded
initial policy, recomputes rewards from evidence, and rejects modified actions.
Only completion tokens contribute to the objective.

## Reward v1

- Structurally invalid source: -1, with no candidate execution.
- Child correctness or compilation failure identified by the trusted worker: -1.
- Reference/infrastructure failure, timeout, insufficient repeats or noisy
  measurements: abstain; do not guess a penalty or speed reward.
- Correct repeated training measurements: 0.25 correctness credit plus a
  bounded speed component.
- Speed component is log(geometric-mean paired speed ratio), capped at +0.75
  or -0.75. Positive speed credit needs >=1.03 overall and no individual
  session/shape ratio below 0.98; small gains get no speed credit.
  Overall regressions >=3% runtime incur a negative speed component.
- A correct but slow kernel can still have positive net reward because
  correctness credit is separate from performance credit. It earns less than
  a correct baseline-speed kernel. This version is deliberately correctness-first.
- Every training shape counts. Only reduction-train-v2 is accepted, with two
  distinct same-GPU/image sessions. No validation reward input is accepted.

This pilot explicitly opts into provisional experimental rewards. They are not
verified optimization labels and do not flow into the old curated datasets.

## Execution

From the repository root, create a fresh batch:

    .venv-training/bin/python -m training.rl_pilot rollout --output training/rl-pilot-next --samples 2

To continue from a prior policy, add:

    --adapter training/rl-pilot-v1/updated_adapter

Review every structurally valid source before recording its exact approval.
The user has delegated routine review to Codex; preserve that provenance rather
than claiming the user personally inspected newly generated code. The Python
pipeline itself does not automatically approve generated sources. Static checks
alone do not establish safety. Candidates are never imported on the host.

After review, run:

    .venv/bin/python -m training.rl_pilot evaluate --output training/rl-pilot-next --acknowledge-gpu-container-risk
    .venv/bin/python -m training.rl_pilot score --output training/rl-pilot-next
    .venv-training/bin/python -m training.rl_pilot update --output training/rl-pilot-next

The evaluator invokes the existing exact-hash-approved paired GPU Docker runner
twice per structurally valid sample. GPU Docker is not a security VM.
Model generation exits before GPU evaluation, avoiding competing GPU workloads.

The optimizer performs one gradient-clipped AdamW step at 1e-6 using
reward * completion negative log likelihood, summed over the sampled tokens,
with baseline zero. A negative reward therefore decreases the sampled action's
likelihood. Rewards are not batch-centered, so an all-invalid batch can still
provide a learning signal. Reusing a batch for additional updates is refused.
All-abstention batches skip training.

## First completed pilot

Batch: training/rl-pilot-v1

Two unedited on-policy completions from the initial adapter were structurally
invalid. Both received -1. Neither generated kernel was executed on the GPU.
One real RL optimizer step changed 56 adapter tensors. Saved adapter weights
reloaded exactly. The updated adapter is not deployed in Ollama.

Historical correct paired results were also passed through the reward function
as diagnostics: row tiling received correctness credit minus a slowdown penalty;
noisy chunked timing abstained. Those assistant-authored historical sources were
not used for the model update, because they are not on-policy actions.

Validation: 14 focused reward/evaluator tests passed. The actual model rollout,
policy-likelihood check, gradient update and saved-weight reload completed.
The successful generated-kernel GPU-to-speed-reward-to-update path has not yet
been exercised end to end; this batch exercised rejection-to-update.

## Limits and next milestone

The pilot has no KL regularizer, learned value baseline, adaptive scheduler,
multi-GPU support or demonstrated performance improvement. One tiny update is
deliberate; do not assume repeated unconstrained negative-reward updates are
stable. The next milestone is a fresh batch from the updated adapter, including
a correctly generated and reviewed kernel that can earn a measured reward.
A frozen untouched evaluation set is still needed before claiming improvement.

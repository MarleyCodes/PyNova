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

Each `evaluate` invocation now conducts **one** GPU session per reviewed
candidate, not two consecutive sessions. Repeat the same `evaluate` command
in a separate operator-initiated session (preferably with a real idle interval
and comparable hardware load), before scoring:

    .venv/bin/python -m training.rl_pilot evaluate --output training/rl-pilot-next --acknowledge-gpu-container-risk
    .venv/bin/python -m training.rl_pilot score --output training/rl-pilot-next
    .venv-training/bin/python -m training.rl_pilot update --output training/rl-pilot-next

The evaluator uses the existing exact-hash-approved paired GPU Docker runner
once per eligible candidate per operator invocation. Review approval is
still separate from launch authorization. GPU Docker is not a security VM.

The scorer verifies an evaluation receipt against complete host-generated
paired records, including a canonical SHA-256 fingerprint of every session
record and the exact source/ref identities. The optimizer checks the receipt
hash, recalculates rewards and rejects changed evidence. This strengthens
provenance but cannot make locally editable files cryptographically
tamper-proof against a malicious local operator.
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

## Next milestone: frozen held-out model comparison

This repository already has `training/evaluation_suite_v2.json`, but it was
used for prior adapter comparison. Therefore **do not describe it as an
untouched RL holdout**. Before further training, freeze a small new, independent
suite for the RL pilot:

    .venv/bin/python -m training.rl_freeze_eval --output training/rl_holdout_v1.json

The new suite reserves clamp, row-maximum and row-variance tasks, all with
trusted references and pre-registered GPU evaluation workloads. They are
drawn from the existing catalog, so this is a **fresh RL-held-out split, not
proof of completely unseen task novelty**. Do not train on these reserved
examples or use their evaluation results to tune reward thresholds, prompts,
or checkpoint selection. Preserve the emitted manifest SHA-256.

For a future baseline-versus-RL-adapter comparison:

    .venv-training/bin/python -m training.compare_adapter \
      --suite training/rl_holdout_v1.json \
      --adapter training/rl-pilot-next/updated_adapter \
      --variants base adapter

This command produces candidate source runs and static validation records,
without importing or GPU-executing generated sources. The comparator now loads
the pinned base tokenizer, so an RL adapter containing only weights/config
is accepted. The candidate outputs still require manual source review and
exact-hash approval before separate GPU evaluation. Report baseline and
updated-model correctness and performance at identical budgets. A single
three-task sample has very low statistical power; report it as a smoke test.

**Important:** The above paths and the next successful-kernel GPU reward are
not yet evaluated here. The first pilot had only negative rewards from two
static failures. Do not report improved model quality until the measured
held-out comparison is complete.

## Explicit manual source-review rejection (reward-policy amendment)

The v2 pilot produced a structurally valid but manually rejected generated
reduction kernel. Its invalid constructs include `with tl.atomic_add:` and
nonconforming vector accumulation. **Do not approve or GPU-execute that
candidate.** It was not a compilation failure: no compiler was invoked.

A new reward-policy identifier `reduction_reward_pilot_v1_review_v1`
distinguishes a reviewed source rejection from an AST/static rejection and
from a genuine measured GPU correctness failure. The reward for an exact
human-reviewed source rejection is -1, with no fabricated GPU timing.

To reject the v2 candidate, inspect the exact source first, then record the
hash and a substantive reason (source review is an operator attestation):

    .venv/bin/python -m autokernel.approval inspect autokernel_runs/run-64sk_rqw

    .venv/bin/python -m training.rl_pilot reject \
      --output training/rl-pilot-v2 \
      --run-dir autokernel_runs/run-64sk_rqw \
      --sha256 e2ce9d9b1a7ba3435443f19125cbaec2d04177de23e30cd30983f79f6c436bb3 \
      --reason "Invalid with tl.atomic_add context manager and incompatible slicing in vector accumulation; reviewed source rejected before GPU execution." \
      --reviewed-source

This creates `rl_review_rejection.json` exclusively within the candidate run.
It binds the exact source hash, rollout digest and review reason. The reviewed
source cannot have a prior approval, revocation, or paired GPU evaluation.
The record is never silently promoted to an execution approval.

For a batch containing **only** static failures and manually reviewed
rejections, `score` creates an empty GPU receipt and assigns documented
negative rewards without invoking Docker. No GPU risk acknowledgement is
needed because no candidate is executed:

    .venv/bin/python -m training.rl_pilot score --output training/rl-pilot-v2
    .venv-training/bin/python -m training.rl_pilot update --output training/rl-pilot-v2

The batch was sampled under reward policy v1. Its score and update report
must explicitly retain `rollout_reward_version` and the review-policy
amendment; no rollout action or token sequence is regenerated. This is a
**post-sampling policy extension**, not a pre-registered reward for that batch.
It should be disclosed when reporting results. Historical rewards and
successful GPU reward thresholds are otherwise unchanged. It must not be
presented as evidence that GPU performance-guided training worked.

In batches containing eligible, approved generated kernels, GPU evaluation
remains a separate operator-authorized step; the rejection path does not
change that control.

After the negative-only v2 update, start a **fresh** on-policy rollout from
the new adapter and seek a genuinely correct, reviewed kernel that can earn
a measured performance reward. Do not repeatedly train on v2 samples.

## Iteration 3 results and revised on-policy sampling strategy

The `training/rl-pilot-v3` batch was scored under reward policy
`reduction_reward_pilot_v1_review_v1`: one exact-source manual review
rejection and three static syntax failures, all `-1`. The reviewed sample's
hash `e2ce9d9b1a7ba3435443f19125cbaec2d04177de23e30cd30983f79f6c436bb3`
was **identical** to a previously rejected source from v2. It was never
executed, and **v3 has no confirmed model update**. Do not reuse its
off-policy samples for additional training without a separately documented
experiment.

The original rollout reset the sampling seed to 42 each time the model
loaded, potentially reusing nearly identical sampled trajectories from a
slightly updated policy. The next iteration introduces two **opt-in** controls:

- `--seed` sets the sampling RNG **after model initialization**, and records
  the exact seed in `rollout.json`. The default stays 42 for compatibility.
- `--prompt-mode warp_launch_only_v1` asks for exactly one legal Triton
  launch change, `num_warps=4` to 1 or 2, and requires the reference
  source to contain exactly one such launch option. It keeps the correctness
  task, frozen held-out suite, benchmark profile, reference hash, token
  recording, review gate and reward function unchanged.

To run a fresh iteration from **the last completed adapter**:

    .venv-training/bin/python -m training.rl_pilot rollout \
      --output training/rl-pilot-v4 \
      --parent autokernel_runs/run-6fmzpl30 \
      --adapter training/rl-pilot-v2/updated_adapter \
      --samples 4 --seed 20261109 --prompt-mode warp_launch_only_v1

The model still produces the full source as an on-policy text completion,
not a manually repaired kernel or an automatically generated warp sweep.
The new prompt does not guarantee it will obey instructions or compile.
Inspect all structurally valid snapshots before approval. A correct
candidate can earn correctness credit and, if supported by paired GPU
measurements, speed reward (including a speed penalty). Nonzero model
weight changes alone do not prove model improvement.

**Do not** automatically punish repeated hashes as if they were GPU failures.
Retain exact generated source and sample-token evidence; skip redundant
experiments only through an explicit, versioned handling policy.

## Prospective reward policy v2 (experimental)

The four GPU-correct training candidates in v5 received identical v1
rewards of +0.25 because all their speed changes fell inside the original
3% deadband. **Do not rescore or rewrite v5.** Its update was a correctness-
reinforcement smoke test, not demonstrated performance optimization.

Select v2 only when creating a **new on-policy rollout**. This flag and the
policy identity are frozen in the new `rollout.json`; subsequent `score` and
`update` infer and verify the same policy from this manifest:

    .venv-training/bin/python -m training.rl_pilot rollout \
      --output training/rl-pilot-v6 \
      --parent autokernel_runs/run-6fmzpl30 \
      --adapter training/rl-pilot-v5/updated_adapter \
      --samples 4 --seed 20261111 \
      --prompt-mode warp_launch_only_v1 --reward-policy v2

This is a **generation-only** command. It does not approve generated source or
execute it. Inspect and approve each exact-source hash before manually running
the paired GPU evaluation twice, in separate operator-invoked sessions; do
not benchmark while a game or AI inference is using the GPU. After two
sessions, `score --output training/rl-pilot-v6` writes the rewards once.
Inspect them before any `update`.

**V2 reward:** correctness and evidence-gating requirements remain identical
to v1. Invalid or manually rejected source earns -1; infrastructure failures,
noisy timings and incomplete evidence **abstain** with `null`. For correct,
adequately measured source, the numeric reward is:

    0.25 + clip(2*log(geomean(parent_time/child_time)), -0.65, +0.65)
         - clip(max(0, log(0.98/repeated_worst_shape_ratio)), 0, 0.35)

Then clamp the total to [-0.75,+0.95].
`repeated_worst_shape_ratio` is the minimum across training shapes of
the **higher** of the two session ratios for that shape. Thus the
shape-specific penalty applies only when BOTH sessions show a regression
greater than 2% for the **same** training shape. This is a provisional
engineering objective, not an inferential claim about generalization.
The old 15% timing noise gate is **unchanged**; do not relax it to force a
non-abstaining reward.

**V2 optimizer:** normalize source with `ast.dump(..., include_attributes=False)`
and hash it as `python_ast_v1`. This groups sources differing only in comments
or whitespace. Such syntactic identity does **not** prove arbitrary code is
semantically equivalent. A duplicate group with missing or strongly conflicting
reward evidence is excluded conservatively. Each remaining group receives
equal total weight regardless of how many copies Qwen generated. Subtract the
**mean reward across distinct groups**, scale the centered advantages by
`max(0.05, largest_absolute_group_advantage)`, and use a per-completion
REINFORCE loss with that bounded group-level weight. A batch with fewer than
two reliable groups or with a group reward spread below 0.01 is marked
`skipped` with no model update. This prevents a correctness-only uniform
reward from being incorrectly described as a performance preference.
The old v1 optimizer and reward function remain available for historical
batches and their exact policy identity is checked on each update.

The v2 mechanism is still an extremely small, exploratory policy-gradient
experiment. It lacks a KL anchor and an advantage-value estimator, and uses
a tiny sample batch. It **does not** establish that RL improved Qwen. Reserve
the frozen `training/rl_holdout_v1.json` for precommitted evaluations, not
reward shaping or repeated checkpoint selection.

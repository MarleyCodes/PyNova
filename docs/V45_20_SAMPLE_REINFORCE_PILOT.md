# AutoKernel v0.45 — twenty-example GitHub-reviewed REINFORCE pilot

**Objective:** exercise the entire **local policy generation → GitHub → approved
ChatGPT v1 review → local one-step policy-gradient update** feedback loop on
twenty training examples.

This is an **integration pilot**, not evidence that the updated model is
better or faster. Scores are human-assisted static LLM opinions; generated
candidate Python is never executed, benchmarked, or authorized to execute.

## Stage A: local QLoRA policy generates and uploads 20 examples

At a WSL terminal in the existing v43 working tree:

    cd ~/projects/autokernel-v40
    git fetch origin
    git switch -c feat/v45-20-sample-git-rl-pilot --track origin/feat/v45-20-sample-git-rl-pilot
    source ~/projects/autokernel/.venv/bin/activate
    python -m pytest -q tests/test_v45_policy_rl.py tests/test_v44_scoring_contract.py
    python -m training.v45_policy_rl rollout \
      --batch policy20-20261111 \
      --count 20 \
      --max-new-tokens 1536 \
      --publish

**No OpenAI API key or billable API requests are required.** The GPU is used
to generate Qwen tokens, not to execute generated code. This uses the
locally pinned Qwen/Qwen2.5-Coder-7B-Instruct Hugging Face snapshot and a
fresh randomly initialized, trainable LoRA adapter by default.
An existing compatible LoRA adapter may optionally be supplied via
\`--adapter /path/to/adapter\`.

The 20 **distinct TRAIN-split task groups** include moderately challenging
and difficult DR.Kernel PyTorch references, chosen deterministically using
static AST heuristics. No test/validation tasks are used.

The command publishes just these source/review/trajectory files to the
\`feat/v45-20-sample-git-rl-pilot\` branch:

    training/v43-review-batches/policy20-20261111/
      manifest.json
      policy_rollouts.jsonl
      01-drkernel-.../{candidate.py,review.md,generation_response.txt}
      ... (20 candidates total)

The full sampled token sequences are retained because a later
REINFORCE update must use the *exact actions* sampled from the policy.
Sampling uses temperature=1, top_p=1 and top_k=0 so the rollout action
distribution matches the model log-probabilities used for the single update.
The original LoRA weights are saved **locally only** in:

    training/v45-local-state/policy20-20261111/initial_adapter/

The adapter and model weights are NOT committed to GitHub.

If CUDA/model loading fails or any sample fails before all 20 token traces
can be captured, the script refuses to publish a pretend complete batch.

## Stage B: ChatGPT scores the 20 candidates with approved policy v1

After stage A publishes, send one chat message:

    Review and score the v45 policy20-20261111 GitHub batch using the
    APPROVED SCORING_POLICY_V1.md, including safety triage; commit all 20
    records in scores-v1.jsonl to feat/v45-20-sample-git-rl-pilot.

The reviewer reads **each complete reference and candidate**, follows the
canonical \`docs/SCORING_POLICY_V1.md\`, and records two static scores,
detailed source-specific issues, and a separate execution-risk triage. The
review records include exact candidate/reference and approved-policy hashes.
They never grant executable-code approval, claim GPU correctness, or claim
speed measurements.

Scores are committed as:

    training/v43-review-batches/policy20-20261111/scores-v1.jsonl

The reviewer should score all 20 *independently*; if a task cannot be
responsibly reviewed, mark it \`unscorable\`, rather than invent a score.

## Stage C: local CPU audit and one-step REINFORCE

After I report the v1 score commit:

    cd ~/projects/autokernel-v40
    git pull --ff-only

    python -m training.v45_policy_rl audit --batch policy20-20261111

    python -m training.v45_policy_rl update \
      --batch policy20-20261111 \
      --lr 0.000001 \
      --max-total-tokens 4096

The CPU audit validates policy and candidate hashes, exact task identity,
approved v1 scoring and risk fields, original adapter identity, and rollout
tokens. The update reloads the *exact original* QLoRA checkpoint, reconstructs
the scored generated code from sampled token IDs, and performs **at most one
REINFORCE-style policy-gradient step** using an across-task leave-one-out
baseline (no PPO, GRPO or KL regularizer). It saves:

    training/v45-local-state/policy20-20261111/
      initial_adapter/
      final_adapter/
      policy_state.json
      training_report.json

The output reports exactly how many samples and optimizer updates were used.
If proxy rewards have no variation (e.g. all zeros), the script saves the
adapter with \`status=no_learning_signal\` and \`optimizer_steps=0\`. It must
not present that as an achieved RL update.

**The 20 rollouts are sampled from the same frozen local policy that is
subsequently updated.** This differs from our earlier 14B Ollama-generated
batch, which could not be called on-policy for the 7B LoRA model.

## What this DOES and DOES NOT prove

What it checks:
- Policy rollout provenance and deterministic 20-task selection.
- GitHub transfer and scoring under a frozen, human-approved rubric.
- Offline review reward binding to exact generated token sequences.
- Whether the local QLoRA optimizer can take one reward-weighted update.

What it does not show:
- That GPT-based judgments are equivalent to execution tests.
- Correctness of generated CUDA/Triton source.
- GPU benchmark speedup.
- Safety of candidate code or permission to run it locally.
- Improvement on independent held-out tasks.
- Convergence, stable learning, or a production-scale RL training system.

The approved rubric's safety gate remains separate from reward training.
Benchmarking is not automatically launched by this command.

To claim improvement, later sample *new* held-out tasks before and after
training, compare independent correctness/performance tests, and repeat over
multiple seeds.

## Cost / workload limits

- No paid OpenAI API calls.
- Exactly 20 generated candidates by default.
- One local GPU policy-generation pass and at most one LoRA optimization step.
- No model checkpoint or large dataset uploaded to Git.
- Requires the existing local Hugging Face snapshot, CUDA, PyTorch,
  Transformers, PEFT, bitsandbytes and Ollama-independent project venv.
- The batch and local state paths must be NEW; do not overwrite immutable
  sampling evidence or previously completed training outputs.

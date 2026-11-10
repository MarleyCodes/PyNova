# AutoKernel v0.34 — First Qwen adaptation experiment

## Goal

**Make an actual model weight update.** Keep the pretrained and immutable
Qwen2.5-Coder-7B-Instruct model from training/base_checkpoint.json.
Train one QLoRA adapter on v0.34 DR.Kernel final Triton examples, then
evaluate the frozen base and adapter on the same *task-group-separated*
validation examples. This is the first stage of answering whether
AutoKernel can *improve Qwen*, rather than building more benchmarking
infrastructure.

This is **not yet evidence that Qwen generates faster or more correct
CUDA code**. Teacher-forced validation negative log likelihood (NLL)
measures predictive fit to reference text, not executable correctness.
Our next independent experiment must run both models on held-out
programming problems, under equal generation/test budgets.

## Quick start

If the downloaded corpus is in the separate v0.34 worktree from the
earlier instructions, update that worktree to the latest remote:

~~~bash
cd ~/projects/autokernel-data
git fetch origin
git switch feat/v34-data-curation 2>/dev/null || git switch --track origin/feat/v34-data-curation
git pull --ff-only
bash scripts/v34_train_first_adapter.sh --audit
bash scripts/v34_train_first_adapter.sh --start
~~~

The audit is CPU-only. The launcher verifies the existing source file
SHA256 hashes, preserves disjoint training and validation task groups,
and checks local CUDA dependencies before starting the experiment.
No external candidate code is executed during curation or training.

**The command returns quickly and doesn't dump model output into chat.**
The training runs detached, with detailed logs in
training/sft-logs/v34-TIMESTAMP.log and a compact report in
training/sft-runs/v34-TIMESTAMP/report.json.

For a concise status while running or after completion:

~~~bash
cd ~/projects/autokernel-data
bash scripts/v34_train_first_adapter.sh --status
~~~

On success the adapter lives at
training/sft-runs/v34-TIMESTAMP/adapter/adapter_model.safetensors.
The report includes the exact pinned base checkpoint, training and
validation source hashes, sample counts, training/validation NLL,
adapter SHA256 and training hyperparameters.

The shared GPU lock prevents this pilot from running simultaneously
with prior AutoKernel paired benchmarks. No guarantee is made that a
16 GB GPU will fit every configured sequence; the pilot skips
overlength samples without truncating answers and reports those
counts. Failures leave a partial report and full log, not a false
success status. Use a new timestamped run for any changed settings.

## Pilot design

- Model: pinned Qwen2.5-Coder-7B-Instruct, already present locally.
- Data: v0.34 DR.Kernel, excluding the CUDA C++ archive in this first
  controlled intervention.
- Target: only the **final, parseable Triton Python** implementation
  from a multi-turn trajectory (not all intermediate failed outputs).
- Source screening: reported final speedup >=1.0; local correctness
  remains unverified. This is only a source-reported filter.
- Prompt: source task's first user request, explicit instruction
  for complete correct Triton Python output.
- Training: assistant-completion-only token loss (user prompt masked).
- Sequence length: <=2048 without truncation; records skipped if longer.
- LoRA: NF4 four-bit base, all-linear adapters rank 8, BF16 compute.
- Initial budget: 60 optimizer steps, 4 gradient-accumulated samples
  per step, up to 600 selected training and 12 validation examples.
- Audit: identical untouched validation data for base/adapter loss;
  no validation examples used as training targets.
- All model output stays in the run directory; source data are not
  automatically eligible as verified GPU RL rewards.

A decreasing training loss by itself means nothing about generalization.
A reduced held-out validation NLL would be an initial learning signal,
but **generated-code correctness and speed on new problems remain
the primary success criterion**. We'll measure those immediately
after this checkpoint exists.

## Cautions

The previous v0.34 curation branch was created on the v0.32 remote
because the user's v0.33 Git branch was local and not visible to the
GitHub connector. Use the separate data worktree, not a force reset of
the v0.33 worktree. Do not merge older branches into v0.33 blindly.

The dataset still carries an explicit pre-publication provenance and
license review requirement. Do not publicly redistribute generated
weights or the training corpus without resolving those rights. The
publicly reported correctness and relative runtimes are not equivalent
to independent RTX 5080 validation.

If the corpus audit finds very few valid Triton completions, don't
train on random or incorrect fallback code. Inspect the archived
examples, adjust selection or add higher-quality sources explicitly,
and rerun with a new dataset manifest.

The model-generated code is never automatically executed in this
training pilot. Follow-on candidate execution must continue to use
AutoKernel's explicit source review, correctness gate and isolated
GPU evaluation.

## Research progression

1. **Now:** make the first LoRA checkpoint and compare independent
   source-group validation loss with the untouched Qwen base.
2. **Next:** independently generate code from both models on frozen
   held-out tasks, run correctness and measure only large, credible
   speed differences under equal budgets.
3. **Then:** test adding the curated Sakana CUDA C++ examples as a
   separate tagged dataset mixture, measuring whether this improves
   transfer or merely changes output format.
4. **Later:** use appropriately verified rewards for RL only after
   measurable supervised improvement and a sufficiently varied task
   set exist.

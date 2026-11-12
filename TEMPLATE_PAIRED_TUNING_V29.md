# AutoKernel v0.29 — paired, replicated template parameter study

## Motivation

The first v0.28 trusted-template kernel (elementwise_abs_015, block=256,
warps=4) **passed all 12 configured GPU correctness tests**. Its single
CUDA-graph benchmark against torch.compile suggested 1.02–1.27x speedups,
but some raw timing samples were strongly variable. It would be
incorrect to label that apparent improvement verified or to use it as
an RL reward.

AutoKernel already has a stronger manually initiated paired runner,
which compares the same input within nine counterbalanced ABBA/BAAB
rounds, checking both candidates against the trusted PyTorch reference.
v0.29 adds a prospective study definition, same-source negative controls,
independent repetitions and a read-only evidence report.

## Hard limits

- Planning, preparing, listing commands and reporting **never** invoke
  Docker, launch kernels, approve source or load a language model.
- The baseline must be a reviewed, GPU-correct v0.28 trusted template.
- Every parameter variant gets a distinct exact SHA-256 snapshot and
  requires human source review and explicit approval.
- Each GPU evaluation must be deliberately initiated with a separate
  risk acknowledgement; GPU-enabled Docker is not a security VM.
- Frozen RL holdouts are excluded from this training-split optimization.
- A selection on the known benchmark shapes does not demonstrate
  out-of-sample improvement. No scores become RL labels automatically.

## Install and run CPU-only tests

Check and preserve your uncommitted local files first:

~~~bash
cd ~/projects/autokernel
git status --short
git fetch origin
git switch --track origin/feat/template-paired-tuning-v29

.venv/bin/python -m pytest -q tests/test_v29_template_tuning.py
.venv/bin/python -m pytest -q
~~~

If the branch exists locally, switch to it and pull with --ff-only.
Do not reset or clean untracked experiments.

## 1. Preview the frozen experiment

Use the exact previously reviewed and evaluated v0.28 baseline:

~~~bash
.venv/bin/python -m autokernel.template_tuning plan \
  --baseline autokernel_runs/run-72e8h3lj
~~~

Pre-registered variants are:
- block 128 / 4 warps
- block 512 / 4 warps
- block 1024 / 4 warps

The baseline is block 256 / 4 warps. You may specify custom
--config BLOCK:WARPS arguments (at most six), before seeing
any paired measurements. The manifest freezes this selection.

## 2. Create unapproved source snapshots

~~~bash
.venv/bin/python -m autokernel.template_tuning prepare \
  --baseline autokernel_runs/run-72e8h3lj \
  --output training/template-tuning-abs-v29 \
  --runs-dir autokernel_runs
~~~

This only creates three run-* folders and an evidence manifest.

## 3. Get the exact manually executable commands

~~~bash
.venv/bin/python -m autokernel.template_tuning commands \
  --experiment training/template-tuning-abs-v29
~~~

The command prints, but NEVER executes:

1. Two separately initiated baseline-vs-itself negative-control sessions.
2. For each variant: source inspection, separate exact-hash approval, and
   three separately initiated baseline-vs-variant paired sessions.
3. A read-only report command.

**Do not execute the whole output blindly.** Read each candidate's full
source before approving its exact hash. An approval is not a security
guarantee. Consider idle GPU, stable power and thermal conditions, and
separating independent sessions when practical.

## 4. Read the results (anytime)

~~~bash
.venv/bin/python -m autokernel.template_tuning report \
  --experiment training/template-tuning-abs-v29
~~~

The report validates approved baseline identity and candidate source hashes,
task and shape coverage, worker correctness evidence, timestamps,
GPU/container image identity, complete ABBA/BAAB rounds and noise gates.

A candidate can be classified as **provisionally promising** only after:

- At least two same-source controls, with a consistent GPU/image,
  passing all noise gates.
- Each control's aggregate ratio within +/-3%, each shape within +/-5%.
- Three separately initiated candidate sessions passing task-specific
  correctness on both inputs and all timing noise gates.
- The same GPU and Docker image for all controls/candidate sessions.
- Median of per-session geometric-mean speedups >= 1.03x, each session
  > 1.00x, all four per-shape medians >= 0.98x, and at least three
  shapes with a median >= 1.01x.

**These are pre-specified descriptive gates, not a significance test.**
There is no correction for the multiple tried configurations, and a
single study cannot verify a winner or justify training labels.

## Next

After noise-controlled training-shape observations, offer the results
to Qwen and ask for a new two-integer proposal. Evaluate the model
against a deterministic/random parameter-search baseline, using new
independent validation shapes or tasks that have not been tuned on.
The three original frozen RL holdouts remain untouched.

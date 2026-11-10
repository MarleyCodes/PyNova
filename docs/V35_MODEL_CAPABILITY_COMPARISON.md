# AutoKernel v0.35 — Does the trained Qwen generate better kernels?

## Scientific objective

We completed the first local Qwen2.5-Coder-7B QLoRA training.
The reported held-out reference-token NLL decreased from 0.785685 to
0.516262 after 60 steps (240 training samples; 12 validation samples).
**That does not establish a code-generation capability gain.**

v0.35 compares the original frozen checkpoint and its verified LoRA
adapter with exact same prompts and deterministic generation budget.
Generated code is saved for review; it is NOT imported, executed,
compiled or scored as GPU-correct merely because the Python AST parses.

This deliberately uses the existing AutoKernel task catalog instead of
building a new benchmarking framework. Experiment is *completed* only
once model outputs have been independently tested for correctness, and
performance measured for the correct subset. Do not claim an improved
model from static syntactic passes or training loss.

## One-paste setup

The current v0.34 worktree contains the trained adapter; keep it
untouched and create a separate v0.35 code worktree:

~~~bash
cd ~/projects/autokernel-data
git fetch origin
git worktree add ../autokernel-v35 origin/feat/v35-base-vs-adapter-generation
cd ../autokernel-v35

~/projects/autokernel/.venv/bin/python -m pytest -q tests/test_v35_compare.py tests/test_v35_score.py
bash scripts/v35_run_comparison.sh --audit
bash scripts/v35_run_comparison.sh --pilot
~~~

This reads the most recent **complete** QLoRA run in
~/projects/autokernel-data/training/sft-runs. The SHA-256 of the saved
adapter is independently checked against that training report. The
base model is loaded once, used for its responses, then wrapped with
the trained adapter for matched responses. Original base weights are
unchanged; no RNG sampling differences (greedy decoding, seed fixed,
1536-token generation budget).

**Do not paste logs.** Use:

~~~bash
cd ~/projects/autokernel-v35
bash scripts/v35_run_comparison.sh --status
~~~

All generated source, model outputs, exact SHA-256 hashes, and reports
are local under training/v35-runs/TIMESTAMP-*/experiment/. The worker
writes a full timestamped log and incremental JSON as it generates.
If a job fails, saved outputs and log remain available.

### Frozen task selection

First pilot: **eight** catalog tasks, four AutoKernel validation
normalization tasks and four AutoKernel held-out matmul test tasks.
This is a **paired feasibility pilot**, not 30-50 independent tasks.

- Validation: softmax, log-softmax, layernorm, RMSnorm. Existing
  AutoKernel trusted GPU runner supports these task types.
- Test: matrix multiplication, batched matmul, matmul+ReLU and
  matmul+bias+ReLU. Existing catalog has these tasks, but **the
  current trusted runner does not support them**; code generation
  and static/AST checking only. Do not call those 'correct'.

After pilot, use the optional expanded preset for **24 problems**
including 16 additional unary/reduction/tensor/fusion operations:

~~~bash
bash scripts/v35_run_comparison.sh --expanded
~~~

AutoKernel catalog validation/test splits were created independently
of v0.34's dataset curation. However DR.Kernel is public training data:
we **cannot guarantee** the public corpus lacks semantically similar
problems. An independent semantic contamination check is still needed
before making strong out-of-distribution claims. These 24 tasks are
not 24 new benchmark families.

## What the v0.35 generator records

For each original and fine-tuned model, it saves:

- exact identical prompt text (per task, one common prompt file)
- decoded model response and extracted inert Python source
- AST syntax pass/fail
- required entrypoint argument signature check
- existing AutoKernel static gate status (supported tasks only)
- generated-source SHA-256
- optional blocked approval-gated run folder for candidates which
  satisfy the existing structural gate (and terminated normally)
- explicit GPU correctness = not_tested and performance = not_measured

A higher static pass rate is **only preliminary evidence**. It cannot
establish better functional GPU code, speed or useful optimization.

## Next phase: real correctness and performance

Never run random downloaded/model-authored Python as a host module.
First personally inspect any proposed source and its exact SHA-256.
Only then approve that exact hash using the existing workflow and run
the separate isolated Docker correctness evaluation with explicit
risk acknowledgement. Docker restricted containers are NOT VM-grade
adversarial-code sandboxes. Code generation does **not** grant GPU
execution authority.

The existing trusted runner supports the four validation tasks and
can be used after those exact-source approvals. Example for ONE
candidate whose source you personally reviewed:

~~~bash
# RUN_DIR comes from one output result.json -> reviewable_run
python -m autokernel.approval inspect RUN_DIR
# If, and only if, you have PERSONALLY read the entire exact source:
python -m autokernel.approval approve RUN_DIR --sha256 EXACT_64_HEX_HASH --reviewed-source
# Separate bounded Docker GPU correctness evaluation requiring explicit authorization:
python -m autokernel.container_runner RUN_DIR --sha256 EXACT_64_HEX_HASH --acknowledge-gpu-container-risk
~~~

Inspect and approve the model's exact generated source before any
execution; do NOT paste the placeholder commands literally. The
approval/runner will reject an invalid SHA or unsatisfied security
gate.

After completing any reviewed GPU evaluations, summarize all matched
first-attempt correctness receipts with:

~~~bash
bash scripts/v35_run_comparison.sh --score
~~~

The scorer verifies original source hashes, selects the **first**
recorded Docker evaluation (never cherry-picking favorable retries),
counts correct solutions for each model and lists exploratory relative
speeds only where both passed. A failed/missing execution is not a
successful kernel. Output is stored in experiment/gpu_score.json. It does **not**
currently support the four matmul test tasks. If too few candidates
pass the structural gate, report that limitation honestly before
claiming functional success. This workflow deliberately does not
silently relax the gate or invent reward data.

Desired eventual outcome: per-task pass@1 correctness (and
pass@k with equal samples if enabled), execution success, task-family
breakdown, and runtime comparisons for correct implementations.
With 4 GPU-evaluable pilot tasks the evidence will be weak; scale
to a broader *genuinely held-out, executable* benchmark once
generation feasibility and security review workflow have been confirmed.

Do not expand the SFT dataset or run new RL until this base-versus-
adapter test tells us what practical capability actually changed.

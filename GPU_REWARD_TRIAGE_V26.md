# v0.26: close the gap between static RL reward and real GPU correctness

## Why this is the next experiment

The first 50-task Qwen2.5-Coder-14B REINFORCE update changed its adapter
weights successfully, but on three frozen held-out tasks it produced 4/15
static passes versus 5/15 for the pre-update adapter. That small comparison
does **not** demonstrate improved generalization. More importantly, a static
pass has never guaranteed that a generated Triton kernel is numerically
correct on the GPU.

Before another costly RL run, **measure the false-positive rate of the existing
static reward** on a diverse, pre-selected subset of the 50 *training-split*
static-pass kernels. The measured outcomes can guide subsequent changes to
reward design and training. We must not train on the frozen holdouts.

This bridge **does not** add an autonomous arbitrary-code execution loop.
The existing exact-hash human approval and explicit GPU Docker risk
acknowledgement remain mandatory.

## 1. Install and test

This branch is based on v0.25, so it includes the v0.24 progress reporter
and v0.25 held-out evaluator. Check for uncommitted changes before switching:

```bash
cd ~/projects/autokernel
git status --short
git fetch origin
git switch --track origin/feat/rl-train-gpu-triage-v26

.venv/bin/python -m pytest -q tests/test_v26_rl_gpu_triage.py
.venv/bin/python -m pytest -q
```

Use `git switch feat/rl-train-gpu-triage-v26 && git pull --ff-only` if you
already have the branch. Do not reset or clean unrelated local changes.

## 2. Preview a representative eight-candidate training queue (no writes)

```bash
.venv/bin/python -m training.rl_gpu_triage plan \
  --rollout training/rl-pilot-14b-all50-v23 \
  --limit 8
```

Selection is deterministic: the first **static-passing** completion of each
available training task, rotated across operation families, one per task and
unique SHA-256. The output reports the original rollout/score digests and
selected task IDs. All three frozen RL holdouts are explicitly excluded.

To request a particular training task, add `--task <task_id>` (repeat as
needed). This does not permit importing holdouts.

## 3. Export the review-only queue

```bash
.venv/bin/python -m training.rl_gpu_triage export \
  --rollout training/rl-pilot-14b-all50-v23 \
  --runs-dir autokernel_runs \
  --output training/gpu-triage-14b-v26 \
  --limit 8
```

The tool creates normal `autokernel_runs/run-*` directories, each containing
the **exact original source bytes**, a source SHA-256, task prompt, origin
provenance, a candidate registry and an **inert** evaluation request. It
creates *no* `review_approval.json`, starts *no* container, and cannot
execute/import generated Python. It checks compatibility using the existing
`autokernel.approval.inspect` validator before returning.

The export manifest is at
`training/gpu-triage-14b-v26/manifest.json`. Preserve this alongside the
original training evidence. The output directory must not exist before export.

## 4. Review a candidate manually before any GPU execution

Use the exact printed `run_dir` and `source_sha256` from the export manifest.
For example, after replacing the placeholders:

```bash
.venv/bin/python -m autokernel.approval inspect autokernel_runs/run-REPLACE_ME
```

Review *all* source carefully: imports, decorators, module-level statements,
host-side wrapper behavior, GPU kernel memory bounds, output allocation,
unsafe APIs or side effects, and input shapes. Static validation is not a
security check. **If review fails, do not approve or run it.**

After personally reviewing the **exact source**, and only then:

```bash
.venv/bin/python -m autokernel.approval approve autokernel_runs/run-REPLACE_ME \
  --sha256 REPLACE_WITH_ACTUAL_FULL_SHA256 \
  --reviewed-source
```

Then, if you accept the risks of GPU execution in a restricted Docker
container (not a security VM), you may **separately** initiate:

```bash
.venv/bin/python -m autokernel.container_runner autokernel_runs/run-REPLACE_ME \
  --sha256 REPLACE_WITH_ACTUAL_FULL_SHA256 \
  --timeout 300 \
  --acknowledge-gpu-container-risk
```

The worker compares outputs against task-specific trusted PyTorch references
over the registered correctness cases; it benchmarks only when correctness
passes. Correctness is still limited to tested cases. No automation should
approve or run unreviewed arbitrary Python.

## 5. Read the evidence overview (no GPU activity)

```bash
.venv/bin/python -m training.rl_gpu_triage report \
  --rollout training/rl-pilot-14b-all50-v23 \
  --output training/gpu-triage-14b-v26
```

The overview verifies original rollout/score hashes, verifies exported source
against the existing review gate, and counts each sample as:

- `awaiting_manual_review`
- `reviewed_not_evaluated`
- `correctness_failed` or `candidate_load_failed`
- `evaluated` (full registered correctness + benchmarks)
- `worker_failed` or `execution_failed` (not evidence of incorrect math)

For successful runs it shows a **provisional geometric-mean speed ratio
against torch.compile**. This does not yet establish speed superiority: single
benchmarks can be noisy; independent sessions and paired parent/child runs
are needed for reliable speed comparisons.

**Do not count pending or infrastructure-failed candidates as incorrect.**
**Do not feed frozen holdout results into training.** The initial objective is
to learn how often our static-pass training samples really execute correctly,
which structural failures remain invisible to AST validation, and which
candidate families deserve higher-quality supervision.

## Next phase after this review

Use confirmed GPU-correct training examples as seeds for deterministic
`num_warps` and tile/configuration sweeps; evaluate hash-reviewed variants
with `autokernel.paired_runner` and existing noise gates. Only then build
a **GPU correctness-gated, performance-aware reward** into subsequent RL.

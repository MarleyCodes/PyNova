# AutoKernel multi-task training expansion (catalog v2)

This change expands the **versioned trusted task catalog** and introduces
training-only data collection and curation tools. It does **not** claim that
new Triton kernels are GPU-correct or that a new model has been trained.

## Scope and splits

- **65 catalog tasks total**: 57 tagged `train`, 4 existing normalization
  development-validation tasks, 4 existing matrix-multiplication test tasks.
- Of the 57 training tasks, 53 are unary `candidate(x)` tasks supported by
  the GPU evaluator. The four original two-input fusion tasks remain
  **catalog-only**, because the current static checker/worker only supports
  `candidate(x)`.
- Three previously frozen RL holdout tasks are *explicitly reserved* despite
  having original `train` labels:
  `elementwise_clamp_004`, `reduction_max_003`,
  `reduction_variance_004`.
- **Exactly 50 training tasks** are both GPU-runner-supported and not part
  of that reserved holdout: 5 original tasks + 45 new unary tasks.
- The 45 new tasks cover 24 elementwise functions, 13 row reductions,
  5 tensor transforms, and 3 unary fused computations.
- The existing normalization development-validation and matrix-multiplication
  test-only families stay unchanged and untrained. Future training on matrix
  multiplication needs a **new frozen, disjoint held-out family** before any
  matmul task is reassigned to train.

Existing evaluation specs and the frozen `training/rl_holdout_v1.json` are
unchanged. `CATALOG_VERSION` increases from 1 to 2, but
`EVALUATION_VERSION` remains 1 to preserve historical evaluation receipts.
The new tasks use previously established float32 vector or row workloads.

Each new operation has an explicitly hand-authored PyTorch reference; source
expressions in the catalog are **descriptions, never executed via eval()**.
The existing trusted GPU worker and reviewed-pair runner discover the new
unary tasks through `EVALUATIONS` and `trusted_references`. They need real
CUDA testing; CPU reference tests do not establish GPU correctness.

## Test the implementation

From the repo root in WSL:

```bash
python -m pytest -q tests/test_v08_catalog_dataset.py tests/test_v20_multitask_dataset.py
python -m pytest -q
python -m training.validate_task_catalog --device cpu
python -m training.validate_task_catalog --device cuda
python -m autokernel.task_catalog list --split train
```

The tests do not execute candidate code. Do **not** change historical
benchmark profiles or weaken noise gates in response to GPU contention.

## Stage 1: Generate candidate snapshots, with NO GPU evaluation

Dry-run a reproducible selection of five eligible tasks:

```bash
python -m training.multitask_collect --limit 5 --per-task 2 --seed 20261109
```

If the plan looks appropriate, make ten **unapproved, unexecuted** proposals:

```bash
python -m training.multitask_collect \
  --limit 5 --per-task 2 --seed 20261109 \
  --output training/multitask-collection-v1 \
  --generate
```

To cover all 50 eligible tasks with 5 proposals each (250 proposals), set
`--limit 50 --per-task 5` and use a new output directory. This can take
considerable model inference time. The selection seed determines *which*
tasks are sampled, not deterministic output from Ollama.

The collection's `generated.jsonl` and `summary.json` record each
static attempt and source identity, if successful. Nothing here is an
approval token, Docker job, evidence of correctness, or training label.

## Stage 2: Exact-source review and independent GPU correctness

For each structurally valid run, manually inspect
`attempt-NNN.py`, including any imports, pointer accesses, helper functions,
and launch configuration. Then approve the exact digest:

```bash
python -m autokernel.approval inspect autokernel_runs/run-EXAMPLE
python -m autokernel.approval approve autokernel_runs/run-EXAMPLE \
  --sha256 FULL_PRINTED_SHA256 --reviewed-source
```

Only after approval, start a separate reviewed CUDA Docker evaluation:

```bash
python -m autokernel.container_runner autokernel_runs/run-EXAMPLE \
  --sha256 FULL_PRINTED_SHA256 --acknowledge-gpu-container-risk
```

This performs configured functional tests and timing. It is not a strong
security boundary; do not approve suspicious model-generated Python.
Prefer an otherwise-idle RTX 5080 for performance measurement. The runner
and training modules do not automatically elevate generated code.

You may later use `autokernel.paired_runner` to compare two *separately
reviewed* candidates of the same task; their results remain descriptive,
not automatically trusted preference labels. The old RL v1/v2 code stays
restricted to the single row-sum training task; this expansion does not
pretend to provide a generalized RL optimizer.

## Stage 3: Curated verified SFT corpus

This stage requires real, manually curated and GPU-correct kernels. It
**does not invent 250–500 successful training samples**.

First create a `curation.json` using the original strict
`schema_version:1` / `include_sft` manifest, for example:

```json
{
  "schema_version": 1,
  "decisions": [{
    "run_id": "run-EXAMPLE",
    "sha256": "FULL_PRINTED_SHA256",
    "decision": "include_sft",
    "reason": "Reviewed the complete candidate and independently checked all correctness results"
  }]
}
```

The dataset builder will reject held-out, unapproved, untested, or
identity-mismatched training source:

```bash
python -m autokernel.dataset \
  --runs-dir autokernel_runs --output-dir datasets/multitask-v2-inventory \
  --curation curation.json
```

Balance and reverify each selected source with a new, immutable output:

```bash
python -m training.multitask_sft \
  --curated datasets/multitask-v2-inventory/sft_train.jsonl \
  --runs-dir autokernel_runs --max-per-task 5 --min-tasks 3 \
  --output datasets/multitask-v2-sft.jsonl
```

The preparer caps exact source duplicates, interleaves tasks, hashes
the output, and preserves original human-curation and run provenance.

The existing `training.qlora_smoke` script can then perform a single
supervised adapter-training trial on this dataset after inspection.
For example:

```bash
.venv-training/bin/python -m training.qlora_smoke \
  --dataset datasets/multitask-v2-sft.jsonl --epochs 1
```

This is a smoke/training trial, not evidence of generalization.
Compare against a fixed development validation suite and reserve the
frozen held-out tasks for infrequent precommitted final evaluations.

## Stage 4: Performance-feedback inventory (no automatic labels)

```bash
python -m training.performance_feedback_export \
  --runs-dir autokernel_runs \
  --output datasets/multitask-v2-performance.jsonl
```

The export includes successful, approved training-only paired GPU sessions,
shape-wise paired ratios, and noise-gate flags where available. Every row
is labeled **provisional**, with `preference_training_eligible: false`.
It does not infer reward labels or use held-out task results as training
data. Separate sessions and a future general multi-task reward policy
would be required before cross-task RL.

## Limits and what remains

- Exactly **50 eligible training problems** are defined, not 50 verified
  Triton solutions. GPU evaluations for the 45 new operations are pending.
- This phase intentionally keeps all newly runner-supported tasks unary
  float32. Multi-argument fusion and new matrix-multiplication training
  require validator and worker interface extensions, and fresh isolated
  held-out tasks for those families.
- The simple `training.qlora_smoke` script trains only on verified curated
  examples and has no built-in automated evaluation loop.
- Versioned v2 GPU performance rewards still apply only to the previously
  validated row-sum RL profile. Generalized multi-task RL must be developed
  and audited separately; **do not reuse SUM_TASK rewards on new tasks**.

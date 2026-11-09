# AutoKernel v0.31 — larger, safe batch operations

This adds a Python command module for multi-task preparation, source review
queues, and sequential GPU benchmark batches. It reuses existing trusted
templates, manual exact-hash approval, Docker GPU runners, and v0.29 study
and reporting rules.

**It does not implement reinforcement learning, create reward labels,
automatically approve sources, or verify performance improvements.**
Restricted GPU Docker is NOT a security VM.

## Initial task coverage

Seeds five additional, training-split tasks at 256 elements / 4 warps:

- elementwise_square_016
- elementwise_cube_017
- elementwise_relu_006
- reduction_max_abs_010
- tensor_flip_columns_003

The existing elementwise_abs_015 study remains untouched. The reduction
template's effective block is the maximum of the configured size and the
next power of two of the number of columns. Some settings therefore use
identical effective blocks for wide inputs; such comparisons provide less
information about the nominal block-size parameter.

## Step 1 — test and seed baselines (CPU only)

From a local checkout of feat/v31-batch-workflows:

~~~bash
cd ~/projects/autokernel
.venv/bin/python -m pytest -q tests/test_v31_batch_workflow.py
.venv/bin/python -m pytest -q

.venv/bin/python -m autokernel.batch_workflow seed \
  --output training/v31-baseline-seeds \
  --runs-dir autokernel_runs
~~~

This creates five SHA-256-pinned, unapproved snapshots and a checksummed
workspace manifest. Neither Docker nor candidate execution is invoked.

## Step 2 — review all baselines with one interactive command

~~~bash
.venv/bin/python -m autokernel.batch_workflow review-seeds \
  --workspace training/v31-baseline-seeds --interactive
~~~

The command prints each complete source file and asks the operator to type
the FULL SHA-256 for that specific file to attest actual manual review.
Press Enter to skip. This is explicit per-source user approval, not
automatic bulk approval. If you prefer separate approval commands, omit
--interactive to print the source and commands without approving anything.

## Step 3 — preview and run a bounded GPU baseline batch

~~~bash
.venv/bin/python -m autokernel.batch_workflow baseline-plan \
  --workspace training/v31-baseline-seeds
~~~

Verify that the pending operations are the ones you want, the sources
were reviewed, and the list of blocked operations is empty. Copy the
plan_sha256 value from this output:

~~~bash
.venv/bin/python -m autokernel.batch_workflow run-baselines \
  --workspace training/v31-baseline-seeds \
  --plan-sha256 PASTE_REAL_64_CHARACTER_PLAN_HASH \
  --max-runs 5 \
  --execute-reviewed-batch \
  --acknowledge-gpu-container-risk
~~~

This runs up to five individually approved GPU baselines in sequence.
It refuses stale plan hashes, unreviewed code, and missing flags. It
stops on any correctness or execution failure and never auto-retries.

## Step 4 — prepare five separate v0.29 tuning studies

Only after every baseline has passed its GPU correctness evaluation:

~~~bash
.venv/bin/python -m autokernel.batch_workflow prepare-studies \
  --workspace training/v31-baseline-seeds \
  --output-root training/v31-studies \
  --runs-dir autokernel_runs \
  --config 128:4 --config 512:4 --config 1024:4
~~~

This creates 15 additional inert, unapproved candidate snapshots. It
does not run Docker or launch GPU code.

## Step 5 — review the candidates in one operation

~~~bash
.venv/bin/python -m autokernel.batch_workflow review-studies \
  --study-root training/v31-studies --interactive
~~~

The full source for each candidate is shown before its individual manual
full-hash approval prompt. Never attest without reviewing. Skipping an
unreviewed candidate leaves later GPU batches blocked.

## Step 6 — preview, then run multiple reviewed paired sessions

~~~bash
.venv/bin/python -m autokernel.batch_workflow study-plan \
  --study-root training/v31-studies
~~~

Check that there are no blocked items and copy the current plan_sha256:

~~~bash
.venv/bin/python -m autokernel.batch_workflow run-studies \
  --study-root training/v31-studies \
  --plan-sha256 PASTE_REAL_64_CHARACTER_PLAN_HASH \
  --max-runs 12 \
  --execute-reviewed-batch \
  --acknowledge-gpu-container-risk
~~~

The command executes at most twelve reviewed, hash-verified paired GPU
benchmarks sequentially. It completes same-source controls before
candidate comparisons, and refuses to benchmark candidates without
passing control evidence. It stops on failed correctness, execution
or noise rather than retrying automatically. The maximum per-batch
cap is 24.

After each batch, regenerate the study-plan output and use the NEW
plan_sha256; previously completed sessions are automatically skipped.
Five tasks with two negative controls and three repetitions of each of
three candidates require at most 55 paired sessions, assuming no earlier
stop conditions. None of those commands need to be pasted individually.

## Step 7 — report all tasks without GPU execution

~~~bash
.venv/bin/python -m autokernel.batch_workflow report-studies \
  --study-root training/v31-studies
~~~

All task-specific results retain the original v0.29 noise gates and
descriptive provisional classifications. Training remains ineligible
and independent holdout validation remains required.

## Protocol and integrity

- Source is rendered only by the trusted fixed templates; model-generated
  Python never runs on the host.
- Every candidate requires exact-source manual review and approval.
- Batch execution requires an explicit acknowledgement for the bounded
  plan; Docker/GPU is not an isolation guarantee.
- Source hashes and manifests are checked again before GPU exposure.
- The batch plan is SHA-256 pinned; it must be regenerated after each run.
- A batch will fail closed instead of silently retrying a failure.
- The old v0.29 15% absolute timing-range gate remains unchanged.
- The v0.30 exploratory relative-ratio diagnostics are still exploratory.
- This work establishes scalable **non-AI training-side baseline data**.
  It does not yet demonstrate that Qwen optimizes better than grid or
  random search. Comparing those approaches prospectively is the next
  milestone.

Close games and other GPU-intensive apps before executing GPU batches.

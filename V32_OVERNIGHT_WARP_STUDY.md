# AutoKernel v0.32 — Overnight warp/tile experiment

## What this actually does

**One-button next research experiment:** run a bounded *new* series of GPU
experiments on the RTX 5080 while you are away, using only canonical trusted
Triton templates and a newly preregistered six-config launch grid.

The full scientific findings through v0.31 are summarized at:

[Research report (2026-11-10)](docs/RESEARCH_REPORT_2026-11-10.md)

This is **not yet** the Qwen-versus-random competition, model fine-tuning
or RL. The purpose is to explore warp counts as well as blocks and determine
whether the tiny/noisy speedups of v0.31 are driven by a too-narrow parameter
space. The model-comparison harness follows after this controlled study.

## Start it in WSL Ubuntu

From the existing repository, with a clean working tree:

~~~bash
cd ~/projects/autokernel
git fetch origin
git switch --track origin/feat/v32-overnight-warp-search
bash scripts/v32_start_overnight.sh --acknowledge-gpu-container-risk
~~~

If this branch is already created locally, substitute:

~~~bash
git switch feat/v32-overnight-warp-search
~~~

The launcher first acquires the shared experiment lock, then runs the FULL pytest suite and checks the existing v0.31 baseline evidence and the exact v0.32 preregistered study data *before* detaching.
If any test or source/evidence preflight fails, it refuses to start GPU work. When tests pass, it
prints the detached PID and its exact log path and returns control to
your shell. You can then close the terminal.

Before leaving: ensure Windows does **not** sleep on AC power, the
machine is plugged in, GPU cooling is clear, and games and other
GPU-heavy tasks are closed. nohup does not stop Windows sleep or
survive a reboot. WSL and Docker must already be configured as in
v0.31. Restricted Docker GPU access is NOT a complete security
isolation boundary.

## Pre-registered workload

Reuses the five already independently evaluated v0.31 baselines:

- elementwise_cube_017
- elementwise_relu_006
- elementwise_square_016
- reduction_max_abs_010
- tensor_flip_columns_003

Each 256-block / 4-warp baseline is compared with exactly SIX new
parameter configurations (BLOCK_SIZE, num_warps):

- (128, 1)
- (256, 1)
- (512, 1)
- (256, 2)
- (512, 2)
- (1024, 2)

Five task studies, each with 2 independent same-source controls and
3 sessions per candidate = **100 maximum NEW paired sessions**.
Each session uses the existing 9-round counterbalanced ABBA/BAAB
timing procedure and the four predeclared task benchmark shapes.
The study writes new manifests to training/v32-warp-studies/, leaving
training/v31-studies/ and the v0.31 report untouched.

The v0.31 time/noise/correctness criteria are not changed. A
correct-but-noisy *candidate* is excluded and preserved; a failed
or noisy same-source control, source/provenance mismatch, incorrect
candidate, execution failure or bad record stops the campaign.
No automatic retries, no fabricated rewards or validated optimizations.

## Check when you wake up

The launcher prints the exact logfile path. Alternatively:

~~~bash
cd ~/projects/autokernel
tail -n 100 "$(ls -t training/v32-overnight-*.log | head -1)"
~~~

The report on success is:

    training/v32-warp-studies/report-v32.json

If stopped early, an attempted partial report is at:

    training/v32-warp-studies/report-v32-partial.json

Read the report's scope.blocked,
scope.excluded_noisy_candidates, recorded_paired_sessions,
planned_paired_gpu_sessions, individual task negative controls
and candidate statuses. Only configurations with three clean
independent sessions and a passed same-source control are candidates
for descriptive comparison. Even those are NOT verified improvements.

## Existing study / interruption / resumption

The launcher can safely be run again with the same explicit
fixed-scope GPU authorization. It checks every source, the fixed roster,
candidate parameters, number of sessions, negative controls, exact
prior evidence and recorded approval provenance. The existing
manifest data and completed sessions are reused.

The experiment uses the same advisory GPU lock as v0.31 to prevent
concurrent v0.31/v0.32 scripts. A host reboot or corrupted/unsupported
snapshot requires manual investigation; don't delete raw run folders.

## Not included yet

This experiment does not use Qwen and does not test if AI optimizes
better than grid/random selection. Running a local Ollama model
concurrently with paired timings could introduce GPU memory load
and confounding. We'll implement a Qwen versus grid/random experiment
with strictly preregistered budgets after evaluating the new v0.32
observational data and adding more diverse trusted kernels.

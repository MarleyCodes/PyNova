# AutoKernel Scientific Research Log — v0.31 findings and v0.32 preregistration

**Report version:** 1.0  
**Prepared:** 2026-11-10  
**Hardware:** User-reported NVIDIA RTX 5080 (consumer Blackwell GPU)  
**Study type:** Exploratory GPU launch-parameter benchmarking; no model training and no confirmed optimization wins  
**Status of v0.31:** Completed with one noisy excluded variant  
**Status of v0.32:** New study code prepared; **not yet measured** at the time this report was written

> **Evidence provenance.** The v0.31 numerical table and completion status below
> are transcribed from the user's local
> training/v31-studies/report-v31.json console output (2026-11-10).
> That local JSON and the files in autokernel_runs/ are the primary records.
> They have **not** been uploaded into this GitHub report and are not
> independently recomputed here. Preserve the local raw paired JSONL records.
> The described experimental rules are grounded in the versioned source files
> autokernel/template_tuning.py, autokernel/paired_stats.py,
> autokernel/batch_workflow.py and autokernel/correctness_templates.py.

## 1. Research question

Can a local optimization system improve execution of carefully specified
Triton GPU kernels, and can prospective, counterbalanced measurement prevent
misleading selection of apparent speedups caused by jitter, sample selection,
or benchmark overfitting?

The *long-term* hypothesis is that a local LLM policy may outperform
conventional search at proposing high-performance GPU kernels under an equal
evaluation budget. The present study **does not test that hypothesis**.
Only deterministic, constrained kernels and predefined parameter values have
been measured. Qwen is not compared to grid or random search here.

## 2. Experimental methods

### 2.1 Source and task scope

- GPU: NVIDIA RTX 5080 (reported local test system).
- Candidate language/framework: Python wrapper around fixed Triton JIT kernels.
- Floating-point evaluation: trusted TRAIN workloads with independent
  correctness cases and shape-specific benchmark inputs.
- Canonical implementation and pointer logic held constant. The varied
  parameters were block_size and, in the planned v0.32 follow-up, num_warps.
- Code is not freely synthesized by an LLM in this experiment.
- The baseline configuration was block_size=256, num_warps=4.
- Candidate outputs were compared with their baseline on each task.

The five v0.31 tasks:

| ID | Operation | Distinguishing feature |
| --- | --- | --- |
| elementwise_cube_017 | x*x*x | 1D pointwise arithmetic |
| elementwise_relu_006 | max(x,0) | 1D pointwise thresholding |
| elementwise_square_016 | x*x | 1D pointwise arithmetic |
| reduction_max_abs_010 | max(abs(x), axis=-1) | Rowwise reduction, effective block depends on column count |
| tensor_flip_columns_003 | Reverse column order | 2D indexing and nontrivial source access |

These are five tasks, **not** five distinct ML workload families with
fully independent performance behavior. The three pointwise kernels are
particularly correlated in implementation structure.

### 2.2 Source review and workload safety

Snapshots have exact SHA-256 source identities and recorded provenance.
Trusted-template auto-verification checks exact source bytes against the
pinned deterministic renderer. Existing manual source approvals remain
distinct from these automated verification records; neither is treated
as permission to run arbitrary model-authored Python. A separate, explicitly
scoped GPU consent is required for unattended execution. Docker GPU
containment is **not equivalent to a strong VM sandbox**.

### 2.3 Timing protocol

The existing v0.29 paired protocol performs **9 ABBA/BAAB rounds per
session**, with two parent and two child timings in every round. Each
shape's ratio is summarized using the median within-round paired ratio,
rather than the ratio of separate unpaired medians. At most four predeclared
benchmark input shapes are compared per experiment task.

Noise gate: the larger of the baseline and candidate relative timing ranges
must be at most **15%** within a session. A negative-control experiment runs
the same source on both sides and must meet the source-identity drift
thresholds: per-shape speedup within 1/1.05–1.05 and geometric-mean speedup
within 1/1.03–1.03. The protocol requires two independent negative-control
sessions and three independent candidate sessions per task/configuration.

Prospective *practical* improvement threshold: geometric-mean aggregate at
least **1.03×**, all session aggregate speedups >1, per-shape median
speedup at least 0.98×, and at least three shape medians >=1.01×.
This is **not** a formal significance claim or a correction for multiple
comparisons. The bootstrap intervals from correlated timing rounds
should be treated descriptively, not as independent-sample confidence
intervals.

A noisy candidate is excluded from further automatic repetitions, but the
measurement is **retained and marked noisy**, not silently discarded.
A failed or noisy same-source negative control, source mismatch, correctness
failure or execution failure is a campaign-level stop condition.

### 2.4 What the performance ratio means

Let T_base and T_cand denote within-round timed execution (µs).

    speedup = T_base / T_cand

Thus, 1.0× = equal time, 1.01× = approximately 0.99% shorter candidate
execution time, and 0.75× = candidate execution approximately 33% longer.
This is a relative timing ratio, **not an increase in throughput by
1/0.75 - 1 expressed as a speedup**. We avoid mixing speedup and latency
percentage terminology.

The aggregate number reported per candidate is the **median of three
session geometric-mean speedups across benchmark shapes**.
The report is descriptive and specific to these kernel variants, shapes,
driver/environment and target hardware.

## 3. v0.31 results: completed observational experiment

All five tasks' **same-source negative controls passed**.

For the fifteen preregistered configuration/task combinations,
fourteen have three measured candidate sessions each. One combination
(column flip, block 512, warps 4) was noisy after one session and was
excluded from further unattended testing. Under the nominal protocol
this corresponds to **43 candidate paired sessions** (14×3 + 1),
**10 control sessions** (5×2), and **53 task-level paired sessions**.
Five baseline GPU evaluations had already been completed when the
final overnight continuation ran. Check the original raw JSONL records
for an independent audit of any repeated or invalid sessions.

**Speedup relative to each task's 256/4 baseline:**

| Operation | 128/4 | 512/4 | 1024/4 |
| --- | ---: | ---: | ---: |
| Cube | 0.757772× | 1.010259× | 0.979871× |
| ReLU | 0.756370× | 1.006506× | 0.973992× |
| Square | 0.754654× | 1.010795× | 0.979065× |
| Maximum absolute-value reduction | 1.000523× | 0.999406× | 1.004647× |
| Column flip | 0.700963× | Noisy / inconclusive (1 session) | 0.959008× |

All fourteen completed variants were classified
inconclusive_or_slower by the preregistered descriptive rule.
The fifteenth was classified noisy_inconclusive.
**Zero candidates were provisionally promising, and zero were verified
optimization winners.** The experiment completed successfully as a
data-collection process; this does *not* imply success at optimization.

### 3.1 Interpretation: 1D pointwise kernels

For square, cube and ReLU, the 128/4 alternative has speedup ratios
approximately 0.755–0.758; the implied candidate latencies are around
1.32× baseline latency, consistent with a repeated execution-structure
effect. The 512/4 alternative is approximately 1.006–1.011×, a small,
consistent observed timing benefit; 1024/4 is slightly slower.

**Hypothesis, not a demonstrated mechanism:** register occupancy, CTA
scheduling and memory traffic may dominate these elementwise cases more
than the arithmetic differences. Testing this requires profiler evidence
(Nsight Compute / occupancy metrics) and separate shape-specific
experiments. The three closely related tasks should not be treated as
independent support for a broadly transferable optimization policy.

### 3.2 Interpretation: max-abs reduction

All three alternatives are within roughly 0.5% of baseline. The
reference trusted renderer uses

    effective_block = max(configured_block, next_power_of_2(n_columns))

so nominal block-size choices often produce the **same effective
reduction width**. These configurations may therefore provide little
distinctive optimization information for broad row widths. To study
reduction optimization, we need appropriate shapes and *meaningfully
distinct* mapping/warp choices, not only larger nominal block sizes.

### 3.3 Interpretation: column flipping

The 128/4 configuration exhibited a substantial slowdown (0.700963×),
while the 1024/4 configuration gave 0.959008×. The 512/4 variant
failed the within-session noise gate after one recorded session.

The noisy 512/4 result must not be used as evidence that its true
performance is better or worse. It is **missing reliable comparative
performance evidence**, and not a statistical zero or a failed correctness
test. V0.31 recovered by quarantining that candidate without losing
other valid results.

### 3.4 Earlier single-task absolute-value pilot (historical)

An earlier fixed abs-kernel study reported approximately 1.0052×
overall for 512/4 versus 256/4, approximately 0.986× for 1024/4,
and a failed noise gate at 128/4. The 512/4 variant did not pass the
prospective 3% practical improvement threshold.

**Provenance note:** these earlier approximate values come from prior
project discussion, not raw data included with this report. They
should be rechecked against the original v0.29 JSON if used in a
publication or quantitative comparison.

## 4. Engineering/reproducibility results

AutoKernel now has:

1. Versioned trusted task definitions and canonical kernel source hashes.
2. Explicit correctness gates before performance acceptance.
3. Restricted Docker GPU evaluation with bounded timeouts.
4. Paired, counterbalanced timing and independently repeated sessions.
5. Same-source negative controls with drift and stability thresholds.
6. Plan-digest pre-registration of study inputs and candidate configs.
7. Resumable, non-overlapping overnight experiments and preserved evidence.
8. Candidate-local noise quarantine rather than discarding the entire
   remaining experiment.
9. Clear separation between exploratory observations and training data.

At one successful local checkpoint, the user reported **516 passing
pytest tests and 17 subtests**. This describes that past code revision
only; later v0.31 noise-quarantine changes and v0.32 code must be tested
again on the actual system before relying on them.

## 5. Limitations and threats to inference

- Very limited mathematical and execution diversity; 3/5 tasks share
  closely related 1D pointwise implementations.
- A single GPU/driver/software environment with fixed default shapes.
- No randomized independent held-out task-level evaluation, no blinded
  winner verification, and no testing across new GPU architectures.
- No multiplicity correction for many candidate/config/shape comparisons.
- The 15% within-session noise gate and two negative-control sessions
  are practical engineering safeguards, **not** a substitute for
  statistical power analysis, replication or environment monitoring.
- One noisy variant lacks the minimum three sessions and should not
  receive an aggregate performance ratio.
- Current benchmarks are of **fixed kernels with launch parameter
  choices**, not arbitrary new Triton algorithms or architectural
  changes; these results do not measure LLM programming skill.
- Original raw local measurements and environment attestations are
  not checked into this report.
- No proof that any candidate is faster than an optimized
  torch.compile or other suitable strong compiler baseline at the
  task level. The paired ratios in this report are relative to the
  specific trusted 256/4 kernel, **not torch.compile**.
- Any future RL reward based on these same noisy/selected measurements
  would risk reward hacking, selection bias and benchmark overfitting.

## 6. Preregistered v0.32 overnight follow-up

**Purpose:** test whether varying warp count and smaller block/warp
combinations produces task-specific performance effects beyond the
nearly duplicate block-size-only comparisons.

All five v0.31 *baseline* runs are reused unchanged. Five **new,
independently preregistered** study manifests (new timestamps and
hashes) are created with six candidate configurations each:

| Config | Block size | Warps |
| --- | ---: | ---: |
| A | 128 | 1 |
| B | 256 | 1 |
| C | 512 | 1 |
| D | 256 | 2 |
| E | 512 | 2 |
| F | 1024 | 2 |

All six are supported by the deterministic renderer's fixed
parameter allowlist and remain distinct from 256/4 baseline.

Required effort: 5 tasks × (2 negative controls + 6 candidates ×
3 paired sessions) = **up to 100 new paired sessions**.

The run uses the *same default benchmark shapes*, paired timing rules,
noise gates and provisional winner thresholds as v0.31. Keeping these
unchanged allows descriptive comparisons but also means these are
**not independent held-out shape tests**.

The overnight runner:
- validates all five existing baseline approvals and GPU evidence;
- creates or resumes new checksummed six-config manifests and registers
  exact template-rendered snapshots with truthful provenance;
- executes only after explicit one-time fixed-scope GPU authorization;
- preserves failed/noisy results, never retries them automatically;
- stops for noisy/failed controls, invalid source, correctness or GPU
  execution failure; excludes only individual candidates with noisy
  but correctly executed paired sessions;
- writes the local machine-readable report at
  training/v32-warp-studies/report-v32.json (or partial report on failure);
- never outputs validated RL rewards or verified optimization status.

The number 100 is an upper bound; candidate noise quarantine can reduce
the amount of GPU work. No particular wall-clock duration is guaranteed.

## 7. Forward research plan (not yet completed)

1. Analyze v0.32 candidate outcomes and per-shape noise, using v0.31 as
   exploratory context; identify parameter aliasing and trivially bad configs.
2. Expand the *trusted correctness reference* and renderer to qualitatively
   different kernels (e.g., transpose/softmax/matmul) and challenging layouts,
   not simply another parameter grid of the same unary kernels.
3. Create prospectively frozen train/validation/test splits by tasks and
   shape distributions. Keep final holdouts untouched until policy selection.
4. Compare Qwen (strict JSON parameter proposals) with seeded random
   search and grid search under equal GPU evaluation budgets, accounting
   for model overhead and selection/adaptation. Do NOT run an LLM concurrently
   with paired GPU timing sessions.
5. Only after independently replicated winning configurations emerge,
   design a conservative, validated feedback/reward protocol.
6. Fine-tune/RL the local model and compare prospectively with a frozen
   base-model and non-AI baselines across independent holdouts.
7. If successful, gradually allow more expressive Triton transformations
   under a separate, stricter execution/review policy.

**Research conclusion as of v0.31:** The data support a functioning
multi-task, audit-friendly GPU kernel *measurement system*. They do
**not yet support the claim of generalizable AI-discovered optimization,
Qwen superiority, statistically significant speedups, or successful RL
training**.

## 8. Where to find/reproduce the evidence

- Reported v0.31 output:
  training/v31-studies/report-v31.json
- v0.31 full paired evidence:
  autokernel_runs/run-*/experiment_records.jsonl
- v0.31 checksummed study manifests:
  training/v31-studies/*/manifest.json and manifest.sha256
- Canonical renderer:
  autokernel/correctness_templates.py
- Task evaluation specifications:
  autokernel/task_catalog.py
- Paired sampling/statistics:
  autokernel/_paired_worker.py and autokernel/paired_stats.py
- Frozen paired-study analysis:
  autokernel/template_tuning.py
- Conservative v0.32 experiment driver:
  autokernel/v32_warp_study.py
- New local results:
  training/v32-warp-studies/report-v32.json

For an independently reproducible public release, archive the
corresponding raw JSONL data, manifest SHA-256 digests, container image
IDs, actual GPU model/clock metadata, code commit SHAs and dependency
versions. GitHub Markdown on its own is **not** a substitute for those
source measurements.

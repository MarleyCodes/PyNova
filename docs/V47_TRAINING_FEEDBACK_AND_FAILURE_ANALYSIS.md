# PY//NOVA — training-side GPU evidence intake, numerical failure analysis and training plan

**Scope:** Generator, repair, QLoRA/SFT provenance, workload-aware diagnostic scoring and future RL *design*. This document lives on **draft PR #39** (SFT branch) and is distinct from **PR #38** (experimental policy-gradient RL). The separate GPU Verification chat owns **PRs #40/#41**, independent candidate selection/curation, trusted contracts, exact-source approval, isolated GPU execution, and GPU benchmark generation. **Do not change its formats or promote examples without coordinating first.**

**Status (2026-11-13):** Design, analysis and CPU-only diagnostics; no new GPU verification, no new synthetic "verified" performance data, no training steps and **zero positive optimized training targets promoted**.

## 1. What the polynomial pilot actually established

The source and immutable candidate identity, statistical methods, full per-size results, correctness cases and local raw-data reconciliation are archived on the active baseline branch in [the polynomial research report](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/docs/research/2026-11-13-polynomial-validation-and-benchmark.md).

- RTX 5080 / CUDA 13.2 / PyTorch 2.15.0+cu132 / Triton 3.9.0.
- **One** generated/repaired Triton candidate for `x*x + 2*x + 1`; static source review: **91/100**, not execution evidence.
- Independent **12/12 native correctness tests passed**, with candidate-defined Triton launch evidence for 10 nonempty inputs, for the *declared* FP32/FP16 native contract only.
- **95,442** valid three-way CUDA Graph timing records: per-record median ratio **0.992508×** versus `torch.compile` and **3.676431×** versus eager; 44.1315% of records faster than compile.
- Significant workload dependence: stride-1 1,048,576 FP32 **1.482×**, stride-1 4,194,304 FP16 **1.804×**, stride-1 4,194,304 FP32 **1.675×**, but stride-2 257 FP32 **0.442×** and stride-2 1,048,576 FP32 **0.595×**.
- Exploratory correctness: **181,303/190,896 passed (94.97%)**, **9,593** mismatches. **9,556** labeled BF16/stride-3/large; **37** labeled FP16/stride-2/large. The original 12-case success and the exploratory failures are **not contradictory** because coverage and tolerances differ.
- **Zero discrepancies** when the original operator reran a CPU-only JSONL reconciliation script. Historical H100 metrics in the shared corpus have **not** been independently verified on this local setup.

The ~95k benchmark records are repeated samples of **one candidate, 12 configurations, one GPU**; they do not constitute 95k optimized SFT pairs or independent tasks. **Do not promote this partially correct candidate as a general positive optimization target.**

## 2. A critical confound in the exploratory fuzzer (source-confirmed)

In `training/native_overnight_bench.py::fuzz_profiles` (baseline branch), the fuzzer selects **both** `stride` and `dtype` from the **same** index:

```python
stride = (1, 2, 3)[(i + cycle) % 3]
dtype  = ("float32", "float16", "bfloat16")[(i + cycle) % 3]
```

Hence, across **all** fuzz cycles:

| Dtype | Only observed stride |
|---|---:|
| FP32 | 1 |
| FP16 | 2 |
| BF16 | 3 |

This is **perfect collinearity**, not a factorial test. The error labels are accurate descriptors of the tested groups, but the experiment cannot attribute the BF16 or FP16 failures uniquely to dtype, stride, or their interaction. The `large` pattern was coupled by `(i+cycle)%5` but produces additional variation. All repeated failures belong to those combined conditions; rates must not be interpreted as dtype-only effects.

**Coordination handoff for PR #40/#41 (request, not implementation):**

1. Use the already approved candidate and a **crossed 3 dtypes × 3 strides** design on selected sizes (e.g. 257, 4,097, and randomized larger tensors). Vary input patterns independently, especially large negative/positive magnitudes. Reproduce and save *raw bit patterns* of mismatched elements.
2. Identify one or more exact failing FP16 and BF16 input scalar values. Log candidate, eager PyTorch, an explicitly step-rounded simulation, and a high-precision mathematical reference **separately**. Report absolute error, relative error, ULP distance, finite/Inf/NaN transitions, shape/stride and compiler flags.
3. Try kernel fusion and rounding controls only as **hypothesis tests**, not as ad-hoc tolerance increases; separate correctness and timing.
4. Verify any repair with the trusted contract and explicit extra edge cases before it can be considered a positive data point. The training chat will consume receipts **read-only** once the other chat finishes its evidence schema.

No changes were made here to `autokernel/native_contracts.py`, `autokernel/_native_worker.py`, `autokernel/native_runner.py`, PR #40, PR #41 or their benchmark format.

## 3. Mechanistic hypotheses — *not yet verified*

**BF16 large-value mismatch:** `x*x + 2*x + 1` is not necessarily numerically equivalent when a fused Triton expression evaluates intermediates in FP32 or uses fused multiply-add and rounds only at store, versus separate PyTorch BF16 operations that may round at intermediate outputs. BF16 has a short significand, so multi-ULP discrepancies (example maximum reported absolute difference **4.0**) are plausible. Causality requires inspecting Triton generated code/rounding and reproducing matching input values. Because dtype and stride were confounded, a stride-specific indexing bug has **not** been experimentally ruled out.

**FP16 sparse `Inf` mismatch:** `float16` finite range tops at 65,504. Near a transition where the reference's `x*x` (or a later intermediate) rounds/overflows to infinity but the mathematically equivalent fused expression remains finite—or vice versa—an output can differ as finite vs infinity. The observed `inf` absolute difference / `nan` relative-error diagnostic is compatible with nonfinite disagreement; the exact values are required to prove overflow as its cause. Do **not** assume this is merely a tolerable numeric error.

**Concrete scalar counterexamples (CPU-only hypotheses, newly reproducible):** The [standalone pure-Python arithmetic demonstrator](../training/low_precision_rounding_hypotheses.py) implements IEEE FP16/BF16 rounding after each polynomial operation versus one rounding after the whole arithmetic expression, without importing Torch, Triton or any generated source.

- For **FP16 input `x=-256`**: the staged path rounds `x*x=65536` to `+Inf` and produces `+Inf`, while the single-round polynomial `x*x+2*x+1=65025` rounds to **65,024 (finite)**. This demonstrates a mathematically plausible source of an observed FP16 **finite/Inf** discrepancy.
- For **BF16 requested input `x=-31.5625`**, rounded BF16 input is `-31.5`: step-rounded arithmetic produces **928**, while single-round arithmetic produces **932** — an absolute difference of **4**, the magnitude reported in an overnight BF16 mismatch.

These **are not the actual failing overnight inputs** and do not prove that the generated Triton kernel or PyTorch reference evaluates exactly like either scalar simulation. The other chat must identify real failing input bit patterns and actual GPU operation sequence before we conclude that rounding/overflow caused the test failures. The differing BF16/FP16 examples also do not resolve the dtype/stride confound.

Reproduce without GPU or generated-code execution:

```bash
python -m training.low_precision_rounding_hypotheses --dtype float16 --x -256
python -m training.low_precision_rounding_hypotheses --dtype bfloat16 --x -31.5625
```

**Optimization slowdown on noncontiguous inputs:** The candidate's `x.contiguous()` copies stride-2 inputs before its Triton launch. Eliminating this materialization with direct strided `tl.load(x_ptr + offs * stride)` is a concrete optimization *hypothesis*, requiring guarded tensor-stride handling, retesting and measurement before any claims.

**Generator/repair instruction improvements (proposed):**
- Make the numerical contract explicit: permitted tolerance, NaN/Inf and low-precision intermediate semantics; do not assume mathematical algebraic identity equals PyTorch operation-order equivalence.
- Distinguish input strides from output-layout obligations: preserve required output semantics, and avoid copies when direct strided loads are correct and faster.
- Require stable ModelNew constructor/forward/state semantics, empty/broadcast/irregular shapes where applicable, correct dtypes and devices, and no silent reference fallback for CUDA paths when a custom Triton implementation is requested.
- Guide repair prompts with **small, hash-bound, independently verified counterexamples** and workload-specific latency bottlenecks. Prefer one hypothesis-driven change per generation/repair to preserve causal interpretation.
- Explicitly reject unsupported code-generation claims about speed without verification; source-only static review is advisory.

## 4. Read-only training-side performance scoring (implemented on PR #39)

See [`training/v47_feedback_scoring.py`](../training/v47_feedback_scoring.py), CPU-only synthetic tests in [`tests/test_v47_feedback_scoring.py`](../tests/test_v47_feedback_scoring.py).

The function `score_workload_feedback(rows, workload, min_distinct_runs=2)` is a **diagnostic transformation**, not an evidence validator or model-update reward.

- Input is **normalized numeric rows** to be produced *later* by an approved, verifier-owned adapter. It intentionally accepts neither raw PR #41 receipts nor arbitrary candidate code; it cannot authenticate `run_id` or numerical inputs.
- Every task's **required profile set** must be explicit and nonempty (n, stride, dtype, positive weight). No task/shape silently disappears from the objective because it performed poorly.
- **Any observed correctness failure, including outside the timing profiles, blocks the diagnostic performance score.** Missing profile coverage or fewer than **two independently verified runs** per profile results in an abstention.
- For each workload profile, take a median `log(compile_us / candidate_us)` **within each run**. Then median across distinct runs. Thus 8,000 repeated samples in one run do **not** count as 8,000 independent replications or dominate profiles with fewer samples.
- Clip each profile median log ratio to `[-log(4), log(4)]` to bound incentives from outliers. Compute a **weighted average of profile logs** using an explicit policy distribution, and exponentiate to report a *diagnostic* workload geometric speedup. Clipping and weights are policy design choices, **not** benchmark definitions or verified task fitness.
- Every output sets `training_eligible=False` and `execution_rl_reward=None`, including high-speedup diagnostics. Future RL integration must revalidate source identity, all mandatory and adversarial correctness cases, independent run receipts, split and license, and only then define a versioned real reward.

**Why size-conditioning matters:** the polynomial candidate was up to 1.8× faster at some large contiguous sizes but much slower on stride-2. A single global mean based on whichever shapes happened to be sampled would reward the wrong behavior. Define the target workload distribution *before* optimization and report robustness across held-out sizes.

## 5. Proposed read-only handoff from the GPU Verification chat

**Do not modify PR #41's benchmark schema without coordination.** Before a GPU receipt can feed a training-side calculation, the verifier team should expose a stable, independently audited, non-executable export or accessor with at least:

| Domain | Required information |
|---|---|
| Identity | Task/group/split, exact candidate SHA256, trusted reference/contract/harness SHA256, Docker image ID and benchmark method/version |
| Correctness | Declared complete mandatory coverage, input seeds, shapes/dtypes/strides and patterns, per-case pass/fail, NaN/Inf/overflow policy, mutation/state checks, observed candidate-defined kernel launches with limits documented |
| Timings | Raw baseline and candidate CUDA-event samples, units, warmup/replay method, per-shape metadata, GPU model/version, round/order, explicit exclusions and failure statuses |
| Replication | Distinct independently run evaluation receipts, raw-log SHA256 and verifiable run IDs; a time series within one run is not independent replication |
| Provenance | Candidate source/generation lineage, parent source and feedback hashes, operator approvals, trusted comparator result, holdout and near-duplicate exclusion, licensing |
| Eligibility | A separate verified recommendation may be made by the verifier/curation owner; a numeric speedup or static score **must not** be a replacement for that decision |

The training-owned adapter would refuse ambiguous profiles, missing hashes, changes to benchmark semantics, contradictory correctness status, mixed source digests, unattested output or overlap with held-out families. Schema versioning and curation/promotion gates should be agreed **with the other chat first**. Until that happens, the new scorer is a tested analysis-only module.

## 6. Full-corpus SFT provenance and leakage control (PR #39)

The user-reported shared inventory currently has **44,600 historical candidates**, **5,834 historically promising candidates by an old speedup interval**, and **3,891 eligible task parents**. These are inventory/ranking statistics, **not** 44,600 verified solutions. The recovered Dr. Kernel reference subset used by PR #39 consists of **8,920 unpaired task references** (train 8,076 / validation 405 / test 439) according to local audited manifests. These populations are different; do not equate them or assume they are independent corpora.

The existing PR #39 process validates recovered SHA256 lineage, exact task group and source leakage, source AST syntax, split assignments, and the separate curated SFT exporter. It exports the recovered references as **prompts with no optimized target**; supervised targets remain empty without independent verified curation.

**New safe enhancement on PR #39:** cross-split **exact-AST-equivalence collision checks** now detect cases where the source differs only by comments/whitespace but has the same parsed syntax tree (`ast.dump(include_attributes=False)`). This extends exact source SHA/task-group leakage checks **without executing source**. It does not detect renamed variables, mathematically equivalent architectures, near-duplicates or benchmark contamination beyond identical ASTs. Such broader leakage checks need a separately versioned, reviewed algorithm and false-positive study.

**No broad auto-promotion was added**. The 5,834 historically promising candidates are only *search/triage hints*, not SFT labels. The one locally verified polynomial still has known exploratory failures and was not promoted to positive training.

## 7. Next controlled training studies (separate workstreams)

**PR #39 / SFT:** finish reproducible corpus audit, investigate cross-split near-duplicates beyond byte/AST equivalence, review license/provenance, define prompt/target schema aligned with the **actual** Dr. Kernel `ModelNew` interface, then run QLoRA SFT *only when verified curated targets exist*. Establish frozen held-out tasks and matched compute/tokens, evaluate against untrained control. Track data efficiency and regressions, not dataset size.

**PR #38 / RL:** leave existing 5×4 static-policy pilot intact. Static source scores are *not* performance RL. A future separate version should use independently validated correctness-gated rewards from approved GPU receipts, require genuine task diversity and hard held-out evaluation, and compare with a zero-RL baseline under fixed inference/test budgets.

**GPU Verification / PRs #40/#41:** own candidate sourcing, contract expansion, reproducible numeric counterexamples, approval and benchmark output. Training team makes no edits to these branches or their candidate queue.

### Stop/go for positive optimization labels

A training target must not be treated as a verified positive solely because: it has a high historical H100 score; a ChatGPT reviewer likes the code; one original contract passed while exploratory required semantics fail; a single shape has a 1.8× speedup; `torch.compile` compilation succeeded; or a JSON field says `verified=true`. Only the agreed independently audited, split-safe, human-curated process can establish a scoped label. Even then, correctness is relative to a declared contract, not universal.

# PyNova research log 001 — Dr. Kernel polynomial, native validation and GPU performance

**Experiment date:** 2026-11-12–13 (Europe/Amsterdam)  
**Status:** Historical, exploratory single-candidate experiment; **not RL training**  
**Repository/branch:** [MarleyCodes/PyNova](https://github.com/MarleyCodes/PyNova), `feat/v46-grouped-20-rl-pilot`  
**Evidence classification:** Code, static review and harness inspected in repository; **numerical results transcribed from local operator output in the research conversation, not independently recomputed from the raw overnight JSONL files in GitHub**. Raw files remained on the WSL host as of reporting.

## Executive summary

1. The local Dr. Kernel-8B generation/repair workflow yielded one reviewed custom Triton `ModelNew` implementation for the one-dimensional polynomial `y = x*x + 2*x + 1` (same operator semantics as the trusted PyTorch reference).
2. A manual GPT-6 **static-only** review rated the exact candidate **91/100**; this was advisory, not execution correctness, performance, safety attestation or an RL reward.
3. An independently executed restricted-Docker native evaluator reported **12/12 trusted correctness cases passed**, including **10 candidate-defined Triton launches on the 10 nonempty cases**. Launch instrumentation is heuristic, not proof of hostile-code safety or of which kernel generated the returned values.
4. A small-fixture clean benchmark initially reported **1.196× speedup over `torch.compile`** at 257 FP32 elements. Individual timing samples were notably noisy; the earlier run was also confounded by MTG Arena running on the GPU.
5. A much larger, no-scheduled-pause **CUDA Graph** measurement series reported an *aggregate median speedup ratio* of **0.993× vs `torch.compile`**, **3.676× vs eager PyTorch**, and **44.1% of three-way comparison records** faster than `torch.compile`. These numbers describe this repeated profile distribution, **not model quality or arbitrary Python programs**.
6. Stratification overturned the simplistic overall conclusion: the candidate reached **1.804×** at 4,194,304 FP16 contiguous elements and **1.675×** at the same size FP32; it was **0.442×** at 257 FP32 stride-2 and **0.595×** at 1,048,576 FP32 stride-2. At 16,777,216 FP32 contiguous elements it was approximately equal (**0.994×**).
7. Exploratory fuzz testing recorded **181,303 passes / 190,896 cases (94.97%)** and **9,593 failures**: **9,556** BF16 / stride 3 / large-magnitude; **37** FP16 / stride 2 / large-magnitude. Numerical causes have **not** been conclusively established.

**Interpretation:** The generation → static review → personal approval → independently checked execution → performance measurement pipeline works on one simple task. The candidate has workload-dependent wins, losses, and low-precision limitations. **No model weights were changed; no RL training or generalization claim is supported.**

## 1. Experiment question, artifact and provenance

**Research questions.** (a) Can a locally generated/repaired Triton candidate satisfy a known PyTorch contract on RTX 5080? (b) Is it competitive against eager and `torch.compile` across shapes, layouts and dtypes? (c) Can exploratory tests find numerical weaknesses omitted by the original contract?

**Trusted mathematical workload** (one 1D tensor, elementwise):

```python
def forward(x):
    return x * x + 2 * x + 1
```

The reviewed candidate has a `ModelNew(torch.nn.Module)` class with `forward(x)`, a `@triton.jit` polynomial kernel, fixed block size 1,024, `num_warps=4`, `num_stages=2`, and `x.contiguous()` before dispatch for noncontiguous inputs. The source includes a broad Triton-import fallback and special-cases empty tensors with PyTorch.

| Provenance item | Value |
|---|---|
| **Exact candidate SHA-256** | `11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da` |
| Repaired source (local) | `drkernel-runs/poly-repair-9f6857c4110940d9af2d0366b0ed3474/candidate.py` |
| Same source evaluated again (local) | `drkernel-runs/poly-clean-benchmark-20261113-v1/candidate.py` |
| Static review request (committed) | [`training/native-review-requests/poly-repair-9f6857/request.json`](../../training/native-review-requests/poly-repair-9f6857/request.json) |
| Static review result (committed) | [`training/native-review-requests/poly-repair-9f6857/review.json`](../../training/native-review-requests/poly-repair-9f6857/review.json) |
| Static review implementation | [`autokernel/native_static_review.py`](../../autokernel/native_static_review.py) |
| Trusted contract, reference prompt, comparator | [`autokernel/native_contracts.py`](../../autokernel/native_contracts.py) |
| Trusted Docker worker | [`autokernel/_native_worker.py`](../../autokernel/_native_worker.py) |
| Trusted host auditor / approval | [`autokernel/native_runner.py`](../../autokernel/native_runner.py) |
| Candidate-defined Triton launch heuristic | [`autokernel/native_backend_trace.py`](../../autokernel/native_backend_trace.py) |
| Overnight measurements/fuzz code | [`training/native_overnight_bench.py`](../../training/native_overnight_bench.py) |
| Overnight launcher | [`scripts/start_native_overnight_poly_bench.sh`](../../scripts/start_native_overnight_poly_bench.sh) |
| Detailed native pipeline design | [`docs/V47_DRKERNEL_PIVOT.md`](../V47_DRKERNEL_PIVOT.md) |

Raw candidate and per-run approval/log/results are **local** and cannot be reconstructed from this summary alone. The candidate text is embedded in the committed review request, but the reviewed executable has an independent source identity above. The local `generation.json` and approval/evaluation records remain critical provenance.

## 2. Software and hardware

| Component | Reported configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 5080, compute capability **12.0** |
| Host | Windows + WSL Ubuntu + Docker Desktop / NVIDIA GPU access |
| Container image tag | `pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime` |
| PyTorch (container) | `2.15.0+cu132` |
| Triton (container) | `3.9.0` |
| CUDA runtime (container) | `13.2` |
| Generator | Dr. Kernel-8B workflow, pinned profile described in [v47 pivot](../V47_DRKERNEL_PIVOT.md); generation and later review are **distinct operations** |
| Container restrictions | Nonroot, network disabled, read-only root, dropped capabilities, bounded CPU/memory/PIDs/tmpfs, explicit GPU access; Docker GPU isolation is **not a VM security boundary** |
| Image provenance | The actual Docker image **ID** is recorded in the local `native_approval.json` and overnight `docker_image_id.txt`; this log intentionally does not invent it from the tag |

A trusted smoke test first established that the container could access RTX 5080, execute CUDA tensors and run `torch.compile`. The local CPU regression suite for the hardened evaluator passed **66 tests** after synchronization (as reported by the operator). A separate overnight-benchmark CPU smoke suite passed **8 tests**.

## 3. Experiment A — static review, source acceptance and trusted correctness

### A1. Static review

Manual model reviewer: GPT-6, mode `manual_chatgpt_static`, review rubric `pynova_native_static_review_v1`. Five axes and scores:

| Axis | Score / max |
|---|---:|
| Output extraction | 2 / 2 |
| Interface structure | 3 / 3 |
| Semantic fidelity | 4 / 5 |
| Backend feasibility | 3 / 3 |
| Optimization reasoning | 2 / 2 |
| **Weighted static score** | **91 / 100** |

Findings included: a broad import-failure fallback could silently select eager PyTorch; FP16 rounding/fusion differences were not yet tested; an output-layout comment was misleading; and making strided inputs contiguous requires an additional copy. The review explicitly recorded `verified_correctness=null`, `measured_speedup=null`, `approved_for_execution=false`, `execution_rl_reward=null`. A **human** separately approved the exact source for restricted GPU execution.

### A2. Trusted native evaluator method

- The **trusted reference** and **candidate** execute in **separate bounded Docker containers** for each native evaluation round. Host comparison does not import untrusted candidate Python.
- Identical deterministic input cases are constructed from fixed seeds. The comparator checks finite elementwise values with `abs(actual - expected) <= atol + rtol * abs(expected)`, shape, dtype, input stride, input/model-state nonmutation, and evidence of a successfully launched candidate-defined Triton JIT function on nonempty inputs. It does not require matching output stride.
- Trusted contract: **12 cases = 6 shapes/patterns × FP32 and FP16**, specifically `n=0,1,257,513,65,129` with selected stride 1/2 and random/negative/alternating/zero/large patterns. FP32: `atol=1e-5, rtol=1e-5`; FP16: `atol=0.02, rtol=0.002`.
- The successful native result was rechecked with `autokernel.native_runner.audit`, including approval/source/contract/harness/image identity and evidence consistency. The host records `training_eligible=false` pending separate provenance/export checks: **passing correctness does not automatically make a training target**.

**Observed outcome:** `status=correctness_passed`, `correctness=True`, **12/12 cases passed** and **10 launch observations** across the nonempty cases. These are tests against the **implemented** contract, not proof for all inputs or arithmetic semantics.

## 4. Experiment B — small-fixture timing and GPU-contention investigation

### B1. Method

The trusted native worker used the polynomial reference at **257 FP32 contiguous elements**, 5 warmups and **20 CUDA-event samples per method** over **3 benchmark rounds**. Eager reference, `torch.compile` and candidate ran in their respective worker modes. Each timing recorded one invocation with CUDA events; host aggregated the 60 samples per method.

### B2. First run with concurrent GPU activity

An early run reported particularly unstable reference timings. Examples from the operator-provided output:

| Method | Median (µs) | Observed minimum (µs) | Observed maximum (µs) |
|---|---:|---:|---:|
| Eager PyTorch | 63.280 | 8.288 | 1,913.248 |
| `torch.compile` | 109.088 | 2.048 | 1,498.112 |

MTG Arena was running on the GPU during this experiment, a **plausible confound**, but the precise source of all variance was not isolated. Do not treat the small-run ratios as representative speedups.

### B3. Clean repeat after closing MTG Arena

Reported independently audited aggregate medians:

| Method | Median latency (µs) |
|---|---:|
| **Candidate** | **38.960** |
| Eager PyTorch | 45.520 |
| `torch.compile` | 46.608 |

Ratio of baseline median to candidate median: **1.168×** vs eager and **1.196×** vs `torch.compile`.

Additional reported **round medians** in microseconds:

| Round | Candidate | Eager | `torch.compile` |
|---|---:|---:|---:|
| 1 | 40.976 | 45.296 | 51.648 |
| 2 | 37.504 | 46.160 | 41.824 |
| 3 | 38.928 | 40.688 | 47.200 |

Important: even after closing the game, within-round sample ranges remained substantial (candidate maxima approximately 74–80 µs). This 257-element **non-graph** timing technique was not considered reliable evidence of durable performance superiority.

## 5. Experiment C — exploratory overnight time series (CUDA Graph replay)

### C1. Runs and data locations (local WSL; **not committed**)

1. Initial scheduled version: `experiments/pynova-night-poly-20261113T020526Z-2666/`, **12 benchmark records** and **24 fuzz records** at first check; reported 2 exploratory failures. The operator intentionally stopped that container (Docker exit code 143), preserving the files.
2. Dense/no-pause version: `experiments/pynova-night-poly-20261113T021408Z-2845/`. Launched with `--hours 8 --interval-minutes 0 --max-cycles 10000`. Logs showed the Python worker consuming ~one CPU core and JSONL row counts increasing between checks. **No intentional pauses.** At final reporting, the fuzz file contained **190,896 records = 7,954 × 24**; per-profile valid three-way comparison counts sum to **95,442**, with each of 12 profiles appearing 7,953 or 7,954 times.

**Local outputs:** `manifest.json`, `measurements.jsonl`, `fuzz.jsonl`, optional `summary.json`, prior approval/result copies and hash files. Log with `docker logs --tail 25 <container-name>`, **not** `tail 25 <container-name>`. Since raw data were not provided through GitHub, final container exit state, complete row count including invalid comparisons and full raw distributions remain to be independently verified.

### C2. Benchmarked profiles and timing method

- **12 configurations**, FP32 and FP16, `n` from 257 through 16,777,216; input stride 1 or 2. Every profile compared the same inputs across candidate, eager PyTorch and `torch.compile`.
- For each method/profile, 3 warmup calls, then capture a **separate CUDA Graph** containing repeated calls; CUDA events measured **20 graph replays**.
- Calls per graph: **128** for `n<=4096`; **32** for `n<=65536`; **8** for `n<=1048576`; **4** for `n<=4194304`; otherwise **2**. The event time was divided by this count to obtain an amortized per-call latency in **microseconds**.
- Before timing, candidate and `torch.compile` outputs were checked against eager PyTorch by `torch.testing.assert_close`; candidate-defined Triton launch evidence was required for valid candidate comparisons. For each profile, the candidate, eager and compiled timing order was pseudorandomly shuffled.
- The Python/GPU process was primarily a **latency experiment**, not a sustained-GPU-throughput stress test. One CPU core was observed busy, with relatively low aggregate GPU utilization. Wall-clock setup, graph capture, allocations, imports and compilation were **excluded** from per-call CUDA event timings.
- The reported speedup for each record is `torch_compile_median_us / candidate_median_us`. The reported aggregate **0.993×** is the median of those per-record ratios, **not** the ratio of global medians.
- Critically, graph replay uses a **different timing regime** from Experiment B, so 1.196× and 0.993× should not be interpreted as the same estimator with more repetitions.

### C3. Observed results — all 12 benchmark profiles

Values below are medians of the **individual record ratios**; win percentage is the percentage of records where `torch_compile_median_us / candidate_median_us > 1`. Each profile is repeatedly measured on one GPU, so the ~7,953 observations/profile are **not independent biological/statistical replications**.

| Elements | Input stride | Dtype | Median speedup vs `torch.compile` | Candidate win rate | Valid comparisons |
|---:|---:|---|---:|---:|---:|
| 257 | 1 | float16 | 0.950× | 0.7% | 7,954 |
| 257 | 1 | float32 | 0.976× | 2.1% | 7,953 |
| 257 | 2 | float32 | 0.442× | 0.0% | 7,953 |
| 4,096 | 1 | float32 | 0.895× | 0.8% | 7,954 |
| 65,536 | 1 | float16 | 1.101× | 95.4% | 7,953 |
| 65,536 | 1 | float32 | 0.990× | 39.9% | 7,953 |
| 1,048,576 | 1 | float16 | 1.566× | 93.2% | 7,953 |
| 1,048,576 | 1 | float32 | 1.482× | 96.9% | 7,954 |
| 1,048,576 | 2 | float32 | 0.595× | 1.2% | 7,953 |
| 4,194,304 | 1 | float16 | **1.804×** | **97.2%** | 7,954 |
| 4,194,304 | 1 | float32 | **1.675×** | **98.1%** | 7,954 |
| 16,777,216 | 1 | float32 | 0.994× | 4.0% | 7,954 |

**Operator-reported aggregates across repeated profiles:** median speedup **0.993× vs `torch.compile`**; **3.676× vs eager PyTorch**; **44.1%** of valid candidate-vs-`torch.compile` records faster. The full breakdown shows why this aggregate hides important shape/layout dependence. The constant `x.contiguous()` path introduces an additional copy on stride-2 inputs; this is a plausible explanation for the severe strided-input slowdown, not a separately timed causal isolation.

### C4. Exploratory correctness method

A separate deterministic fuzzer generated **24 cases per cycle**, combining sizes (including 0, small irregular and randomized up to ~1M), strides **1/2/3**, dtypes **FP32/FP16/BF16**, and input patterns `random`, `negative`, `zeros`, `large` (input ×50), and `nan_inf`. The candidate output was compared to eagerly evaluated `x*x + 2*x + 1` with `torch.testing.assert_close(..., equal_nan=True)` and a candidate-defined Triton launch check for nonempty inputs.

Tolerances:
- FP32: `atol=1e-5`, `rtol=1e-5`
- FP16: `atol=0.02`, `rtol=0.002`
- BF16: `atol=0.05`, `rtol=0.01`

Results reported from the **dense run only**:

| Outcome | Count | Share |
|---|---:|---:|
| Passed | 181,303 | 94.97% |
| Failed | 9,593 | 5.03% |
| **Total** | **190,896** | **100%** |

All reported failures fell into two profile-pattern groups:

| Failure group | Count | Portion of failures | Observed example |
|---|---:|---:|---|
| BF16, stride 3, `large` | **9,556** | **99.61%** | 3/257 mismatched (1.2%), maximum absolute difference **4.0**, max relative difference ~0.01318 |
| FP16, stride 2, `large` | **37** | **0.39%** | 1/508,743 mismatched, with **inf** absolute difference and **nan** relative-error report |

**Caveats:** The fuzzer is deliberately exploratory; BF16, stride 3, NaNs/infinities are outside the original trusted 12-case contract. The repeated trial distribution is constructed by a deterministic cross-product pattern; the 94.97% aggregate is **not a general correctness probability**. The BF16 results are consistent with different intermediate rounding/fusion, and the FP16 `inf` result could be related to overflow—but neither mechanism has been proven by a matched single-element arithmetic trace. Do not silently increase tolerances to hide failures; first specify the intended reference arithmetic and acceptable error policy. Both low-precision issues deserve separate reproducer tests.

### C5. Performance interpretation and limitations

- **Meaningful wins:** roughly 1.5–1.8× on mid-to-large **contiguous** tensors at 1M–4M elements, with high repeated win fractions.
- **Meaningful losses:** substantially worse at tiny sizes and **strided** inputs; the 16M FP32 case is near parity despite the 4M wins.
- **Aggregate not a ranking:** a near-one overall median hides heterogeneous workloads; task-level benchmarks must avoid rewarding only frequently repeated, cherry-picked shapes.
- **No independent repeats:** all measurements came from one RTX 5080, one optimized reference, and a specific local environment, with many time-correlated samples. No second GPU, kernel family or statistical independence. No energy data, cold-start compilation cost, memory-pressure profiling or power-normalized throughput measured.
- **Correctness policy:** only samples with passing profile checks should enter performance comparisons; numerical issues in the exploratory fuzzer must not be ignored when deploying to tasks that require those semantics.
- **No performance-RL reward is yet defined or trained**. Static score is not a runtime reward; a successful evaluation does not imply any model update. GitHub repository docs and code establish the pipeline, not a generalized claim about PyNova against frontier LLMs.

## 6. Reproduction and verification

### Inspect the local approved evaluation and archived measurements

```bash
cd ~/projects/autokernel-v40
source .venv-drkernel/bin/activate
python -m autokernel.native_runner audit drkernel-runs/poly-clean-benchmark-20261113-v1

ROOT=experiments/pynova-night-poly-20261113T021408Z-2845
cat "$ROOT/manifest.json"
cat "$ROOT/summary.json"  # if the worker finished cleanly
wc -l "$ROOT"/measurements.jsonl "$ROOT"/fuzz.jsonl
sha256sum "$ROOT"/manifest.json "$ROOT"/measurements.jsonl "$ROOT"/fuzz.jsonl
# Recompute all performance/fuzz aggregates, compare with the GitHub JSON,
# and save SHA-256 checksums in a new, non-overwritten audit receipt.
python scripts/verify_polynomial_research_log.py --report-out /tmp/pynova-polynomial-reanalysis.json
docker ps -a --filter name=pynova-night-poly
```

The overnight benchmark was run through the existing [launcher](../../scripts/start_native_overnight_poly_bench.sh) after verifying the earlier audited source and approval; do **not** re-execute unreviewed AI-generated code or auto-approve new models simply to replicate this historical run.

**Raw data preservation requirement:** The overnight `measurements.jsonl`, `fuzz.jsonl`, `manifest.json`, local `candidate.py`, `generation.json`, `native_approval.json`, `native_result.json` and `native-*.log` are currently local. The [read-only reanalysis script](../../scripts/verify_polynomial_research_log.py) checks the local raw data against the committed [machine summary](data/2026-11-13-polynomial-summary.json). A GitHub Markdown summary is **not** a substitute for archiving these with checksums and appropriate access controls. Do not publish private unreviewed generated code or third-party dataset contents without provenance/license review.

## 7. Implications and next experiments (not yet run)

1. **Targeted numerical reproducer.** For BF16 stride-3 large and FP16 stride-2 large: save exact `n`, dtype, seed, stride, failing indices, raw inputs/outputs as bit patterns; compare eager step-by-step rounded arithmetic, fused FMA and Triton execution; explicitly test overflow, nonfinite behavior, and tolerance policy. Treat an `inf` mismatch as qualitatively different from a small rounding error.
2. **Optimization ablation.** Profile time spent in `x.contiguous()`, output allocation and Triton kernel separately; compare direct strided reads, block sizes and fusion controls. Revalidate all changes under the agreed correctness contract.
3. **Task diversity.** Repeat this end-to-end protocol for reductions, stateful operations, broadcasts and more representative kernels after source review and explicit approval. Use distinct tasks and held-out groups, not 95k repeated variants of one task.
4. **RL readiness.** Define a versioned correctness-gated, per-task reward based on audited latency distributions; investigate performance confidence intervals across **independent runs**; preserve generation lineage and train/validation/test decontamination. Only then run comparative RL vs no-RL controls.
5. **Archive format.** Add one immutable report per meaningful experiment and link it from [the research index](README.md); store aggregate summaries plus raw evidence paths and hashes. Claims should remain explicitly versioned and avoid retroactively converting static reviews into execution rewards.

---

**Provenance note:** The raw overnight files were not uploaded in this chat or GitHub commit. This document accurately records the output reported by the experiment operator and links to the source code needed to reproduce its method. Future researchers should use the exact raw JSONL and image digest to recompute numerical summary metrics before using them in publications or training decisions.

## 8. Raw-data reconciliation (2026-11-13)

**Status: PASSED — zero discrepancies in the local read-only reconciliation.**

On 2026-11-13, the operator executed [`scripts/verify_polynomial_research_log.py`](../../scripts/verify_polynomial_research_log.py) against the complete local `measurements.jsonl` and `fuzz.jsonl` and reported:

| Recomputed quantity | Verified result |
|---|---:|
| Total benchmark records | **95,442** |
| Valid three-way comparisons | **95,442** |
| Median per-record speedup vs `torch.compile` | **0.9925080779090953×** |
| Median per-record speedup vs eager | **3.6764313215324504×** |
| Records faster than `torch.compile` | **44.13151442761048%** |
| Exploratory fuzz trials | **190,896** |
| Fuzz passes | **181,303** |
| Fuzz failures | **9,593** |
| BF16 / stride-3 / large failures | **9,556** |
| FP16 / stride-2 / large failures | **37** |
| Reconciliation discrepancies | **0** |

The script recomputed metrics from raw JSONL rows, compared the result with the committed [structured research summary](data/2026-11-13-polynomial-summary.json), and reported **no differences beyond the documented rounding precision of the committed summary**. This upgrades confidence that the transcribed **numerical aggregates are faithful to the local evidence**. It does **not** mean we directly fetched the raw files into GitHub or independently inspected their bytes in this conversation, nor does it resolve correctness mismatch mechanisms or generalization concerns.

**Outstanding provenance work:** Commit or privately archive the raw JSONL with SHA-256 checksums, the actual Docker image ID, and the emitted verification receipt. Until those are accessible to other researchers, reanalysis remains reproducible **on the original WSL host**, not on a clean checkout.


# PY//NOVA verification research — Dr. Kernel 5520 RTX 5080 top-k + Softplus

**Report date:** 2026-11-14, Europe/Amsterdam  
**Experiment:** `drkernel:5520:turn2` from the recovered historical candidate corpus  
**Task:** `drkernel_5520_topk_softplus`  
**Experiment owner:** GPU Verification track (stacked draft PR #43 over #42, #41, #40)  
**Evidence status:** Operator-reported stdout from local WSL and an operator-run **independent large-result audit**. The raw `native_result.json`, individual worker logs, and GPU machine are **not mounted in this GitHub research report**. No claim of a second-party reexecution is made.

## Verified identities and status

- Candidate source SHA-256: `0c5de75079350318500185eade438e16547cf38ee38a6afe88b25c434986c44c`
- Contract SHA-256: `2810a402a33c17ef724c73347649399fb62442df03ce4ebd85d14ea452c3a147`
- Harness SHA-256: `b7463b3f91556434f6f1b80882d4fdcf26caa034f78d4123ab5b4e34e477ed2f`
- Native result file size: **4,447,668 bytes**
- Run directory: `~/projects/pynova-evaluations/drkernel-5520-turn2-benchmark-v1`
- Outcome: `audit: passed`, `status: correctness_passed`, `correctness: true`, `failure: null`
- Evidence rounds: **4** = initial correctness-only round plus three benchmark rounds
- `training_eligible: false`; no automated SFT or RL positive label emitted
- Local auditor and relevant test command: operator reported **64 passed in 3.16 s**

The earlier, separate correctness-only evaluation also reported all **36/36** varied finite-input cases passed and `native_runner.audit` passed. The benchmark independently checks complete numeric outputs against the trusted top-k followed by Softplus reference.

## RTX 5080 measured performance

All ratios and latency medians below are **transcribed** from the operator-provided `python -m autokernel.native_large_audit` output. Times are CUDA Graph replay-amortized GPU latency in microseconds, not Python end-to-end wall time.

| Input shape | k | Input elements | Candidate (µs) | Eager PyTorch (µs) | torch.compile (µs) | Speedup vs compile | Minimum per-round speedup vs compile |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16×32 | 5 | 512 | 1.290999993 | 6.740999874 | 6.410500035 | **4.965530649×** | 4.273089605× |
| 128×256 | 5 | 32,768 | 1.795500051 | 8.578000125 | 7.946500089 | **4.425786612×** | 4.347659556× |
| 512×1,024 | 16 | 524,288 | 20.841999911 | 81.441000104 | 81.293001771 | **3.900441518×** | 2.000082218× |
| 2,048×2,048 | 5 | 4,194,304 | 29.871500097 | 227.747499943 | 239.579506218 | **8.020337293×** | 5.529963975× |

The candidate was faster than both eager PyTorch and `torch.compile` in all four tested scenarios. Minimum per-round ratios remained greater than 1.0. The third scenario changes both shape and `k`, so **do not interpret the four rows as a controlled fixed-`k` scaling curve**.

## Audit infrastructure incident

The original benchmark exited 0 with `correctness_passed`, but `native_runner.audit` could not read the 4,447,668-byte result due to its original 4 MiB input cap. PR #43 added `autokernel.native_large_audit`: a **read-only** companion that increases only the result-file cap to 32 MiB while invoking the **unchanged original native audit**. The approval-bound files `__init__.py`, `native_contracts.py`, `native_adapter.py`, `_native_worker.py` and `native_runner.py` were verified byte-for-byte identical to the approved pre-fix commit. The operator then reported `audit: passed` for the original run, without any GPU rerun or approval modification.

## Scientific interpretation and limits

1. This is **strong local evidence of a meaningful GPU implementation speedup** for the four exact finite float32 2D workloads under CUDA Graph capture on an RTX 5080. Top-k selection is input-dependent; unlike the previously found constant-output workloads, this is not trivially constant-propagated.
2. **No generality claim** follows for arbitrary dtype, `k`, ties outside fixtures, dimensions/layouts, backward/autograd, CUDA graph-unfriendly contexts, other GPUs, or end-to-end Python call latency.
3. The candidate originates from the *historical* recovered data; it is **not proof that a trained PY//NOVA model generated the kernel** or that a current model reproduces its performance.
4. Benchmarking involves three rounds of 20 graph-replay samples per arm and shape; these are not 60 independent workloads. Minimum-per-round gains are a useful robustness check, not a fully specified inferential confidence interval or independent replication.
5. The candidate is **not promoted** to a curated positive optimization example. Promotion requires human review of leakage/split membership, exact provenance and test domain, use case, relevant baseline, and the destination SFT corpus's rules.
6. The completed Dr. Kernel-8B prompt A/B study in the separate research track measured structural ModelNew completion, not GPU correctness or speed. Next inter-track experiment should pair its frozen outputs with independently approved reference contracts and fixed evaluation budgets. Generator/SFT/RL changes remain owned by PR #39 and related training branches, not this verification branch.

## Preservation and coordination

Preserve the existing run directory and raw worker logs unchanged. Use this report as a **summary**, not a replacement for `native_result.json` or the independent GPU evidence. To re-audit in the verified WSL environment:

```bash
cd ~/projects/pynova-gpu-pilot-7665
python -m autokernel.native_large_audit \
  ~/projects/pynova-evaluations/drkernel-5520-turn2-benchmark-v1
```

The other PY//NOVA chat may consume this report read-only and coordinate any training-data promotion explicitly; it should not reimplement or change our independent verification contracts without consultation.

## 2026-11-14: independent second local benchmark run (potential contention controlled)

After the first benchmark, the operator disclosed that **MTG Arena had been running in the background**. The operator then carried out a second experiment as requested using a **fresh run directory** and explicit new approval; the intent was to run without the game. The available console transcript does *not* include independent contemporaneous GPU-utilization telemetry; we therefore cannot uniquely attribute the changed results to MTG Arena.

- Run: `~/projects/pynova-evaluations/drkernel-5520-turn2-benchmark-v2`
- Same candidate, contract and harness SHA-256 as v1; same pinned image ID `sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5`
- `evaluate --benchmark` exit 0; `native_large_audit` reported `audit: passed`, `status: correctness_passed`, `failure: null`, **4 rounds** and `training_eligible: false`.
- Results transcribed from operator-provided terminal output, not independently downloaded raw files.

| Input shape | k | v1 candidate (µs) | v1 compile (µs) | v1 speedup | v2 candidate (µs) | v2 eager (µs) | v2 compile (µs) | v2 speedup | v2 minimum per-round speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16×32 | 5 | 1.2910 | 6.4105 | 4.9655× | 1.3660 | 6.7630 | 6.4900 | **4.7511×** | 4.5473× |
| 128×256 | 5 | 1.7955 | 7.9465 | 4.4258× | 1.8695 | 8.5890 | 8.0225 | **4.2913×** | 4.2600× |
| 512×1,024 | 16 | 20.8420 | 81.2930 | 3.9004× | 19.8270 | 45.3145 | 44.7165 | **2.2553×** | 2.2536× |
| 2,048×2,048 | 5 | 29.8715 | 239.5795 | 8.0203× | 22.9405 | 100.6505 | 100.0575 | **4.3616×** | 4.3560× |

The compiled baseline latencies are much lower in v2 for the larger shapes (81.293→44.7165 µs; 239.5795→100.0575 µs). The candidate is also faster in both cases, although by less. This is **consistent with** a first-run GPU-contention effect; it does not establish its cause because concurrency, thermal/power and clock telemetry were not captured. The smallest two shape results agree reasonably closely across runs.

**Reporting decision:** prefer v2 as the currently best-controlled estimate for the exact four CUDA-Graph workloads *if* the game and other GPU applications were indeed closed for that run. Preserve v1 without altering its measurements or audit. Both runs show a substantial local advantage, and all four v2 minimum per-round ratios exceed 2.25×. The v2 values supersede earlier performance headline figures; do not claim an unconditional 8× advantage. Do not merge these GPU timing measurements with wall-clock Python timings, and do not mark the source training-eligible without separate curator approval.

To re-audit the v2 original raw logs on the operator machine:

```bash
python -m autokernel.native_large_audit \
  ~/projects/pynova-evaluations/drkernel-5520-turn2-benchmark-v2
```

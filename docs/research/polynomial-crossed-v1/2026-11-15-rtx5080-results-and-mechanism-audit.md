# PY//NOVA — 81-case crossed polynomial arithmetic probe: RTX 5080 evidence audit

**Date:** 2026-11-15.  
**Workstream:** independent GPU verification; [draft PR #46](https://github.com/MarleyCodes/PyNova/pull/46).  
**Frozen protocol:** [spec.json](spec.json), freeze commit `9469f50324a4142eb12d40ce0afcc5dca14c3c88` (before results).  
**Raw evidence:** [RTX 5080 v1](rtx5080-v1/manifest.json), operator commit `f2b5c2d7d8c6ea8098029c90070ca84175200786`.  
**Audit tool:** `autokernel.polynomial_crossed_audit`, which checks raw artifact hashes, the runner identity, all 81 predeclared case IDs and 2,853 original mismatch rows without running any GPU code.

## Executive summary

1. The operator-reported local RTX 5080 **trusted arithmetic** probe completed **81/81 crossed cases** with **0 infrastructure failures**. The evidence manifest declares PyTorch `2.7.1+cu128`, CUDA 12.8, NVIDIA GeForce RTX 5080 (compute capability 12.0).
2. The eager, same-dtype staged expression `x*x + 2*x + 1` differed beyond the original 2026-11-13 exploratory fuzzer tolerance from a **trusted one-final-cast float32 arithmetic proxy** in **9/81 cases**, affecting **2,853 elements**. All 2,853 fall under **`finite_nonfinite_disagreement`**.
3. **All 2,853** discrepancies are in the float16 `overflow_boundary` pattern, **equally across strides 1, 2 and 3**. The only offending input values are `-256.0`, `-256.25` and `-256.5`, repeated across sizes/strides. These are **three unique values**, not 2,853 independent scientific replicates.
4. There are **45/81 cases with different output SHA-256 values** (bitwise disagreement). Only nine exceed tolerance. Both FP16 standard-normal and ×50 patterns, and BF16 standard-normal and ×50 patterns, have bit-level differences **within** the original declared tolerances. No FP32 case has a differing output hash.
5. **The historical candidate itself was never executed**, and no original candidate correctness error has been proved or disproved. This tests a *possible arithmetic mechanism*, not the actual historical Triton implementation, the effect of stride on that implementation, or candidate performance.
6. The historical 9,556 BF16 stride-3 ×50 failures were **not reproduced** as above-tolerance differences between these two trusted arithmetic forms. This reduces support for the *specific* single-float32-rounding proxy as a sufficient explanation for that BF16 stratum, but it does not refute other rounding mechanisms, compiler choices or bugs.

## Crossed results from complete recorded events

All 27 dtype × stride × pattern cells contained exactly three predeclared sizes (257, 1023, 4097). There was no post-outcome case filtering.

| Dtype | Total cases | Cases with different output bits | Cases beyond original tolerance | Out-of-tolerance elements |
|---|---:|---:|---:|---:|
| FP32 | 27 | 0 | 0 | 0 |
| FP16 | 27 | 27 | 9 | 2,853 |
| BF16 | 27 | 18 | 0 | 0 |
| **Total** | **81** | **45** | **9** | **2,853** |

Only these three crossed cells had above-tolerance differences:

| Dtype | Stride | Pattern | Sizes (number of differing elements) | Total |
|---|---:|---|---|---:|
| FP16 | 1 | overflow boundary | 257 (46), 1023 (182), 4097 (723) | **951** |
| FP16 | 2 | overflow boundary | 257 (46), 1023 (182), 4097 (723) | **951** |
| FP16 | 3 | overflow boundary | 257 (46), 1023 (182), 4097 (723) | **951** |

All other **24 cells** have **zero above-tolerance mismatches** at the prescribed inputs and tolerances. This does **not** mean all of their raw outputs have exactly matching bits.

The 27 BF16 cases contain 18 cases whose output hashes differ from the float32-once-rounding proxy (all nine standard-normal and all nine ×50). None of these differences exceeds the historical BF16 threshold `atol=0.05, rtol=0.01`. BF16 overflow-boundary cases produce identical output hashes across the two trusted arithmetic forms. Float32 outputs match bitwise in this particular execution.

## Concrete mechanism: finite mathematical result vs intermediate FP16 overflow

The original PyTorch expression uses separate target-dtype tensor intermediates, whereas the proxy evaluates in float32 and casts at the end. FP16 has maximum finite positive value **65,504**.

| Original input x | Rounded FP16 `x*x` | Eager staged output | Float32-then-FP16 proxy |
|---|---|---|---|
| `-256.0` | `+Inf` | `+Inf` | `65024` |
| `-256.25` | `+Inf` | `+Inf` | `65152` |
| `-256.5` | `+Inf` | `+Inf` | `65280` |

For example, with `x=-256`, the first intermediate computes `x*x=65536`, which exceeds FP16 maximum 65,504 and becomes infinity. Subsequent addition of finite terms cannot recover it. In mathematical real arithmetic `x²+2x+1=(x+1)²=65025`, a finite result; casting the float32-evaluated value to FP16 gives 65,024.

**Interpretation:** intermediate overflow is sufficient to produce these trusted-arithmetic discrepancies. That causal mechanism is supported directly by the recorded intermediate FP16 outputs. It is *not evidence* that the historical unexecuted Triton candidate used the same arithmetic schedule or that its earlier 37 FP16 stride-2 ×50 failures came from this exact issue.

Each stride shares the same **fixed overflow-boundary input values** at the visible logical tensor positions; identical mismatch counts across all three strides are expected under these operations. In the *random* and *large50* cells the seed depends on stride and different storage positions are selected, so although the design crosses factors, the actual sampled values differ across stride conditions. The absence of above-tolerance errors there cannot establish stride-invariance for arbitrary fixed inputs or for the historical kernel.

## Comparison to the historical Dr. Kernel fuzzer

The [historical report](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/docs/research/2026-11-13-polynomial-validation-and-benchmark.md) gave **9,593 exploratory candidate fuzzer failures** in 190,896 cases, of which 9,556 were BF16/stride-3/×50 and 37 FP16/stride-2/×50. The original fuzzer's dtype/stride/pattern choices were not an independently crossed design. Neither the original failed input values nor their candidate output values were published with that summary. The current 81-case probe compares two **trusted** arithmetic schedules and **does not execute or emulate the actual candidate**. Accordingly, juxtaposing those failure counts does not validate historical error rates or establish a candidate mechanism.

## Provenance and numerical evidence

| Artifact/identity | SHA-256 |
|---|---|
| Frozen spec | `dcdfeee45427032f0b12955d2868f605c56ada7b7009bfb3229aedb2f65b786a` |
| Trusted probe runner | `9bb4e92f9ae20ec6bd7cc910caabe94474443026a4a601be0936d8177f7354f5` |
| Manifest | `03722b4445178a592beba3f83b347a2355c9c4eacaf29b4b553080c98a0f1ba6` |
| All 81 events | `ede192654362ff31b3483efd2650316f4b68bc0eecbd3920b14455e048ad0a77` |
| All 2,853 raw mismatches | `b1bbbfde8d8e54e9cbcfc8285268f5076475c32fed3ef3b3e6bfdf6cc2f19a9f` |
| Historical generated candidate, **not executed** | `11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da` |

`autokernel.polynomial_crossed_audit` verifies byte hashes, exact frozen case definitions, metadata, no-candidate-execution flags, all event labels, every mismatch's case ID and index, per-case element/category counts and summary totals. This is an **independent consistency review of user-produced evidence**, not a second GPU measurement. The recorded v1 files remain immutable; no candidate was imported, approved, executed, repaired or timed. All RL/SFT/optimization-positive eligibility flags remain false.

Read-only audit:

```bash
cd ~/projects/pynova-gpu-pilot-7665
git fetch origin feat/pynova-poly-dtype-stride-probe
git switch --detach FETCH_HEAD
python -m pytest -q tests/test_polynomial_crossed_audit.py
python -m autokernel.polynomial_crossed_audit \
  --evidence docs/research/polynomial-crossed-v1/rtx5080-v1 \
  --spec docs/research/polynomial-crossed-v1/spec.json
```

## Decision and next single experiment

The trusted arithmetic mechanism study is **complete** at its declared 81-case scope. Further repeats of the same unmodified proxy would not establish the root cause of the earlier candidate failures.

**Next bounded experiment:** Recover the *historical raw fuzzer failure records* and identify one or several exact original failing case IDs/seeds (especially BF16/stride3/×50 and FP16/stride2/×50). Reconstruct and freeze those exact input values *from the historical input builder*; preserve original recorded errors. Then, only after verifying the previously reviewed polynomial candidate SHA, current runner/contract/harness/image identity, and obtaining any necessary new approval, compare that actual original candidate against PyTorch eager in a bounded, isolated container on predeclared matched inputs. Capture raw input/output bits and stage-level intermediate analysis. Keep the original test cohort and the recovered diagnostic stratum distinct. Do not invent a new candidate correctness estimate or training reward.

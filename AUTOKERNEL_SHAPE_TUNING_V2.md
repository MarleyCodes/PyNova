# Reduction shape-aware tuning pilot (v2)

This pilot keeps every existing v1 evaluation task, score, and historical run
unchanged. It adds **opt-in versioned paired benchmarks**, an offline report-only
policy fit, and an **unseen-shape audit**.

## Study design

The training profile `reduction-train-v2` contains 12 float32 2D shapes,
including just-below/above power-of-two boundaries (255/257, 511/513,
1023/1025, 2047/2049 and 4095/4097 columns) and several row counts.

The separate `reduction-validation-v2` profile contains nine different shapes.
Keep these performance results unseen until after writing the frozen policy
file. These are shape holdouts **within one reduction task on one GPU**, not a
held-out kernel family or a new model generalization benchmark.

The legacy four-shape `default` profile and `EVALUATION_VERSION=1` are
unchanged. The new paired profiles carry a separate
`benchmark_profile_version=2`. Their exact ordered shape lists are validated
by the host. GPU correctness is checked before every benchmark; only the
configured finite suite is covered.

## 1. Run paired training profiles

Use the existing *approved* 4-warp reference and approved 2-warp and 1-warp
siblings. Close other GPU-intensive applications and ensure your workstation
has thermal headroom.

### 4 versus 2 warps, training shapes

```bash
python -m autokernel.paired_runner \
  autokernel_runs/run-6fmzpl30 autokernel_runs/run-4mzz_k3w \
  --parent-sha256 7ce5469535a325f376ddbf2360bb7fd1a8c6053eae6c33df103ae21aa0d9540e \
  --child-sha256 5101762ec55d018a7bc6400603720d110da6b3b4d8828993475b4bd05dfa6ea2 \
  --compare-siblings --benchmark-profile reduction-train-v2 \
  --acknowledge-gpu-container-risk --timeout 900
```

### 4 versus 1 warp, training shapes

```bash
python -m autokernel.paired_runner \
  autokernel_runs/run-6fmzpl30 autokernel_runs/run-7pisf4z0 \
  --parent-sha256 7ce5469535a325f376ddbf2360bb7fd1a8c6053eae6c33df103ae21aa0d9540e \
  --child-sha256 145cea707a01e88db6937d4fdd5ebeeb69762115518c6c690702fa1bbd4c4789 \
  --compare-siblings --benchmark-profile reduction-train-v2 \
  --acknowledge-gpu-container-risk --timeout 900
```

Repeat each command in another independent session (preferably after an idle
period or reboot) to obtain at least two distinct paired records per candidate.
The tool does not schedule, authorize, or execute these runs on its own.
GPU-enabled Docker is **not a security VM**. An execution error or correctness
failure is a valid experimental outcome, not a reason to waive safety checks.

## 2. Freeze a provisional policy before testing holdouts

```bash
python -m autokernel.shape_policy fit \
  --reference-run autokernel_runs/run-6fmzpl30 \
  --candidate-runs autokernel_runs/run-4mzz_k3w autokernel_runs/run-7pisf4z0 \
  --min-repeats 2 \
  --output tuning_reports/reduction_policy_fit_v2.json
```

This only reads exact-hash-approved paired records for the **training profile**.
Unknown, mismatched, incomplete or noisy records cannot establish a preferred
candidate. It groups shapes by `next_power_of_two(n_cols)`, and requires:

- At least two different training shapes per selected width bucket
- At least two full paired sessions for the candidate, same GPU and image
- All within-session noise gates passing
- At least 3% bucket geometric-mean speedup
- At least 1% median improvement per shape and no per-session regression

Otherwise, the policy falls back to 4 warps. The JSON includes candidate
hashes, training evidence, and the selected width buckets, but **no runnable
dispatcher or automatic training rewards**.

**Important:** distinct session timestamps are a weak proxy for independent
replication. Bootstrap intervals remain descriptive under GPU clock and thermal
correlation. The resulting policy is necessarily provisional.

## 3. Only after freezing: collect held-out data

Run the two earlier explicit `paired_runner` commands again, replacing
`--benchmark-profile reduction-train-v2` with
`--benchmark-profile reduction-validation-v2`.

Repeat them in a second independent session, even if only one width bucket
changed. Keep the original policy JSON unchanged.

```bash
python -m autokernel.shape_policy validate \
  --policy tuning_reports/reduction_policy_fit_v2.json \
  --reference-run autokernel_runs/run-6fmzpl30 \
  --candidate-runs autokernel_runs/run-4mzz_k3w autokernel_runs/run-7pisf4z0 \
  --output tuning_reports/reduction_policy_holdout_v2.json
```

The audit applies the frozen width buckets to the nine new shapes and calculates
the provisional geometric-mean speedup versus the fixed 4-warp reference.
Missing repeats or noisy measurements yield an insufficient-validation outcome;
the report **never deploys a policy or promotes results to verified rewards**.

This is not reinforcement learning or proof of generalization. Next steps
would be more input distributions, multiple GPU sessions, profiling,
comparison with Triton autotune, testing on another device and carefully
curated training labels.

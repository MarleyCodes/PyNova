# AutoKernel v0.30 — paired-ratio diagnostics

## Why

The first v0.29 identical-source paired control unexpectedly showed:

| Input size | Min/max per-round apparent speedup | v0.29 absolute-latency gate |
| --- | --- | --- |
| 100K | 0.981–1.703x | noisy |
| 1M | 0.714–1.503x | noisy |
| 4M | 0.920–1.188x | noisy |
| 16M | 0.871–1.020x | pass |

Despite the 16M gate "passing," the same kernel appeared 12.9% faster
in one direction in round 8. The original absolute-latency range check
does not adequately describe the variability of **within-round ratios**.
Pairing is not automatically sufficient to cancel intermittent bias.

## What this version does

Read-only diagnostic CLI that reuses the verified v0.29 manifest, task,
approved source-hash evidence, paired-session records and existing
ABBA/BAAB round validation. It reports, per benchmark shape:

- per-round parent/child speedup ratios (9 values);
- ratio minimum/maximum and max/min spread;
- relative range of both absolute latency series;
- number and identity of same-source control rounds exceeding a 5% deviation
  from unity;
- whether the old absolute noise gate passed despite relative discrepancies;
- for non-identical source comparisons, round ratio dispersion relative to
  the within-session median.

These 5% and 10% exploratory diagnostic thresholds were selected AFTER
looking at the first v0.29 control. They **must not be used as an ex-post
confirmatory benchmark acceptance criterion for the existing study**.

No candidate is loaded, approved, benchmarked, ranked, or rewarded by
this command. A clean diagnostic is not a proof of GPU correctness.

## Install and test

From the existing repository, after reviewing uncommitted local state:

~~~bash
cd ~/projects/autokernel
git status --short
git fetch origin
git switch --track origin/feat/paired-ratio-diagnostics-v30

.venv/bin/python -m pytest -q tests/test_v30_paired_diagnostics.py
.venv/bin/python -m pytest -q
~~~

If the branch is already tracked locally, switch to it and pull with
--ff-only; do not delete untracked experiments.

## Analyze the existing v0.29 control

~~~bash
.venv/bin/python -m autokernel.paired_diagnostics \
  --experiment training/template-tuning-abs-v29
~~~

This outputs JSON with each shape's detailed ratios and flags.
The report reads existing local results. It does not launch Docker
or change prior approval/benchmark records.

## Scientific interpretation

All four workloads have apparent identity-kernel speedups varying
materially within a single session. The 16M discrepancy demonstrates
that absolute-latency variation and within-pair ratio variation must
both be checked. The evidence does **not** establish the physical cause.
Possibilities to test prospectively include clock and power transitions,
other GPU activity, CUDA Graph measurement behavior, cache changes and
the timing protocol itself.

No GPU candidates from the v0.29 parameter grid should be promoted,
and no performance reward should be generated, based on the current
unstable control.

### Recommended prospective v0.31 work

1. Pre-register a fresh null-control acceptance protocol before observing
   new controls; keep that separate from the post-hoc diagnostic threshold.
2. Add per-round GPU-clock/power/temperature/utilization metadata where
   available. Record unavailable telemetry explicitly rather than invent it.
3. Review graph warm-up and replay design: the current worker calls
   triton.testing.do_bench_cudagraph separately **four times per round**,
   which may change warm-up state. Keep the original v0.29 implementation
   intact while evaluating a versioned prospective method.
4. Test repeated identical-source controls on an otherwise idle GPU and
   compare the null distribution of within-round log ratios.
5. Only then pre-register the next real parameter comparison and validate
   candidate correctness before any performance ranking.

Do not relax noise thresholds solely to obtain a benchmark winner.

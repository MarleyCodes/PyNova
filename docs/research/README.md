# PyNova research experiment registry

This folder archives **methods, verified/observed results, caveats, provenance, and next questions** for each meaningful PyNova research experiment. It is intended to survive long ChatGPT conversations and prevent shifting baselines or lost measurements.

| ID | Date | Topic | Result and scope | Evidence |
|---|---|---|---|---|
| 001 | 2026-11-12–13 | [Native Dr. Kernel polynomial: static review, audited correctness, small-fixture timing, and large CUDA Graph/fuzz series](2026-11-13-polynomial-validation-and-benchmark.md) | 12/12 trusted checks; 0.993× median vs `torch.compile` across repeated 12-profile distribution, with ~1.5–1.8× wins on some large contiguous cases and 9,593 exploratory low-precision failures | [Machine-readable summary](data/2026-11-13-polynomial-summary.json); locally reanalyzed from raw JSONL on 2026-11-13 (**0 discrepancies**); **raw files not yet archived in GitHub** |

## Evidence standard for future entries

Every entry should record (1) falsifiable question and exact workload, (2) immutable model/candidate/source/harness/contract/image identity, (3) hardware/software versions, (4) approvals and execution isolation, (5) full method including seeds, shapes, dtypes, inputs, warmup and timing scheme, (6) numerical correctness **and** runtime performance, (7) failure cases and abstentions, (8) raw paths **with SHA-256 digests** and access rules, (9) independently rerunnable analysis, (10) limitations and actionable next experiments.

**Do not** label a static code-quality score as execution correctness, an elapsed time as kernel latency, or repeated measurements of one workload as independent tasks. Distinguish operator-reported aggregates from raw-data-recalculated findings. Preserve failing runs and original data rather than overwriting them.

## Local raw dataset for experiment 001

The measurements presently live under `~/projects/autokernel-v40/experiments/pynova-night-poly-20261113T021408Z-2845/`; source/approval and trusted evidence under `~/projects/autokernel-v40/drkernel-runs/`. GitHub contains the analysis and experiment scripts, but **not the full overnight raw JSONL files**. For reproducibility, archive those files and their checksums separately after reviewing repository privacy, generated-code provenance and file sizes.

Recommended local verification:

```bash
cd ~/projects/autokernel-v40
ROOT=experiments/pynova-night-poly-20261113T021408Z-2845
wc -l "$ROOT"/measurements.jsonl "$ROOT"/fuzz.jsonl
sha256sum "$ROOT"/manifest.json "$ROOT"/measurements.jsonl "$ROOT"/fuzz.jsonl
python -m autokernel.native_runner audit drkernel-runs/poly-clean-benchmark-20261113-v1
```

The report contains a complete per-profile table and an explicit warning that the raw JSONL was not uploaded or independently recomputed when it was written.

# PY//NOVA — isolated per-profile RTX 5080 polynomial benchmark v2

**Frozen before GPU execution.** Benchmark v1 is preserved and is not
overwritten. The v1 operator-reported summary showed 18/18 repair
correctness passes but only 8/18 eligible `torch.compile` comparisons.
The ten later profiles encountered `compile_or_runtime_failed`, while the
worker emitted repeated Dynamo `recompile_limit (8)` warnings. Shared
specializations of `eager` across shapes/dtypes are a plausible root
cause. We do **not** treat v1's missing 10 comparisons as negative
performance evidence for PyTorch or as positive evidence for the repair.

Contract: `docs/research/polynomial-benchmark-v2/contract.json`. Same
18 profiles, seeds, dtype tolerances, 16 calls per CUDA Graph, 3 blocks of
5 samples/method/profile, and reference/repair source SHA as v1.

## Crucial changes

- Run **each** workload in a fresh Python interpreter (18 independent
  processes inside one bounded pinned GPU Docker container). This prevents
  Dynamo's in-process compilation history from consuming the later
  profiles' recompilation budget.
- Pass an instrumentation wrapper around the real PyTorch Inductor
  backend into `torch.compile(...,fullgraph=True,dynamic=False)`.
  The wrapper uses `torch._dynamo.backends.registry.lookup_backend(
  "inductor")`, not a proxy that executes PyTorch eager.
- Require `inductor_graph_compilations >= 1`, Inductor backend runtime
  invocation during standalone correctness, **and additional backend
  invocation during graph creation/warmup** before labeling compiled
  timing as eligible. This is execution-path evidence, not proof of PTX
  or SASS content.
- If compilation fails, no backend invocation is observed, graph capture
  fails, or an output fails tolerance, preserve the failure and mark the
  compiled comparison **ineligible**. Do not silently time eager fallback
  as `torch.compile`. Repaired Triton remains bitwise-gated against eager.
- Each case writes its own raw JSON result; the parent collects results
  into `execution/cases.jsonl` and a source-bound receipt. The host
  independently checks case order, allowed workload data, SHA strings,
  launch counts, exact sample medians/MAD and Inductor proof fields
  before writing `summary.json`.
- Same pinned image, no-network/read-only-root/no-root/cap-dropped Docker
  limits. GPU Docker is NOT a security VM. Worker subprocesses inherit
  all the container's isolation restrictions.
- Output is descriptive CUDA Graph latency only. No learned code,
  no historical incorrect candidate, no training labels, no aggregate
  champion score.

Reference source SHA:
`d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484`

Pinned Docker image:
`sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5`

## Preparation: CPU-only and inert

```bash
cd ~/projects/pynova-gpu-pilot-7665
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
git status --short
git fetch origin feat/pynova-repair-benchmark-v2-isolated
git switch --detach FETCH_HEAD
python -m pytest -q tests/test_polynomial_repair_benchmark_v2.py

RUN="docs/research/polynomial-benchmark-v2/rtx5080-v2"
python -m autokernel.polynomial_repair_benchmark_v2 prepare --output "$RUN"
cat "$RUN/plan.json"
sha256sum "$RUN/staged/"*

# Inspect the exact candidate, worker and trusted host controller.
less "$RUN/staged/candidate.py"
less "$RUN/staged/worker.py"
less autokernel/polynomial_repair_benchmark_v2.py
```

**Stop before approving.** The 87-case repair approval and v1 benchmark
approval do not transfer. The review flags below are statements that the
operator has actually inspected all those sources; do not set them
without that review.

## Fresh approval (NO GPU execution)

```bash
python -m autokernel.polynomial_repair_benchmark_v2 approve \
  --output "$RUN" \
  --source-sha256 d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484 \
  --reviewed-exact-source \
  --reviewed-trusted-harness
```

## Execute only when the RTX 5080 is otherwise idle

```bash
python -m autokernel.polynomial_repair_benchmark_v2 execute \
  --output "$RUN" \
  --acknowledge-gpu-container-risk \
  --timeout 2400

cat "$RUN/execution/summary.json"
```

If any execution phase fails, DO NOT remove or rename `execution/`. Inspect
`execution/failure.json`, `execution/worker.log`, each
`execution/profile-??.json` and `execution/cases.jsonl` if available.
Create a new versioned experiment for any correction.

## Commit immutable evidence after execution

```bash
git add -- "$RUN"
git diff --cached --stat
git commit -m "Record independent-profile Inductor-proven RTX 5080 benchmark v2"
git push origin HEAD:refs/heads/feat/pynova-repair-benchmark-v2-isolated
```

Only compare genuine Inductor-executed profiles to the repaired candidate.
If v2 succeeds but stride-3 latency is still poor, the next separate
experimental change should test a **stride-aware Triton kernel** that
avoids `x.contiguous()`, with another full correctness approval before
timing it.

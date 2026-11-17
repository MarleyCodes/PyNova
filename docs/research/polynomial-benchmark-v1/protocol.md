# PY//NOVA — RTX 5080 Polynomial Repair CUDA Graph Benchmark v1

Contract is `docs/research/polynomial-benchmark-v1/contract.json` and was
committed **before** the first performance result or benchmark worker.

## Why this experiment

The handwritten semantics-preserving Triton candidate SHA
`d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484`
passed the 87-case, full-output bitwise correctness study at commit
`f992085ac22d0b9300a9a4acd4c8ee19a010cba8`.
The historical generated candidate is **excluded** because it failed
documented BF16/FP16 correctness checks. We now evaluate the performance
cost of maintaining eager PyTorch semantics, not the fastest incorrect code.

## Locked benchmark design

- 18 profiles: each of FP32/FP16/BF16 crossed against six frozen workload
  shapes: 257, 100k, 1M, and 4,194,304 contiguous/random; plus 1M and
  4,194,304 stride-3/large50 cases.
- Deterministic CPU-generated seeds, cast before striding, then target
  dtype `×50` where specified.
- Implementations: eager PyTorch `x*x+2*x+1`; default inductor
  `torch.compile(..., backend='inductor', fullgraph=True, dynamic=False)`;
  exact source- and SHA-matched repaired Triton `ModelNew`.
- Before timing, repair must be **bitwise identical** to eager on that
  profile and have at least one actual candidate-defined Triton launch.
  A compiled result must pass the pre-frozen dtype-specific numerical
  tolerance to be compared or timed. If a method fails compile/correctness,
  record the failure; do **not** invent or impute a speedup.
- CUDA Graph timing: 16 calls per captured graph; warm each graph with
  3 untimed replays; then 3 ordering-balanced blocks × 5 CUDA-event samples
  per method per block = 15 raw timings/method/profile. Report median and
  median absolute deviation (MAD), including all raw samples.
- The method order rotates by block and case index. Timing excludes
  `torch.compile` compilation, warmups and CPU generation but includes
  captured GPU allocation/layout normalization as executed by each
  implementation. The eager reference naturally launches multiple kernels.
- `speedup_vs_compiled = median(compiled_us)/median(repair_us)`, emitted
  **only** for profiles where both implementations passed correctness and
  their timing samples are valid. No aggregate speedup, winner ranking,
  model-training labels or unverified model claims.
- Single RTX 5080 and pinned image:
  `sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5`,
  PyTorch `2.15.0+cu132`, Triton `3.9.0`, CUDA `13.2`.
  `nvidia-smi` snapshots are recorded only if available. They cannot
  prove that a GPU was otherwise idle. **Do not game on the same GPU.**
- Design is exploratory and post-selection; performance claims are
  descriptive for the specified hardware and workloads only.

## Isolation, provenance, and safety

Stages are intentionally separate:

1. **Prepare:** verify the exact SHA of previously validated repair,
   independently verify previous 87-case pass summary, and stage immutable
   source, benchmark worker and frozen specification with SHA-256s.
2. **Approve:** operator must actually review the new benchmark
   worker/controller and exact candidate source. This phase does NOT run
   Docker, compile models or benchmark.
3. **Execute:** requires separate risk acknowledgment; launches a single
   pinned-image, nonroot, no-network, capability-dropped, read-only-root
   GPU Docker container, 10GB RAM/4 CPU/PID limits, bounded time/log size.
   No image pulls. It is **not a security VM**.

All raw timing profiles, correctness outcomes, environment, per-case input
and output hashes, summary and approval identity remain versioned evidence.
The first attempt is immutable; on failure preserve
`execution/worker.log`, `cases.jsonl`, and `failure.json`, never retry in
place. To change source or harness, freeze a **new** benchmark version.

## WSL: fetch, CPU-test, and stage (no CUDA benchmark)

```bash
cd ~/projects/pynova-gpu-pilot-7665
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate

git status --short
git fetch origin feat/pynova-repair-benchmark-v1
git switch --detach FETCH_HEAD

python -m pytest -q tests/test_polynomial_repair_benchmark_v1.py

RUN="docs/research/polynomial-benchmark-v1/rtx5080-v1"
python -m autokernel.polynomial_repair_benchmark_v1 prepare --output "$RUN"

cat "$RUN/plan.json"
sha256sum "$RUN/staged/"*
less "$RUN/staged/candidate.py"
less "$RUN/staged/worker.py"
less autokernel/polynomial_repair_benchmark_v1.py
```

**Do not issue the next commands until the source and harness have actually
been reviewed. Approval from the earlier 87-case correctness study DOES NOT
authorize benchmarking.**

## Approve after exact source/harness review (does not execute)

```bash
python -m autokernel.polynomial_repair_benchmark_v1 approve \
    --output "$RUN" \
    --source-sha256 d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484 \
    --reviewed-exact-source \
    --reviewed-trusted-harness
```

## Execute only after separate approval, with idle GPU

```bash
python -m autokernel.polynomial_repair_benchmark_v1 execute \
    --output "$RUN" --acknowledge-gpu-container-risk --timeout 2400
cat "$RUN/execution/summary.json"
```

`execute` writes raw source-bound per-profile samples; it may identify
ineligible `torch.compile` outputs or a CUDA Graph capture failure and
report a missing comparison instead of attributing performance to an
incorrect or unmeasured method.

## Preserve the result

```bash
git add -- "$RUN"
git diff --cached --stat
git commit -m "Record controlled RTX 5080 repaired-polynomial CUDA Graph benchmark"
git push origin HEAD:refs/heads/feat/pynova-repair-benchmark-v1
```

The readout is to be independently audited from the committed raw sample
records and the receipt hashes before accepting the first performance claim.

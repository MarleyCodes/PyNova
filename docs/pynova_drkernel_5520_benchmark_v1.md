# PY//NOVA: top-k Softplus RTX 5080 CUDA Graph benchmark v1

## Scientific provenance

The historical candidate `drkernel:5520:turn2` has source SHA-256
`0c5de75079350318500185eade438e16547cf38ee38a6afe88b25c434986c44c`.
The operator reported it passed all **36 of 36** trusted finite-input GPU
correctness cases with independent raw-log audit on their RTX 5080, using
`drkernel-5520-turn2-correctness-v1` on the earlier correctness-only contract.

That result establishes **bounded correctness only**. The historical H100
~10× speedup is **not** accepted as a local benchmark.

## New isolated size-conditioned benchmark

All scenarios: float32, finite, randomly generated, contiguous 2D inputs.
The benchmark intentionally varies input shape and `k`:

| Input shape | k | Input elements | Output elements |
|---|---:|---:|---:|
| 16 × 32 | 5 | 512 | 80 |
| 128 × 256 | 5 | 32,768 | 640 |
| 512 × 1,024 | 16 | 524,288 | 8,192 |
| 2,048 × 2,048 | 5 | 4,194,304 | 10,240 |

For each shape, we independently evaluate the candidate and trusted
`topk(dim=1, sorted=True).values → softplus` reference inside separate
restricted GPU container processes. The reference process never imports
candidate source. Every benchmark receipt contains **all float32 outputs**,
not only a subset or opaque hash, plus shape/dtype/`k`/input-immutability
metadata. The host rejects nonfinite results, wrong shapes and values,
and mismatched sorted top-k output. Comparison tolerance is
`atol=rtol=2e-5`, explicitly limited to this benchmark dtype.

For each separate reference/candidate process and shape, initialize on a
side stream, capture **32 calls** into a fixed-shape CUDA graph, replay
3 warmups, then measure **20** per-replay CUDA events, dividing
milliseconds by 32. Three rounds alternate execution order between
reference and candidate. Capture/warmup or compilation failures must
fail closed, not cause a silent fallback.

Measured ratios compare **amortized GPU work** against eager PyTorch and
`torch.compile`. They are not claims about end-to-end Python invocation
overhead, other input sizes, other dtypes, or different hardware.
The host preserves full sample arrays, per-round medians,
minimum per-round speedup, and source/harness/contract hashes.
`training_eligible` remains **false regardless of speedup**.

## Reviewer / operator runbook

Use a **new directory**; do not alter the existing successful
correctness-only run or carry over approval. Checkout the reviewed
`feat/pynova-5520-audited-benchmarks` branch in the isolated verification
worktree and run CPU-only tests before GPU execution.

```bash
cd ~/projects/pynova-gpu-pilot-7665
git fetch origin feat/pynova-5520-audited-benchmarks
git switch --detach FETCH_HEAD
python -m pytest -q tests/test_pynova_native_topk.py tests/test_pynova_topk_benchmarks.py tests/test_v47_native.py tests/test_pynova_verification_queue.py

OLD=~/projects/pynova-evaluations/drkernel-5520-turn2-correctness-v1
RUN=~/projects/pynova-evaluations/drkernel-5520-turn2-benchmark-v1
mkdir "$RUN"
cp "$OLD/candidate.py" "$RUN/candidate.py"
cp "$OLD/provenance.json" "$RUN/provenance.json"

sha256sum "$RUN/candidate.py"
python -m autokernel.native_runner inspect "$RUN" --task drkernel_5520_topk_softplus
```

Source must still match
`0c5de75079350318500185eade438e16547cf38ee38a6afe88b25c434986c44c`.
Re-inspect the complete source; the prior approval does **not** apply
to this new contract/harness. After explicit operator review:

```bash
python -m autokernel.native_runner approve "$RUN" \
  --task drkernel_5520_topk_softplus \
  --sha256 0c5de75079350318500185eade438e16547cf38ee38a6afe88b25c434986c44c \
  --reviewed-exact-source

# Only if the operator accepts the remaining third-party GPU-container risk.
python -m autokernel.native_runner evaluate "$RUN" \
  --benchmark --timeout 600 \
  --acknowledge-gpu-container-risk \
  > "$RUN/evaluation-console.log" 2>&1

python -m autokernel.native_runner audit "$RUN"
```

Do not automatically promote any result to SFT/RL positive optimization data.
Investigate GPU failures, compilation incompatibility, numerical instability
or performance variance first. Keep unmodified immutable receipts.

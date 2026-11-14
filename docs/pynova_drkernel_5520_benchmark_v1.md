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

python -m autokernel.native_large_audit "$RUN"
```

Do not automatically promote any result to SFT/RL positive optimization data.
Investigate GPU failures, compilation incompatibility, numerical instability
or performance variance first. Keep unmodified immutable receipts.

## 2026-11-14: verified large-result audit compatibility

The operator reported a completed RTX 5080 benchmark with `correctness_passed`, but the historical `native_runner.audit` halted before checking the raw logs because the indented `native_result.json` exceeded its original **4 MiB** read cap. That is an infrastructure audit failure, not a candidate numerical failure or an independently audited speedup.

The fixed benchmark **must not be rerun solely to fix this**. The exact approved evaluation-controller bytes are preserved, so the existing `harness_sha256` remains valid. Use the separate `autokernel.native_large_audit` module instead. It temporarily increases the read cap for **only** `native_result.json` to a bounded **32 MiB**, then invokes the original immutable raw-log, SHA, numerical and timing checks. It never alters a run, reapproves a candidate, or expands reads of source/approvals/logs. The old `native_runner.audit` command may still reject large reports by design.

```bash
RUN=~/projects/pynova-evaluations/drkernel-5520-turn2-benchmark-v1
stat -c '%s bytes: %n' "$RUN/native_result.json"
python -m autokernel.native_large_audit "$RUN" > "$RUN/audit-large-console.log"
```

If this audit completes successfully, only then extract and interpret `performance.by_size` from the **existing** `native_result.json`. For a result larger than 32 MiB, preserve it and investigate rather than silently increasing the cap further.

## Separate training-track research

The adjacent PyNova SFT research branch (PR #39) reported 8,071 safe, inert training prompts and **zero** verified optimization SFT targets; a paired 256-task Dr. Kernel-8B prompt A/B experiment improved *AST-only* ModelNew completion from 150/256 to 188/256 (14.84 percentage points). It did not test any GPU kernel. Those findings favor focused semantic validation of generated solutions, but do not change this benchmark's source approvals or justify any training promotion. Verification PRs #40–#43 exclusively own trusted GPU execution; PR #39 owns generation and SFT experiments.

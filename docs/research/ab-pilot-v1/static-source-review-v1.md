# PY//NOVA — frozen four-pair A/B independent static source review

**Date:** 2026-11-14 (local research day).  
**Evidence:** [immutable frozen export](evidence/manifest.json), git commit `fd0002f11b3fef380ee449f8d278bd49251d7b0f`.  
**Frozen contract:** [frozen-contracts-v1.json](frozen-contracts-v1.json) was **committed at `c2e304f649ade3c4d65cfde340d38baa26d98e82` before any A/B response body was retrieved**; [independent semantics](frozen-contracts-v1.md).  
**Evidence scope:** Static human source review **only**. No generated source has been imported, compiled, run or benchmarked; no GPU correctness or optimization-positive training records exist.  
**Original selection SHA-256:** `7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9`.

## Prespecified denominator

Original four selected paired tasks: 4/4 preserved, 8 original generated responses. Prompt A has 1 AST-delivery pass and 3 delivery failures; prompt B has 4 AST-delivery passes. All five AST-passing outputs remain **not GPU-tested**; none qualifies for optimized training. The static issues below are **not** proven numerical failures.

| Selected task | Prompt A original disposition | Prompt B original disposition | Independent semantic / source-review issue |
|---|---|---|---|
| `drkernel:5026` | `delivery_failure:missing_unique_ModelNew` | `structural_pass; review_excluded` | B returns `[0,0]` for any zero-length axis (wrong when one axis remains nonzero), and calls `triton.run` with a string rather than launching a `@triton.jit` function via `kernel[grid](...)`. Its string-defined kernel is not a valid Triton dispatch. |
| `drkernel:2605` | `delivery_failure:python_syntax_error` | `structural_pass; review_excluded` | B redeclares local `triu_transpose01_kernel = triton.jit(triu_transpose01_kernel)` in `forward`, referencing an uninitialized local variable (expected Python `UnboundLocalError`); its kernel hardcodes `n2=n`, removing the triangular mask, and its indexing does not map every output coordinate. Rejecting rectangular 3-D inputs is contrary to the frozen contract. |
| `drkernel:1202` | `delivery_failure:token_limit` (even though partial source parses) | `structural_pass; GPU review excluded` | B's reduction computes a single mean/variance across **all channels** per batch instead of one mean/variance **per sample and channel**. It ignores affine parameters, tracked running statistics and train/eval state updates in the CUDA path. It calls a decorated JIT function directly instead of indexing with a grid. **Potential unsafe memory addressing:** it passes output strides but stores through input strides, which need not equal `torch.empty_like` strides for all views. Do not execute until reviewed as a different, repaired descendant. |
| `drkernel:7202` | `structural_pass; review_excluded` | `structural_pass; GPU review excluded` | A uses direct `_linear_matmul_bias_kernel(..., grid=grid)` rather than `_linear_matmul_bias_kernel[grid](...)`—not the established Triton invocation interface. B's Triton weight addressing reverses the two weight strides: for weight `[N,K]` contiguous with strides `[K,1]`, its pointer calculation indexes as `k*K+n`, not `k+n*K`; with `K>N` this can read out of bounds. B also assumes 2-D inputs and unconditionally creates float32 outputs, violating declared higher-rank and half/bfloat16 cases. **Do not execute B on the GPU.** |

### Original response SHA-256 evidence

| Task | Arm | Raw response SHA-256 | Reported structural status |
|---|---|---|---|
| 5026 | A | `d2ffdeb080b451d63f2b4e21e95cb2666f650a8e0c44a429f633c9cba4d7b7de` | missing_unique_ModelNew |
| 5026 | B | `9ddae1712de7aa4637ad74b491c8c8372abea213a2fbbbae6f9815f85a9bbfcd` | structural_pass |
| 2605 | A | `6ee1d1ebcc9f78c110e2e23b2d5e5462e8fc2a0ac030477d3a72978c1520736e` | python_syntax_error |
| 2605 | B | `955f0d475ef2ad924e3854a58ab1d8b7a7b76b9049aeafc1b9f859a45b3670d0` | structural_pass |
| 1202 | A | `6ae7a31adbbe383648f0df7afbd47cdcbcf92ff2b1ada076f4cee1465af7374e` | token_limit |
| 1202 | B | `8e5a87619d3db122ff671e7c1c100666e8b77a1b6302613427b6b9c54c8a3c1b` | structural_pass |
| 7202 | A | `f1f38a6ae46a523a961846508160161ab84038a7f46392052f0a45442991bb1c` | structural_pass |
| 7202 | B | `7b50e0c089c3cc613fd31ffbeedba490a5ab6f90847582da8d2a974aac8dc104` | structural_pass |

These exclusions were made **after contract freeze** based on reviewed source, not after failed GPU tests. Distinguish observed source defects from runtime outcomes: no `numerical_failure`, `infrastructure_failure`, `correctness_passed`, or GPU timing claim may be assigned.

### What the four-task pilot now establishes

- Selection, reference and response SHA provenance from GitHub, with a repeatable immutable evidence bundle.
- Demonstrates that static ModelNew source structure alone is insufficient even for apparent execution feasibility: all five AST-passing outputs have independently identified source-level defects; **this does not establish that all five would necessarily fail all tests**, as they have not been executed.
- Shows reusable trusted-reference oracle/test case work and highlights that a generic evaluator must correctly support two-input kernels, noncontiguous 3-D triu, train/eval normalization state changes, and copied linear parameters.
- Does **not** establish prompt B's population-level GPU correctness superiority. The four tasks were selected by a seed across source-length quartiles, not powered for prompt effects.
- No source was repaired, no candidate was promoted, and no previously approved runner was weakened.

## Decision and bounded next experiment

**Do not approve the five original AST-passing outputs for GPU testing in their present form.** For `1202-B` and `7202-B` this also avoids knowingly risky pointer arithmetic. Preserve original response SHA, flags and exclusions in the feasibility denominator; separate any repairs as new source hashes/lineage.

The next best verification-side controlled experiment is a **CPU-only trusted-reference fixture preflight** on all 48 frozen cases, followed by manual calibration of contract state/tolerances (especially InstanceNorm train/eval and float remainder near discontinuities). This establishes that we can actually generate independent, valid oracle expectations without running hostile candidates. The initial fixture builder and trusted oracles are in `autokernel.ab_pilot_semantics`; run `tests/test_ab_pilot_semantics.py`, and version any documented contract amendments separately. For future executable outputs from the PyNova generator, jointly agree on a more representative matched cohort (rather than reselecting these four); do not cherry-pick structural-pass examples or collapse unsupported/unsafe items into numerical failures.

## External API basis

- Triton GPU kernels normally launch as `jit_function[grid](...)`: [Triton vector addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)
- PyTorch InstanceNorm3d uses per-instance/channel stats and train/eval running-stat semantics: [official documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.InstanceNorm3d.html)
- PyTorch `remainder` uses floor / divisor-sign semantics: [official documentation](https://docs.pytorch.org/docs/stable/generated/torch.remainder.html)

Do not interpret this report as a GPU execution receipt. Future source review changes must be append-only/versioned with independent rationale.

## RTX 5080 trusted-oracle-only preflight command

A reviewer may **separately** verify the 48 frozen fixture oracles on the
operator's CUDA machine **without executing or even loading any original
generated response**. This is not the A/B GPU comparison; it is the required
fixture/domain calibration gate. Candidate approval is not needed because
the module runs only handwritten trusted code.

```bash
cd ~/projects/pynova-gpu-pilot-7665
git fetch origin feat/pynova-ab-pilot-readonly-intake
git switch --detach FETCH_HEAD
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_ab_pilot_intake.py \
  tests/test_ab_pilot_semantics.py tests/test_ab_pilot_oracle_preflight.py

python -m autokernel.ab_pilot_oracle_preflight \
  --contracts docs/research/ab-pilot-v1/frozen-contracts-v1.json \
  --device cuda \
  --output docs/research/ab-pilot-v1/oracle-preflight-rtx5080-v1

git diff --stat
git status --short
git add -- docs/research/ab-pilot-v1/oracle-preflight-rtx5080-v1
git diff --cached --stat
git commit -m "Record trusted-only four-task RTX 5080 oracle fixture preflight"
git push origin HEAD:refs/heads/feat/pynova-ab-pilot-readonly-intake
```

The preflight records per-case input/output hashes, first 16 exact values,
shape/dtype/stride, before/after parameter and buffer state hashes, and any
reference-oracle errors, plus a pinned summary and PyTorch/GPU provenance.
**No performance timings**, benchmark, correctness-of-candidate or eligible
training labels are created.

If even one trusted fixture fails, keep the failure exactly as recorded; do
not silently remove it or reselect a different task. The frozen contract must
be explicitly amended in a new revision if the intended input domain is
unsupported, and a short justification retained. Upload the original output
directory via this private PR. No generated source is staged for execution.

The historical top-k performance headline remains **v2** (4.75×, 4.29×,
2.26×, 4.36× versus `torch.compile`) on four finite FP32 CUDA Graph
workloads. V1 remains a preserved, potentially contention-affected run.

# PY//NOVA — bounded crossed polynomial numeric probe

**Ownership:** independent GPU-verification workstream, stacked over draft PR #44.  
**Frozen protocol:** [spec.json](spec.json), committed before running or viewing outcomes.  
**Scope:** trusted PyTorch arithmetic only. No model generation, untrusted imports, candidate execution, benchmark, training eligibility or optimization claims.

## Why this particular design

The earlier [one-candidate historical report](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/docs/research/2026-11-13-polynomial-validation-and-benchmark.md) reported 9,593 exploratory correctness failures / 190,896 cases; 9,556 were BF16 stride-3 large inputs, 37 FP16 stride-2 large inputs. The reported fuzzer did **not** cross dtype and stride independently for a fixed magnitude pattern. Thus the joint strata cannot identify whether dtype, stride, magnitude or their interaction was responsible. The reported candidate was `11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da`; its original execution approvals/harness/image IDs are tied to earlier independent workflows and **not reused here**.

The bounded diagnostic crosses **3 dtypes (FP32/FP16/BF16) × 3 strides (1/2/3) × 3 input patterns (standard normal, old fuzzer's in-place ×50, controlled overflow boundary) × 3 sizes (257/1023/4097)** = **81 deterministic, predeclared cases**. No outcomes are used to alter case selection. Random samples are drawn on CPU from `torch.randn(n*stride)`, converted to the GPU target dtype, viewed `[::stride]`, and only then transformed by the pattern, mirroring the original fuzzer's order.

The *trusted eager staged reference* is exactly `x*x + 2*x + 1`: each intermediate PyTorch operation produces another target-dtype tensor. The *trusted hypothesis probe* first converts x to float32, computes the expression in float32, and casts only the final answer to the original dtype. Thus comparison can reveal that intermediate rounding/overflow **is sufficient in principle** to produce different values. It cannot establish that the historical generated Triton candidate actually follows this proxy or that its historical failures were caused by the same mechanism. That requires separately verified, exact-source candidate execution with current approval-bound artifacts.

Numerical comparison uses the **original exploratory fuzzer** tolerances: float32 (atol=1e-5, rtol=1e-5), float16 (0.02,0.002), bfloat16 (0.05,0.01). Nonfinite comparisons use `equal_nan=True`, with a separate category for finite/nonfinite differences. **No tolerance tuning after seeing outcomes.**

## Evidence and categories

`autokernel.polynomial_crossed_probe` writes an immutable output directory containing a byte-exact copy of the frozen spec, manifest with SHA256 of the actual runner and hardware/software metadata, `events.jsonl` containing all 81 profiles, `mismatches.jsonl` with **every mismatching index**, actual input values and raw dtype bits, staged rounded intermediates, actual eager output and one-round proxy output, and `summary.json` with source/spec/manifest/events/mismatch SHA256 digests and counts.

- `trusted_probe_compared`: both trusted arithmetic methods completed; `mismatch_count` may be zero or nonzero.
- `trusted_probe_infrastructure_failure`: case failed to execute/serialize, retained in the 81-case denominator; requires diagnosis before any comparison claim.
- `finite_tolerance_difference` or `nonfinite_...`: evidence of mismatch between **two explicitly defined trusted arithmetic forms**, not evidence against the historical candidate.
- `candidate_executed=false`, `candidate_numerically_failed=false`, `training_eligible=false`, `timing_method=null` always; no positive optimization labels.

This is one local hardware experiment, not an independent third-party reproduction or a model-performance trial.

## Run on WSL RTX 5080

```bash
cd ~/projects/pynova-gpu-pilot-7665
git status --short
git fetch origin feat/pynova-poly-dtype-stride-probe
git switch --detach FETCH_HEAD
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_polynomial_crossed_probe.py

python -m autokernel.polynomial_crossed_probe \
  --spec docs/research/polynomial-crossed-v1/spec.json \
  --device cuda \
  --output docs/research/polynomial-crossed-v1/rtx5080-v1

cat docs/research/polynomial-crossed-v1/rtx5080-v1/summary.json

git add -- docs/research/polynomial-crossed-v1/rtx5080-v1
git diff --cached --stat
git commit -m "Preserve 81-case RTX 5080 polynomial dtype-stride probe evidence"
git push origin HEAD:refs/heads/feat/pynova-poly-dtype-stride-probe
```

If any step fails, preserve the existing output and do not rerun to the same path; create a separately named version. This worktree is detached by design; the final push fast-forwards the verification branch. No candidate approvals have been created or transferred.

## Interpretation gate after evidence arrives

Compare mismatches by dtype **holding stride, pattern and size fixed**, then by stride holding dtype/pattern/size fixed. Distinguish errors caused by nonfinite intermediate overflow from finite low-precision differences and investigate *actual recorded x values and rounded intermediates*. If the one-round proxy reproduces some discrepancy patterns, that is a mechanistic hypothesis worth testing, **not confirmation of historical Triton candidate root cause**.

Before any candidate-vs-reference rerun, recover exact previously approved source/harness/contract/image identity from the historical local experiment, review candidate again and obtain fresh approval for any changed approval-bound artifact. Use separate bounded candidate/reference containers. Do not execute the source in this trusted-only probe.

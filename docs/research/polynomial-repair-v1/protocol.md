# PY//NOVA — semantics-preserving polynomial repair v1

**Protocol frozen before GPU results:** 2026-11-17.

## Motivation and historical evidence

The approved historical generated Triton candidate, exact SHA-256
`11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da`,
reproduced all six historical fuzz failures in a new isolated replay, with
**5,248 above-tolerance elements** (BF16: 5,245; FP16: 3), full raw
reference/candidate tensor evidence on private GitHub commit `3a79645`.
The separate trusted float32/rounding analysis subsequently reproduced all
**480,693 candidate BF16 outputs** bitwise using the model

```python
t = round_to_bf16(x*x + 2*x)
y = round_to_bf16(t + 1)
```

as distinct from eager PyTorch's multiple target-dtype intermediates.
Matching those output bytes does not itself attest the executed PTX/SASS
instruction sequence. FP16 overflows at `x=-256.75, -256.25, -256.5`
explain staged eager `+Inf` while the historical candidate emitted finite
values.

## Frozen study design and repair

The new, **handwritten** repair is a wholly separate source file:
`training/polynomial_repair_v1/candidate.py`. It does not alter the
historical candidate. Its arithmetic explicitly rounds to input dtype after
`x*x`, after `2*x`, after their sum, and after the final `+1`, then uses
`enable_fp_fusion=False` to prevent contraction. This is a hypothesis to
**validate**, not an established correct kernel.

The study contract is `docs/research/polynomial-repair-v1/contract.json`
(committed before the repair and results). It covers **87 cases**:

- 81 previously frozen factorial cases: FP32/FP16/BF16 × contiguous/stride
  2/stride 3 × random/large×50/overflow boundary × sizes 257/1023/4097.
- Six historically failed BF16/FP16 cases, with identical fixed seeds/shapes
  and **pinned input SHA-256s** from the 2026-11-17 original-image replay.

Reference and candidate use separate bounded Docker processes with the exact
pinned historical image:
`sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5`
(PyTorch 2.15.0+cu132, Triton 3.9.0, CUDA runtime 13.2).

The reference container **never mounts candidate source**. The candidate
container imports only the manually reviewed candidate SHA, requires
candidate-defined Triton JIT launches in all cases, and checks for input
mutation. Both save complete logical input/output bytes plus per-case hashes.
The trusted host comparator verifies binary equality of all inputs across
workers, receipt identities, full output hashes, bitwise differences,
nonfinite values, and *every above-tolerance element* under previously
frozen tolerances. Repair passes only if **all 87 cases have zero
above-tolerance elements and zero infrastructure failures**.

Bitwise differences are reported separately and are not automatically
correctness failures under the prespecified tolerances. A zero mismatch
result does not prove correctness on inputs outside the 87-case contract.

**No benchmarks or training eligibility** in this validation. A separate
benchmark protocol is allowed only after this evidence passes and is
independently audited. Tests are diagnostic and post-selected, not a random
holdout or model ranking.

## WSL — fetch, CPU tests, and stage (no candidate execution)

```bash
cd ~/projects/pynova-gpu-pilot-7665
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate

git status --short
git fetch origin feat/pynova-poly-staged-rounding-repair-v1
git switch --detach FETCH_HEAD

python -m pytest -q tests/test_polynomial_repair_v1.py

RUN="docs/research/polynomial-repair-v1/rtx5080-validation-v1"
python -m autokernel.polynomial_repair_v1 prepare --output "$RUN"

cat "$RUN/plan.json"
sha256sum "$RUN/staged/candidate.py" "$RUN/staged/repair-worker.py"
less "$RUN/staged/candidate.py"
less "$RUN/staged/repair-worker.py"
less autokernel/polynomial_repair_v1.py
```

**Stop here to review both source and worker/controller.** `prepare` is
read-only with respect to generated code execution and does not launch Docker.
Existing historical and replay evidence is never overwritten.

## Approval (requires distinct manual review, does not execute)

After verifying the source and trusted harness yourself, set `HASH` to the
actual **complete** SHA-256 shown in `plan.json` and approve:

```bash
HASH=$(python - "$RUN/plan.json" <<'PY'
import json,sys
with open(sys.argv[1]) as f:
    print(json.load(f)["staged_sha256"]["candidate.py"])
PY
)

python -m autokernel.polynomial_repair_v1 approve \
  --output "$RUN" \
  --source-sha256 "$HASH" \
  --reviewed-exact-source \
  --reviewed-trusted-harness
```

These flags assert actual manual review and must not be used reflexively.

## Execute **only after new approval**

```bash
python -m autokernel.polynomial_repair_v1 execute \
  --output "$RUN" \
  --acknowledge-gpu-container-risk \
  --timeout 300

cat "$RUN/execution/summary.json"
```

Execution is intentionally a separate invocation. GPU Docker restrictions:
nonroot user, no network, read-only filesystem, dropped capabilities,
no-new-privileges, pinned image with pull disabled, bounded 300-second
containers, fixed CPU/memory/PID limits and no benchmark. **GPU Docker
isolation is not a hostile-code VM**.

On any failure preserve the entire `execution/` directory and
`failure.json`; do not delete it or retry in place. An amended source,
reviewer approval or test contract requires a new versioned plan.

## Commit and review

```bash
git add -- "$RUN"
git diff --cached --stat
git commit -m "Record reviewed 87-case polynomial repair validation"
git push origin HEAD:refs/heads/feat/pynova-poly-staged-rounding-repair-v1
```

Interpret only after reviewing every case's `above_tolerance_elements`,
full input hashes, launch counts and runtime metadata. **Do not turn passing
this handpicked diagnostic suite into a generalized model-correctness or
reinforcement-learning promotion claim.**

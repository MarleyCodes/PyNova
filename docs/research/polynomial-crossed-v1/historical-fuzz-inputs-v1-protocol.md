# PY//NOVA — historical polynomial failure-input reconstruction

**Date:** 2026-11-16. **Workstream:** independent GPU verification, stacked on draft PR #46.  
**Input:** six operator-exported immutable failed records:
[historical-fuzz-selection-v1](historical-fuzz-selection-v1/selection.json).
The historical **190,896-line** source file was verified by the operator with
SHA-256 `0cbdc0d34cf1212b0515ad2d7eb72885e0298e40d00cf44f926f5fc83dbe7d3e`,
including 9,556 BF16/stride3/`large` and 37 FP16/stride2/`large` failures.
The complete original 190,896 lines are **not** present in this GitHub repository;
the original-file hash and first-three-per-group selection were verified locally
by the operator, not independently reproduced from GitHub.

## Exact source provenance

The frozen six records were pushed as raw JSONL, together with line number,
SHA-256 for each original raw line, original failure error and input metadata.

| Source line | Dtype | Stride | N | Seed | Reported maximal abs/rel error indices |
|---|---|---:|---:|---:|---|
| 9 | BF16 | 3 | 257 | 20261121 | 6 |
| 24 | BF16 | 3 | 480181 | 20261136 | 79 / 3932 |
| 32 | BF16 | 3 | 255 | 20271127 | 68 |
| 2465 | FP16 | 2 | 508743 | 21281843 | 105966 |
| 5927 | FP16 | 2 | 569840 | 22722857 | 154130 |
| 6739 | FP16 | 2 | 184412 | 23063091 | 1897 |

The source [training/native_overnight_bench.py](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/training/native_overnight_bench.py)
at the historical v46 branch has Git **blob SHA**
`7aad1e4dfd7c964d9ef9534690e93c25579a956e`.
Its original input construction is:

```python
generator = torch.Generator(device="cpu").manual_seed(seed)
values = torch.randn(n * stride, generator=generator)
x = values.to(device="cuda", dtype=getattr(torch, dtype))[::stride]
x.mul_(50)  # original `large` branch; executed AFTER dtype conversion
expected = x*x + 2*x + 1
```

Order of input casting, slicing and multiplying is deliberate.
The original failure reports were collected from a separately approved
candidate SHA-256
`11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da`.

## Current task: reconstruct and inspect *trusted* inputs only

New `autokernel.historical_poly_inputs` reads the frozen six-line JSONL as
inert text. Before doing any tensor work, it checks SHA-256 of the entire
six-line export, each source line, all six IDs/seeds/dtypes/strides/patterns,
original failure descriptions and frozen source metadata. It uses handwritten
trusted PyTorch only to reconstruct each input with its seed, then evaluates
staged eager `x*x+2*x+1` and the separately defined one-float32-cast proxy.
All six original reported greatest-absolute/relative error coordinates are
serialized with **actual reconstructed x**, the FP16/BF16 bit pattern, four
trusted arithmetic intermediates and both trusted results. The tool hashes the
entire reconstructed input and outputs; results preserve original failure
strings and source-line hashes.

**Important:** The historical container's PyTorch/CUDA build may differ from
the present `.venv-drkernel` environment. The source fuzzer never stored the
original full input bytes or per-element original candidate output.
Reconstruction of the same deterministic generator/seed **does not establish
byte-for-byte identity with the historical tensor** without additionally
proving matching RNG behavior and environment. These are new reproducible
reconstructions, not independently verified historical input identities.

Even if the same input is regenerated, the current tool does **not** import,
approve, launch or inspect an executable version of the historical candidate.
It cannot confirm which reported candidate error mechanism occurred, and it
may *not* turn a trusted-proxy discrepancy into a candidate correctness label.

All comparison, benchmark and training eligibility flags remain disabled.

## WSL commands

Use a clean worktree, preserving local uncommitted edits, then pull the
stacked branch. Execute the trusted generator on RTX 5080:

```bash
cd ~/projects/pynova-gpu-pilot-7665
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate

git status --short
git fetch origin feat/pynova-historical-poly-inputs-v1
git switch --detach FETCH_HEAD

python -m pytest -q tests/test_historical_poly_inputs.py

python -m autokernel.historical_poly_inputs \
  --selection docs/research/polynomial-crossed-v1/historical-fuzz-selection-v1 \
  --device cuda \
  --output docs/research/polynomial-crossed-v1/historical-input-reconstruction-rtx5080-v1

cat docs/research/polynomial-crossed-v1/historical-input-reconstruction-rtx5080-v1/summary.json
```

If `git status --short` shows local modifications, preserve them before
switching commits. If the output directory exists, the tool refuses to
overwrite it; do not delete/recreate or overwrite earlier raw experiments.

Then push unchanged output to the **private** verification branch:

```bash
git add -- docs/research/polynomial-crossed-v1/historical-input-reconstruction-rtx5080-v1
git diff --cached --stat
git commit -m "Record six trusted historical polynomial input reconstructions"
git push origin HEAD:refs/heads/feat/pynova-historical-poly-inputs-v1
```

After evidence arrives, compare **the exact reported historical indices**
against the new trusted values and inspect current/historical PyTorch
version differences. Any test of the historical **candidate** must be a
**separate**, freshly approved, bounded isolated execution on the exact
reviewed candidate/hash/harness/container image, and cannot happen as a
side-effect of this trusted-input generator.

# PY//NOVA v52 — trusted-source correctness-contract **draft**

This workstream is **separate from PR #44's original 4-pair A/B pilot**. It covers
four training-split sources selected in the v52 **SFT target-acquisition**
feasibility cohort, not model evaluation or hold-out tasks.

## Provenance

- Original 12-source inert handoff ZIP: SHA-256
  `3be9450d01f10633d38d5b8ddadb0af6e60b2cdc0439476edc829a537352a70e`.
- Original v52 selection SHA-256:
  `1751ab45790a1eed6669011cb403433082c2fc28ce10e145b7f1ad0d0ffb2835`.
- Original v52 source-packet manifest SHA-256:
  `e01075ce958740ae517df664e4d7e009a8a756832d773e72d7435d4da10f76d1`.
- Draft spec: `trusted-contracts-draft-v1.json`. SHA-256:
  `8921d89088b88b5a17c5d8488febbb1d53f6bae653df08d1bb4b0d5dc04e1ec8`.

The original reference Python source **is neither imported nor executed** by the
preflight. The ZIP is read and byte-hash-verified, and *only* fixed handwritten
PyTorch operations in `autokernel.v52_trusted_oracle_preflight` are executed.

## Four pinned source behaviors

1. `drkernel:6016`: sequential `torch.tanh` twice, preserving a dtype-rounded
   intermediate. Original constructor `()`.
2. `drkernel:8430`: subtract `0.5` in input dtype, then
   `torch.where(z > 0.0, z, torch.zeros_like(z))`. Constructor `(0.5,0.0)`.
3. `drkernel:7968`: `clamp_min(x,0.5)`, then strict `(z>0.5)&(z<0.8)`.
   **Output is bool**, not input dtype. Constructor `(128,0.5,0.8)`.
4. `drkernel:270`: `F.gelu(x, approximate='none')`, then `torch.relu`.
   Constructor `(128,)`.

**Important**: These four task references are train-only; no evaluation or
optimization benchmark task has been silently added.

## Draft fixture coverage

16 distinct cases per task = **64 total**. CPU-created seeded normal inputs and
fixed-value threshold/nonfinite/extreme patterns; FP32/FP16/BF16;
contiguous/last-dimension stride-two; scalar, empty, 1D/2D/3D shapes.
The generator uses a newly seeded CPU `torch.Generator`, then dtype/device
conversion for deterministic fixture specification. The GPU preflight records
actual input/output SHA-256, shape, stride, dtype, and nonfinite counts; it
checks no input mutation and repeated trusted execution on each case.

**Numerical tolerances in the draft JSON are provisional and have NOT been
validated against candidate outputs.** Review them *before* locking a future
candidate-evaluation contract. In particular, preserve reference FP16/BF16
rounding, verify NaN/Inf masks and exact boolean values; do not use an allclose
pass alone to infer identical semantics or guaranteed optimizations. CPU and
CUDA reference outputs can diverge in floating transcendental implementations;
record differences as *trusted-platform behavior*, not generated-candidate
failures.

## Operator commands (WSL, RTX 5080)

```bash
cd ~/projects/pynova-v52-contracts
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_v52_trusted_oracle_preflight.py

PACKET=~/projects/pynova-evaluations/v52-dataset-contract-handoff.zip
CONTRACT=docs/research/v52/trusted-contracts-draft-v1.json
mkdir -p ~/projects/pynova-evaluations/v52-preflight-evidence
OUT=~/projects/pynova-evaluations/v52-preflight-evidence/rtx5080-$(date -u +%Y%m%dT%H%M%S%NZ)
python -m autokernel.v52_trusted_oracle_preflight \
  --contracts "$CONTRACT" --packet "$PACKET" --device cuda --output-dir "$OUT"
sha256sum "$CONTRACT" "$OUT"/{manifest.json,events.jsonl,summary.json}
```

Output is a new directory. A summary with `trusted_oracle_passed=64`,
`trusted_oracle_failed=0`, and matching hashes is **necessary but not sufficient**
for final contract freeze. Require explicit review and a separate, immutable
versioned freeze decision, no retrospective edits, after the RTX 5080 preflight.

## Read-only RTX 5080 receipt reconciliation (not an independent numerical re-run)

After trusted-only preflight, the separately versioned `autokernel.v52_preflight_receipt_audit` reads the *stored* `manifest.json`, `events.jsonl`, and `summary.json` as inert bytes. It checks the SHA-256 chain, contract provenance, declared hardware/torch version, all 64 exact fixture identifiers, per-task counts, dtypes/layouts/shapes, source/candidate execution flags and draft status. This is a **consistency audit**, not another evaluation, an external reproduction, or a candidate approval:

```bash
cd ~/projects/pynova-v52-contracts
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_v52_preflight_receipt_audit.py
python -m autokernel.v52_preflight_receipt_audit \
  --contracts docs/research/v52/trusted-contracts-draft-v1.json \
  --evidence ~/projects/pynova-evaluations/v52-preflight-evidence/rtx5080-20261117T120532144824852Z \
  --expected-summary-sha256 a1294ed93fc8fac5d1c3827cd1b1311380df95bf6547619491f800799ecdcc80
```

**Operator report, pending independent receipt check:** 2026-11-17, local RTX5080 draft preflight reported `trusted_oracle_passed=64`, `trusted_oracle_failed=0`, contract SHA `8921d89088b88b5a17c5d8488febbb1d53f6bae653df08d1bb4b0d5dc04e1ec8`, events SHA `86001445c634bb5f3f297aabe844ce6306aae7c5ef1ce0a23e0ce1ab77fa0683`, manifest SHA `a9c1e9f5a77820c0ae57acc7a7023f10db6dd438d297a4ed4f882f15fac84aeb` and summary SHA `a1294ed93fc8fac5d1c3827cd1b1311380df95bf6547619491f800799ecdcc80`. Original event bytes have not been uploaded to GitHub, and these checks do **not** certify numerical operator equivalence to the unexecuted original `Model`, prove allclose tolerances sufficient, or establish kernel performance.

**Before freezing a candidate-verification contract:** explicitly inspect per-case numerical outputs and tolerance specifications, particularly FP16/BF16 repeated `tanh`, default-`gelu`, and exact threshold boundary behavior. The current trusted preflight re-executes the **same handwritten reference** twice; this detects nondeterminism, *not* reference-implementation errors. Contract freeze must be separately versioned and signed off after reviewing these limitations; no candidate evaluation is authorized merely by a passing preflight.

## v52 CUDA-specific source-fixture freeze gate

The 2026-11-17 numerical sensitivity review on RTX 5080 identified one
CPU-vs-CUDA exception only: case \`270-07\` contains float32 \`+inf\`; the
handwritten PyTorch GELU→ReLU oracle outputs \`NaN\` on CPU, and \`+inf\` on CUDA.
Both results were reproduced with PyTorch \`2.7.1+cu128\`. Finite numerical
CPU/CUDA comparisons remained within the draft's per-dtype tolerances. This
does **not** indicate an incorrect generated GPU kernel. The CUDA PyTorch
output is authoritative for the GPU-specific contract; CPU is advisory.

The sensitivity review also showed per-suite detection of the five handwritten
mutants, with respectively \`13/16\` (omit second tanh), \`10/16\` (omit subtraction),
\`8/16\` (inclusive threshold), \`10/16\` (omit GELU), \`4/16\` (approximate tanh GELU)
cases detecting differences. These are not general correctness coverage rates.

Original sensitivity report remains operator-local; it is pinned by SHA-256:
\`7edd6f317859e7a91b7d14b6314f3ed8169ded68632d4bcf5f6845eea4d93d6d\`.
The new fail-closed \`autokernel.v52_contract_freeze_gate\` audits the original
GPU preflight receipt, validates all 64 case identities and sensitivity results,
re-executes the *handwritten trusted* CUDA oracle for 64/64 stored input/output
SHA-256 matches, and explicitly rechecks GELU \`+inf\`. It writes a
**new versioned freeze attestation**, leaving the original draft and all 64
fixtures byte-identical.

After fast-forwarding the v52 worktree, run:

\`\`\`bash
cd ~/projects/pynova-v52-contracts
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_v52_trusted_oracle_preflight.py \
  tests/test_v52_preflight_receipt_audit.py tests/test_v52_contract_freeze_gate.py
python -m autokernel.v52_contract_freeze_gate \
  --contracts docs/research/v52/trusted-contracts-draft-v1.json \
  --packet ~/projects/pynova-evaluations/v52-dataset-contract-handoff.zip \
  --evidence ~/projects/pynova-evaluations/v52-preflight-evidence/rtx5080-20261117T120532144824852Z \
  --sensitivity ~/projects/pynova-evaluations/v52-preflight-evidence/numerical-sensitivity-20261117T141847217697Z.json \
  --output docs/research/v52/frozen-source-fixture-contract-v1.json
\`\`\`

**This attestation freezes *source fixtures and GPU comparison policy* only.**
The generated-candidate evaluation path remains a separate security boundary:
nothing in this work authorizes executing generated code, benchmarks, or SFT
positives. Before approving a future candidate, a strict isolated GPU verifier
must read the frozen attestation and independently check the exact submitted
candidate hash with explicit manual approval. The freeze does not replace
that verifier. Future corrections require a v2, never rewriting v1.

## Safety / evidence boundaries

- **No original untrusted Python code or generated candidate code executed**.
- **No model generation, SFT/RL, or performance benchmarking**.
- **No candidate has been manually approved**; this cannot authorize execution.
- **No SFT positive labels** have been created.
- Original PR #44 contracts and GPU verification tests are left unchanged.
- Do not modify these draft fixtures after viewing candidate responses; future
  corrections must be explicitly versioned and fully re-preflighted.

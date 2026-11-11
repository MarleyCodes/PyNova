# AutoKernel v0.40 — trustworthy correctness **evidence** (pilot)

## Research goal

Previous v0.38/v0.39 on-policy training penalizes AST-level structural
mistakes. A syntactically plausible Triton kernel can be mathematically
wrong, crash on CUDA launch or not launch a kernel at all. **No static
validator may award verified GPU correctness.**

This milestone introduces two **CPU-only**, read-only/provenance operations:

1. `training.v40_recover_references` restores the exact upstream
   `original_python_code` **as inert, untrusted Python text** from the
   immutable DR.Kernel Hugging Face revision in the v0.34/v0.39 manifest.
   It matches the upstream `uuid` or index *and* the saved SHA of the
   original task code's syntax-normalized AST. It processes **all retained
   DR.Kernel records**, not just sampled tasks. Matched reference text
   alone is NOT an executable correctness oracle; the code must first be
   manually reviewed, signatures normalized, and independent test cases
   and expected outputs verified.

2. `autokernel.verified_correctness` audits a single **manually reviewed**
   general-profile v0.37 candidate whose GPU test already ran in the
   authorized Docker worker. It checks the current exact SHA-256 approved
   source, approval status, task split, trusted fixed test-suite digest,
   candidate and container-image digests, host record and ORIGINAL worker
   stdout receipt. It refuses a missing, changed or ambiguous receipt.
   This module never imports or launches generated code.

   Diagnostic classifications:
   - `all_trusted_cases_passed`: reward diagnostic 1.0 **only** for all
     expected cases passed, with no performance conclusion.
   - `output_validation_failed`: diagnostic `0.8*passed/total`, only
     with complete per-case coverage and independent mismatches.
   - `candidate_execution_or_compile_error`: diagnostic 0.0; failed
     kernel may have triggered a Python, Triton compile, or runtime error.
   - `candidate_import_failure`: diagnostic 0.0.
   - `infrastructure_failure`/`worker_failed`: score unavailable (null),
     never penalize the model for the host or benchmark runner failing.

These are **diagnostic scores**, NOT approved RL rewards.
`training_eligible` and `safe_to_use_as_unattended_rl_reward` are always
false. A holder of filesystem write privileges can fabricate both local
worker log and host receipt; the SHA checks provide consistency, not
cryptographic attestation or a hardware-enforced trust boundary.

GPU-enabled Docker with `--network none` and dropped caps is still
**not** a strong security boundary against malicious GPU programs. No
model-generated source may execute without exact-source human inspection,
review approval, separate explicit one-shot GPU launch acknowledgement,
and trusted workload suite identity. Do not attempt unattended evaluation
of arbitrary downloaded DR.Kernel Python.

## WSL commands

First fetch the new research branch, based on v0.39:

```bash
cd ~/projects/autokernel-v39
git fetch origin
git worktree add ../autokernel-v40 origin/feat/v40-verified-correctness-evidence
cd ~/projects/autokernel-v40
source ~/projects/autokernel/.venv/bin/activate
python -m pytest -q tests/test_v40_verified_correctness.py tests/test_v40_reference_recovery.py
```

The historical v0.34 full downloaded dataset typically resides in the
`autokernel-data` sibling WSL worktree. Its immutable original revision
and SHA manifests are verified before recovery.

Reference recovery uses the separate v0.34 *dataset* Python environment,
which has the `datasets`, `huggingface_hub` and `pyarrow` packages:

```bash
cd ~/projects/autokernel-v40
mkdir -p training/v40-references
~/projects/autokernel-data/.venv-dataset/bin/python -m training.v40_recover_references \
  --corpus ~/projects/autokernel-data/training/datasets/v34---full-20261110T124834Z \
  --output training/v40-references/recovered-20261111
```

**Important:** the dataset venv path above is an example; the original
v0.34 script may have created `.venv-dataset` under the original
`autokernel-data` project directory or elsewhere. Verify its existence
before running (`ls ~/projects/autokernel-data/.venv-dataset/bin/python`).
Alternatively create a separate dataset venv and install supported
`datasets`, `pyarrow` and `huggingface_hub` packages; do not change
the pinned Qwen GPU training venv merely to run the CPU-only download.

```bash
# Inspect a previously MANUALLY REVIEWED, single-evaluation v0.37 run:
python -m autokernel.verified_correctness \
  /full/path/to/review_requests/run-XXXXXXX
```

The read-only receipt audit refuses unapproved runs. It does **not** run
a new GPU test or accept copied/reported self-assessed model accuracy.

## Limitations / honest claims

- No new GPU correctness tests run in this PR; CPU tests use mocked
  Docker worker output and synthetic upstream reference records.
- Original upstream PyTorch code is NOT automatically trusted or executed.
- Full-corpus suite manifests (shapes, strides, seeds, tolerance, signature,
  deterministic reference runtime, numerical edge cases) are *future work*
  after auditing representative references. Nothing in this PR opts an
  arbitrary DR.Kernel problem into GPU correctness testing.
- The user remains in control of separate per-source manual review
  and GPU launch approval; there is no automated GPU reward loop.
- Syntax/source hashes are necessary for provenance but insufficient for
  broader benchmark contamination or semantic data leakage detection.
- **Next:** pilot a small family (elementwise, reduction) with independently
  reviewed exact PyTorch semantics and hard-coded deterministic test cases,
  extend the existing restricted worker, calibrate deliberately good/bad
  hand-written examples on the RTX 5080, then consider how to establish
  verifiable external process evidence and safe scalable evaluation.

## Reproducibility

The source download is pinned to the original HF commit revision and
the curated exact task-group IDs. The result manifest stores all
`original_python_code` text hashes, SHA-256 of the output file,
coverage count and untrusted status. The evidence audit always
recomputes the *current* trusted workload suite and source hash from
the original approval, and refuses mismatched or multiple records.

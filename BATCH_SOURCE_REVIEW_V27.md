# v0.27: one ZIP instead of copy-pasting generated kernels

The first two of four manually inspected GPU-triage candidates had severe
correctness defects despite static passes. Requesting code from the user one
candidate at a time is unnecessary and does not scale.

This batch reporter **never imports, compiles, approves or executes** generated
Python. It verifies the existing triage manifest and exact SHA-256 source
snapshots, applies a few **advisory** AST checks and writes a compact ZIP with:

- review.md — summary table and the **complete** source for all candidates
- summary.json — structured warnings, hashes and provenance
- export_manifest.json — the original triage manifest
- sources/*.py — the exact unmodified original candidate bytes

Advisory flags include use of tensor data_ptr(), temporary allocation pointers,
returning x instead of a computed output, suspicious launch grid tuples,
potential missing noncontiguous-input support, and hand-written GELU formulas.
These flags do not establish mathematical correctness or safety. Their absence
is not permission to run code. They do not modify historical static reward.

## Command

First switch to the new branch, preserving any local modifications:

~~~bash
cd ~/projects/autokernel
git status --short
git fetch origin
git switch --track origin/feat/batch-source-audit-v27
.venv/bin/python -m pytest -q tests/test_v27_rl_review_batch.py
~~~

Then produce the complete batch archive:

~~~bash
.venv/bin/python -m training.rl_review_batch \
  --rollout training/rl-pilot-14b-all50-v23 \
  --manifest-dir training/gpu-triage-14b-v26 \
  --output training/gpu-triage-four-review.zip
~~~

**Upload training/gpu-triage-four-review.zip to the chat.** The complete
source code and manifest can then be inspected together in one pass, without
repeated copy-paste.

The ZIP itself is **not** a GPU evaluation, and does not eliminate the separate
manual review, per-source exact-hash approval and deliberate restricted-Docker
execution gates. No unreviewed generated code should be launched automatically.

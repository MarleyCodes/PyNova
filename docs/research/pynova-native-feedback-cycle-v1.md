# PY//NOVA native feedback cycle — first audited integration (2026-11-15)

## Scope and evidence boundary

This change **does not** execute a new kernel, launch Docker, approve code, benchmark, or export SFT/RL examples. It creates the next **inert** Dr. Kernel generation context only after the existing native evaluator independently audits a previous run. Existing evaluator, source approvals, and 48-case reference preflight evidence are not modified.

The supported first-cycle tasks are `polynomial` and `stateful_affine`. Do **not** use the four frozen A/B tasks (`drkernel:5026`, `2605`, `1202`, `7202`) as if they were eligible: they have not been approved/executed and do not have native model-generation prompt adapters.

## What changed

- `autokernel.native_repair.prepare_repair()` calls `native_runner.audit(..., require_success=False)` and `verify()`, verifies exact source and result bytes, and ensures the operator-selected task matches the recorded approval.
- Only verified `correctness_failed`, `candidate_execution_failed`, or `correctness_passed` receipts qualify. Infrastructure errors, fabricated JSON, missing logs, changed approval/harness/contract, source edits, missing approval, and unsupported task contracts **fail closed**.
- `drkernel generate --parent-run <run>` now builds its bounded, provenance-linked previous-source and feedback messages from that auditor. The previous unrestricted `--parent`/`--feedback` route is accepted only when both paths are exactly the same run's `candidate.py` and `native_result.json`, then undergoes the same audit.
- Feedback is intentionally coarse and omits hidden output arrays. Generation always records a new inert candidate. **Every** generated candidate still needs new exact-source review, operator acknowledgement, and isolated evaluation. A previous approval never transfers to a repair.

This is **one repair step**, not an autonomous GPU retry loop. Once the first repaired candidate has been independently reviewed and evaluated, another invocation may use that new audited run. Performance claims require separate measurements; a correctness pass alone is not acceleration.

## Verification in WSL (no GPU code execution)

```bash
cd ~/projects/pynova-gpu-pilot-7665
git status --short
git fetch origin feat/pynova-native-audited-repair-v1
git switch --detach FETCH_HEAD
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_native_repair.py tests/test_v47_native.py
```

Use a **real prior approved and GPU-evaluated native run** for the same supported task, not the A/B preflight directory:

```bash
python -m autokernel.native_repair /path/to/reviewed-run --task polynomial
```

This command verifies provenance and prints a bounded preview of the next command. It does not generate or run code. After successful audit:

```bash
python -m autokernel.drkernel generate \
  --task polynomial \
  --parent-run /path/to/reviewed-run \
  --max-new-tokens 4096 \
  --output drkernel-runs/polynomial-repair-001
```

Choose a **fresh** output directory and do not auto-run its `candidate.py`. A previous trusted-reference run alone cannot be used as a candidate parent. If no audited polynomial candidate exists, the next action is to generate an initial candidate and follow the existing exact-source approval and isolated native evaluation runbook—not to bypass its gate.

## Bounded experimental next gate

1. Confirm new CPU tests and native evaluator regression tests pass.
2. Start from an audited, approved, correctness-failed native candidate; capture one repair step. Compare source/feedback SHA-256 lineage and any structural progress. No automatic GPU launch.
3. Independently review/approve any repaired source before isolated evaluation. Log genuine compiler/runtime/numerical failures separately from environment failures.
4. Once reliable, compare a preregistered fixed-budget serial-repair policy against independent sampling on multiple held-out development tasks. Count successful verified candidates and compute spent, not static source appearance.
5. Only then use verified repair trajectories and solutions to curate the next SFT dataset.

The four-pair A/B pilot remains unchanged, and these modifications do not establish that the generator lacks capability or that feedback improves it.

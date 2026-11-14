# PY//NOVA trusted-oracle preflight v1 incident — singleton strided fp16 receipt

**Date:** 2026-11-14  
**Track:** independent GPU verification; PR #44.  
**Evidence:** [v1 manifest](oracle-preflight-rtx5080-v1/manifest.json), [v1 summary](oracle-preflight-rtx5080-v1/summary.json), [48 unmodified v1 event records](oracle-preflight-rtx5080-v1/events.jsonl).  
**Operator's immutable evidence commit:** `6457fe0`; selection SHA-256 `7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9`.

## Recovered results (verified from the actual GitHub artifacts)

- 48 declared reference-only fixtures; **47 `trusted_oracle_passed`, 1 `trusted_oracle_preflight_failed`**.
- Device: NVIDIA GeForce RTX 5080, compute capability 12.0; PyTorch **2.7.1+cu128**. This is a different PyTorch/CUDA build than some earlier historical PyNova tests; do not assume exact cross-run compatibility.
- The only failure was **`drkernel:5026`, case `5026-05`**, dtype `float16`, x length 7, y length 1, stride-two 1-D layout, pattern `near_ties`, seed 520264.
- Original error string: `self.stride(-1) must be 1 to view Half as Byte (different element sizes), but got 2`.
- `manifest_sha256: 3141faf33e09cbb16f247aabf13ac416bf92cc2bdd9255bd1906c1a6a01018f9`; `events_sha256: 0dbf0dbbb6ced544833ffb6099ee459d4af04bebdd0a535b7cce8621ee57ef2f`.
- `candidate_executed: false`, `benchmark_executed: false`, `training_eligible: false`. The failure is **not** numerical evidence against a generated candidate, nor a failed trusted meshgrid calculation.

## Root cause, fix and approval scope

Root cause located in verification-only `autokernel.ab_pilot_oracle_preflight.tensor_digest`: `t.detach().contiguous().to("cpu").reshape(-1).view(torch.uint8)` attempts byte reinterpretation on a *length-one* float16 stride-two view. PyTorch can call this view contiguous despite its element stride being 2. A byte reinterpretation of a multi-byte dtype requires a unit stride on its last dimension.

The scoped repair in `autokernel/ab_pilot_oracle_preflight.py` packs the logical, flattened tensor values into newly allocated one-dimensional **CPU storage of the identical original dtype**, then interprets those bytes as `uint8`. The typed clone preserves all tensor values/bit representations without changing the frozen semantics, comparison rules, hidden seed or selection. Added adversarial CPU regressions for singleton float16/bfloat16/float32 stride-two views, non-singleton noncontiguous views, 0-D integer state, empty tensors and the exact 5026-05 fixture.

This is a **receipt writer/harness amendment**, not a reference contract change or candidate repair. It requires a **new preflight run directory** and its own result hashes. Keep v1 read-only, append v2 as an independent local execution event on the same GPU, and compare old/new results rather than overwriting v1. Because no generated candidate was ever approved under this oracle-preflight code, no candidate approval is inherited or modified.

## Planned follow-up

Re-run exactly the same 48 frozen inputs in a fresh `oracle-preflight-rtx5080-v2` directory, using `--device cuda`, and publish `manifest.json`, `events.jsonl`, `summary.json` to this private verification PR. Recheck that:

1. `contract_sha256` and `selection_sha256` are exactly unchanged between v1 and v2;
2. `5026-05` is now correctly serialized and classified, and each of the four task families is still represented;
3. all event records and reported SHA-256 values pass read-only consistency checks;
4. any other failures are retained and diagnosed separately, with actual original inputs/outputs preserved as available.

Only after that can the trusted fixture preflight be declared complete. The static-excluded A/B original responses remain unexecuted, and there are **no numerical or performance comparisons** to publish.

# PY//NOVA — trusted-oracle RTX5080 v1/v2 evidence reconciliation

**Date:** 2026-11-14; **Track:** independent GPU verification; **PR:** #44.
**This is a read-only GitHub artifact consistency audit of operator-produced local evidence, not a third-party GPU reproduction.**

## Immutable input identities

- Frozen selection SHA-256: `7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9`
- Frozen contract SHA-256 (same in both manifests): `301486bb71f0a4cb6737ab590de53f1fc1a3e559919ecb08210c41be79469578`
- PyTorch `2.7.1+cu128`, NVIDIA GeForce RTX 5080, CUDA compute capability 12.0.
- Both manifest files are byte-for-byte identical and hash to
  `3141faf33e09cbb16f247aabf13ac416bf92cc2bdd9255bd1906c1a6a01018f9`.
- V1 events SHA-256:
  `0dbf0dbbb6ced544833ffb6099ee459d4af04bebdd0a535b7cce8621ee57ef2f`
- V2 events SHA-256:
  `04e20a05c27e052d5d02d319c7691cf140e1413d6215c7038cabf44a85bdd0f9`

## Reconciliation of all 48 exact JSONL case records

| Task | v1 passed | v1 failed | v2 passed | v2 failed | Changed case records |
|---|---:|---:|---:|---:|---|
| `drkernel:5026` meshgrid maximum | 11 | 1 | 12 | 0 | `5026-05` |
| `drkernel:2605` triangular transpose | 12 | 0 | 12 | 0 | None |
| `drkernel:1202` InstanceNorm3d + Mish | 12 | 0 | 12 | 0 | None |
| `drkernel:7202` linear/remainder/ReLU/bias | 12 | 0 | 12 | 0 | None |
| **Total** | **47** | **1** | **48** | **0** | **1/48** |

All **47 previously successful records are exactly unchanged**, including the serialized input/output tensors, state hashes and metadata. The only changed record is `5026-05`: v1 failed in trusted receipt hashing (float16 singleton with element stride 2), whereas v2 records `trusted_oracle_passed`, output shape `[7,1]`, and output SHA-256:

`290b61fb23e235da8010543e44561fb6e7445a9a311bc1eaec969612f89c77de`.

The new `tensor_digest` uses explicitly packed 1D CPU storage of identical dtype before reinterpreting bytes. Frozen fixtures and numerical contract were not changed. This was a **trusted evidence writer correction**, not a candidate repair.

**Execution chronology limitation:** The WSL log subsequently shown by the operator indicates `oracle-preflight-rtx5080-v2` already existed when a second attempted run started. That second invocation failed its deliberate no-overwrite check; the 48/48 result was from the pre-existing, successfully completed run, which was then committed at `536756b`. We cannot infer its precise execution time from the evidence (manifest lacks time or harness SHA). Do not describe the failing second invocation as a successful new run.

## What is established, and limits

- All **48 frozen trusted-reference cases** produced serialized results successfully in saved local CUDA evidence, with identical declared contract, hardware and PyTorch build in both snapshots.
- The read-only auditor `python -m autokernel.ab_pilot_preflight_audit` checks original per-file SHA values from the summary, both manifests, case identity uniqueness, all 48 names in the frozen contract, all 47 unchanged event payloads, and the expected single v1 failure → v2 pass.
- Neither run executed untrusted generated code, checked candidate-vs-reference numerical outputs, benchmarked, or created SFT/RL/optimization labels.
- This is an operator-reported local execution with independently re-checked committed metadata and logs. It is **not** an independently replicated hardware experiment and cannot validate the original full PyTorch semantics outside the 48 chosen cases.
- The frozen four-pair A/B generator pilot remains 3 structural delivery failures and 5 manually excluded structurally valid implementations (source-level defects; no proven GPU numerical failures). These outcomes are part of a **four-task feasibility diagnosis**, not a population estimate for prompt B.

## Reproduce read-only audit

```bash
cd ~/projects/pynova-gpu-pilot-7665
git fetch origin feat/pynova-ab-pilot-readonly-intake
git switch --detach FETCH_HEAD
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_ab_pilot_preflight_audit.py
python -m autokernel.ab_pilot_preflight_audit \
  --root docs/research/ab-pilot-v1 \
  --contracts docs/research/ab-pilot-v1/frozen-contracts-v1.json
```

**Next bounded experiment:** Prepare the independent polynomial-fuzzer `dtype × stride` crossed regression with predeclared cases and actual mismatch input/output capture; any numerical differences attributable to operation-order rounding remain hypotheses until reproduced. Do not reuse the unsafe A/B responses as executable kernels. Before representative claims about DrKernel prompt B, share a new sampling manifest with the PyNova generator owner, separating a probability-sampled cohort from diagnostic A-only/B-only/neither oversampling.

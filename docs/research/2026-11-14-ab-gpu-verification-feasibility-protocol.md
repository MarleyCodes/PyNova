# PY//NOVA — frozen four-pair A/B GPU-verification feasibility protocol

**Owner:** GPU Verification workstream, stacked draft PR #44 (parent PR #43).  
**Generator/SFT/RL owner:** PyNova PR #39 and related branches.  
**Status:** *pre-execution intake only*. No candidate executions or new approvals in this branch.

## Scientific question, denominator, and existing evidence

The pinned `hkust-nlp/drkernel-8b` generation run used 256 matched A/B train-source tasks (512 generations), the same source in each pair, and an exploratory prompt variant B requiring numerical/layout fidelity. A/B structural passes were 150/256 and 188/256, respectively; exact McNemar p=0.000156, reported in PR #39. **No A/B GPU numerical correctness has been established.**

An existing four-pair feasibility selection was designed in an earlier verification-chat command using seed **2026111401**, selecting one pair from each source-prompt-length quartile by the Python `random.Random(seed).choice(sorted(indexes_in_bin))` rule. The verified source is the **actual local `selection.json`**, not any newly generated sample. This repository does **not** contain that WSL-local selection. If missing, stop and recover it from existing local material; **never silently reselect, replace, or cherry-pick tasks**.

The frozen feasibility denominator is 4 tasks / 8 responses, *including* structural non-passes, difficult/unsupported references, safety exclusions and infrastructure failures. Report each as its own category rather than silently dropping or reclassifying it as a numerical failure. Four matched pairs are for evaluator feasibility and failure diagnosis, **not population-level prompting inference**.

## Read-only intake and extraction

`python -m autokernel.ab_pilot_intake`:

1. Refuses missing or symlinked selected evidence and does not create a selection file.
2. Checks SHA256 for the **original** `manifest.json`, `results.jsonl`, `summary.json` and recovered-reference corpus against the reported immutable research identities.
3. Independently recomputes the seeded four-pair choice from all 256 matched generation records and rejects selected-ID or order changes.
4. Checks all 512 raw response SHA256 hashes, paired task/source identity, selected statuses and all 4 reference source hashes.
5. Uses **the same extraction decision** for both arms: raw Python if it parses; otherwise exactly one complete fenced Python block if it parses. Requires exactly one top-level `ModelNew.forward`. There is **no automatic repair** or code rewriting. Any reported non-`structural_pass` remains a delivery failure even if code could be partially extracted.
6. Writes an exclusive, inert JSON receipt with source/reference identities, selected denominator, failure/delivery categories and missing contract/approval fields. No `candidate.py` is created, imported, executed, staged for GPU or promoted to SFT/RL.

The SHA and source identity fields in this intake are **static evidence** only; `contract_sha256`, `harness_sha256`, `image_id`, supported domain and execution status remain null/pending until a complete manual specification and reviewed run exist.

## Contract-freeze gate before candidate execution

For **each of the four task IDs**, read the complete recovered `Model`, constructor and reference code as *untrusted text*; derive operator semantics from that reference and independently specified PyTorch behavior. Do **not** derive tolerances, shapes or allowed fallbacks from A or B. Confirm the same frozen contract applies to both arms, ideally with independent oracle (trusted handwritten reference) and reusable shared components for:

- input generator with deterministic seeds, distinct shape/layout/dtype and edge-value cases, plus fresh hidden seeds **chosen after responses were frozen**;
- constructor/parameter/buffer state initialization, mutation checks, device/dtype/shape/stride checks and output type;
- correctly specified numerical comparison (including rounding at intermediate casts; nonfinite and signed-zero handling where applicable); metadata and exact failing values;
- time-limited, isolated launch, immutable raw logs, independent output/timing receipts and an inspectable failure taxonomy.

Track each contract as an immutable **pre-comparison** specification: task ID, reference SHA256, source-interpretation summary, declared input domain, fixed visible/hidden test seeds, tolerances, dtype × stride cross-product, trusted implementation ID, contract SHA256, version, and a signature/date from the reviewer. Amendments need **new contract revision/hash and written reasons**, preserving earlier runs and classifications. Do not loosen a contract just because A or B fails.

Before running any original generated response: inspect its **exact source**, SHA and included imports; only approve the unchanged reviewed bytes under the current contract, evaluator harness and image ID. Store A and B as separately identified original candidates with separate approvals. Repaired descendants are new distinct candidates and never replace their frozen originals. Existing top-k approvals do **not** carry over to unrelated tasks.

## Feasibility reporting categories

Per selected pair, per arm, record exactly one delivery/evaluation disposition:

- `delivery_failure`: original structural status not `structural_pass`; never executed and **still in all-selected denominator**.
- `unsupported_contract`: independent semantics/oracle or test domain cannot be safely specified yet; distinct from numerical failure.
- `review_exclusion`: source security review disallows execution; retain exact reason, no model correctness claim.
- `infrastructure_failure`: Docker, CUDA, compiler, timeout, environment or audit failure before a complete comparison; distinguish from incorrect generated code where evidence supports it.
- `numerical_failure`: execution completed and independent reference shows output mismatch; capture actual input/output values and tolerances.
- `correctness_passed`: independent oracle, fixed contract and hidden fixtures agree, raw logs pass audit.
- `performance_valid`: only when correctness passes and benchmark measurement protocol and receipts independently verify; not a SFT-positive label by itself.

A compact summary must expose `n_selected=4`, `n_responses=8`, per-arm denominators of 4, all statuses, contract coverage, and paired results where both were actually testable. **Never treat unsupported/infra/review excluded as proven numerical negatives**. The *all-selected success proportion* counts unverified arms as not established successes, not as proven incorrect kernels.

## Expected evidence export from the verification workstream

For every selected original A and B, preserve:

- task/group/split, input/reference/source SHA256, original response SHA256, extracted-code SHA if applicable, model and prompt arm/revision;
- contract/harness/worker/image identifiers, frozen test-domain dimensions/dtypes/strides/values/seed, exact shape/type/mutation/numerical comparison policies;
- approval record and timestamp, raw result and worker log SHA256, completeness/audit status, exact failing inputs/actual and oracle outputs and failure category;
- per-size, per-round timing method (CUDA Graph/event, repetitions, capture count), hardware/model, available GPU load/clocks/temp telemetry, and baseline/candidate execution order;
- distinct `correctness_sft_eligible`, `repair_transition_eligible`, and `optimization_positive_eligible` flags, **all false absent explicit manual promotion**.

No untrusted kernel code should be imported into the trusted reference process. Candidate execution remains opt-in, reviewed and isolated by `native_runner`; no automatic allowance of model-provided `get_inputs()` or `get_init_inputs()`.

## After the four-pair feasibility pilot: one shared broader sampling protocol (proposal)

Coordinate with PyNova before implementing. First freeze a **representative probability sample of 48 distinct upstream task groups**, stratified by task taxonomy and source length with sampling probabilities and exact manifest recorded; sample regardless of A/B static outcomes. This is the estimation cohort and supports denominator-based paired success-rate comparisons. Because manual oracle work is expensive, stage as 12 then expand only if feasible, without changing the predeclared 48.

Separately freeze a **diagnostic oversample of 24 pairs**, eight each from A-only, B-only, and neither structural-pass strata (excluding all representative IDs and this four-pair pilot), to dissect failure modes. Report this diagnostic cohort **separately**; never pool its unweighted rates with the representative cohort. If a stratum is too small or ineligible, report exhaustion rather than replacing with easier cases. Explicitly address clustering by parent/task groups and potential train/test contamination; these training-split tasks provide process evidence, not held-out model generalization.

Predeclare primary outcome: exact audited GPU correctness **among all selected tasks per arm**, with structural failures and unsupported/unevaluated cases separately itemized. Report evaluable-only accuracy as a secondary descriptive sensitivity analysis. Matched discordant outcomes and per-task uncertainty are considered exploratory until coverage is sufficient. Use predeclared benchmark workloads for a distinct correctness-conditioned speed endpoint.

## Polynomial-fuzzer confound — separate bounded regression after feasibility

Prepare a crossed design (rather than changing one variable at a time) with **dtype `float32/float16/bfloat16` × layout `contiguous/stride-two/transpose`** across small, odd and larger shapes, including exact operation-order probes, signed zeros and finite boundary values. Interpret any precision differences only after saving *actual input values, intermediate/final oracle outputs, candidate outputs, tolerances and GPU/model metadata*. NaN/Inf cases require explicit policy. This is a planned regression for the polynomial task, **not** a reason to retroactively weaken the frozen four-pair contracts.

## Benchmark note — historical top-k

For `drkernel:5520:turn2`, the second local RTX 5080 run is the best current estimate under four finite FP32 workloads and amortized CUDA Graph timing: **4.75×, 4.29×, 2.26×, 4.36×** speedups versus `torch.compile`. Run v1 (4.97×, 4.43×, 3.90×, 8.02×) was potentially affected by MTG Arena contention; preserve both raw logs/audits. A second local run is **not independent third-party reproduction**. For new performance promotion, log available GPU load, clocks and temperature, and randomized or alternating order without allowing concurrent GPU processes to overlap.

### References

- [SFT recovered-reference audit, PR #39](https://github.com/MarleyCodes/PyNova/blob/feat/v47-sft-dataset-preparation/docs/research/2026-11-13-v47-sft-corpus-audit.md)
- [Dr. Kernel-8B paired generation A/B, PR #39](https://github.com/MarleyCodes/PyNova/blob/feat/v47-sft-dataset-preparation/docs/research/2026-11-14-drkernel-generation-ab-results.md)
- [RTX 5080 top-k verification v1/v2, PR #43](2026-11-14-drkernel-5520-rtx5080-benchmark.md)


## GitHub source-review handoff (operator command, 2026-11-14)

The WSL-local four-pair pilot has now been materialized and checked by the
`autokernel.ab_pilot_intake` validator. Its **pinned selection SHA-256** is:

`7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9`

Selected pairs: `drkernel:5026` (A delivery failure, B structural),
`drkernel:2605` (A syntax error, B structural),
`drkernel:1202` (A token limit, B structural),
`drkernel:7202` (both structural).
This is **3 original delivery failures and 5 manually reviewable outputs**, not
0/3 proven GPU failures or 5 correct kernels.

The new `autokernel.ab_pilot_export` module rechecks the pinned selection,
original corpus/experiment hashes, all response bytes and the previously
generated receipt **before** writing any files. It exports raw reference text
and raw, unmodified A/B response text as `.txt` (never executable `.py`),
plus exact byte-hash manifest, selection and receipt. It refuses overwrites,
records no GPU execution, and adds local `.gitattributes` to prevent Git
line-ending normalization. No other 508 generation responses or full
reference corpus are published.

**Prerequisite:** use only the **private** `MarleyCodes/PyNova` repository.
The operator must review the export's destination before pushing; these
original upstream/LLM texts are intentionally untrusted.

```bash
cd ~/projects/pynova-gpu-pilot-7665
git status --short
git fetch origin feat/pynova-ab-pilot-readonly-intake
git switch --detach FETCH_HEAD
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_ab_pilot_intake.py

python -m autokernel.ab_pilot_export \
  --selection ~/projects/pynova-evaluations/ab-prompt-pilot-v1/selection.json \
  --receipt ~/projects/pynova-evaluations/ab-prompt-pilot-v1/intake-receipt-v1.json \
  --experiment ~/projects/pynova-sft39/experiments/drkernel-generation-ab-20261113T235127Z \
  --references ~/projects/autokernel-v40/training/v40-references/recovered-20261111/references.jsonl \
  --output docs/research/ab-pilot-v1/evidence

git status --short
git add -- docs/research/ab-pilot-v1/evidence
git diff --cached --stat
git commit -m "Publish frozen four-pair A/B source review evidence (inert text)"
git push origin HEAD:refs/heads/feat/pynova-ab-pilot-readonly-intake
```

`git switch --detach` is intentional: verification operator keeps an
isolated worktree and pushes a **fast-forward commit to the same review PR**.
On any status/hash/git conflict stop; do not force push, delete or regenerate
the already-exported directory.

Once pushed, the GPU verification reviewer reads the 4 reference `.txt`
and all 8 `response-xxxx-A/B.txt` files **directly through the GitHub
connector**. Contract drafting must take each independent reference first,
preferably before looking at either answer. Contract changes are separately
versioned with justification. The selected A/B originals are never repaired
in-place, promoted based on source appearance, or run before fresh exact-code
manual approval and container checks.

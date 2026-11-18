# PY//NOVA reviewer scope policy v2 — calibration amendment

This is an **append-only methodological amendment**, not a rewrite of the original rubric or completed reviews. Applies to future GitHub review batches with `review_scope_policy_version=pynova_contract_aware_scoring_v2`.

## What the calibration of batch 001 actually established

- 12 blinded static reviews were joined to upstream outcomes.
- Coldstart: 2 upstream compiled/correct; 2 upstream reported incorrect; 2 infrastructure/queue; 2 unknown/unattributed.
- Makora: 4 measured-latency candidates; those records do **not** independently establish numerical correctness.
- One of two upstream-passing coldstart candidates was marked `exclude_from_positive_sft` by static review.
- This is a **discordance**, not a measured 50% reviewer error rate: only two upstream passes, different scopes, and no independent candidate execution.

## Keep two questions distinct

1. **Target-task implementation**: Does `ModelNew` match the provided `Model` on its declared input/init contract, including relevant inference/training state?
2. **Generalization / library-equivalence risk**: Does it behave for alternate shapes, dtypes, noncontiguous inputs, different parameter states, gradients, or state_dict compatibility beyond the explicitly tested contract?

Report both, but don't convert hypothetical or out-of-contract risks into proven failures. When the reference includes trainable parameters or stateful modules, document state and gradient risks explicitly. Decide whether they affect the **explicit task** or merely additional use cases.

## Five scoring axes — unchanged weights

- extraction 10% — exact, complete, importable candidate code. If extracted source is missing, score extraction only; other unsupported axes must be null.
- interface 20% — ModelNew signature and compatibility with provided constructor/forward inputs; record separately any state_dict/interface drift.
- semantic fidelity 45% — arithmetic, operation ordering, shape, indexing, dtype, numerical edge behavior, state and gradients **where relevant to the supplied task**. Identify explicit counterexamples; distinguish observed from plausible risks.
- backend feasibility 20% — static plausibility of Triton launch, code generation, masking, memory safety and device compatibility. A suspected compiler error is not an observed compile failure.
- optimization idea 5% — algorithmic potential only. No unmeasured speedup claims.

Preserve prior criteria-level scores 0–10 and supporting evidence. Unsupported subscore must be JSON `null`, never fabricated zero. Keep scores comparable by storing `review_scope_policy_version` and `reviewer_version`.

## Recommendation criteria

- `retain_as_candidate`: promising within the task contract; still requires independent execution evidence before training approval.
- `manual_review`: important uncertainty about task scope, numerical fidelity, compilation or states.
- `exclude_from_positive_sft`: **concrete critical defect under the declared task contract**, or no extracted code; do not infer a final failure solely from a general-purpose mismatch.
- `retain_for_repair_only`: a useful unsuccessful/partially successful trajectory; maintain full parent, feedback and provenance links.

These are provisional recommendations, **not automatically executable training labels**. A review and an upstream pass can disagree without either being rewritten.

## Evidence protocol

- Review target candidate source and exact original reference without seeing its own upstream result.
- Keep prior repair-feedback visible when the candidate was conditioned on it, while recording that exposure.
- Score criteria with specific source-level evidence and uncertainty; never execute untrusted code during review.
- Only after the JSON review is committed, join with separate execution evidence.
- Keep infrastructure/queue failures distinct from compilation, runtime and numerical failures; avoid inferring nested failure semantics if extraction lacks a trusted parser.
- When a disagreement warrants execution, use approved exact source and the existing isolated runner; static review cannot grant that approval.
- Do not use the DrKernel-exposed coldstart corpus to claim unseen generalization; preserve holdout ancestry and source licenses.

## Batch 001 adjudication note

Candidate `fbcc36b0f47613d1446c948f939377ca9cd8159666ba8ac6721ba7afe4a16b79` was marked `exclude_from_positive_sft` (weighted static score 5.60/10), but the separate H100 feedback reported `compiled=true`, `correctness=true`, five reported correctness trials. State naming, rounding, and GPU scalar extraction were real review concerns. This discordance alone does **not** justify reversing the upstream pass or permanently excluding the record; follow-up should test precisely the targeted contract and any separately claimed generalization behavior.

The original batch 001 scores and execution feedback remain immutable; record any later adjudication as a separate event.

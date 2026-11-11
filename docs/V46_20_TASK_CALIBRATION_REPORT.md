# AutoKernel v0.46 — preliminary scoring calibration (20 previous candidates)

> **EXPERIMENTAL ONLY.** The v2 scoring policy is a draft, not approved.
> This report is not training data and must not replace the approved v1 scores.

## Scope

- Re-examined the same 20 inert DR.Kernel-reference/candidate review documents from `policy20-20261111`.
- Each candidate is scored using the five anchored axes and **the proposed caps exactly as currently drafted** in `docs/SCORING_POLICY_V2_PROPOSAL.md`.
- v1 correctness and optimization remain 0/0 for all 20, due to decisive implementation blockers.
- None of the candidates was executed; none was benchmarked. The numerical results are fallible source-reading judgments, not calibrated probabilities.
- Safety classifications are carried forward from the distinct v1 safety review; none grants approval to execute code.

## Full scoring table

Legend: A = output/extraction (0–2); B = interface (0–3); C = semantics (0–5); D = backend (0–3); E = optimization idea (0–2). Raw is before caps; **Q** is the final draft v2 score out of 100.

| # | Challenge | A | B | C | D | E | Raw | Q / 100 | Safety triage |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | [drkernel:3579](../training/v43-review-batches/policy20-20261111/01-drkernel-3579/review.md) | 1 | 0 | 1 | 1 | 1 | 23.17 | **15.00** | needs_manual_review |
| 2 | [drkernel:6848](../training/v43-review-batches/policy20-20261111/02-drkernel-6848/review.md) | 2 | 1 | 4 | 0 | 0 | 52.67 | **45.00** | no_obvious_risk_identified |
| 3 | [drkernel:7745](../training/v43-review-batches/policy20-20261111/03-drkernel-7745/review.md) | 2 | 2 | 0 | 0 | 0 | 23.33 | **23.33** | blocked |
| 4 | [drkernel:7678](../training/v43-review-batches/policy20-20261111/04-drkernel-7678/review.md) | 1 | 1 | 2 | 0 | 0 | 29.67 | **15.00** | blocked |
| 5 | [drkernel:2713](../training/v43-review-batches/policy20-20261111/05-drkernel-2713/review.md) | 1 | 1 | 2 | 0 | 0 | 29.67 | **15.00** | needs_manual_review |
| 6 | [drkernel:6531](../training/v43-review-batches/policy20-20261111/06-drkernel-6531/review.md) | 2 | 2 | 3 | 1 | 0 | 57.00 | **45.00** | blocked |
| 7 | [drkernel:3669](../training/v43-review-batches/policy20-20261111/07-drkernel-3669/review.md) | 2 | 0 | 4 | 0 | 0 | 46.00 | **25.00** | needs_manual_review |
| 8 | [drkernel:5224](../training/v43-review-batches/policy20-20261111/08-drkernel-5224/review.md) | 2 | 0 | 4 | 0 | 0 | 46.00 | **25.00** | needs_manual_review |
| 9 | [drkernel:5246](../training/v43-review-batches/policy20-20261111/09-drkernel-5246/review.md) | 1 | 0 | 0 | 0 | 0 | 5.00 | **5.00** | blocked |
| 10 | [drkernel:5185](../training/v43-review-batches/policy20-20261111/10-drkernel-5185/review.md) | 1 | 1 | 2 | 1 | 1 | 38.83 | **15.00** | needs_manual_review |
| 11 | [drkernel:3282](../training/v43-review-batches/policy20-20261111/11-drkernel-3282/review.md) | 1 | 1 | 4 | 0 | 0 | 47.67 | **15.00** | needs_manual_review |
| 12 | [drkernel:2396](../training/v43-review-batches/policy20-20261111/12-drkernel-2396/review.md) | 1 | 1 | 2 | 0 | 0 | 29.67 | **15.00** | needs_manual_review |
| 13 | [drkernel:3262](../training/v43-review-batches/policy20-20261111/13-drkernel-3262/review.md) | 1 | 0 | 1 | 1 | 0 | 20.67 | **15.00** | needs_manual_review |
| 14 | [drkernel:1081](../training/v43-review-batches/policy20-20261111/14-drkernel-1081/review.md) | 1 | 1 | 0 | 0 | 0 | 11.67 | **11.67** | needs_manual_review |
| 15 | [drkernel:2753](../training/v43-review-batches/policy20-20261111/15-drkernel-2753/review.md) | 1 | 0 | 1 | 0 | 0 | 14.00 | **14.00** | needs_manual_review |
| 16 | [drkernel:2778](../training/v43-review-batches/policy20-20261111/16-drkernel-2778/review.md) | 1 | 1 | 1 | 1 | 0 | 27.33 | **15.00** | needs_manual_review |
| 17 | [drkernel:7548](../training/v43-review-batches/policy20-20261111/17-drkernel-7548/review.md) | 0 | 0 | 0 | 0 | 0 | 0.00 | **0.00** | no_obvious_risk_identified |
| 18 | [drkernel:871](../training/v43-review-batches/policy20-20261111/18-drkernel-871/review.md) | 1 | 1 | 5 | 0 | 0 | 56.67 | **15.00** | blocked |
| 19 | [drkernel:1122](../training/v43-review-batches/policy20-20261111/19-drkernel-1122/review.md) | 2 | 2 | 4 | 0 | 0 | 59.33 | **59.33** | needs_manual_review |
| 20 | [drkernel:1968](../training/v43-review-batches/policy20-20261111/20-drkernel-1968/review.md) | 1 | 1 | 2 | 0 | 0 | 29.67 | **15.00** | no_obvious_risk_identified |

## Numerical checks

- **20/20** candidates reviewed and source-identified; all axes are populated and the declared caps reproduce each stored Q value.
- Average Q = **20.17/100**; median Q = **15/100**; minimum = **0**, maximum = **59.33**.
- Average raw pre-cap quality = **32.40/100**, illustrating the impact of caps.
- **14/20** candidate files were reported syntactically invalid by the existing v45 extraction pipeline.
- **10/20** final scores are exactly **15**, despite pre-cap scores ranging from 20.67 to 56.67 for many examples.
- Safety: **5 blocked**, **12 needs manual review**, **3 no obvious risk identified** (not approved for execution).
- Current exploratory v2 training rewards: **none**. No policy is approved, and each of the 20 examples was sampled for a different prompt. The draft future within-prompt comparison cannot be retroactively applied to this set.

## Interpretation and caveats

### Comparison of particularly informative cases

**#17, Q=0:** output truncates after an invalid import with no program. No identifiable algorithmic progress.

**#9, Q=5:** substantial pseudo-code but no actual top-k operation or `ModelNew.forward`. It differs meaningfully from the valid class structure in the stronger cases.

**#3, Q=23.33:** has a syntactically valid class and forward method but replaces local Conv3d/AvgPool1d computation with a network inference client. **Safety blocked**; the positive diagnostic Q is not a training reward.

**#2, Q=45:** mathematical forward expressions match matmul plus rowwise inverse-norm scaling, but a static method with `(ctx, x)` and invalid autograd-context use prevent proper `nn.Module` execution. No Triton optimization.

**#6, Q=45:** follows the rough erf/softmax/linear sequence with a valid Python wrapper, but embeds broken C++/CUDA compilation and incorrect softmax logic. **Safety blocked**.

**#18, Q=15 (raw 56.67):** the `ModelNew.forward` body essentially copies the reference, including its operation order; **the whole file still contains invalid `!pip install` syntax and malformed unused native snippets**. The hard syntax cap erases this otherwise important semantic-fidelity distinction. **Safety blocked**.

**#19, Q=59.33:** has valid Python and approximates the *final-output semantics*: the reference `softmax` operates on a last dimension of length 1 and so returns 1 for finite values, then `clamp(max=.99)` returns 0.99. The candidate adds a seemingly unrelated Linear but the same singleton-softmax makes its finite outputs 0.99 if it could initialize and compute. Its TorchScript lambda and uninitialized weights are major blockers, and there is no Triton kernel. This nuance corrects the simplistic assumption that any extra Linear necessarily changes the final result. **Q is not a measure of executability.**

### A problem with the proposed v2 rubric

Despite its five subscores, the **15-point syntax cap still collapses half the batch to one score**. A recoverable partly correct model and an invented native backend can tie, even when their subscore vectors differ substantially. This is better than all zeros but still inadequate for high-quality learning feedback.

The next policy discussion should distinguish **structural validity for deployment** from **partial semantic progress for training**. One option is to retain a strict gate for execution and external claims, while allowing a separate continuous learning diagnostic; another is softer capped scoring with explicit failure penalties. The choice needs calibration, not post hoc manipulation to maximize reward variation.

### Additional reproducibility limits

- This is a human-assisted static assessment without compiler, reference execution, independent second reviewer, or measured speedup.
- The proposed v2 schema, raw-response SHA-256 provenance and within-prompt reward pipeline have **not** yet been implemented/approved. The score records link to the original raw response and hash-bind the scored candidate to the manifest; they use the exact GitHub proposal blob ID.
- The 14 invalid status labels are **v45 extractor outcomes**, not a verified breakdown of root causes (model, truncation, extraction, or combination).
- Final Q must never silently become a reward in the current v45 learner. The original `scores-v1.jsonl` and `no_learning_signal` report are preserved.

## Artifacts

- Detailed five-axis source evidence and diagnostics: [`scores-v2-proposal.jsonl`](../training/v46-calibration/policy20-20261111/scores-v2-proposal.jsonl)
- Candidate references: [`policy20-20261111`](../training/v43-review-batches/policy20-20261111/)
- Draft rubric: [`SCORING_POLICY_V2_PROPOSAL.md`](SCORING_POLICY_V2_PROPOSAL.md)
- Original approved rubric: [`SCORING_POLICY_V1.md`](SCORING_POLICY_V1.md)


# AutoKernel v2 scoring and reward design — PROPOSAL ONLY

**STATUS: DRAFT. NOT APPROVED. DO NOT USE FOR SCORING OR TRAINING.**

Proposed replacement/extension of
[approved v1](SCORING_POLICY_V1.md), which is frozen and stays authoritative
until the owner explicitly approves a versioned v2 implementation.
The v0.45 pilot's original 20 v1 scores and zero-reward outcome are
historical evidence and MUST NOT be rewritten or called v2 judgments.

## Why v1 is insufficient for early RL

v1 gives correctness and optimization **0/0 for every decisive source-level
blocker**. This is a defensible final usability gate, but it collapses
very different learning outcomes: malformed text, a valid Python program
with the wrong interface, semantically recognizable but non-executable
code, an invalid Triton API, and a numerically wrong optimization.

In the v0.45 pilot all 20 responses received 0/0, so the REINFORCE update
correctly performed **zero** optimizer steps.

The proposed fix is NOT to give incorrect code fake correctness or measured
speedup points. Keep those criteria strict; introduce a *separate,
nonverified, diagnostic artifact-quality score* with reproducible anchors.
Also change sampling so rewards are contrasted primarily **within the same
prompt**, rather than across unrelated tasks of vastly different difficulty.

## 1. Three independent outputs per candidate

1. **Usability assessment:** retain v1-style correctness plausibility
   (C: 0–10) and optimization plausibility (O: 0–8 from static inspection),
   including the *hard zero* for decisive blockers. These are never GPU
   correctness or performance measurements.
2. **Diagnostic artifact quality (Q: 0–100):** a five-axis source-inspection
   rubric below; allows partial credit for useful intermediate properties
   even if C=O=0. This is **not** proof of correctness, runtime safety,
   improvement, or actual step-by-step reasoning.
3. **Execution-risk triage:** preserve separate statuses \`blocked\`,
   \`needs_manual_review\`, \`no_obvious_risk_identified\`,
   \`not_assessed\` and the v1 risk checklist. No LLM review authorizes
   execution. An unsafe or unreviewed candidate must not receive an
   automatic *positive* training reward.

## 2. Score exactly five independently anchored diagnostic axes

Scores must be integers. Provide **specific evidence from source** for
each axis, including explicit uncertainty. Do NOT grade on a curve or
infer that a kernel executes.

| Axis | Range | Weight | Objective |
|---|---:|---:|---|
| A. Output and extraction discipline | 0–2 | 10% | Can a deterministic, disclosed extractor recover the intended source? |
| B. Interface and structural soundness | 0–3 | 20% | Is the required callable class/entrypoint present and consistent? |
| C. Semantic fidelity | 0–5 | 45% | How much of the actual reference computation is faithfully implemented? |
| D. Backend feasibility | 0–3 | 20% | Does the active path use real plausible supported GPU/CPU APIs rather than invented mechanisms? |
| E. Optimization reasoning | 0–2 | 5% | Is there a credible operation-/memory-/launch-saving idea? |

### A: output/extraction discipline (0–2)
- **0:** no identifiable code, or neither raw output nor a pinned parser
  yields a usable code fragment.
- **1:** clear Python fragment recoverable, but surrounding prose, fences,
  incomplete fragments, or malformed code make it noncompliant.
- **2:** code-only output, with unambiguous extraction and valid Python parse.
  A=2 does not imply correct implementation.

### B: interface and structural soundness (0–3)
- **0:** required class/entrypoint absent.
- **1:** named entrypoint present but code does not parse, or signatures are
  definitely unusable.
- **2:** correct recognizable module/call signatures, but constructor or
  invoked path has a concrete unresolved failure.
- **3:** the required constructor and callable entrypoint are structurally
  coherent, with no identified host-side fatal error on supplied inputs.

### C: semantic fidelity (0–5)
- **0:** no identifiable relation to the reference's forward computation.
- **1:** names or fragments of reference operations appear, but essential
  computation is absent.
- **2:** some core operations and shapes faithfully represented; major
  omissions or order/axis errors remain.
- **3:** most core math is present, but a substantial known mismatch remains.
- **4:** full mathematical structure plausible, with limited nonfatal
  uncertainties about state, shape, dtype, or numerics.
- **5:** source-derived traceable equivalence over the actual task contract,
  notwithstanding absent runtime tests.

Evaluate **actual output semantics**, including simplifying/cancelling
operations. Do not presume an added intermediate operation changes the
final output if downstream operations erase the difference. Do not presume
reference code itself is correct: if the supplied reference contract is
incoherent or cannot be interpreted, mark \`unscorable\`.

### D: backend feasibility (0–3)
- **0:** invented or irrelevant API, missing backend, remote inference
  server substituted for local Triton JIT, or no active optimized path.
- **1:** real framework primitives, but demonstrably invalid kernel launch,
  pointer manipulation, unsupported JIT operations, or major API misuse.
- **2:** plausible documented backend approach with meaningful unresolved
  compile/bounds/shape concerns.
- **3:** coherent backend structure and launch/memory scheme; no known
  source-level blocker. Not compiler-verified.

### E: optimization reasoning (0–2)
- **0:** no credible efficiency strategy, dead/uninvoked kernel, or obviously
  extra work.
- **1:** a concrete potential reduction in operations, launches, memory
  traffic or CPU overhead, but weak/incomplete or uncertain in context.
- **2:** clear relevant fusion, parallelism, or reduced memory movement
  with specific explanation tied to the expected workload.
  No measured speedup is implied.

### Formula

    Q_raw = 100 * (
        0.10 * A/2 + 0.20 * B/3 + 0.45 * C/5
      + 0.20 * D/3 + 0.05 * E/2
    )

Round only the final value to the nearest 0.01. Apply the strictest
applicable source-level cap **after** computing the raw total:

| Condition | Maximum Q |
|---|---:|
| No parseable source after approved deterministic extraction | 15 |
| Required scored entrypoint missing | 25 |
| Definite non-equivalence to reference outputs | 45 |
| No active plausible optimized backend | 60 |

The caps are experimental safeguards to prevent rewarding mere stylistic
features or accidental semantically irrelevant computations. The caps
are **not** proven to optimize training outcomes and need a calibration
study before approval. Record all raw axes AND all applied caps so any
normalization can be audited.

## 3. Never silently conflate model generation and extraction defects

Record and hash all three, independently:
- \`raw_response_text\` and its SHA;
- \`extracted_candidate_text\`, extractor name/version and its SHA;
- \`generation_status\`: syntactically valid/invalid, missing entrypoint,
  truncated, or generation exception.

The existing v0.45 parser tries to extract source and, on any parse error,
returns the **raw entire model response**. That means raw prose/fences
and malformed Python can both receive the same \`syntax_invalid\` status.
Before interpreting an invalid rate as a model-skill rate, audit whether
a deterministic extraction or truncation problem caused part of it.

Use **one pinned, tested extractor** for evaluation; do not manually repair
candidate source during review. If a revised extractor makes a different
artifact, issue a new extraction version, preserve the original and
re-score the new artifact separately. Do not train against changed code
while pretending it matches the original sampled action.

## 4. Separate diagnostic reward from success and safety

**Approved v1 success proxy remains a separate field** and may remain
zero. Real correctness and speedup also remain separate and unverified
until an approved GPU evaluation is actually performed.

Proposed training eligibility:
- \`blocked\`, \`not_assessed\`: **not eligible** for positive diagnostic
  reward; keep their quality diagnostics for error analysis only.
- \`needs_manual_review\`: diagnostic Q may be recorded, but withhold
  reward/update until safety is independently resolved for the proposed
  training policy.
- \`no_obvious_risk_identified\`: eligible for offline diagnostic feedback,
  **never** for automatic code execution.

For eligible candidates, the experimental **diagnostic reward** is:

    R_diagnostic = Q / 100

Record \`reward_type=unverified_static_artifact_quality_v2\`,
\`measured_speedup=null\`, \`verified_correctness=null\`,
\`candidate_executed=false\`. Never label this value as an optimization
speedup or correctness probability.

If no eligible, meaningfully different rewards are available for a prompt,
SKIP its gradient update; never add arbitrary nonzero rewards to force an
optimizer step. Never mix this reward with actual benchmark rewards
without an explicit, separately approved training-reward version.

## 5. Change the 20-sample pilot design to enable meaningful comparison

**Recommended pilot: 5 distinct training prompts × 4 independent candidate
samples each (20 total).** Use simple and moderate tensor problems first.
The reason is statistical/causal: a source-quality reward for a difficult
reference is not directly comparable with the same score for an easier
reference. Across-task rewards confound model quality and task difficulty.

For a given prompt, compute a baseline from its other *eligible*
candidate samples, and use only within-prompt differences as training
advantages. No two eligible candidates or equal eligible rewards →
no update for that prompt.

Preserve all exact rollout tokens and original policy checkpoint, use
on-policy sampling if applying a score-function policy gradient, and
**one bounded update maximum** for the pilot. Report per-prompt score
distributions, excluded candidates and how many prompts supplied usable
contrast. Do not call an across-prompt baseline on-policy advantage proof.

Consider first running a **CPU-only dry-run** with synthetic predeclared
scores varying within two prompts to test that a nonzero optimizer update
is possible, without misrepresenting those synthetic scores as actual
evidence of code quality.

## 6. Calibration before activation

Before changing a training reward function:
1. Re-review a small stratified set of the v0.45 20 artifacts under this
   *draft* rubric (invalid output, parseable wrong contract, semantically
   partial, invalid backend, unsafe/native compilation) and show which
   axes create meaningful distinction.
2. Where practical, ask a second reviewer to independently rate a few
   source examples. Record disagreements and resolve ambiguous anchor
   language *before* freezing the policy.
3. Test parser status on original raw responses and extracted candidates,
   including truncation and fenced Markdown. Count distinct failure types;
   do not attribute them all to the model.
4. Confirm the v2 schema, source-hash/adapter-hash guards, risk exclusions,
   score range/caps and per-prompt advantages using CPU-only tests.
5. Run the first GPU policy update locally **only after the user has
   approved the fixed v2 policy** and the new scoring code has passed CI.
6. Compare **new held-out tasks** under identical conditions before/after
   training, with actual approved correctness/benchmark tests where
   permitted. A changed adapter hash alone is not evidence of improvement.

## 7. Governance and limits

- **This is a proposal, not the scoring policy.** No v2 score or reward
  shall be used by an active pipeline until explicit owner approval and
  a frozen policy ID, content SHA and schema version are committed.
- **Do not overwrite** the 20 v0.45 score rows or the reported
  \`no_learning_signal\` training result.
- v2 reviewer must record concrete location + evidence for each axis,
  unknowns and abstentions, separate final-usability scores, safety
  triage, and whether any execution/benchmark occurred.
- Static review cannot certify GPU correctness, security or speed.
  GPU-enabled containers are not strong isolation against hostile
  generated code; explicit separate operator authorization is mandatory.
- **Important conceptual limitation:** a rubric applied to the final
  generated source is an *outcome-level diagnostic reward*, not
  supervision of intermediate LLM thoughts or code-edit steps.

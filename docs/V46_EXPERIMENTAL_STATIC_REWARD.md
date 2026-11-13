# v46 experimental source-quality reward — 20-sample grouped pilot

**Status: EXPERIMENTAL ONLY.** This fixed document defines the reward used by one
small, explicitly labeled research pilot. It is not a replacement for approved
`SCORING_POLICY_V1.md`, does not certify safety or correctness, and does not
retroactively change earlier scores.

## Evaluation scope
Review the exact submitted `candidate.py` against the supplied reference in
`review.md`. Inspect source as inert text only. No imports, execution, native
compilation, GPU tests, benchmarking, or copying candidate code to a live runtime.

Five integer axes, source-evidence required for **each**:
- A: output/extraction (0–2): 0 no recoverable program; 1 partial/noncompliant
  fragment or fenced/prose source; 2 clean parseable Python-only output.
- B: interface/structure (0–3): 0 required `ModelNew.forward` absent; 1 recognizable
  entrypoint but invalid syntax/signature; 2 interface mostly correct with a
  known host-side fatal error; 3 correct and coherent class/signature.
- C: semantic fidelity (0–5): 0 unrelated; 1 names/fragments only; 2 some core
  operators but major omissions; 3 most operators with serious mismatch; 4
  most math matches with remaining uncertainty; 5 traceable mathematical
  output equivalence for supplied contract, unverified in runtime.
- D: backend feasibility (0–3): 0 no active plausible local optimized backend or
  invented API; 1 real tools used incorrectly or broken launch; 2 coherent
  intended backend with unresolved issues; 3 credible source-level backend
  implementation without known fatal flaw (not compile-verified).
- E: optimization idea (0–2): 0 no credible improvement; 1 specific but
  incomplete potential fusion/launch/traffic saving; 2 plausible concrete
  improvement tied to reference work.

## Quality scalar (do not cap this diagnostic)

    Q = 100 * (0.10*A/2 + 0.20*B/3 + 0.45*C/5 + 0.20*D/3 + 0.05*E/2)
    R = Q/100

Record raw subscores and concrete source locations. Round only for display;
the learning pipeline computes R from the integers without rounding.
This scalar is **unverified diagnostic source quality**, not a runtime success
rate, correctness probability, benchmark speedup, or optimization certificate.
Approved v1 usability scores remain completely independent and may be zero.
Do not invent benchmark data or assume the reference is correct if incoherent.

## Safety triage and training eligibility (independent of Q)
Classify source as one of `blocked`, `needs_manual_review`,
`no_obvious_risk_identified`, `not_assessed`, based on the existing v1
execution-risk checklist. Record concrete risk findings if present.
Only `no_obvious_risk_identified` candidates are **eligible for offline reward
training** in this conservative pilot. Others are excluded rather than given
a positive learning reward. Even eligible candidates MUST NOT be executed
based on this static label; separate human authorization is required.
Risk classification is not a proof of code safety.

## Grouped RLOO policy gradient
Generate exactly five **distinct training-only source references**, four
independent samples per reference, sampled from the same frozen local adapter,
with temperature 1.0, top_p 1.0 and top_k 0.
Within each task, compare each eligible candidate against the mean eligible
reward among *the other candidates for that same task*. A group with fewer
than two eligible candidates, or identical eligible rewards, gives no usable
gradient signal and is skipped. If no groups have signal, report zero steps.

No reward normalization across tasks. The pilot may make at most one optimizer
step and must use saved exact token sequences, unmodified policy adapter,
hash-bound source and score records. Log all excluded and retained samples,
per-group reward distributions, clip the advantage to ±3, and use conservative
bounded learning-rate limits.

## Guardrails and evaluation
Pin this document's exact SHA-256 in manifest and scoring rows, enforce its
bytes unchanged before training, and preserve original user, source and model
identities. Do not run or import generated code. Do not interpret an adapter
hash change as an improved model; independent held-out correctness and
performance testing with separately approved execution are required.

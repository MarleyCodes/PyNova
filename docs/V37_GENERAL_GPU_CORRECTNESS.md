# AutoKernel v0.37 — general GPU correctness, calibration, and reward preview

## Objective

Distinguish actual functional correctness from the old template-specific
static gate. The starting local Qwen model may initially generate broken code;
that is a learning problem, not a reason to reject this approach. The evaluator
must not mistake syntax, source-reported speedups, or unsupported kernel shapes
for independently verified correctness.

This branch does NOT perform reinforcement learning or assign production
rewards. It adds the correctness evidence needed to decide how to train.

## Implemented

- General immutable correctness case catalog for **all 65 AutoKernel tasks**,
  including 2-input matmul, batched matmul, fused ReLU, 3-input bias+ReLU, and
  fusion operations. Includes zero-sized outputs, non-power-of-two dimensions,
  negative/large inputs, strided and transposed matrices, and input mutation.
- Dedicated independent GPU Docker worker that imports only the explicitly
  reviewed generated source **inside the container**, calls trusted PyTorch
  references, checks result shape/device/dtype/values and input preservation.
  No GPU benchmark timings are collected. Every result names the precise
  task, the SHA-256 of the reviewed candidate, and the versioned suite SHA-256.
- Host runner verifies exact source review and hash, independent approval,
  fixed Docker image, disabled network, read-only mounts and a fresh explicit
  risk acknowledgement. It validates the worker's case-by-case evidence,
  rejects forged/incomplete success records and records first-run outcomes.
  Docker GPU is not a secure sandbox for adversarial source.
- Eight calibration source fixtures: 5 hand-authored believed-correct kernels
  for matrix operations and softmax, and 3 deliberately broken implementations
  (wrong output, invalid Triton API, input mutation).
  **Fixture correctness is a hypothesis until GPU-tested on your machine.**
- Reuses frozen v0.35 base-vs-adapted generated files and v0.36 general
  syntax/interface validation; no new Qwen inference required.
- A correctness reward PREVIEW: full pass 1.0, partial output correctness
  capped at 0.8, compile/run failure 0, infrastructure/timeout failures
  unscored. No CUDA-graph timings, no code-structure points, no positive
  reward from source-reported speedups.
  **training_eligible is ALWAYS false in this experiment.**

## First run in WSL

    cd ~/projects/autokernel-v36
    git fetch origin
    git worktree add ../autokernel-v37 origin/feat/v37-general-gpu-correctness
    cd ../autokernel-v37

    bash scripts/v37_pilot.sh --prepare

This runs CPU-only tests then prepares the following **inert review requests**:
eight calibration fixtures, and the previously generated base/adapter outputs
that satisfy the minimal syntax/entrypoint/JIT checks. Matrix multiplication
tasks are now eligible for the new correctness worker, even though the
historic timing-focused worker could not handle them.

It also prints the first file that requires exact-source inspection.

## How to review and execute one kernel

The CLI will print concrete commands for the NEXT reviewable fixture/candidate:

    bash scripts/v37_pilot.sh --next

First read the entire exact source file (example below, use actual printed
directory and SHA256):

    python -m autokernel.approval inspect RUN_DIR

If and ONLY if you personally inspected and trust that exact source snapshot,
record its exact-source hash approval:

    python -m autokernel.approval approve RUN_DIR --sha256 FULL_SHA256 --reviewed-source

Then **separately authorize** exactly one restricted GPU correctness run:

    python -m autokernel.general_container_runner RUN_DIR --sha256 FULL_SHA256 --acknowledge-gpu-container-risk

Run the next-command helper again for the next fixture/candidate.
No source is automatically approved and nothing launches from --prepare.
The runner has a bounded process time and logs each outcome to
general_correctness_records.jsonl in the reviewed directory.
**Do this when you are not running Cyberpunk if you want to avoid GPU
memory contention; timings are intentionally disabled anyway.**

To see a short summary and write the full report:

    bash scripts/v37_pilot.sh --status
    bash scripts/v37_pilot.sh --report

The full report is under training/v37-pilots/pilot-*/report.json,
containing all task/model identities, first GPU outcomes, calibration
coverage, and nontraining diagnostic score previews. You can upload that
report without uploading the entire generated-code collection.

## Calibration expectations

| Fixture | Trusted task | Expected GPU result |
|---|---|---|
| good_matmul | matmul_basic_001 | correct |
| good_batched | matmul_batched_002 | correct |
| good_relu | matmul_relu_003 | correct |
| good_bias_relu | matmul_bias_relu_004 | correct |
| good_softmax | normalization_softmax_001 | correct |
| bad_wrong_output | matmul_basic_001 | incorrect output |
| bad_invalid_triton_api | matmul_basic_001 | candidate compile error |
| bad_mutates_input | matmul_basic_001 | output/input validation failure |

These are NOT claims of observed GPU success. Calibration passes only
after their exact statuses match what was independently expected.

## Security and training constraints

- AST validation is permissive. It is NOT proof of mathematical correctness,
  GPU compileability, harmlessness, or efficient hardware utilization.
- Candidate code is executed only in restricted GPU Docker following manual
  exact-source approval and one fresh risk acknowledgement.
- The model-authored module shares a Python process with the GPU worker.
  A malicious program could subvert observations; Docker with GPU access
  does not provide a hard security boundary. Do NOT treat this as adversarial
  code safety or automate unattended evaluation of untrusted submissions.
- An infrastructure or timeout failure gets NO model penalty because cause
  is uncertain. A wrong output is distinct from compilation or load failure.
- Unreviewable / untested outputs remain UNMEASURED, never silently labeled
  incorrect or correct in the base-vs-adapted comparison.
- This pilot's matrix tests remain a very small held-out family, with
  potential semantic overlap with public SFT sources. Model comparison
  improvements require much more independent data and execution evidence.
- Future RL rewards need stronger controls against reference-code shortcuts,
  PyTorch-only fallbacks, timing manipulation, and replay contamination,
  plus stable held-out functionality tests across independent tasks.
- No performance signal until correctness has been reliably established.

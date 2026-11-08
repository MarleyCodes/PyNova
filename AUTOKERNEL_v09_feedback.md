# AutoKernel: evaluated-feedback repair with manual approval

A reviewed candidate now records distinct execution failure stages:

- **candidate_import**: import of reviewed source in the GPU container failed (`candidate_load_failed`).
- **candidate_execution**: calling the candidate or synchronizing its kernel raised; this may be a compilation, launch or runtime error (`correctness_failed`).
- **output_validation**: output shape, type or numerical comparison failed (`correctness_failed`).

Infrastructure, Docker, timeout, and trusted baseline failures are **not**
candidate correctness evidence and are not fed to Qwen.

## Workflow

1. Generate: `python -m autokernel --task reduction_sum_001 --extract-single-code-block`
2. Review exact source and SHA: `python -m autokernel.approval inspect autokernel_runs/RUN_NAME`
3. Only after personal source review: `python -m autokernel.approval approve autokernel_runs/RUN_NAME --sha256 FULL_SHA --reviewed-source`
4. Only after separately accepting GPU-enabled Docker risk:
   `python -m autokernel.container_runner autokernel_runs/RUN_NAME --sha256 FULL_SHA --acknowledge-gpu-container-risk`
5. Preview recorded compilation/numerical/benchmark feedback:
   `python -m autokernel.iterate autokernel_runs/RUN_NAME --prompt-only`
6. Generate a new, unapproved revision:
   `python -m autokernel.iterate autokernel_runs/RUN_NAME --max-attempts 4 --extract-single-code-block`

Each new source hash needs **new review and new execution acknowledgement**.
No command runs unreviewed model-generated code on the host. GPU-enabled Docker
is not a strong security boundary. This system never automatically approves or
executes new candidates, nor marks them training-eligible.

Only correctness-passing candidates receive benchmarks. Speedups must be
reproduced independently; small differences can reflect measurement noise.

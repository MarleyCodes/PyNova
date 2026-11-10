# AutoKernel v0.32 overnight warp and tile study

The [v0.32 control report](docs/V32_CONTROL_REPORT_2026-11-10.md) records the first local attempt. It stopped after a noisy same-source control, before the first candidate. The [v0.31 research report](docs/RESEARCH_REPORT_2026-11-10.md) describes the prior measurements and the study rationale.

## Launch from WSL Ubuntu

With the updated feat/v32-overnight-warp-search branch checked out in the existing AutoKernel repository, start an explicitly named fresh attempt:

~~~bash
cd ~/projects/autokernel && bash scripts/v32_start_overnight.sh --acknowledge-gpu-container-risk --attempt control-recheck-01
~~~

The launcher acquires the shared v0.31/v0.32 lock, runs the CPU tests in tests/, validates the existing baseline evidence and exact study plan, and checks that Docker can inspect the evaluator image. It passes the held lock to the detached worker and prints the PID, exact log path, and report paths. Keep Windows and WSL running, leave the machine awake on AC power, and close other GPU workloads during measurement. The existing evaluated v0.31 baselines, Python environment, and GPU-enabled Docker image are required.

Reusing the same attempt name resumes its recorded clean sessions. The original unnamed attempt remains in training/v32-warp-studies and is blocked by its recorded square control. A different name explicitly creates a separate study with ten fresh controls and a new set of candidate runs. New manifests bind paired records to their own study IDs so shared baseline sources cannot mix controls across attempts. Keep all attempts when reporting outcomes.

## Fixed workload and decision rules

The baseline for each of the five existing training tasks is its exact v0.31 256-block, 4-warp trusted template.

| Task | Candidate (block size, warps) |
| --- | --- |
| elementwise_cube_017 | (128, 1), (256, 1), (512, 1), (256, 2), (512, 2), (1024, 2) |
| elementwise_relu_006 | Same grid |
| elementwise_square_016 | Same grid |
| reduction_max_abs_010 | Same grid |
| tensor_flip_columns_003 | Same grid |

The per-attempt cap is 100 paired sessions. Two independent same-source controls per task run before up to three sessions for each of the 30 candidates. Sessions use nine counterbalanced ABBA/BAAB timing rounds across four predeclared shapes per task. The original correctness tests, exact-source verification, and noise and practical-gain thresholds apply.

A noisy or failed control, correctness failure, invalid evidence, source mismatch, or container failure stops the campaign. A correctly executed but noisy candidate is recorded and excluded from the rest of that attempt. The worker performs no automatic retries.

## Read the result

For the command above, final outputs are report-v32.json and report-v32.md in training/v32-warp-studies-control-recheck-01/. If execution stops early, the worker attempts to write report-v32-partial.json and report-v32-partial.md to the same directory. The log prints the stop reason if report validation also fails.

The report lists the controls, failing shapes and timing ranges, candidate coverage, and descriptive speedup ratios for candidates with complete clean evidence. The ratios summarize each candidate against its own task baseline. The fixed grid supports within-task comparisons on the measured shapes. Every result remains training-ineligible and optimization-unverified. An independent holdout or correction for multiple comparisons would require separate work.

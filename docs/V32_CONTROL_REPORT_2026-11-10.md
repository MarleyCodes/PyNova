# AutoKernel v0.32 control report

## Observed attempt

The local log and raw paired records identify an NVIDIA GeForce RTX 5080 run on 10 November 2026, around 02:12–02:15 CET. The worker stopped after **5 of 10 controls** and **0 of 90 candidate sessions**. Of the 100 planned sessions, 95 remained pending when the attempt became blocked.

| Task | Controls recorded | Decision | Session geometric-mean ratios |
| --- | ---: | --- | --- |
| elementwise_cube_017 | 2 | Passed | 0.995187×, 1.000134× |
| elementwise_relu_006 | 2 | Passed | 0.999485×, 0.995561× |
| elementwise_square_016 | 1 | Stopped on timing noise | 1.000830× |
| reduction_max_abs_010 | 0 | Pending at stop | — |
| tensor_flip_columns_003 | 0 | Pending at stop | — |

Both sides of the square control passed all 16 correctness checks. At 4,000,000 elements, the parent and child relative timing ranges were **16.78%** and **8.77%** across nine paired rounds. The larger range exceeded the preregistered **15%** per-shape gate. The median paired ratio at that shape was 1.000323×. A ratio near one can coexist with enough timing variation to block a same-source control. The records establish the gate failure. Its environmental cause remains undetermined.

## Scientific scope

The question is whether adding warp choices reveals performance differences within this fixed task and shape set. Each 256-block, 4-warp baseline is compared against the six fixed configurations in the [study protocol](../V32_OVERNIGHT_WARP_STUDY.md). The grid can compare 1 versus 2 warps at blocks 256 and 512, and 1, 2, and 4 warps at block 256. The rest of the grid gives joint block and warp comparisons. The three unary elementwise tasks share a workload family, so agreement across them provides limited evidence about other kernel families.

This attempt measured only control behavior. The evidence leaves the effect of the six candidate configurations unresolved. A completed sweep would still be exploratory across 30 task/configuration combinations on the same selected workloads. Provisional ratios require three clean candidate sessions and passed same-source controls for the task. Any claim of a verified optimization requires independent replication and holdout evaluation. Training eligibility and optimization verification remain false.

The original attempt stays blocked. The documented command creates a separately identified follow-up with the same fixed grid, exact baseline sources, and control rules. Record both attempts in any study summary.

## Local evidence

- Log at training/v32-overnight-20261110T011247Z.log.
- Archived partial report at training/v32-warp-studies/report-v32-partial.json.
- Raw square control at autokernel_runs/run-gsz5p9wo/experiment_records.jsonl, timestamp 2026-11-10T01:14:57.304321Z.
- Square control manifest SHA-256 is 50a7dd7750f72408c8d0cba9b264dfe2b3c103641bc1246f8e57ccb99d9f3bdd.
- Recorded container image is sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5.
- Earlier experiments are summarized in the [v0.31 research report](RESEARCH_REPORT_2026-11-10.md).

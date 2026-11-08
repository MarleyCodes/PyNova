# AutoKernel experiment archive — November 8, 2026

## Achievements

- Improved Triton static validation.
- Implemented evaluation-aware compiler/runtime feedback.
- Implemented duplicate-parent detection and regeneration.
- Completed reviewed GPU evaluation of reduction_sum_001.
- Qwen proposed reducing num_warps from 8 to 4.
- Both kernels passed the configured GPU correctness suite.

## Reduction-sum comparison

Parent: run-441r7sk0
SHA-256: 53a389e5519b8a9c1757e9882f518135f1eca0591888fca4c37d4c15f655d4d7
Configuration: 8 warps

Child: run-6fmzpl30
SHA-256: 7ce5469535a325f376ddbf2360bb7fd1a8c6053eae6c33df103ae21aa0d9540e
Configuration: 4 warps

Paired speedups (parent time / child time):

Shape         Session 1   Session 2
128x257       0.989x      0.986x
512x1024      0.997x      0.996x
1024x2049     1.005x      1.004x
4096x1024     1.081x      1.082x

The largest workload favored the four-warp candidate in
both sessions. Results remain provisional and are not
automatically approved as reinforcement-learning rewards.

## Training status

The current optimization workflow uses the base Ollama Qwen
model. QLoRA pilot training has been tested separately.

Reinforcement learning has not yet been implemented.

## Archive contents

- autokernel_runs/: generated candidates and evaluation records
- datasets/: task inventories and curated training datasets
- container_runs/: container evaluation metadata
- training/: comparison results, training reports and logs

Model weights and duplicated tokenizer artifacts are excluded.

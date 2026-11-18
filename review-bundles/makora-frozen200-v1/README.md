# PY//NOVA — Makora frozen 200 batch review

This is an **inert review-only source archive**. Never import or run these code strings from the repository or treat static screening as safety approval, GPU verification, or correctness.

The 200 source pairs and exact SHA-256 identities come from `makora-ai/triton-gpu-latency` (listed Apache-2.0) and PyNova's frozen training-only audit handoff. They are redistributed for review and audit. Upstream may include underlying KernelBench programs; preserve upstream notices and attribution.

Start with `index.json` for a cohort-wide static profile and `chunks/chunk-00.jsonl` through `chunks/chunk-19.jsonl` for exact source text. Input memory estimates omit outputs, temporary tensors, CUDA workspace, dynamic dtypes and GPU peak usage.

No source is approved for execution; only the separate reviewed SHA-bound Docker evaluator may ever run candidates.

# KernelBook SFT paired evaluation

Run from the original WSL checkout. Use the training environment with CUDA PyTorch,
Transformers, Accelerate, bitsandbytes and PEFT. On the current host these packages
are available in the sibling AutoKernel environment shown below.

```bash
cd ~/projects/autokernel-v40
git pull --ff-only origin feat/v46-grouped-20-rl-pilot
source ~/projects/autokernel/.venv/bin/activate

python -m training.kernelbook_ab preflight
python -m training.kernelbook_ab loss --output training/sft-runs/kernelbook-ab-loss-v1
python -m training.kernelbook_ab generate --output training/sft-runs/kernelbook-ab-gen-v1
```

Preflight uses the local tokenizer and verifies dataset hashes against the training
manifest. It fingerprints the final adapter's config and safetensors, checks the
pinned snapshot and tests all generation prompts against the context budget.
Paths default to the original SFT manifest, adapter and checkpoint pin.
`--sft-manifest`, `--adapter` and `--checkpoint` can locate those files elsewhere.
The snapshot is opened locally with model remote code disabled.

The base arm loads Qwen2.5-Coder-7B-Instruct at
`c03e6d358207e414f1eca0bb1891e29f1db0e242` with no adapter.
The SFT arm loads the same snapshot and attaches the frozen final adapter.
Both use the same NF4 double quantization, BF16 compute and SDPA. Each phase
uses inference mode, one example per batch and one model on GPU at a time.
Loss disables the KV cache and computes cross entropy in small FP32 blocks.
If CUDA runs out of memory, close other GPU workloads and retry with a fresh
output path. Both arms keep the same 2,048-token context and generation budget.
A completed comparison has a `summary.json`. Each arm's JSONL is published
after the arm completes. Output directories are fresh and local to the run.

## Reading the loss

The validation file tied to the SFT manifest has 290 rows. The exact training
template, including the assistant header and closing framing, retains 238
at 2,048 tokens and drops 52 whole rows. The 279 estimate in the run notes
does not reproduce with the pinned tokenizer and training code. The same
filter reproduces all 4,316 retained training examples. Among retained
validation rows, 39 match a retained training prompt or completion exactly
after trimming outer whitespace. Thirty-two rows were used for training-time
monitoring. The overlap screen leaves 171 unmonitored rows.

Use `no_detected_exact_train_overlap_unmonitored` for the primary comparison,
and `full_validation_diagnostic` for the entire retained validation split.
The intermediate `no_detected_exact_train_overlap` also includes monitored
rows that pass the exact screen. The exact screen compares IDs, repository
names, prompt text and completion text. Semantic duplicates and Qwen
pretraining exposure remain unknown. Both arms score the same records in
the same order, predicting only assistant content tokens and the closing
assistant EOS. The trailing template newline is outside the scored span.
Cross entropy is total negative log likelihood divided by total scored
tokens, in nats. Perplexity is its exponential. A negative SFT-minus-base
cross-entropy delta favors SFT on the corresponding split. Lower values indicate
greater likelihood of these unverified reference completions.

## Reading generation

The six fixed task specs were written for this comparison after the SFT run.
They supply no reference implementations and were selected before seeing
any model outputs. Their full prompts are checked for exact matches with
retained SFT training prompts. Similar tasks may exist in either model's
prior data. Each arm uses the same pinned tokenizer, chat template and
per-task seeds, one greedy completion per task, at most 1,024 generated tokens,
and Qwen's end-of-message or end-of-text stop tokens. Repeatability across
different GPU and library versions is not guaranteed.

Compare the two arm JSONLs by task ID. They contain generated text, token IDs,
stop reason, extracted source and its SHA-256, and AST checks for Python syntax,
the requested interface, recognizable Triton code and review advisories.
A budget stop may leave an incomplete response. The manifest records model,
adapter, suite, input prompts, decoding settings and runtime versions. Treat
candidate text as data. Loss and static checks alone cannot establish runtime
correctness, safety or speed.

## Separate GPU evaluation

The new task specs need trusted reference implementations and frozen suites
covering edge cases, shapes, strides, dtypes and tolerances before GPU testing.
Use the existing isolated evaluator described in
[V37 general GPU correctness](V37_GENERAL_GPU_CORRECTNESS.md) and
[V40 correctness evidence](V40_CORRECTNESS_REWARD.md).
After the tasks and their suites are registered with that evaluator, review the
exact source bytes for each arm and obtain the existing per-source approval
and separate one-shot GPU launch acknowledgement. Require matched correctness
receipts for the same suite and measure performance only for correct
candidates under identical benchmark settings. The A/B CLI performs only
inference and static inspection of generated text.

## License and provenance

KernelBook's upstream [June 9 Researcher Reciprocity License](https://huggingface.co/datasets/GPUMODE/KernelBook/blob/main/LICENSE)
includes attribution and research-access terms. Individual upstream code
sources carry their own notices and terms. The reference Triton is generated
by TorchInductor and has no independent correctness or performance verification
in this run. Keep the local data, adapter and potentially source-reproducing
outputs private pending license and provenance review before redistribution.

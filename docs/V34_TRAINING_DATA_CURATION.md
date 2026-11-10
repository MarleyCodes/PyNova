# AutoKernel v0.34 — Curated GPU Code Training Corpus

## Why we are doing this

The next real milestone is improving a frozen pretrained Qwen checkpoint's
ability to generate **correct, fast CUDA/Triton code** on new tasks. Dataset
curation comes first. We are not training a small language model from scratch:
a single RTX 5080 is better used adapting an already competent code model.

This branch contains a reproducible source-pinned ingestion pipeline,
a short-output shell launcher, and CPU-only tests. **No model training or
RTX 5080 kernel measurements have been run as part of this branch.**

## Currently supported public sources

| Dataset | Source raw rows | What it teaches | Terms and safeguards |
| --- | ---: | --- | --- |
| [DR.Kernel Cold-Start](https://huggingface.co/datasets/hkust-nlp/drkernel-coldstart-8k) | 8,920 | Five-turn Triton kernel generation, feedback and iterative optimization | MIT dataset; credit ByteDance-Seed upstream queries; preserve valid assistant/user turns |
| [Sakana AI CUDA Engineer Archive](https://huggingface.co/datasets/SakanaAI/AI-CUDA-Engineer-Archive) | 30,615 | Optimized CUDA C++ extension implementations for original PyTorch operations | CC BY 4.0; keep only source-reported correct examples with at least 1.05x runtime improvement versus source torch.compile measurement |

**39,535 is the combined raw input count, NOT the number retained.**
Sakana includes many incorrect, slower and duplicate attempts. The
pipeline filters and deduplicates these; the actual retained count is
reported *only after ingestion completes*. The two corpora remain labeled
as different output languages (Triton Python vs CUDA C++).

No downloaded code is compiled, imported or executed. Source-reported
runtime/correctness is not local RTX 5080 measurement. Dataset examples
are not automatically eligible as reinforcement-learning rewards.

## Run without disrupting local v0.33

At creation time, the user's local v0.33 branch was not visible as a
pushed GitHub branch, so v0.34 branches independently from the remote
v0.32. Use a sibling worktree to keep v0.33 intact:

~~~bash
cd ~/projects/autokernel
git fetch origin
git worktree add ../autokernel-data origin/feat/v34-data-curation
cd ../autokernel-data
bash scripts/v34_curate_data.sh --smoke
bash scripts/v34_curate_data.sh --full
~~~

The launcher creates a dedicated isolated Python virtual environment
(.venv-dataset), installs Hugging Face dataset dependencies, pins each
source to its 40-character HF repository revision, and downloads via a
streaming reader. It logs detailed output to
training/curation-logs/v34-TIMESTAMP.log and prints a short summary.

--smoke reads up to 100 rows from each source to confirm compatibility.
--full reads the complete source splits. These are **CPU-only** commands;
no GPU benchmark or training is started.

Outputs in training/datasets/v34-MODE-TIMESTAMP/:

- train.jsonl: examples for training task groups
- validation.jsonl: disjoint task groups for tuning
- test.jsonl: disjoint internal task groups for later assessment
- manifest.json: source commit hashes, licenses, filter counts,
  split counts, file SHA256 checksums, current limitations

The 90/5/5 assignment is by a normalized AST fingerprint of the original
PyTorch problem, so variants from exactly the same task cannot be
split across train and test. This DOES NOT exclude semantically equivalent
programs with different ASTs. Independent external holdout families and
a semantic contamination audit are mandatory before claiming improvements.

The pipeline retains at most three fast source-correct Sakana variants
per task, rather than training on thousands of nearly identical trials
of one problem. Raw dataset files are not added to Git.

## Additional public collections to investigate

| Dataset | Published scale | Why not add blindly? |
| --- | ---: | --- |
| [TritonBench](https://github.com/thunlp/TritonBench) | 4,024 crawled + 4,133 synthetic training examples | Inspect code correctness, provenance and source licenses |
| [GPU MODE KernelBook](https://huggingface.co/datasets/GPUMODE/KernelBook) | 18,162 PyTorch/Triton pairs | Direct current license now says **June 9 Researcher Reciprocity**, although some older metadata and AMD's derived license inventory say MIT |
| [GPU MODE KernelBot](https://huggingface.co/datasets/GPUMODE/kernelbot-data) | Hundreds of thousands of submissions, ~10 GB | Same license concerns, duplicates, errors and heterogeneous hardware |
| [AMD AIG-Datasets](https://huggingface.co/datasets/amd/AIG-Datasets) | Tens of thousands of HIP/Triton entries | Mixed upstream licenses, AMD hardware, source-dependent validation |
| [TenSet](https://github.com/tlc-pack/tenset) | 51,577,248 measured program schedules | For a separate learned cost model; not 51 million chat/code SFT pairs, and hardware is old |
| [DR.Kernel RL Data](https://huggingface.co/datasets/hkust-nlp/drkernel-rl-data) | ~72k queries | Mostly *prompts*, not verified SFT completions |
| [ByteDance cudaLLM Data](https://huggingface.co/datasets/ByteDance-Seed/cudaLLM-data) | 1k-10k listing range | Public viewer currently encounters mixed-schema Parquet conversion errors |

**Licensing discrepancy worth investigating:** AMD's derived provenance
lists KernelBook as MIT while GPU MODE's current primary README and LICENSE
specify a reciprocal research-training restriction. We must resolve this
and preserve applicable notices before including derived examples.

## Important remaining quality work

- Manually audit stratified training examples and licenses. The manifest
  explicitly marks the dataset as not yet ready for model training.
- DR.Kernel trajectories can contain errors in earlier turns; SFT loss
  masking should not teach the model to prefer incorrect intermediate code.
- KernelBench and other held-out problems must remain genuinely unseen.
  Exact AST grouping is not a complete semantic-duplicate filter.
- Test the effect of including CUDA C++ examples *separately* from Triton
  examples. A larger corpus can hurt if it teaches the wrong output format.
- The original AutoKernel goal also covers efficient CPU multithreaded
  Python. A separate CPU parallel code corpus and correctness benchmarks
  are still needed; these GPU corpora do not cover that domain adequately.

## Next model-improvement experiment

1. Complete the full ingest and human audit; freeze a Qwen checkpoint and
   an independent GPU code-generation benchmark set.
2. Fine-tune Qwen on audited DR.Kernel Triton examples using LoRA/QLoRA
   on the RTX 5080.
3. Evaluate original and fine-tuned checkpoints on identical held-out tasks,
   with identical generation and correctness budgets.
4. Add source-correct CUDA C++ examples in a *controlled, tagged mixture*
   only if they improve the outcomes; measure whether transfer is helpful.
5. Continue to supervised preference optimization or reinforcement learning
   only after real model improvements or failure modes are documented.

**Success means a better model, not a larger dataset or a green pipeline.**

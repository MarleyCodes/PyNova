# PY//NOVA: Exploratory Study of Local Reinforcement Learning for Triton GPU Kernel Generation

**Research closeout:** 7 December 2026  
**Project:** PY//NOVA (formerly AutoKernel)  
**Status:** Exploratory development study, terminated before the planned 125 online-RLOO batches were completed

## Abstract

We evaluated whether task-specific supervised fine-tuning (SFT) and subsequent online, correctness-reward reinforcement learning (RL) improved the ability of a locally deployed DrKernel-8B language model to generate functionally correct Triton GPU kernels from PyTorch task descriptions. We compared three local adapters (SFT, a small RL pilot, and a recovered online-RLOO model) with GPT-6 candidates generated in an interactive ChatGPT session. Using the same 50 locally train-disjoint development tasks and a trusted Docker-based GPU correctness evaluator, one task produced an ambiguous infrastructure result for every model and was excluded from paired analysis. Of the 49 remaining tasks, GPT-6 solved **44/49 (89.8%)**, SFT **5/49 (10.2%)**, pilot RL **4/49 (8.2%)**, and recovered online RL **4/49 (8.2%)**. GPT-6 exceeded the best local model by 39/49 tasks (79.6 percentage points; exact paired McNemar p = 3.64 × 10⁻¹²). In this evaluation, additional RL did **not** show an improvement over the SFT baseline. These data support closing this specific training approach as uncompetitive under the tested protocol, **not** a claim that local models can never approach GPT-6.

## Research question and experimental design

The goal was to develop a locally executable code-generation model capable of producing correct and eventually optimized GPU implementations from PyTorch references or natural-language specifications. The evaluated subset focused on Triton GPU kernels. The local foundation was `hkust-nlp/drkernel-8b` (Qwen3-derived), deployed on an NVIDIA GeForce RTX 5080 with approximately 16 GB VRAM.

The SFT dataset contained 4,902 GPU-smoke-accepted examples, representing 2,007 independently recounted parent AST hashes (the original pack manifest reported 3,599, a discrepancy not resolved here). A conservative 2,000-task RL catalog was frozen. Online RLOO sampled four completions per task and used **GPU-verified functional correctness only** as reward. A Docker outage in the original run beginning around batch 38 produced 2,027 confirmed infrastructure failures and suppressed optimizer updates; the experiment was restarted as a separate on-policy V6 branch from the last clean checkpoint. The report evaluates one frozen recovered-V6 adapter; it does not assert the full planned 125-batch training was completed.

**Comparator adapters** (SHA-256 identifiers reported by the benchmark):
- SFT: `bfa4e2aeb12ebb7c47e70af11a7761509b044f618f218bd4829624c3e1942c9e`
- Earlier RL pilot: `e6000cc69c3824ee8a4761c12c89982d28aced5d98dace4d53eeff87b6f8e8ba`
- Recovered V6 RL: `58cb387f3be7bc49c0eeb742caa234409ab390fa63317aa5da460a616d5c4704`

The benchmark used 50 development tasks excluded by exact canonical hashes from the locally curated SFT/RL training inputs, but they were **not demonstrated to be independent of upstream foundation-model pretraining**, nor were semantic near-duplicates ruled out. Each model produced one candidate per task (not an estimate of stochastic multi-sample pass@k). The local arms were run with a maximum of 4,096 generated tokens; GPT-6 candidates were prepared through a separate ChatGPT workflow, and its actual decoding budget was not exactly matched. The GPU evaluator checked numerical correctness; it **did not benchmark kernel latency or throughput**.

## Results

| Arm | Correct / 49 | Observed correctness | Wilson 95% interval |
|---|---:|---:|---:|
| GPT-6 (interactive external comparator) | **44** | **89.8%** | 78.2%–95.6% |
| Local DrKernel SFT | 5 | 10.2% | 4.4%–21.8% |
| Local earlier RL pilot | 4 | 8.2% | 3.2%–19.2% |
| Local recovered online RLOO | 4 | 8.2% | 3.2%–19.2% |

There was one shared unscored task, `dev-ac1742d898bc`, reported as `missing_or_ambiguous_worker_result` for all four arms.

**Paired comparisons (49 common scored tasks):**
- GPT-6 vs SFT: 39 GPT-6-only successes, zero SFT-only successes; absolute difference **+79.6 pp**; exact McNemar p **3.64 × 10⁻¹²**.
- GPT-6 vs pilot RL: 40 GPT-6-only successes, zero pilot-only successes; difference **+81.6 pp**; p **1.82 × 10⁻¹²**.
- GPT-6 vs recovered RL: 40 GPT-6-only successes, zero recovered-only successes; difference **+81.6 pp**; p **1.82 × 10⁻¹²**.
- Recovered RL vs SFT: three RL-only successes and four SFT-only successes; observed difference **−2.0 pp**, reported paired bootstrap 95% CI **−12.2 to +8.2 pp**. This does **not** demonstrate an RL improvement.

**Generation-budget sensitivity:** At 2,048 tokens, SFT/pilot/recovered RL achieved respectively 2/49, 1/49, and 4/49 correct; at 4,096 tokens they achieved 5/49, 4/49, and 4/49. Truncated outputs fell from 19 to 1 (SFT), 14 to 5 (pilot), and 16 to 4 (recovered). Accordingly, the shorter-budget apparent advantage for RL was not robust to longer generations.

## Interpretation and limitations

1. **Large observed capability gap:** The GPT-6 candidate set overwhelmingly outperformed all three local adapters on these development problems under the trusted evaluator. This is a strong *within-sample* finding.
2. **No demonstrated benefit from the evaluated RL procedure:** Recovered online RLOO did not outperform the SFT checkpoint at 4,096 tokens. The result is inconclusive about smaller true effects, the base DrKernel-8B model, or alternate RL methods.
3. **Protocol asymmetry and leakage risk:** The GPT-6 arm was generated interactively, after some earlier local results were already discussed, with unmatched sampling/inference compute and no proof of upstream pretraining-disjointness. It must not be presented as a fully blinded or compute-matched frontier-model leaderboard.
4. **No performance optimization conclusion:** Rewards and benchmark outcomes established correctness only. No latency/speedup comparison against PyTorch, `torch.compile`, or between successful kernels was conducted.
5. **Limited sample and oracle scope:** 49 scored tasks are a convenience development set; one shared evaluator ambiguity indicates task-level infrastructure limitations. Torch/Triton numerical-test coverage and task representativeness require independent review.
6. **Infrastructure lesson:** Missing Docker evaluations must halt an online-RL run rather than be recorded as completed unscored batches. The recovery branch was created to preserve checkpoint ancestry and avoid improperly treating stale samples as on-policy updates.
7. **Missing foundation control:** The unmodified DrKernel-8B base model was not evaluated in the final head-to-head. Consequently the effects of SFT relative to the original foundation are unknown.

## Conclusion

The specific PY//NOVA SFT + correctness-only online-RLOO pipeline did not demonstrate generalization gains over its SFT baseline on the evaluated development set and remained dramatically below an interactive GPT-6 comparator. Discontinuing this research direction is a reasonable resource-allocation choice. **It would be scientifically unjustified to conclude that no local model, architecture, compute budget, or training strategy could ever approach GPT-6.**

## Reproducibility / archival status

The task export was identified by SHA-256 `6964f6861a7c624ea535200dcab007d25a689a77744d5e21d0a8f50ebd3dfe1f`. Benchmark scripts, frozen GPT-6 candidates, console-derived local model reports, and a reconstructed summary of the user-provided GPT-6 results are stored in the separate closeout evidence bundle. Full WSL-only benchmark directories, run logs, training lineage, optimizer states, and model weights must be archived from the workstation; they are **not** all present in this Git commit. Model weights and environments should not be added as ordinary Git objects.

**Data provenance:** local outcomes and paired statistics are transcribed/extracted from the WSL benchmark console outputs supplied on 6–7 December 2026. No independent rerun or audit of the full underlying CUDA-evaluator result files has been performed for this report.

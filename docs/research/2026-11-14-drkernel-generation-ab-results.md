# PY//NOVA research log — Dr. Kernel-8B overnight generation A/B

**Execution:** 2026-11-13/14 (WSL, RTX 5080)  
**Evidence status:** Operator-reported completed logs and summary; raw files remain on local machine and are not in GitHub.  
**Generator implementation:** [training/v47_generation_ab.py](../../training/v47_generation_ab.py), version v47_generation_ab_v1  
**Research branch:** draft PR #39 feat/v47-sft-dataset-preparation; **not** PR #38, #40 or #41.  
**Inference model:** hkust-nlp/drkernel-8b, pinned revision 990fe42cd4970686b50d9e84f25043270618ed7f, runtime NF4  
**No generated candidate code executed or benchmarked. No model training and zero positive SFT examples.**

## Question and protocol

Does adding explicit numerical/layout requirements to the same original ModelNew code-to-code task prompt improve **static source-structure completion**, without changing the model?

- Sampling frame: audited 8,071 train-only, unpaired recovered reference prompts, with **8,070 unique task groups** after deduplication.
- Choose 256 distinct tasks: 64 in each quartile of source-prompt *character length*, deterministic seed 20261114. The sample is not a uniformly random sample of all task types.
- Two prompt arms, each evaluated on the **same task** (256 A + 256 B). **A:** original prompt. **B:** insert the training-side guidance "Preserve the reference's intermediate rounding and overflow semantics; FP16/BF16 operation-order equivalence matters"; preserve shape/dtype/state, noncontiguous/empty/NaN/Inf semantics, avoid copies and silent eager fallback; keep same reference source. Order of A/B randomized within each task.
- Use the same cached pinned model, NF4 quantization, greedy decoding, up to 2,048 new tokens, 8,192 total context-token budget, at most eight wall-clock hours. Model loaded once. Output data are **inert text**.
- For each generation, save raw response bytes plus SHA256, prompt/source identity, arm, length quartile, prompt/generated token counts, stop reason, elapsed time and an **AST-only** test for exactly one top-level ModelNew class with a forward method. This test does not establish runtime correctness or optimization.
- GPU Verification PR #40/#41 exclusively owns candidate curation, trusted reference contracts, reviewed isolated execution, and real benchmark evidence; not invoked here.

## Results from completed operator run

Local output directory: experiments/drkernel-generation-ab-20261113T235127Z

The log ended with a "final" summary, and 512 lines in results.jsonl; the shell reported a completed nohup process (not an error). Elapsed time from the log was ~385 minutes (6.4 hours); the eight-hour cap was not reached. The run did not include scheduled sleep/idle intervals.

| Result | A: original prompt | B: numerical/layout prompt |
|---|---:|---:|
| Generations | 256 | 256 |
| **Structural ModelNew passes** | **150 (58.59%)** | **188 (73.44%)** |
| Missing unique ModelNew | 63 | 30 |
| Token limit (2,048) | 34 | 30 |
| Python syntax error | 9 | 8 |
| EOS-stopped responses | 222 | 226 |
| Length-stopped responses | 34 | 30 |
| Median generated tokens | 1,232.5 | 1,175.0 |
| Verified GPU correctness | Not tested | Not tested |
| Positive optimization SFT labels | 0 | 0 |

**Descriptive difference:** B had **38 more structural passes out of 256 paired tasks**, a **+14.84375 percentage point** improvement in the marginal structural-pass rate and a **25.3% relative increase** (188/150 - 1). The "missing unique ModelNew" status dropped by **33** (63 to 30, a 52.4% count reduction).

These are **marginal counts**. They cannot tell which individual pairs improved or regressed. A paired contingency table, exact McNemar test, and cluster-by-task bootstrap difference interval must be recomputed from the original results.jsonl; see the read-only [paired analyzer](../../training/v47_generation_ab_analysis.py). Do **not** present a paired significance value until the actual paired outcomes have been inspected.

## Interpretation and limitations

1. Stronger, explicit prompt instructions were associated with **better AST-only output-interface adherence** in this paired experimental sample. The effect may reflect generic instruction reinforcement rather than specifically superior numerical reasoning.
2. It is **not known** whether either arm yields more correct CUDA/Triton kernels. In particular, statements about intermediate rounding in an LLM prompt do not prove generated FP16/BF16 arithmetic respects PyTorch semantics.
3. Syntax/structure can be gamed by boilerplate ModelNew with a dummy forward. Count such solutions as a *static structural pass only*, not evidence of task solving.
4. Generation text was limited to 2,048 new tokens; this likely causes some censored examples. A larger token budget is a separate follow-up experiment, not a re-labeling of truncated outputs.
5. The source dataset may contain near duplicates across splits that exact AST matching misses. Hold out 405 validation and 439 test tasks and quarantine near-duplicate groups before training or real generalization claims.
6. The four character-length strata are a proxy for task difficulty, and evaluation was on one model, one GPU and one chronological session. No second model, independent hardware replication or blinded semantic assessment.
7. No GPU execution or Dr. Kernel contract verification was performed; PR #41 benchmark/curation and PR #38 RL development were not modified.
8. The raw output JSONL, individual response files, manifest and run summary were **not** uploaded to GitHub; reproduce local paired statistics before publishing inferential claims.

## Reproduce the paired analysis locally

From the PR #39 worktree after fetching the latest branch:

    python -m training.v47_generation_ab_analysis \
      --run experiments/drkernel-generation-ab-20261113T235127Z \
      --output experiments/drkernel-generation-ab-20261113T235127Z/paired_analysis.json

The analyzer checks output hashes, per-task identities, manifest model/revision and summary totals; computes counts of both-pass/A-only/B-only/neither, exact two-sided paired McNemar/binomial p, and paired task bootstrap CI for the B-A structural-pass percentage-point difference, including quartile and randomized first-arm stratification. It never imports a generated candidate or produces a training reward.

**Next research decision:** Use pair-level improvements/regressions to identify *prompt/interface* failure modes, then ask the separate GPU Verification chat to evaluate a small, explicitly reviewed and diverse candidate subset if needed. That would require coordination and must not replace independent source approvals or evidence contracts.

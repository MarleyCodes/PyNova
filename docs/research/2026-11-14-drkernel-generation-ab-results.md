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

## Completed paired analysis — 2026-11-14

**Evidence status:** The operator ran the read-only paired analyzer on the original local experiment directory and provided the resulting JSON. The statistics below are transcribed from that output, not independently recomputed from the raw `results.jsonl` in GitHub. CPU analyzer tests passed: **6/6** (`tests/test_v47_generation_ab_analysis.py`). Analysis ran with repository commit `c34bf3ce3f82e026574600992a1ce47e42b269ce`.

**Analysis output state:** `status: generation_structure_only_no_execution`; **256 planned/completed pairs, 512 completed generations, 0 incomplete pairs**. The pinned model is still `hkust-nlp/drkernel-8b` revision `990fe42cd4970686b50d9e84f25043270618ed7f`; **no weight updates, fine-tuning or RL training occurred**.

| Paired outcome | Number of tasks |
|---|---:|
| Both A and B pass the structural check | 120 |
| A passes, B fails | 30 |
| B passes, A fails | 68 |
| Neither passes | 38 |
| **Total matched tasks** | **256** |

Therefore A passes `120 + 30 = 150` tasks (58.59375%) and B passes `120 + 68 = 188` (73.4375%). The paired difference is **B − A = +14.84375 percentage points**. On the discordant pairs (30 vs 68), the analyzer reported an **exact two-sided McNemar p = 0.00015615831700632916** and a **paired task-bootstrap 95% interval of [+7.8125, +22.265625] percentage points**. These inferential statistics are exploratory and conditional on the sampled tasks; a significant structural result is **not** a correctness or performance result.

### Prompt-character-length quartiles (64 pairs each)

Quartiles are numbered 0 (shortest source prompt) through 3 (longest). Each row is an exploratory subgroup result, not evidence of a confirmed interaction.

| Quartile | A structural passes | B structural passes | B − A (pp) | Exact McNemar p | Paired bootstrap 95% interval (pp) |
|---|---:|---:|---:|---:|---|
| 0 | 33/64 (51.56%) | 49/64 (76.56%) | +25.00 | 0.002494 | [+10.94, +39.06] |
| 1 | 36/64 (56.25%) | 45/64 (70.31%) | +14.06 | 0.136046 | [−3.13, +31.25] |
| 2 | 40/64 (62.50%) | 48/64 (75.00%) | +12.50 | 0.168638 | [−3.13, +28.13] |
| 3 | 41/64 (64.06%) | 46/64 (71.88%) | +7.81 | 0.332306 | [−4.69, +20.31] |

B's structural benefit was numerically larger on shorter source prompts, but the quartile contrasts were not pre-established as confirmatory interaction tests. The subgroup p-values were not adjusted for multiplicity.

### Generation order strata

| Which arm generated first | Matched pairs | A passes | B passes | B − A (pp) | Exact McNemar p | Paired bootstrap 95% interval (pp) |
|---|---:|---:|---:|---:|---:|---|
| A first | 141 | 84 (59.57%) | 101 (71.63%) | +12.06 | 0.030029 | [+2.13, +21.99] |
| B first | 115 | 66 (57.39%) | 87 (75.65%) | +18.26 | 0.001914 | [+7.83, +28.70] |

B's structural pass rate was higher in both randomized order strata, but the two strata are parts of the **same single-GPU/session experiment**, not independent replications.

### Local input identity and analysis reproduction

The analyzer recorded these SHA-256 checksums for the original local inputs:

| Input file | SHA-256 |
|---|---|
| `manifest.json` | `d11dabe08e0613b95a2b0f98c3cbbab0d63ccfd62de979ee5bee9c77ac97ebc7` |
| `results.jsonl` | `e61c79cdb7c4f56f898135ed7bc7b58a99b89cb1f6336afc47fb70351b5e53f6` |
| `summary.json` | `c66c5d49044784aacfcb278c7b8c6616409a70d08be6ae8a566d0abbd2560281` |

Source artifacts remain locally under `experiments/drkernel-generation-ab-20261113T235127Z`; this Markdown report preserves **the statistics and input identities**, not the complete 512 response files or generated analysis JSON. To regenerate the report on the operator machine, use the command below with `--output` set to a new immutable filename.

**Research decision:** Keep **prompt B as the preferred generation-structure prompt** for the next controlled evaluation, while preserving A as the frozen comparator. This does not imply B kernels are numerically correct, performant, safe to execute, or eligible for positive SFT labels; those conclusions require separately approved independent verification. This experiment **changed prompting, not Dr. Kernel weights**.

## Interpretation and limitations

1. Stronger, explicit prompt instructions were associated with **better AST-only output-interface adherence** in this paired experimental sample. The effect may reflect generic instruction reinforcement rather than specifically superior numerical reasoning.
2. It is **not known** whether either arm yields more correct CUDA/Triton kernels. In particular, statements about intermediate rounding in an LLM prompt do not prove generated FP16/BF16 arithmetic respects PyTorch semantics.
3. Syntax/structure can be gamed by boilerplate ModelNew with a dummy forward. Count such solutions as a *static structural pass only*, not evidence of task solving.
4. Generation text was limited to 2,048 new tokens; this likely causes some censored examples. A larger token budget is a separate follow-up experiment, not a re-labeling of truncated outputs.
5. The source dataset may contain near duplicates across splits that exact AST matching misses. Hold out 405 validation and 439 test tasks and quarantine near-duplicate groups before training or real generalization claims.
6. The four character-length strata are a proxy for task difficulty, and evaluation was on one model, one GPU and one chronological session. No second model, independent hardware replication or blinded semantic assessment.
7. No GPU execution or Dr. Kernel contract verification was performed; PR #41 benchmark/curation and PR #38 RL development were not modified.
8. The raw output JSONL, individual response files, manifest and run summary were **not** uploaded to GitHub. The operator-reported paired analysis is now recorded above with its input hashes. Re-run against those original local files before any external publication or independent audit.

## Reproduce the paired analysis locally

From the PR #39 worktree after fetching the latest branch:

    python -m training.v47_generation_ab_analysis \
      --run experiments/drkernel-generation-ab-20261113T235127Z \
      --output experiments/drkernel-generation-ab-20261113T235127Z/paired_analysis.json

The analyzer checks output hashes, per-task identities, manifest model/revision and summary totals; computes counts of both-pass/A-only/B-only/neither, exact two-sided paired McNemar/binomial p, and paired task bootstrap CI for the B-A structural-pass percentage-point difference, including quartile and randomized first-arm stratification. It never imports a generated candidate or produces a training reward.

**Next research step:** With prompt B frozen as the stronger *structural* generator, use verified evidence from the separate GPU Verification PR #40/#41 track to determine whether its outputs actually preserve semantics and improve performance. Do not import these AST-only outputs as SFT positives or use the structural rate as an RL reward. Preserve A as a matched, frozen comparator and never bypass independent source approval or evidence contracts.

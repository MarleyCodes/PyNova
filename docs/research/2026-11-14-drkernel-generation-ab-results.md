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

## Professor review alignment — 2026-11-14 (training-side decision)

**Evidence categories:** The paired generation counts, confidence interval and p-value above are **operator-reported local analyzer outputs**, not an independent reanalysis of the raw dataset. The A/B model weights were frozen. The earlier `drkernel:5520:turn2` candidate has reported local correctness/timing evidence owned by Dataset's PR #42/#43; it is **historical-candidate evidence, not a generator A/B result or verified SFT promotion**. A/B GPU correctness remains **unmeasured**; positive Dr. Kernel SFT labels remain **zero**.

**Selection ownership:** The Dataset chat owns the proposed **four matched A/B pairs, one per source-prompt character-length quartile**, for a feasibility-only development diagnostic. Training must **not** independently create the previously suggested 20-pair pilot. As of this GitHub review, **no published four-pair selection manifest or IDs were found** on PR #39 or Dataset PRs #40–#43; an uncommitted local manifest may still exist. Preserve an existing Dataset freeze if found and coordinate a **single shared manifest**, rather than selecting replacement tasks. The new [read-only v48 exporter](../../training/v48_frozen_ab_export.py) does not perform task selection; it requires a Dataset-owned manifest and fails closed without one.

### Dataset PR #44: one selection authority and its actual manifest format

Dataset has now published [PR #44](https://github.com/MarleyCodes/PyNova/pull/44), implementing read-only frozen A/B intake. The **actual** original local selection is `selection.json`, NOT the previously proposed `pynova_dataset_ab_feasibility_selection_v1` schema. **No original selection.json was found in the operator's `~/projects` search**; the Dataset report says it must be recovered, not reconstructed as a new sample.

The Dataset-owned manifest uses `experiment` (exact local path), `seed: 2026111401`, `purpose`, `training_eligible: false`, and four ordered `pairs`. Each pair has `pair_index`, `quartile` (0–3), `task_id`, `reference_sha256`, and per-arm `A`/`B` records containing `key`, `status`, `response_sha256`. There is no `schema_version` in Dataset's actual manifest. Dataset's code checks the choice against the original seeded rule `random.Random(2026111401).choice(sorted(indexes_in_each_bin))`, original 512 response bytes, immutable input file hashes and recovered-reference SHA.

**Training-side integration change:** The [v48 inert exporter](../../training/v48_frozen_ab_export.py) has been aligned to this **existing** Dataset schema; it now checks the same original fixed experiment SHA-256 identities and verifies the recorded seed, four pair indexes and exact per-arm keys/statuses/hashes against the frozen 256-pair schedule. It does not write a replacement `selection.json`, sample a new pilot, regenerate outputs, run candidates or change verifier contracts. Tests use a synthetic four-pair fixture to verify the parser and rejection behavior; such tests do not prove the real local selection exists. The release is still blocked until the original local Dataset `selection.json` has been recovered and checked.

### Completed operator-local four-pair inert export — 2026-11-14

**Status: operator-reported local validation, NOT independent reproduction or GPU correctness.** The original Dataset `selection.json` was located at `/home/marley/projects/pynova-evaluations/ab-prompt-pilot-v1/selection.json`; the operator's local SHA-256 calculation was `7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9`, with selector seed `2026111401`. The manifest points to the preserved original A/B run `/home/marley/projects/pynova-sft39/experiments/drkernel-generation-ab-20261113T235127Z` and contains **four paired task IDs**.

The operator ran `training.v48_frozen_ab_export.prepare` in the PR #39 WSL worktree after automatically locating an audited `drkernel_train_prompts.jsonl` whose SHA matched the generation-run manifest. The command reported:

- `EXPORT VERIFIED`
- Export: `experiments/frozen-ab-export-20261114T195123582628Z`
- Pairs: **4**; original arm responses: **8**
- `training_eligible: False`

The exporter checks the original experiment input identities, all original response SHA-256 hashes, the audited prompt-dataset SHA, the deterministic schedule, Dataset's seed and selected pair indexes, original reference/prompt bytes and selected A/B arm records before creating the new inert files. The operator separately ran **15 passing local CPU tests** for the exporter plus A/B analyzer on PR #39 commit `f27dabe`; synthetic tests are not independent verification of real source quality.

**No generated candidate was executed**, no trusted four-task contracts were established, no performance was measured and no SFT/RL target was promoted. This four-task cohort remains **development feasibility only**, not a clean generalization set. The selected task IDs and complete raw artifacts remain WSL-local; they have not been independently inspected or uploaded to GitHub. The immediate handoff is to Dataset PR #44 for exact-source inspection and independent contract specification before any approved isolated execution.

### Dataset PR #44 intake and pre-execution static review — 2026-11-14

**Status and attribution:** The operator reported successfully running the unmodified Dataset `autokernel.ab_pilot_intake` on the original local WSL selection/response/reference files, producing `/home/marley/projects/pynova-evaluations/ab-prompt-pilot-v1/intake-20261114T202833810310Z.json`. Reported outcome: 4/4 frozen tasks, 8 original responses, **5 awaiting source review and 3 structural delivery failures**, `raw_code_executed: False`. Selection SHA-256 remains `7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9`. Task IDs: `drkernel:5026`, `drkernel:2605`, `drkernel:1202`, `drkernel:7202`. This is **operator-reported local validation**, not independent GPU reproducibility or verified correctness.

**New independently reviewable GitHub artifacts:** Dataset's [PR #44 evidence bundle](https://github.com/MarleyCodes/PyNova/tree/feat/pynova-ab-pilot-readonly-intake/docs/research/ab-pilot-v1/evidence) now stores four references, eight frozen A/B responses, the original selection, intake receipt, and SHA-256 manifest as inert text. Dataset froze [four task semantics with 48 declared fixtures](https://github.com/MarleyCodes/PyNova/blob/feat/pynova-ab-pilot-readonly-intake/docs/research/ab-pilot-v1/frozen-contracts-v1.md) at commit `c2e304f` **before reviewing any A/B response source**. Its [static source-review report](https://github.com/MarleyCodes/PyNova/blob/feat/pynova-ab-pilot-readonly-intake/docs/research/ab-pilot-v1/static-source-review-v1.md) documents source-level defects in all five AST-passing outputs and marks them **review-excluded**, including potential out-of-bounds pointer arithmetic. These findings **do not constitute executed numerical failures**; neither independent GPU correctness nor performance has been measured. No positive training examples, repairs or RL rewards were promoted.

**Training decision:** Keep all eight originals frozen; report all structural failures and review exclusions in the complete four-task/eight-response denominator; **do not execute or promote the five reviewed outputs**. Dataset owns CPU-only fixture/oracle preflight, contract versioning and any future exact-source approval. Training next awaits genuinely executable, independently verified `ModelNew` candidates and a clean final-generalization set; it does not infer that A/B structural uplift improved GPU correctness.

### Trusted-oracle GPU preflight complete (operator report + matching Dataset GitHub receipt)

On **2026-11-14**, the operator fetched Dataset PR #44 in a separate worktree and ran all relevant CPU tests and a fresh *trusted PyTorch only* RTX 5080 oracle preflight under unchanged precomparison contract. Local report: **50 CPU tests passed**, **48/48 GPU trusted-oracle cases passed**, **0 trusted-oracle failures**. The new immutable local preflight output is `/home/marley/projects/pynova-evaluations/ab-prompt-pilot-v1/oracle-preflight-rtx5080-v2-20261114T212409562572947Z`.

Provenance: operator-reported manifest hash `3141faf33e09cbb16f247aabf13ac416bf92cc2bdd9255bd1906c1a6a01018f9`; event hash `04e20a05c27e052d5d02d319c7691cf140e1413d6215c7038cabf44a85bdd0f9`. These exact hashes and counts also appear in [Dataset's versioned v2 summary](https://github.com/MarleyCodes/PyNova/blob/feat/pynova-ab-pilot-readonly-intake/docs/research/ab-pilot-v1/oracle-preflight-rtx5080-v2/summary.json), committed in PR #44 at `536756b`. Its original 47/48 v1 run was separately preserved; the sole failure was a *trusted harness hashing defect* involving a singleton strided FP16 tensor, fixed in Dataset's byte-digest path with regression tests. The version string inside the preflight receipt remains `pynova_ab_trusted_oracle_preflight_v1` because it identifies the receipt **schema**, not the immutable run version; directories distinguish v1 and v2.

**Interpretation:** These are trusted-oracle fixture/harness readiness results, not independent numerical correctness or measured speed of any model-generated `ModelNew`; `raw_candidate_executed=false`, `benchmark_executed=false`, `training_eligible=false`. Static review in Dataset PR #44 excludes all **five structurally deliverable original outputs**, and the other three original outputs failed structural delivery. No correctness-only SFT, verified repair SFT, optimization-positive target or execution RL reward has been promoted. This pilot is finished as an intake/source-review and oracle feasibility milestone, **not** a successful generator-correctness comparison. Next evidence must come from *new independently specified candidate verification*, a representative prospectively frozen evaluation design, and clean train/final-test separation; Dataset owns trusted contracts and execution.

### Variable-renamed AST cross-split check — local operator report, 2026-11-15

The operator fetched PR #39 at `46c78c0` and ran `training.v49_alpha_ast_overlap` over the pinned 8,920 recovered references (source SHA-256 `7702d8d5f7f5f3264d5826afaac16f295a1cf5f9d2f890cbd7ea9e034f097839`). **Six synthetic tests passed**, followed by a local report of **zero alpha-renamed AST cross-split groups or records** and **zero parse failures**. Source split counts remained train **8,076**, validation **405**, test **439**. Report saved to `experiments/alpha-ast-overlap-20261115T115426154286451Z.json` in the operator's `~/projects/pynova-sft39` worktree. No holdout was modified and no source code executed.

**Evidence boundary:** This is one transparent, exact-normalization heuristic; absence of a match does **not** show absence of semantic near-duplicates, restructured equivalents, overlapping computation patterns, external benchmark exposure or pretraining exposure of `hkust-nlp/drkernel-8b`. The audit does not certify clean generalization or authorize SFT/RL. Next training-owned audit will use independently reported lexical near-duplicate candidate retrieval, still review-only, while Dataset independently owns all verifier contracts and GPU execution.

### Token-shingle cross-split near-overlap findings — operator report, 2026-11-15

The operator ran the pinned, read-only `training.v50_token_shingle_overlap` on all **8,920** recovered references, SHA-256 `7702d8d5f7f5f3264d5826afaac16f295a1cf5f9d2f890cbd7ea9e034f097839`, after **13/13** v49/v50 synthetic local tests passed. The scan used 7-token shingles, Jaccard threshold **0.75**, at least 5 shared less-common held-out shingles, and excluded 195 highly frequent boilerplate shingles (posting length above 64). It retrieved/compared **302,824** candidate pairs, flagging **175 potentially similar cross-split pairs**. All **844** validation/test records were indexed, with **0** too short, **0** train too short and **0** tokenization errors. The diagnostic did not execute reference code or alter any split.

**Incomplete review listing:** The original operator output requested `--max-report 100`, and its report is marked `similar_pairs_truncated: true`. The on-disk original report is `~/projects/pynova-sft39/experiments/token-shingle-overlap-20261115T120409399098727Z.json`. The highest displayed similarity is **0.912** (`drkernel:5544` vs `drkernel:5620`); other top IDs were operator-reported but are *not* reviewed for semantic equivalence.

**Interpretation:** These are **heuristic lexical candidates**, not 175 confirmed same-semantics examples, and not an estimated leakage prevalence or statistical false-positive rate. A negative variable-renamed exact AST test (v49: 0 matches) is compatible with partial token similarity (v50: 175 candidates). The number **302,824** is a filtered retrieval pool rather than an exhaustive denominator for all cross-split pairs. Identifiers and string literals are normalized; near-duplicate boilerplate and different computations can cause false matches; removal of high-frequency shingles and fixed token windows can cause misses. Pretraining contamination of the frozen `hkust-nlp/drkernel-8b` remains unknown.

**Next gate:** Materialize a separate **complete** read-only v50 listing (set `--max-report` above 175; retain original report) and inspect representative top source pairs and split/group relationships **as inert text** against the original pinned reference corpus. Record overlap types, distinct task groups and whether semantics appear equivalent before declaring independent validation/test splits. **Do not** drop, shuffle, reassign or train on records yet; preserve declared holdouts, and decide an explicit versioned contamination policy first. No correctness-only SFT targets have been promoted.

### v50 complete token-overlap review and initial source comparisons — operator report, 2026-11-15

**Complete local report** `experiments/token-shingle-complete-20261115T120759404453846Z.json` holds **all 175** heuristic Jaccard ≥0.75 cross-split pairs (`similar_pairs_truncated=false`), rather than only the top 100 in the initial report. Corpus checksum and all scanning parameters were unchanged: 8,920 references, 844 held-out indexed, 0 short/parse-error cases, 302,824 filtered candidates examined. Pair distribution: **112 train–test**, **61 train–validation**, **2 validation–test**. Involved unique IDs: **138 train, 27 validation and 35 test**, i.e. **62 distinct held-out references (~7.3% of 844) flagged by this specific heuristic**, **not** verified contamination prevalence. No data changed or code executed.

The first five **operator-printed source diffs** show high structural similarity with semantically meaningful operator differences, e.g. `drkernel:5544` (train) versus `5620` (test), `torch.isinf` versus `torch.erf` (similarity 0.912); `8075` versus `7868`, `torch.argmin` versus `torch.sum` (0.883); `7014` versus `8798`, `torch.expm1` versus `torch.minimum` (0.868); `3077` versus `5354`, `torch.count_nonzero` versus `torch.erf` (0.865). Reported task group IDs were different for each of these five examples. **These differences cannot be treated as equivalent functional tasks.** They do indicate shared code templates that could make an otherwise held-out transformation easier if analogous training sources are available.

**Research implications:** The original v47 exact source/AST screen and v49 variable-normalized exact AST screen both returned zero collisions; this is logically compatible with v50's **partial structural similarity candidates**. No conclusion follows about Dr. Kernel-8B pretraining contamination or transferable optimization correctness. First classify the complete 175 pairs by source-level semantic structure/forward operator changes and review high-similarity representatives; document a prospective group/template-based training exclusion or holdout policy **before SFT**, preserving original splits and retaining all post-hoc diagnostics for audit. For strong *independent* final capability claims, develop a newly frozen, execution-verified external/generalization set and avoid tuning on the current inspected original test split. No rows should be silently discarded or promoted on the basis of v50 alone.

### Full-forward call-sequence review of all 175 v50 pairs — operator report, 2026-11-16

The operator compared `Model.forward` AST call sequences for **all 175** complete v50 token-shingle pairs, with the original pinned corpus re-hashed. Exactly **4 pairs have identical forward call sequences**, **171 do not**, and **0 pairs share an existing `task_group_id`**. This secondary diagnostic reported `experiments/v50-forward-review-20261116T220947739638Z.json` locally; matching calls alone are not proof of complete semantic equivalence because constructor state, arguments, constants, shapes and arithmetic may differ.

A further operator source-diff review of those four pairs (local artifact `experiments/v50-four-pair-manual-review-20261116T222336261937Z.txt`) found:

| Train upstream task | Original held-out task | Source-level assessment |
| --- | --- | --- |
| `drkernel:1137` | `drkernel:775` (test) | Same `self.linear(x) → torch.argmax(dim=1)` computation, but initialization differs: linear output width **512 vs 64** and parameter names differ |
| `drkernel:1017` | `drkernel:727` (test) | Same `F.softplus(x)` forward expression; example input shapes **64×128 vs 32×128** |
| `drkernel:2532` | `drkernel:957` (validation) | Same `F.softmax → torch.log` forward body; example input shapes **1×10 vs 10×5** |
| `drkernel:658` | `drkernel:924` (test) | Same `torch.relu → torch.sqrt` forward body; example input shapes **64×128 vs 1×4** |

**Scientific interpretation:** Three have identical displayed forward computations but different example shapes, and one uses the same parameterized computational template with different constructed layer size. This is more concrete evidence of **template overlap** between original splits than mere high lexical similarity, even though they are not necessarily identical fully configured tasks. **Different task-group IDs did not protect against such structural overlap.** The other 171 pairs can still share reusable template fragments or equivalent arithmetic despite differing call sequences; they have not been manually classified.

**Conservative training-side policy proposal, not yet applied:** Preserve all existing train/validation/test IDs and source bytes. Create a checksum-bound *advisory*, versioned future-training quarantine set of the **138 distinct original train IDs** involved in any of the 175 v50 cross-split pairs (112 train–test pairs, 61 train–validation pairs, 2 validation–test pairs), including the four strongest manually reviewed train counterparts. This is ~**1.71%** of the 8,076 original train references. Exclusion from eventual SFT requires an explicit curator/training-manifest decision and can be examined by sensitivity analysis; it does not mean 138 proven semantic duplicates and does not retroactively rewrite split memberships. The original 62 held-out flagged IDs retain their original assignments; a **new never-tuned external final test** is still needed for strong model generalization claims. Until then, use these older validation/test splits only for exploratory development diagnostics, not as an untouched final evaluation. No verified SFT-positive label is created by this research.

### v51 advisory quarantine and v52 train-only verification-acquisition cohort — operator-reported 2026-11-16

The operator locally constructed an inert, checksum-linked **v51 train-only advisory exclusion proposal** at `experiments/v51-quarantine-proposal-20261116T222617144187Z.json`, covering **138 train reference IDs** with potential v50 template similarity to **62** held-out source IDs; original splits are unchanged, no exclusion actually applied to the recovered corpus, and no model training started. Its inputs were the complete v50 pair report and the AST forward-call review of four strongly overlapping pairs. These are diagnostic exclusions *for future training-manifest design*, **not 138 demonstrated semantic duplicates**.

The operator then locally froze **12 training-source task IDs** in the new manifest `experiments/v52-verification-acquisition-20261116T222918630718Z.json` with reported SHA-256 **`1751ab45790a1eed6669011cb403433082c2fc28ce10e145b7f1ad0d0ffb2835`**, deterministic sampling seed `20261116`. Sampling frame: **7,684** eligible audited train prompts after excluding the 138 advisory IDs and 256 original A/B task IDs, accounting for overlapping exclusions; three independently sampled tasks per prompt-length quartile:

| Quartile | Upstream source IDs (not generated kernel candidates) |
| --- | --- |
| Q1 | `drkernel:6016`, `drkernel:1317`, `drkernel:2285` |
| Q2 | `drkernel:8430`, `drkernel:7968`, `drkernel:270` |
| Q3 | `drkernel:692`, `drkernel:8150`, `drkernel:3048` |
| Q4 | `drkernel:584`, `drkernel:8806`, `drkernel:2440` |

The user-provided local command reported **12 distinct source IDs and task groups**, zero verified targets, zero candidate execution and `training_eligible=false`. The **manifest itself has not been independently inspected through the repository**; SHA and source identity are operator-reported until a separately verified inert reference packet is provided. The four quartiles stratify **source length**, not operator family, correctness difficulty, or representative task taxonomy. This is a **future SFT target-acquisition feasibility pool**, not proof of availability of 12 valid optimized targets, not a model performance sample and not a new final held-out set.

**Proposed handoff:** Verify manifest and reference byte identities against the pinned `references.jsonl`, prepare a 12-source *inert text-only review packet*, and have GPU Verification independently inspect the original `Model` semantics, admissible domain/constructor/state and trusted test contracts **before any generated candidate source is used to adjust those contracts**. Treat this as a new protocol, not an expansion/reselection of Dataset PR #44's completed four-pair feasibility pilot. Neither PR #39 nor its acquisition manifest grants candidate execution approval or SFT-label promotion. Keep the 405/439 existing validation/test references outside training, retain the stricter held-out/template policy as a versioned independent decision, and build a separate prospective final evaluation set.

### Final generalization evaluation set — separate proposal, NOT yet assembled

Do not reassign or rewrite the historical 8,076/405/439 split or 256 A/B selections. Build a **new versioned final-evaluation manifest** with freshly authored, independently specified workloads or audited sources **outside known Dr. Kernel, cudaLLM and related specialist-training ancestry**. Capture source, author/date, derivation/license, operator family, tested input contract, task-group/family identity and independent reference hash. Quarantine conflicts and unresolved lineage to a separately versioned exclusion set.

Before freezing the final protocol, audit exact SHA, AST-normalized source, identifier-normalized structure, operation graphs/template ancestry, input signatures and near-duplicate family relationships against all recovered references, cold-start trajectories, known Dr. Kernel/cudaLLM source families, local generated/repair traces and all evaluation exposures. Cross-check upstream IDs/repositories and document **known vs uncertain** checkpoint exposure. A negative exact-AST check **does not** rule out semantic duplication, and the released Dr. Kernel checkpoint cannot be made clean by locally resplitting tasks. Final-test tasks, outputs, repairs and feedback must be unavailable to SFT, RL, retrieval, prompt tuning and model selection; evaluate **once after the protocol is frozen**. No independent final set, sample size or generalization result is claimed yet.

### Versioned verifier → training evidence handoff — proposal pending agreement

Propose a verifier-owned, non-executable receipt `pynova_verifier_training_evidence_v1` with a stable record ID, task/group/split/exposure classification, reference and candidate hashes, model/generation ancestry, contract/harness/container hashes, environment and CUDA/timing policy, independent input-suite identifiers and tolerances, approved exact-source snapshot, explicit approval status, raw-evidence digest(s), evaluator status, and separate nullable fields below. The Dataset owner defines and signs off on the authoritative receipt; this training branch must not modify PRs #40–#43 or reinterpret their raw formats.

| Independent evidence class | Required evidence | Permitted training claim |
|---|---|---|
| **Verified implementation** | Approved complete `ModelNew`, admissible train partition, independent configured correctness suite, provenance, reviewer/curation decision | Correctness-only SFT target; **need not beat `torch.compile`** |
| **Verified repair** | Same task/contract, identified earlier failed proposal, approved new proposal that passes independent tests, linked before/after receipts | Repair SFT target; not automatically an optimization gain |
| **Measured optimization improvement** | Both alternatives correct; matched paired measurements against a declared strong baseline, uncertainty, fresh finalist test and scope | Performance-positive optimization label only when improvement is supported |
| **Unverified / failed / infrastructure error** | Failure stage, identity and raw evidence; preserve unknown vs false | Diagnostics or repair context only; **not** a positive target |

The verifier must own `correctness_verified`, `performance_measured`, `performance_improvement_verified`, the approval decision and immutable receipts. Training consumes **read-only, versioned, independently audited** evidence and then applies provenance, licence, partition and explicit curator gates; it does not promote a label from a source-level static score or a local candidate's historical speedup metadata.

**Go/no-go:** No Dr. Kernel-8B SFT or execution-reward RL until there are valid curated targets and a meaningful separate evaluation set. The first training study, when ready, will compare a **small reversible SFT adapter** against the **frozen Dr. Kernel-8B checkpoint** on executable task correctness and measured speed coverage, with matched task contracts, generation/search budgets and explicit non-regression requirements. Continue using the native `ModelNew` interface consistently for training and inference.

### Reproducible next operator step (no GPU execution)

First locate Dataset's existing frozen selection, if any, and agree on the one shared JSON manifest. Do **not** generate or manually substitute four new IDs. Then from the PR #39 WSL worktree:

```bash
cd ~/projects/pynova-sft39 || exit 1
git status --short
git fetch origin feat/v47-sft-dataset-preparation || exit 1
git switch --detach origin/feat/v47-sft-dataset-preparation || exit 1
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
python -m pytest -q tests/test_v48_frozen_ab_export.py tests/test_v47_generation_ab_analysis.py
# Dataset provides SELECTION pointing at its *already frozen* manifest.
RUN=experiments/drkernel-generation-ab-20261113T235127Z
AUDIT=$(find datasets -maxdepth 1 -type d -name 'v47-sft-audit-*' \
  -printf '%T@ %p\\n' | sort -nr | head -1 | cut -d' ' -f2-)
test -n "$AUDIT" && test -f "$SELECTION" || { echo "Dataset selection/audit missing"; exit 1; }
python -m training.v48_frozen_ab_export \
  --run "$RUN" --dataset "$AUDIT" --selection "$SELECTION" \
  --output "experiments/frozen-ab-export-$(date -u +%Y%m%dT%H%M%SZ)"
```

The exporter checks input hashes; choosing the wrong audited dataset or any changed experiment files fails rather than silently regenerating data.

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


## v52 frozen four-source generation-only milestone (2026-11-17)

The independent Dataset source-fixture freeze is published on PR #49 (commit
`98e43ce`), covering train-only sources `drkernel:6016`, `8430`, `7968`,
and `270`. Its immutable frozen source-fixture receipt SHA-256 is
`33b85b8b314c74b8237010c039cc29c36b7e5d6d7f99578c5f263ed4613c1e2a`.
The 64-case trusted CUDA fixture replay passed, including explicitly accepted
CPU/CUDA GELU exceptional-case divergence at `270-07` for `+Inf`. **This
freeze does not approve GPU candidate execution, benchmark results or SFT.**

Training provides `training/v52_frozen_four_generate.py`: a new
**generation-only, inert-text** four-task pilot, separate from the original
v47 256-pair A/B study and from Dataset's original four-pair pilot. It verifies
the exact frozen receipt, twelve-source handoff ZIP, all four train-only source
byte hashes and the previous prompt B text before loading
`hkust-nlp/drkernel-8b` at pinned revision
`990fe42cd4970686b50d9e84f25043270618ed7f`, using the original NF4,
bfloat16 compute and greedy decoding. It emits a fresh hash-identified
`manifest.json`, four original `prompts/*.txt`, inert
`responses/*.txt`, `results.jsonl` and a summary, without importing or
running the original source or candidate code. The AST-only status is
**structural, not correctness**.

Operator WSL procedure (once the frozen receipt is visible locally):

```bash
cd ~/projects/pynova-sft39
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
git pull --ff-only
python -m pytest -q tests/test_v52_frozen_four_generate.py
python -m training.v52_frozen_four_generate \
  --freeze ~/projects/pynova-v52-contracts/docs/research/v52/frozen-source-fixture-contract-v1.json \
  --packet ~/projects/pynova-evaluations/v52-dataset-contract-handoff.zip \
  --check-only

mkdir -p experiments/v52-frozen-four-generations
python -m training.v52_frozen_four_generate \
  --freeze ~/projects/pynova-v52-contracts/docs/research/v52/frozen-source-fixture-contract-v1.json \
  --packet ~/projects/pynova-evaluations/v52-dataset-contract-handoff.zip \
  --output experiments/v52-frozen-four-generations/run-$(date -u +%Y%m%dT%H%M%S%NZ)
```

No generated Python is permitted to execute here. After review, the exact
candidate text hashes can be proposed for separate Dataset isolated GPU
verification and manual approval. Zero SFT labels exist until then.

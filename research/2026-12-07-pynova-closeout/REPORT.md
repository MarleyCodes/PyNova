# PY//NOVA: A provenance-audited, execution-grounded study of local Triton-kernel generation

**Expanded research closeout and reproducibility protocol — 7 December 2026**  
**Project:** PY//NOVA (previously AutoKernel)  
**Repository:** [MarleyCodes/PyNova](https://github.com/MarleyCodes/PyNova) (private at closeout)  
**Study class:** Exploratory, single-workstation model-development study; *not* a blinded or publication-grade estimate of population-level model performance.  
**Result:** Additional supervised fine-tuning and online correctness-only RLOO did **not** show measurable generalization improvement over the project's own supervised checkpoint on this 49-task scorable development benchmark. A frozen set of in-chat GPT-6-generated candidates outperformed all three local adapters by a large margin. The later V8 experiment added the unmodified DrKernel-8B foundation as a fifth arm and observed **0/50 end-to-end passes**, predominantly because generated text failed source extraction rather than numerical GPU tests.  
**Reproducibility status:** The methodology, principal identities, checkpoint hashes, task selection logic and aggregated results are documented here. **Independent exact execution is not yet possible from this repository alone** unless the WSL-only source corpora, immutable train/run manifests, adapter weights, raw per-candidate results and Docker environment image are additionally archived. See §13–15. Do not equate this detailed report with proof that every artifact has been released.

## 1. Questions, scope and inference

**Long-term objective.** Given a natural-language request or unoptimized Python source, produce a functionally equivalent, faster implementation on an appropriate backend, including parallel CPU or CUDA. This study evaluated the *narrower* problem of generating functionally correct Triton GPU kernels from PyTorch reference programs in the DrKernel \`Model\`, \`get_inputs\`, \`get_init_inputs\` interface, with a generated \`ModelNew(torch.nn.Module)\`.

The study asked (i) whether a curated execution-smoke-checked SFT corpus and online correctness-reward RLOO improve over prior adapters; and (ii) how the resulting local model's one-shot correctness compares on matched task specifications with an external GPT-6 candidate set. **Kernel speed, speedup over PyTorch, throughput optimization, energy consumption and correctness on arbitrary unseen inputs were not established** by the final correctness-only evaluation.

The local baseline for the final paired comparison is **the *additional* SFT checkpoint**, not the original unmodified DrKernel-8B. An unmodified foundation-model control was subsequently run on the frozen 50-task V7 suite as V8; the unmodified checkpoint achieved **0/50 complete harness passes**, but 43/50 responses failed code extraction. The observed end-to-end output gain after SFT cannot be cleanly attributed to newly acquired numerical reasoning ability without diagnosing this extraction failure.

## 2. Research design and timeline

| Stage | Approximate dates (2026) | Evidence / result |
|---|---|---|
| Earlier KernelBook exploration | 12 Nov and earlier | Separate experimental TorchInductor-derived SFT, **not** the corpus underlying the final three-arm comparison |
| Coldstart recovery, source-aware QA and candidate export | 18–20 Nov | Corrected upstream trajectory-feedback parsing; created direct-answer and multi-turn repair SFT targets |
| Local GPU smoke validation and curated SFT pack | 20–21 Nov | 6,060 attempted candidate/reference tests; 4,902 accepted examples; 8,952 training windows |
| DrKernel QLoRA SFT | 21 Nov | Checkpoint \`checkpoint-step-004476\` |
| Small GPU-only RLOO/Dr.GRPO ablations | 24–25 Nov | One-update pilot on 38 tasks; not independent evidence of generalization |
| Task/source ancestry audit and frozen RL catalog | 25–26 Nov | 2,007 distinct SFT parent hashes; 2,000 exact-joined RL parents |
| Original online 125-batch RLOO run | 26 Nov–2 Dec | Docker unavailability contaminated evaluation from batch 38; original run preserved |
| On-policy recovery branch V6 | 2–6 Dec | Reused committed batches 0–37; regenerated subsequent samples and updated adapter using verified Docker preflights |
| Benchmark V6 (2,048 token cap) | 6 Dec | 50 locally disjoint development tasks, 49 paired scored |
| Benchmark V7 (4,096 token cap) | 6 Dec | Same task list, checkpoints, seeds and GPU evaluator |
| Frozen in-chat GPT-6 arm | 6–7 Dec | 50 source candidates; 44/49 passed the GPU correctness harness |

Timeline dates derive from source reports, chat-export logs and artifact names. The exact creation timestamps and final optimizer-update count of the *evaluated* recovered adapter must be taken from its immutable V6 benchmark manifest (§13), **not inferred** from chronological chat messages.

## 3. Machine, software, trust boundary

**Reported training/evaluation machine:** Windows 11 Home with WSL2 Ubuntu; NVIDIA GeForce RTX 5080, 16,303 MiB reported VRAM; NVIDIA-SMI driver 620.67.01 and KMD 621.01 observed on 27–28 Nov 2026. CPU: AMD Ryzen 7 7800X3D; system RAM reported 64 GB. Model worktree: \`~/projects/autokernel-v40\`; Python environment: \`.venv-drkernel\`; Docker Desktop Linux engine 29.9.2 confirmed 2 Dec. Exact *evaluation-day* driver, Python/CUDA/PyTorch/Triton/PEFT/Transformers versions and image ID are not recoverable from the supplied aggregate reports alone.

**Reported environment from earlier project records** (historical, not a verified final-environment lock): PyTorch 2.7.1 with CUDA 12.8 in the DrKernel venv; Transformers 4.57.6; Accelerate 1.15.0; bitsandbytes 0.50.2. Another earlier project environment used PyTorch 2.15.0+cu132/Triton 3.9.0. These must **not** be silently conflated. The exact installed package freeze and Docker image content digest of this benchmark remain required archival evidence.

**Isolation and evaluator.** The V3 worker invokes \`docker run --rm --pull=never --gpus all\` on image \`pynova-gpu-validation:cc-v1\`, with \`--network none\`, \`--read-only\`, \`--cap-drop ALL\`, \`no-new-privileges\`, process/memory/CPU limits (128 PIDs, 10 GB container memory, 4 CPUs), 512 MiB shared memory, a 3 GB \`/tmp\` tmpfs, host-mounted **read-only** candidate/reference/worker files, and a 600-second evaluator timeout in the benchmark script. The CUDA GPU and its driver remain hardware/host attack surfaces; a Docker container is **not** a proof of complete containment. Candidate import and GPU execution were separately acknowledged by the operator.

## 4. Training data: exact provenance and semantics

### 4.1 Upstream sources

**Source A — HKUST DrKernel coldstart trajectories:** [\`hkust-nlp/drkernel-coldstart-8k\`](https://huggingface.co/datasets/hkust-nlp/drkernel-coldstart-8k), approximately **8,920** trajectory records in prior source inventory. These contain PyTorch reference tasks, model-generated candidate code and multi-turn feedback (including compilation/numerical success claims from the *upstream* environment). The project's \`tools/pynova_coldstart_recover_v2.py\` and \`tools/pynova_coldstart_quality_gate_v2.py\` recover candidate/feedback ancestry, repair malformed colon-separated feedback parsing, and distinguish explicit upstream success from final-response-only, timeout-only and speed-only suggestions. They create **direct** positive-answer training examples and **repair** conversations retaining prior candidate/feedback context. Upstream explicitly reported success is **not equivalent** to independent local GPU correctness.

**Source B — Makora:** [\`makora-ai/triton-gpu-latency\`](https://huggingface.co/datasets/makora-ai/triton-gpu-latency), introduced via the separately staged Makora-only release \`~/pynova-corpus-v1/releases/makora-only-v1/\`. The available notes describe PyTorch/Triton targets associated with measured latency. Upstream latency alone is **not** accepted as an independent local correctness guarantee. Named Makora DEV (9 parents) and FINAL (6 parents) identities were protected in the SFT combination.

**Not part of this final SFT pack:** a separate [GPUMODE/KernelBook](https://huggingface.co/datasets/GPUMODE/KernelBook) exploration that produced about 5,335 tokenizer-usable examples from a different staging process; [CUDA-Agent-Ops-6K](https://huggingface.co/datasets/BytedTsinghua-SIA/CUDA-Agent-Ops-6K) was proposed as a future task source, **not established as a contributor** to the curated 4,902-row pack. Distinguish these explorations from the final data lineage.

**Source exposure concern:** the upstream DrKernel-8B model was already specialized using closely related training material, including coldstart data. Recombining these trajectories or splitting them by local parent hashes does not make them novel to the pretrained foundation.

### 4.2 Processing code, selection and counts

The audited transformation chain is:

\`\`\`text
HKUST drkernel-coldstart-8k          Makora triton-gpu-latency
  -> v1 immutable source index         -> Makora-only staged TRAIN/DEV/FINAL
  -> coldstart_recover_v2              |
  -> coldstart_quality_gate_v2         |
  -> v2_release_candidate -------------+
            -> dual_source_qlora_candidate_v1
            -> combined_direct / combined_repair
            -> full_sft_quality_pack_v1
            -> 6,060 Docker smoke evaluations
            -> gpu-pass-qlora-pack-001
            -> accepted_examples.jsonl (4,902)
            -> tokenized_train_windows.jsonl (8,952)
            -> full_sft_window_qlora_v2 -> SFT adapter
\`\`\`

Source scripts in the repository under \`tools/\`: \`pynova_coldstart_recover_v2.py\`, \`pynova_coldstart_quality_gate_v2.py\`, \`pynova_v2_release_candidate.py\`, \`pynova_dual_source_qlora_candidate_v1.py\`, \`pynova_full_sft_quality_pack_v1.py\`, \`pynova_full_sft_window_qlora_v2.py\`. **Do not assume the current GitHub \`main\` equals the exact historical code:** archive the original file hashes or a commit that reproduces every stage.

| Dataset unit | Number | Meaning |
|---|---:|---|
| Combined SFT candidate rows | 10,788 | Direct + repair proposals prior to final GPU acceptance |
| Structural/quality acceptances | 10,783 | QA stage, not GPU-verified positives |
| Historical GPU smoke result records | 6,060 | Selected candidate/reference evaluations |
| Accepted GPU smoke-passing SFT examples | **4,902** | Final supervised targets |
| Distinct accepted reference-parent AST hashes | **2,007** | Independently recounted |
| Packed supervised training windows | **8,952** | Causal LM windows, at most 1,536 tokens |
| Full RL catalog rows | **74,696** | References/task definitions, *not* all validated GPU tasks |
| SFT examples joined strictly to catalog + smoke | **4,857** | Exact parent/reference/source evidence |
| RL parents in conservative frozen cohort | **2,000** | Unique reference tasks for online RLOO |
| Unmatched SFT examples | **45** | 40 differing reference bytes; 5 missing catalog parent |

SFT source composition: **Coldstart repair 3,804**, **Coldstart direct 1,051**, **Makora 47** (sum 4,902). Unique parent hashes *within* groups: 1,891; 1,050; 8 respectively. These group-level unique counts **overlap**, and the union is 2,007. Per-parent frequency: 381 parents with one SFT example, 647 with two, 713 with three, 262 with four, and four with ten (2,007 parents; 4,902 rows).

**Historical data discrepancy:** \`qa_manifest.json\` reports \`number_of_distinct_accepted_parents = 3599\`, while the SHA-matched \`accepted_examples.jsonl\` contains **2,007** distinct \`parent_ast_sha256\` values. Independent recount and exact ancestry join support 2,007. The origin of the manifest inconsistency was not established. **Do not silently correct the original manifest or claim 3,599 actual parents.**

Local historical GPU smoke counts: 4,902 \`pass_inference_smoke\`; 404 \`numerical_mismatch\`; 249 \`state_alignment_unverified\`; 228 \`infrastructure_failure\`; 185 \`candidate_exception\`; 81 \`reference_exception\`; 10 \`worker_report_missing\`; one \`container_launch_failed\`. These sum to 6,060. A smoke pass establishes tested candidate/reference concordance, **not** universal mathematical correctness, independently verified reference semantics, or a confirmed Triton launch.

### 4.3 Windowing, labeling and QLoRA

\`gpu-pass-qlora-pack-001/accepted_examples.jsonl\` contains the retained 4,902 SFT examples. \`tokenized_train_windows.jsonl\` contains 8,952 windows, maximum **1,536 input tokens**, with a nominal **768-token assistant span**. The packing preserves assistant target-token coverage; it does **not** preserve all long conversation context inside every window. Repair histories can therefore be context-truncated.

The supervised trainer \`tools/pynova_full_sft_window_qlora_v2.py\` uses assistant-only causal-LM loss (prompt token labels masked), one window per microstep, optional inverse-square-root source-group loss balancing, and a one-pass shuffled window order. Its **code defaults** (the exact executed settings must be confirmed from \`initial_plan.json\` in the WSL run):

| Setting | Trainer code/default |
|---|---|
| Foundation | \`hkust-nlp/drkernel-8b\` revision \`990fe42cd4970686b50d9e84f25043270618ed7f\` |
| Quantization | 4-bit NF4 with double quantization, bfloat16 compute |
| PEFT | LoRA rank **8**, alpha **16**, dropout **0.05**, \`all-linear\` modules; bias none |
| Memory | SDPA attention, gradient checkpointing with \`use_reentrant=False\` |
| Microbatch / accumulation | 1 window / **2** accumulated microsteps |
| Optimizer | AdamW, weight decay **0.01** |
| Peak LR | **5e-5**, warmup **2%**, cosine schedule down to **10%** of peak |
| Balancing | Per-window inverse-square-root of source-group count (exponent **0.5**) |
| Seed | **20261120** |
| Max context | **1536** |
| Checkpoint frequency | **250** optimizer steps (code default) |
| Training horizon | 8,952 windows / two accumulated steps = **4,476** planned optimizer updates |

The 4,476-step adapter is recorded at \`~/pynova-training-runs/qlora-gpu-pass-20261121T002313Z/checkpoint-step-004476/\`; adapter SHA-256 **\`bfa4e2aeb12ebb7c47e70af11a7761509b044f618f218bd4829624c3e1942c9e\`**. Recorded optimizer-step completion and data sizes agree with one pass over the packed windows, but the live run plan and complete checkpoint audit have not been independently re-read for this report.

## 5. Frozen RL dataset and pilot

The full reference catalog: \`~/pynova-corpus-v2/release-candidate-001/rl/tasks.jsonl\` (**74,696** tasks) with chat-structured \`prompt\` (list of role/content messages), \`reference_python_text\`, \`model_ast_sha256\`, reference input helpers, contract fields, and source parent identities. Most entries were **not** locally GPU executed. Earlier static checks found 74,693 AST-parsable references and excluded named holdout identities; structural readiness is not runtime validation.

\`pynova_existing_gpu_evidence_join_v1.py\` reconciled the 4,902 accepted SFT examples with exact reference bytes, AST parent identity, candidate/source SHA and the 6,060 smoke results: **4,857** strict matched examples, **2,000** parent identities, and 45 quarantined exceptions (40 reference-byte mismatches; 5 absent-parent rows). Seven distinct accepted SFT parents were outside the strict 2,000-parent cohort.

Versioned conservative freeze: \`~/pynova-training-runs/rl-frozen-exact2000-v3/frozen_rl_tasks.jsonl\`; SHA-256 **\`e078ad4b04ba3e336fcd4e10b695a4db25523c85f98431df8bb4e1b7e69115f2\`**. This 2,000-task freeze retains the original role/content prompt and reference; its v3 *freeze metadata* incorrectly marked structured list prompts as missing because it checked for strings. An independent tokenizer audit found **2,000/2,000** structurally valid original chat prompts containing their references; Qwen3 prompt tokens ranged from 117 to 2,911 (median 182, p95 267). The freeze's metadata bug should remain noted when reproducing from historical files.

Prior pilot: exploratory GPU-only grouped RLOO, blended-RLOO and Dr.GRPO ablations on **38 RL-training parent tasks reconstructed from 150 historical pilot responses**, with **four new generations per parent per arm** (152 attempts/model). Of scorable attempts, the best **in-sample** pilot arm attained **32/148** correctness (21.62%) versus the matched SFT checkpoint's **27/148** (18.24%). In-sample conditional kernel speed summaries also changed favorably, but the paired task-cluster bootstrap CI for correctness included zero; these observations **do not establish unseen-task generalization**. Full four-arm results, conditional speed statistics, and the task-selection bias discussion appear in **§19**. Final pilot adapter \`~/pynova-training-runs/rloo-001-gpu-only-retry1/final_adapter/\`, SHA-256 **\`e6000cc69c3824ee8a4761c12c89982d28aced5d98dace4d53eeff87b6f8e8ba\`**.

## 6. Online RL protocol: RLOO and recovery

Original experiment: \`~/pynova-training-runs/rloo-online-exact2000-v1\`. Recovered on-policy branch: \`~/pynova-training-runs/rloo-onpolicy-docker-recovery-v6\`.

**Default parameters in the V4 runner** (the immutable original \`manifest.json\` is the authoritative executed configuration): seed **20261126**; **16** reference tasks per batch; **4** independently sampled implementations per task; **64** planned candidates per full batch; **125** batches for 2,000 tasks; total **8,000** planned candidates; QLoRA AdamW learning rate **1e-6**, weight decay **0.0**, clipping gradient norm to **1**; maximum generation **3,072** Qwen tokens; overall context **6,144**; sampling \`do_sample=True, temperature=1.0, top_k=0, top_p=1.0, repetition_penalty=1.0\`; Docker timeout **600 s**. Each sampled candidate's seed is derived deterministically from the task index and rollout number. QLoRA uses the same pinned DrKernel base, 4-bit NF4/double quantization, bfloat16 compute, SDPA and gradient checkpointing. The prior adapter and AdamW optimizer state are carried across optimizer updates.

**Reward:** 1 iff the candidate passes all trusted numerical GPU checks *and* the static Triton gate; 0 for candidate failures; **undefined/unscored** for selected infrastructure/reference failures and truncated generations. For a fully scored four-candidate group, \`A_i = r_i − (Σ_{j ≠ i} r_j)/3\`. A group with identical rewards has zero useful relative advantage. Groups with missing rewards are excluded, not imputed. The code applies the advantages to per-completion mean token cross-entropy and updates QLoRA parameters once per batch if at least one usable mixed group survives. **A committed batch is not necessarily an optimizer update.**

**Memory safeguards:** V4 optionally excludes a **whole** four-rollout group if any prompt-plus-response sequence exceeds the configured training-memory cap; no partial response truncation during training. V5/V5.1 introduced successive lower caps after CUDA OOM; these retries mean later updates may use selected shorter training groups. Recorded per-batch exclusion lists and limits are needed for exact training replay.

**Evaluator migration:** V3 retained the numerical tests and reward but removed unnecessary \`torch.compile\` and CUDA-graph performance benchmarks from training correctness evaluation; it emitted \`correctness_verified_no_benchmark\`.

**Docker failure:** the original run had **2,027** evaluation records independently confirmed as Docker connectivity failures beginning at **batch 38**. Logs contain \`failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine\`. One example of an unrelated failure was a Triton/MLIR abort (exit 134), so not every missing worker result had the same cause. Original process-level summaries reported 74 done batches but only **38** optimizer updates, with many unscored groups; those were **not** 74 effective RL updates.

**Recovery V6:** \`pynova_recover_onpolicy_v6.py\` audited the first confirmed Docker-offline batch, preserved batches **0–37** by symlink/reference with hashed \`update_report.json\` files, saved a separate recovery marker and Docker image ID, and regenerated batch **38 onward** from the appropriate updated policy, with Docker/CUDA preflight checks and stage-level fail-fast rules. Reusing the previously generated post-38 candidates as *fresh on-policy* samples would be invalid after new adapter updates. The recovery branch was not the same uninterrupted run as the original and should be labeled accordingly. A user-provided log showed a valid RLOO update at batch index 75 and generation starting at 76; the **exact batch index and number of successful optimizer updates represented by the frozen evaluation adapter require reading the benchmark manifest**.

Evaluated recovered adapter SHA-256: **\`58cb387f3be7bc49c0eeb742caa234409ab390fa63317aa5da460a616d5c4704\`**. **Do not substitute a later checkpoint** when reproducing these reported results.

## 7. Exact benchmark task selection

V6 script \`pynova_benchmark_threeway_v6.py\` prepared **50 development tasks** from the *full* 74,696-row RL catalog, **not** the 2,000 frozen training cohort. Eligibility required: nonempty structured chat messages, a reference source between 100 and 60,000 characters, \`structural_contract_ready == True\`, \`modelnew_required == True\`, the canonical three-definition AST (\`Model\`, \`get_inputs\`, \`get_init_inputs\`) and a passed reference static safety policy.

**Exact-parent exclusions:** every \`parent_ast_sha256\` in the 4,902-row SFT accepted file; every \`freeze_metadata.source_catalog_parent_ast_sha256\` in frozen RL 2,000; and protected Makora **FINAL** parent IDs from the final-reference list. Parent hashes are SHA-256 of AST dumps of those three definitions, without location attributes. Duplicate parent hashes within eligible catalog records were removed. **Caution:** the benchmark selector expressly loaded the Makora FINAL list, but did not separately enumerate the Makora DEV list; DEV exclusion therefore cannot be assumed unless covered by other exclusion sets.

With benchmark sampling seed **20261202**, each eligible parent was ranked by the lexicographically ordered SHA-256 \`sha256(f"{seed}:{parent_hash}".encode())\`; the **50 lowest ranks** were selected. Task IDs are \`dev-\` + first 12 hex digits of the parent AST hash. Task prompts/reference identities were fixed in an immutable \`tasks.jsonl\`, with file SHA-256:

\`6964f6861a7c624ea535200dcab007d25a689a77744d5e21d0a8f50ebd3dfe1f\`.

These tasks are **exact local SFT/RL train-disjoint**, *not* demonstrated independent of DrKernel's upstream training, GPT-6 pretraining, or semantic near-duplicates. They were repeatedly used for development decisions, not reserved as a final untouched test set.

**V7:** \`pynova_benchmark_threeway_v7_4096.py\` copied the **identical 50 task file**, frozen adapters and seeds from V6 rather than selecting new tasks, changed maximum generation from 2,048 to **4,096** Qwen tokens, and increased the sequence ceiling to **8,192**. It wrote to an independent result directory and validated adapter/worker/task hashes.

## 8. Local-model inference and scoring protocol

Three local arms, all on the same pinned foundation:

| Arm | File | SHA-256 of \`adapter_model.safetensors\` |
|---|---|---|
| \`sft\` | \`qlora-gpu-pass-20261121T002313Z/checkpoint-step-004476\` | \`bfa4e2aeb12ebb7c47e70af11a7761509b044f618f218bd4829624c3e1942c9e\` |
| \`pilot\` | \`rloo-001-gpu-only-retry1/final_adapter\` | \`e6000cc69c3824ee8a4761c12c89982d28aced5d98dace4d53eeff87b6f8e8ba\` |
| \`recovered\` | frozen adapter from V6 benchmark manifest | \`58cb387f3be7bc49c0eeb742caa234409ab390fa63317aa5da460a616d5c4704\` |

Prompt serialization used Qwen3 \`apply_chat_template(..., tokenize=True, add_generation_prompt=True, enable_thinking=False)\`. Each model loaded the same NF4-quantized foundation and its respective PEFT adapter in inference mode. **One generated response per task per arm**; no iterative corrections; same per-task \`seed = 20261202 + task_index*1000\` across arms. Decoding: \`do_sample=True\`, temperature **1**, top-k **0**, top-p **1**, repetition penalty **1**, beams **1**, stop at configured EOS / \`<|im_end|>\` or max-new tokens, \`use_cache=True\`.

Generation exactly hitting max-new without ending was classified \`generation_truncated_unscored\`; it counted as **not correct** in the success-rate denominator, unlike declared infrastructure failures. Empty/ambiguous code, failed static policies, missing Triton patterns and runtime/numeric failures were also negative outcomes for end-to-end pass@1. Evaluator \`correctness_verified_no_benchmark\` was positive.

**GPU correctness procedure:** the V3 trusted worker runs the PyTorch \`Model\` reference and generated \`ModelNew\` on CUDA with deterministic seeds **104729**, **130363**, **155921**, then a fourth case with seed **180181** and floating-point inputs perturbed as \`x*0.37 - 0.17\`. It reinitializes reference/candidate module constructors with aligned seeds, clones input trees and checks returned nested structure, shape, dtype, device, contents (\`torch.testing.assert_close(..., check_device=True, check_dtype=True, equal_nan=True)\` with library-default numerical tolerances) and input mutation behavior. All four checks must pass. Tests are *examples*, not a proof for every input, and shared reference mistakes could mislabel results.

A shared task \`dev-ac1742d898bc\` had \`missing_or_ambiguous_worker_result\` for **all four** model arms at both local budget settings. All four denominators excluded it: **49 paired scored tasks**. The reason is not yet conclusively isolated. A follow-up \`diagnose\` / \`reprobe-shared\` path exists; no successful fixed diagnostic is provided in this evidence.

**Primary endpoint:** verified end-to-end GPU-correct solution on one sampling attempt per task, \`correct / 49\`. **Not:** success@4, expected fast@1, code readability, speed, or FLOP reduction. Exact paired McNemar p-values were calculated on discordant correctness outcomes; bootstrap paired confidence intervals were reported for local-local differences. No multiplicity correction or preregistration is claimed.

## 9. External GPT-6 candidate protocol

The frozen 50 benchmark prompts were exported from V7 to \`pynova_gpt6_exact_benchmark_prompts.jsonl\` via \`pynova_benchmark_chatgpt_bridge_v1.py export\`. Export SHA-256:

\`183213152f54c122a5365ae39bcab276f9f177140653b50ae7ef4d0a09a329b1\`.

GPT-6, via an **interactive ChatGPT session**, authored **one source implementation for each of the 50 supplied PyTorch tasks**. Before GPU evaluation, the candidate set was frozen to \`pynova_gpt6_candidates_50_v1.jsonl\`, source SHA-256:

\`7b52d55e7fb60001bbb3378b6d256e8970a27ca9bad60c1241da9adf6baaea30\`.

A separate static audit file had SHA-256 \`046db812f6034f669f19155b500a8835ae358766f88041827d5085d938eafe21\`. Initial checks reported 50/50 parsing, policy and Triton launch-pattern acceptances. The imported candidates were evaluated with the **same V3 Docker GPU worker and same task reference code** as the local arms.

**Important lack of control:** the GPT-6 generation was interactive and occurred *after* earlier local benchmark outcomes had been discussed in the chat. It was not blinded. GPT-6's native token accounting, inference compute, hidden inference settings, interaction context, latency and candidate-editing time were **not matched** to one 4,096-Qwen-token sampled local response. The bridge imposed a **Qwen-tokenized approximate 4,096-token limit**, not a true common native-token or compute budget. For exact **evaluation replay**, use the frozen candidate JSONL; one cannot claim to reproduce the **sampling process** merely by supplying the same prompts to a new ChatGPT session. This comparison therefore supports an exploratory *candidate-set* capability gap, not an architecture-controlled model ranking.

## 10. Results

### 10.1 Local generation-cap sensitivity

| Arm | Correct at 2,048 tokens | Correct at 4,096 tokens | Truncated at 2,048 → 4,096 |
|---|---:|---:|---:|
| SFT | **2/49 = 4.08%** | **5/49 = 10.20%** | 19 → 1 |
| Pilot RL | **1/49 = 2.04%** | **4/49 = 8.16%** | 14 → 5 |
| Recovered RLOO | **4/49 = 8.16%** | **4/49 = 8.16%** | 16 → 4 |

For the SFT and pilot models, three additional tasks passed at 4,096; none were lost relative to 2,048. The recovered model gained none and lost none; inference-budget sensitivity is a confounder in the 2,048-token results. One infrastructure-unscored task was excluded in all arms at both caps.

### 10.2 Final five-arm comparison (4,096-token local cap)

**Figure 1. End-to-end correctness for all five model arms.** This is a figure of the final V7/V8 results, **not** five models' intrinsic per-kernel execution correctness. In particular, the unmodified base model's zero rate largely reflects source-extraction failures.

![Horizontal comparison of the five frozen model arms, showing GPT-6 89.8%, additional SFT 10.2%, RL pilot and recovered RLOO each 8.2%, and unmodified DrKernel-8B 0%.](figures/five_arm_correctness.svg)

*Figure 1 caption.* Fifty matched development tasks per arm, one generated candidate per task. GPT-6 and the three adapted models had 49 scorable results each (the same task had an ambiguous infrastructure result); the unmodified base had 50 negative outcomes. GPT-6 generation was interactive and not matched in inference compute to the local samplers. The endpoint is correctness-only, not speed.

**Table 2. Final PY//NOVA benchmark: exactly the same 50 tasks across the five model arms.**

| Model | Correct | Success rate |
|---|---:|---:|
| **GPT-6** | **44/49** | **89.8%** |
| Additional SFT | 5/49 | 10.2% |
| Earlier RL pilot | 4/49 | 8.2% |
| Recovered RLOO | 4/49 | 8.2% |
| **Unmodified DrKernel-8B** | **0/50** | **0%** |

*Denominators:* GPT-6 and the three adapted models each had one shared ambiguous evaluator result excluded (49 scored tasks). All 50 base-model outputs were classified as unsuccessful by the end-to-end harness; 43 failed at code extraction, **not** GPU numerical validation. These are our own benchmark results, **not** the original DrKernel paper's KernelBench Level 1/2/3 figures.

GPT-6: 44 \`correctness_verified_no_benchmark\`, five \`correctness_failed\`, one common \`missing_or_ambiguous_worker_result\`. **Unmodified base: 43 \`generation_source_invalid\`, four \`generation_truncated_unscored\`, two \`candidate_policy_blocked\`, and one \`no_static_triton_pattern\`. No base responses reached the GPU numerical test stage.** Recovered RLOO: 33 \`correctness_failed\`, three \`candidate_policy_blocked\`, three \`generation_source_invalid\`, four \`generation_truncated_unscored\`, one \`candidate_import_failed\`, one \`no_static_triton_pattern\`, four correct, one infrastructure-unscored. Note that statuses describe different stages; they are not all evidence of numerically wrong kernels.

### 10.3 Matched statistical comparisons

| Comparison | Comparator-only wins | Local-only wins | Ties | Pass-rate difference | Test |
|---|---:|---:|---:|---:|---|
| GPT-6 vs unmodified base | **44** | **0** | **5** | **+89.80 pp** | Exact two-sided McNemar p = **1.136868377×10⁻¹³** |
| Additional SFT vs unmodified base | **5** | **0** | **44** | **+10.20 pp** | Exact two-sided McNemar p = **0.0625** |
| Pilot RL vs unmodified base | 4 | 0 | 45 | +8.16 pp | Exact McNemar p = 0.125 |
| Recovered RLOO vs unmodified base | 4 | 0 | 45 | +8.16 pp | Exact McNemar p = 0.125 |
| GPT-6 vs SFT | 39 | 0 | 10 | **+79.59 pp** | Exact two-sided McNemar p = **3.637978807×10⁻¹²** |
| GPT-6 vs Pilot | 40 | 0 | 9 | **+81.63 pp** | Exact McNemar p = **1.818989404×10⁻¹²** |
| GPT-6 vs Recovered | 40 | 0 | 9 | **+81.63 pp** | Exact McNemar p = **1.818989404×10⁻¹²** |
| Recovered vs SFT | 3 | 4 | 42 | **−2.04 pp** | Paired bootstrap 95% CI **[−12.24, +8.16] pp** |
| Pilot vs SFT | 3 | 4 | 42 | **−2.04 pp** | Paired bootstrap 95% CI **[−12.24, +8.16] pp** |

These exact tests treat the **49 eligible problems** as the relevant paired observations and are conditional on this development-task sample. They do **not** correct biases caused by task selection, model-exposure overlap, unblinded GPT-6 candidate generation or unmatched inference compute. They are **not a test** that no local approach could ever reach a frontier model.

## 11. Interpretation, negative result and stopping decision

1. **The additional SFT checkpoint produced more harness-usable outputs than the unmodified checkpoint:** 5/49 versus 0/49 on common tasks, though the exact paired test was p = 0.0625 and 43/50 unmodified generations failed source extraction; this does not establish a wholly new GPU-programming ability.
2. **Additional local RL was not demonstrated to help:** recovered RLOO (4/49) did not outperform SFT (5/49). The paired interval includes material harm and benefit; there is not enough information to assert training was intrinsically harmful. The earlier in-sample pilot's apparent benefit did not transfer to a clear unseen-task improvement here.
3. **The GPT-6 frozen candidate set won decisively on this benchmark:** 44/49 against at most 5/49. The gap cannot plausibly be attributed to ordinary binomial sampling variance *within these observed paired tasks*. Nonetheless, it is not a matched-compute, blinded foundation-model comparison.
4. **More GPU training is not justified for this specific unchanged configuration on current evidence:** restarting the remaining RLOO batches without fixing data/evaluator and evaluation-design limitations would be poorly motivated. This is a practical project stop, **not a general impossibility theorem**.
5. **No code-optimization claim follows from correctness:** the V3 evaluator intentionally skipped speed measurements. Even the 44 accepted GPT-6 candidates are not shown to outperform strong PyTorch/\`torch.compile\` baselines.

## 12. Threats to validity and unresolved inconsistencies

- **Upstream contamination / originality:** DrKernel's training exposure to coldstart and RL source families; no audited external-pretraining independence. Canonical AST exact hash filtering excludes only certain overlaps, not semantically similar tasks or overlapping test shapes.
- **Small, model-selected development sample:** 50 tasks, one excluded; repeated development evaluation; no untouched confirmatory final set. Very wide uncertainty for the small SFT-vs-RL contrast.
- **Original DrKernel control now executed, but dominated by extraction failures:** V8 returned 0/50 end-to-end passes, with 43 invalid source extractions. This does not isolate a newly acquired reasoning skill from better output-format compliance. The 17-task historical static test is not a GPU execution baseline.
- **GPT-6 non-equivalent inference protocol:** different model size, training, chat context, prompt serialization, compute, budget and potential post-outcome leakage. The 50 GPT-6 sources *are* frozen for evaluation replay, not necessarily native-sampling replay.
- **Dataset metadata mismatch:** 3,599 manifest parents vs 2,007 counted parents unresolved.
- **Reference/task soundness:** numerical tests rely on the same Python references; a shared task was not scored; stochastic/stateful references can complicate equality checks.
- **Docker outage:** some original RL batches wrongly advanced with missing feedback. V6 is an explicitly versioned fork from valid prefix, not retroactive correction.
- **Dynamic PyTorch numerical tolerances:** library-default \`assert_close\` tolerances depend on exact dtypes and PyTorch version; must pin image and package versions.
- **Task type/domain mismatch:** the study tests GPU Triton transformations, not the broader original goal of optimized multithreaded CPU/general Python implementations.
- **Licensing:** model/dataset/trajectory redistribution and possible teacher-response reuse require independent review of upstream license and terms. Preserving SHA and lineage does not itself grant publication rights.
- **Partial archival:** WSL-local checkpoint weights, optimizer states, exact source release and raw worker logs have not all been confirmed uploaded.

## 13. Reproduction: required artifacts and checksums

**All paths are relative to the original home workstation, not this remote report-authoring environment.**

| Required artifact | Expected location / identity | Status at closeout |
|---|---|---|
| Foundation | Hugging Face \`hkust-nlp/drkernel-8b\`, revision \`990fe42cd4970686b50d9e84f25043270618ed7f\` | Model ID/revision reported; binary cache not archived here |
| Coldstart raw pin | \`~/pynova-corpus-v1/raw/coldstart/pin.json\` (or actual v1 root) | Exact file SHA needed |
| Makora v1 release | \`~/pynova-corpus-v1/releases/makora-only-v1/\` | Per-file SHA and upstream revision needed |
| Combined SFT source | \`~/pynova-corpus-v2/\` release candidate | Release manifest and sha files needed |
| Curated SFT pack | \`~/pynova-corpus-v2/gpu-pass-qlora-pack-001/\` | \`qa_manifest.json\` plus exact JSONL bytes needed |
| SFT training plan | \`~/pynova-training-runs/qlora-gpu-pass-20261121T002313Z/initial_plan.json\` | Required to distinguish actual run args from code defaults |
| SFT adapter | \`.../checkpoint-step-004476/adapter_model.safetensors\` | SHA \`bfa4e2...3e1942c9e\` |
| Full RL catalog | \`~/pynova-corpus-v2/release-candidate-001/rl/tasks.jsonl\` (74,696) | Exact catalog SHA needed |
| Frozen RL tasks | \`~/pynova-training-runs/rl-frozen-exact2000-v3/frozen_rl_tasks.jsonl\` | SHA **\`e078ad4b04ba3e336fcd4e10b695a4db25523c85f98431df8bb4e1b7e69115f2\`** |
| Original online RL manifest | \`~/pynova-training-runs/rloo-online-exact2000-v1/manifest.json\` | Needed for definitive executed RL settings and image |
| V6 recovery manifest | \`~/pynova-training-runs/rloo-onpolicy-docker-recovery-v6/onpolicy_recovery_manifest_v6.json\` | Needed for true fork lineage |
| V6 update reports | \`.../batches/*/update_report.json\` | Need entire sequence incl. memory exclusions and optimizer steps |
| Frozen local benchmark | \`~/pynova-training-runs/benchmark-threeway-v6/manifest.json\`, \`tasks.jsonl\` and raw results | V6 tasks SHA **\`6964f686...d3dfe1f\`** |
| V7 benchmark | \`~/pynova-training-runs/benchmark-threeway-v7-4096/\` incl. 150 responses/evals/logs | Aggregated output reported; raw files should be archived |
| GPT-6 export | \`pynova_gpt6_exact_benchmark_prompts.jsonl\` | SHA **\`183213152f54c122a5365ae39bcab276f9f177140653b50ae7ef4d0a09a329b1\`** |
| GPT-6 frozen code | \`pynova_gpt6_candidates_50_v1.jsonl\` | SHA **\`7b52d55e7fb60001bbb3378b6d256e8970a27ca9bad60c1241da9adf6baaea30\`** |
| GPT-6 GPU results | \`~/pynova-training-runs/benchmark-chatgpt-gpt6-v7/\` | User supplied full aggregate; raw logs needed |
| Evaluator worker | \`pynova_rl_gpu_correctness_only_v3.py\` | Exact worker SHA in benchmark manifest needed |
| Docker environment | \`pynova-gpu-validation:cc-v1\` | Must archive content digest/recipe; mutable tag insufficient |
| Package lock / hardware | Python freeze, NVIDIA driver/CUDA details, host/WSL versions | Not yet certified for evaluation day |

**Critical point:** without the actual weights, raw source dataset versions, Docker image ID and native training environment, this report gives an *auditable protocol*, **not a self-contained bit-for-bit training reproduction**. Rerunning stochastic GPU sampling with the same seed may also differ across versions/hardware; the frozen candidate/result artifacts are the stronger means of reproducing the **reported scoring**.

## 14. Exact replay commands (original WSL environment)

These are **versioned entry points and paths**, not a claim that the original datasets have been redistributed or that re-execution is safe on arbitrary hosts. **Never evaluate generated code outside the reviewed Docker isolation boundary.**

\`\`\`bash
cd ~/projects/autokernel-v40
source .venv-drkernel/bin/activate

# Verify identities before running any code:
sha256sum \
 ~/pynova-training-runs/rl-frozen-exact2000-v3/frozen_rl_tasks.jsonl \
 ~/pynova-training-runs/qlora-gpu-pass-20261121T002313Z/checkpoint-step-004476/adapter_model.safetensors \
 ~/pynova-training-runs/benchmark-threeway-v6/tasks.jsonl
docker info --format 'Docker server: {{.ServerVersion}}'
docker image inspect pynova-gpu-validation:cc-v1 --format '{{.Id}}'

# Evaluate frozen V7 local candidates, if raw suites and adapters exist:
BENCH=/mnt/c/Users/marle/Downloads/pynova_benchmark_threeway_v7_4096.py
python "$BENCH" selftest
python "$BENCH" report
python "$BENCH" compare

# Evaluate already-frozen GPT-6 candidate sources (only if not yet evaluated):
BRIDGE=/mnt/c/Users/marle/Downloads/pynova_benchmark_chatgpt_bridge_v1.py
python "$BRIDGE" selftest
python "$BRIDGE" status
python "$BRIDGE" report
\`\`\`

To **rerun generation and GPU evaluation** from a new, truly isolated experiment, restore all pinned source files and model adapters to the paths expected by V6/V7; use a **new output directory**, and invoke the documented \`prepare\`, \`generate --arm {sft,pilot,recovered}\`, \`evaluate --arm ... --acknowledge-gpu-risk\` actions. The existing V7 \`prepare\` requires the original immutable V6 suite; do not overwrite existing \`manifest.json\`, \`tasks.jsonl\` or responses. For the GPT-6 arm, rerun \`bridge import --candidates FROZEN.jsonl\`, followed by \`bridge evaluate --acknowledge-gpu-risk\` and \`bridge report\` in a new branch/output directory. This is **evaluation replay**, not independent regeneration of GPT-6 responses.

For full **training reproduction**: reconstruct upstream source snapshots from pinned revisions; run source recovery/release and the SFT pack builder; verify every input/output SHA, QA count and label mask; execute \`pynova_full_sft_window_qlora_v2.py\` with the exact archived \`initial_plan.json\`; reconstruct/freeze RL tasks; train original prefix; fork at batch 38 and run V6 with its historical memory cap and Docker image. The exact historical checkpoint sequence and optimizer state should be preferred over recomputation where possible.

## 15. Replication completion checklist (DO NOT tick without verification)

- [ ] Commit and archive the **exact source release manifests and every included dataset artifact SHA** (respecting licenses); provide a retrieval recipe for large private data.
- [ ] Preserve the **executed** SFT \`initial_plan.json\`, final report, logs and LoRA adapter files.
- [ ] Preserve each **evaluated** local adapter and the exact recovery checkpoint index, training-update count and memory exclusions.
- [ ] Preserve \`original/manifest.json\`, V6 recovery marker, per-batch update/evaluation records and source-code SHA pins.
- [ ] Export \`pip freeze\`, \`python --version\`, \`nvidia-smi\`, \`docker image inspect\`, WSL version and Dockerfile/build provenance.
- [ ] Archive complete \`benchmark-threeway-v6\`, \`benchmark-threeway-v7-4096\`, and \`benchmark-chatgpt-gpt6-v7\` directories; maintain read-only raw evidence.
- [ ] Verify all 50 references and all 50 GPT-6 source candidates against their SHA hashes; retain all task-level error logs.
- [ ] Diagnose shared task \`dev-ac1742d898bc\` or explicitly keep it infrastructure-unscored.
- [ ] Review upstream source licenses and whether specific candidate files can be distributed publicly.
- [ ] Independently check source-to-task ancestry, the **3,599 vs 2,007** discrepancy and semantic leakage in future confirmatory evaluations.
- [x] Run unmodified DrKernel-8B on the same frozen V7 development tasks (V8; results documented here).
- [ ] Inspect raw V8 base generations for source-extraction and chat-template incompatibility; run a genuinely independent final set before any broad generalization claim.

## 16. References and evidence hierarchy

**Primary external:**
1. Liu W, Xu J, Li Y, et al. *Dr. Kernel: Reinforcement Learning Done Right for Triton Kernel Generations*. ICML 2026, PMLR 306:79275–79291. https://proceedings.mlr.press/v306/liu26fd.html
2. HKUST NLP, \`hkust-nlp/drkernel-8b\` (model card and revision): https://huggingface.co/hkust-nlp/drkernel-8b
3. HKUST NLP, \`drkernel-coldstart-8k\`: https://huggingface.co/datasets/hkust-nlp/drkernel-coldstart-8k
4. Makora AI, \`triton-gpu-latency\`: https://huggingface.co/datasets/makora-ai/triton-gpu-latency
5. HKUST NLP, \`drkernel-rl-data\`: https://huggingface.co/datasets/hkust-nlp/drkernel-rl-data
6. GPUMODE, KernelBook (separate preliminary work): https://huggingface.co/datasets/GPUMODE/KernelBook
7. PyTorch \`torch.testing.assert_close\` API: https://pytorch.org/docs/stable/generated/torch.testing.assert_close.html

**Primary project evidence:** \`PyNova_Training_Dataset_State_and_Lineage_2026-11-26.docx\` (dated source audit); exact versioned source-processing scripts in \`tools/\`; \`pynova_existing_gpu_evidence_join_v1.py\`; frozen QLoRA pack/release manifests; original and V6 recovery manifests; \`pynova_rloo_online2000_v4_memory_guard.py\`, \`pynova_recover_onpolicy_v6.py\`, \`pynova_rl_gpu_correctness_only_v3.py\`; \`pynova_benchmark_threeway_v6.py\`, \`pynova_benchmark_threeway_v7_4096.py\`, \`pynova_benchmark_chatgpt_bridge_v1.py\`; frozen 50-task export and 50 GPT-6 candidates; user-provided console reports of all benchmark arms. The historical 26 November document describes the freeze *as then proposed*; the completed V3 freeze and V6 recovery are documented separately above.

## 17. Final conclusion

This was a valuable **negative exploratory result for one specific local SFT-plus-online-RLOO implementation**, paired with a strong external frozen-candidate reference. The corrected on-policy branch did not demonstrate a benefit over its own SFT baseline (4/49 vs 5/49). The unmodified base yielded 0/50 end-to-end passes, mainly due to source extraction, while the GPT-6 candidate set passed 44/49 on the same paired task specifications.

**Closing this research branch is justified.** The data **do not** show that locally deployed models can *never* approach GPT-6, nor that all RL for GPU kernels is ineffective. Exact replication of this study requires the additional artifact capture listed above; until then the report is rigorous about the evidence **available**, while explicitly listing what cannot yet be independently reproduced.


## 18. Unmodified DrKernel-8B control: V8 completed on 7 December 2026

**Historical context.** The 19 November static-generation experiment on 17 prompts reported 12/17 parseable Python responses, 10/17 with a valid `ModelNew` interface and 0/17 meeting the conservative static Triton pattern. It used different prompts and **did not test numerical GPU correctness**; it must not be pooled with V8.

### 18.1 Exact matched evaluation

The pinned foundation was `hkust-nlp/drkernel-8b`, revision `990fe42cd4970686b50d9e84f25043270618ed7f`, **without any PEFT adapter**. V8 copied the immutable V7 50-task input (SHA-256 `6964f6861a7c624ea535200dcab007d25a689a77744d5e21d0a8f50ebd3dfe1f`). It used the same Qwen3 chat template with thinking disabled, NF4 double quantization/bfloat16, SDPA, 4,096-token generation cap, temperature 1, top-k 0, top-p 1 and per-task seed `20261202+1000*index`. The trusted extraction/static policy and Docker numerical evaluator were identical to the V7 local-model pipeline.

Versioned script: `pynova_benchmark_base_drkernel_v8.py`. Local run directory: `~/pynova-training-runs/benchmark-unmodified-drkernel-v8/`. Outputs: `five_arm_final_report.json` and `five_arm_final_report.md`.

### 18.2 Complete observed base-model outcomes

| Base arm status | n / 50 | Consequence |
|---|---:|---|
| `generation_source_invalid` | **43** | Candidate source could not be extracted/validated from the response |
| `generation_truncated_unscored` | **4** | 4,096-token cap exhausted |
| `candidate_policy_blocked` | **2** | Source rejected by static policy |
| `no_static_triton_pattern` | **1** | Expected Triton pattern absent |
| `correctness_verified_no_benchmark` | **0** | No end-to-end correctness successes |

**Reported base outcome: 0/50 end-to-end passes. This is not a measurement that 50 compiled kernels failed numerical testing.** None of the base outputs reached a successful numerical GPU check. The 43 extraction failures may reflect incompatibility among the model's response style, task prompt, Qwen3 chat serialization and the specific code extractor. These have not yet been individually examined; do not make a causal claim about intrinsic source-generation ability.

### 18.3 Five-arm paired comparisons

On the **49 common scorable reference tasks**, the unmodified base remained 0/49; SFT 5/49, pilot RL 4/49, recovered RLOO 4/49, and GPT-6 44/49.

- **SFT versus base:** five SFT-only wins, zero base-only wins, 44 ties; observed +10.20 percentage points, two-sided exact McNemar p = **0.0625**. The report's *percentile paired bootstrap* interval is **[+2.04,+18.37] percentage points**; this interval does not align with the rejection threshold of the discrete exact test, so the exploratory interval should not be used to claim confirmatory statistical significance.
- **Pilot or recovered RL versus base:** each has four wins, zero losses, 45 ties; +8.16 points, exact two-sided McNemar p = **0.125**.
- **GPT-6 versus base:** 44 wins, zero losses, five ties; +89.80 points, exact two-sided McNemar p = **1.1368683772161603e-13**.

### 18.4 Replication and scientific implication

The V8 report confirms generation of 50 responses under the frozen V7 task SHA and the expected pinned base revision. **The raw frozen response/evaluation/log directory has not yet been fully committed**, and remains a required research artifact alongside the script SHA and exact environment/image pins. The V8 result is *harness-conditioned end-to-end success*, not a diagnosis of underlying model reasoning, and not a measure of GPU performance speedup.

The observation that SFT yields some accepted solutions while the original base produces none is consistent with SFT teaching or reinforcing **usable output behavior under this benchmark interface**. It does **not** prove that the local foundation model acquired an entirely new GPU-coding capability: its upstream DrKernel training already included related material, and the unmodified checkpoint predominantly failed at source extraction.

## 19. Historical 38-parent RL pilot: in-sample improvements, conditional speed, and domain shift

This section retains the positive pilot observations rather than retrospectively treating the final negative generalization result as if **nothing** improved during RL. The numerical source is the **25 November 2026 WSL console report**, transcribed verbatim into [the archived original aggregated pilot JSON](results/rl_pilot_38parent_ablation_2026-11-25.json) (\`pynova_drgrpo_ablation_added_to_38parent_v1\`). The earlier three-arm aggregate (\`pynova_rl_38parent_insample_three_arm_v2\`) agrees on the original/SFT, GPU-only and blended RLOO counts. Complete response sources and timing traces remain on the workstation, so the archived summary is **not** a full per-kernel performance replication.

### 19.1 Pilot sampling and relation to the final evaluation

The **38 distinct reference-task parents were reconstructed from 150 historical pilot responses** used during the RL pilot. The exercise re-generated **four completions per task per model** on those *same RL-training parent tasks* (38 × 4 = 152 attempted candidates for each model). The original checkpoint here means the **SFT checkpoint prior to the pilot RL update**; it is **not** the unmodified \`hkust-nlp/drkernel-8b\` foundation.

The task family was not a new random holdout: the protocol was expressly named \`IN_SAMPLE_RL_TRAIN_PARENT_REGRESSION_NOT_GENERALIZATION\`. These 38 references were represented in the pilot's RL training experience. Their exact membership in the curated 4,902-example *SFT* dataset has **not** been proven separately by hash in this report; do not assume it without a join of archived task identity files.

**The later development suite was different.** Its 50 references were selected from a larger catalog after exact AST-parent exclusions for the local SFT and frozen 2,000-task RL cohort (see §7). It produced one response per model per task, with 49 common scored tasks and no feedback loop. The early pilot yielded 147–148 scorable **candidate attempts**, while the later benchmark yielded 49 scorable **distinct task references**. Those denominators cannot be interpreted as identically distributed independent trials. Additional differences in task composition, prompt construction, decoding and inference budget obstruct direct baseline-rate comparisons.

**Were the pilot tasks easier?** Possibly, but there is **no matched task-difficulty measurement** in the recovered records. The 18.24% SFT correctness in the pilot versus 10.20% in the later development suite cannot, by itself, distinguish easier source problems from known-training-parent familiarity, multiple samples per task, protocol differences, or task-family mixture. This is a plausible selection/distribution-shift hypothesis, **not an established result**.

### 19.2 Full pilot correctness results

**Table 5. Original pilot report, four candidate generations per each of 38 RL-training parent tasks.** The denominator is the number of attempts eligible for correctness rate after infrastructure exclusions; it is not the number of distinct tasks.

| Model arm in original pilot | GPU-correct candidates | Eligible attempts | Correctness rate |
|---|---:|---:|---:|
| Original SFT | 27 | 148 | **18.24%** |
| **GPU-only RLOO** | **32** | **148** | **21.62%** |
| Blended RLOO | 31 | 147 | **21.09%** |
| Dr.GRPO ablation | 29 | 148 | **19.59%** |

The best observed result was GPU-only RLOO: **+5** correct candidates and **+3.38 percentage points** versus SFT (approximately **18.5% relative** improvement in candidate success rate). This is an *observed within-training-parent difference*, not proof that generalization improved.

**Table 6. Paired GPU-correctness changes versus the SFT arm.** Paired records cover **37 reference tasks**, not the full 38, because a common paired set excluded an unscorable task. The source report's 95% intervals are explicitly **task-cluster bootstraps**, respecting the four completions within each parent.

| Arm − SFT | Candidate-pair wins | Losses | Ties | Paired n | Correctness difference | Task-bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| GPU-only RLOO | 13 | 8 | 127 | 148 | **+3.38 pp** | **[−2.70,+8.78] pp** |
| Blended RLOO | 13 | 9 | 125 | 147 | +2.72 pp | [−4.05,+8.78] pp |
| Dr.GRPO | 10 | 8 | 130 | 148 | +1.35 pp | [−4.05,+7.43] pp |

Every interval spans zero. Thus, these pilot comparisons cannot establish positive benefit on even the selected training-parent distribution at conventional confidence levels, despite positive point estimates.

### 19.3 Pilot GPU performance results

The earlier pilot ran paired GPU timing where correctness had passed. Its speedup is relative to the tested \`torch.compile\` reference: **greater than 1.0× means faster; less than 1.0× means slower**. The report's \`benchmarked\` field counts valid speed measurement outcomes, which are **fewer than** the GPU-correct counts because some correct kernels could not be benchmarked.

**Table 7. Speedup conditional on GPU correctness and a successful timing benchmark.**

| Arm | Valid performance benchmarks | Median speedup | Geometric-mean speedup |
|---|---:|---:|---:|
| Original SFT | 27 | 0.765× | 0.464× |
| **GPU-only RLOO** | **31** | 0.805× | **0.646×** |
| Blended RLOO | 30 | **0.884×** | 0.586× |
| Dr.GRPO | 28 | 0.768× | 0.543× |

Descriptively, the **GPU-only RLOO** geometric-mean speedup was \`0.64565 / 0.46402 = 1.3914\` times the SFT value (approximately **39.1% higher as a ratio**), and the **blended RLOO** median was about **15.6% higher** than SFT's median. The GPU-only arm had the highest *geometric mean*; the blended arm had the highest *median*.

These numbers **do not show overall speedups versus \`torch.compile\`**. Every aggregate is below 1.0×. Nor do they prove that a particular identical kernel was accelerated after RL: **the conditional selection of correct, benchmarkable candidates differs between arms** (27, 31, 30 and 28). Changes in which implementations passed correctness can alter the speed distribution even if no individual kernel implementation becomes faster. There was no reported task-matched, paired speedup confidence interval or speed-throughput evaluation covering all attempted tasks. Hence no validated *system-wide* speed improvement or statistically demonstrated kernel-speed acceleration is claimed.

### 19.4 Learning objective and interpretation

The experimental arms represented alternatives to the same SFT policy: (i) GPU-correctness reward with grouped RLOO; (ii) a blended reward that, according to the historical experiment description, assigned 50% weight to GPU correctness, 40% to ChatGPT-assisted semantic review and 10% to static quality; and (iii) Dr.GRPO as a further ablation. **The historical description of the blended component weights must be checked against the exact frozen training configuration** before calling this detail fully reproduced.

The pilot provided two distinct observations:

1. **Positive in-sample direction:** the GPU-only RLOO arm solved five more scorable candidate attempts and had higher conditional GPU speed ratios than the SFT arm on the 38 training parents. The difference was small, inconclusive and did not imply fewer failures on unseen parent tasks.
2. **No confirmed transfer:** the later distinct-parent development evaluation found **SFT 5/49 (10.2%)**, pilot RL **4/49 (8.2%)**, and recovered RLOO **4/49 (8.2%)**. Its narrower correctness-only protocol did **not** time kernels, and its single-sample task distribution differs from the pilot. Thus one cannot interpret the raw difference between 18.24% and 10.20% as a causal performance decline or proof of task difficulty.

**Scientific conclusion:** The pilot is consistent with the system learning a task-dependent improvement on references already encountered during RL. It is also compatible with sampling variation. In the follow-up benchmark, there was **no evidence** of a corresponding generalized gain over SFT. Describing both findings is more informative than claiming RL was uniformly unsuccessful, or that its early speed metrics demonstrated transferable GPU optimization.

**Reproduction requirements:** Archive \`~/pynova-training-runs/rl-38parent-3arm-8192/\` and the Dr.GRPO ablation's output directory, plus the exact scripts \`pynova_rl_regression_38_v2.py\` and \`pynova_drgrpo_eval_38_v1.py\`, their hashes, 38-parent task manifests, evaluation receipts, response JSONL, per-kernel raw timing distributions and optimizer checkpoint SHAs. The aggregated historical report archived in GitHub **does not substitute** for those primary artifacts.

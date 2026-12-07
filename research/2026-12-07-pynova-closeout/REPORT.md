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

## 6. Final RL training: algorithm, executed procedure, decisions and recovery

This section documents **what we actually attempted**, not a generic description of reinforcement learning. The initial reward-ablation pilot (GPU-only, blended and Dr.GRPO) is treated separately in **§19**. The subsequently executed long run was a **fresh-generation, correctness-only, grouped RLOO policy-gradient experiment**, starting from the previously trained DrKernel-8B QLoRA checkpoint. Its goal was to increase the probability of producing **functionally correct, genuinely Triton-backed GPU implementations** under the project's trusted local evaluator. **It did not optimize latency in its reward.**

### 6.1 Why we selected this method

After supervised fine-tuning, the primary unsolved problem was that a generated implementation could look valid yet fail to reproduce the PyTorch reference on real CUDA inputs. We tested reward alternatives in a small exploratory experiment: **GPU-only binary correctness**, **a blend of GPU correctness with ChatGPT semantic review and static-quality scoring**, and **a Dr.GRPO-style alternative to the advantage/loss formulation** (details, exact formulas and numbers in §19). GPU-only RLOO had the best observed in-sample correctness (32/148 vs SFT's 27/148), but the improvement was not statistically established and did **not** show transfer to unseen parent tasks.

The decision to proceed with GPU-only RLOO was therefore an **engineering choice and research hypothesis**, not proof from the pilot that it was the best generalizing reward. The underlying rationale was:
- **Executable ground truth:** numerical agreement with the trusted reference is more directly aligned with the task than a language model's subjective preference or a static code-style heuristic. A static Triton-pattern gate was retained as a necessary condition, not as a substitute for execution.
- **Avoiding reward ambiguity:** a blended score can reward an attractive or confidently reviewed but numerically wrong candidate, even though its GPU component is 0. GPU-only reward cannot assign a positive score without verified CUDA correctness. The original blended pilot also required extra semantic-review evidence.
- **Avoiding GPU timing in the learning loop:** speed measurements had varying noise, introduced benchmark failures even for correct candidates, and increased the cost of thousands of training evaluations. We deliberately narrowed the reward to correctness and moved performance testing outside the RL training update. This was a change in **research scope**, not an empirical demonstration that correctness-only RL improves speed.
- **Hardware feasibility:** sampling four rollouts of an 8B NF4/QLoRA model and updating only LoRA weights on a single RTX 5080 was more feasible than introducing a separately trained critic/value model. Within-prompt leave-one-out baselines use the already sampled candidates.
- **Interpretability and provenance:** binary rewards, exact source hashes, frozen task identity and one committed optimizer update per eligible batch permitted investigation of optimizer and Docker failures. Simpler did not mean unbiased or fully secure.

### 6.2 Training references: what the RL model had already seen

The full release-candidate reference catalog was `~/pynova-corpus-v2/release-candidate-001/rl/tasks.jsonl`, containing **74,696** tasks; **we did not train RL on all 74,696**. We first reconciled the GPU-smoke-accepted SFT examples with exact reference bytes and canonical parent AST hashes using `pynova_existing_gpu_evidence_join_v1.py`. Of 4,902 accepted SFT records, 4,857 strict matches and 45 quarantined exceptions were recorded. The accepted strict-join set yielded **2,000 distinct parent identities** selected for RL, represented in:

`~/pynova-training-runs/rl-frozen-exact2000-v3/frozen_rl_tasks.jsonl`

Frozen SHA-256: `e078ad4b04ba3e336fcd4e10b695a4db25523c85f98431df8bb4e1b7e69115f2`. The selection uses the parent identity in `freeze_metadata.source_catalog_parent_ast_sha256`, not a similarly named but non-equivalent catalog metadata field. Each row retains the upstream chat messages, full PyTorch reference and aligned contract data. The runner verified 2,000 unique parent AST hashes, non-held-out status, three-definition reference identity, reference byte hash, structured chat prompt and inclusion of the reference source in the prompt. Tasks were **deterministically shuffled with seed 20261126** before sequential batching.

**Crucial overlap distinction:** the RL references were intentionally sourced from SFT-associated, locally smoke-matched *parent programs*; this was a continuation of SFT, **not** an independent RL holdout. The later 50-task development benchmark was selected from the wider catalog after excluding SFT and frozen RL parents by **exact** AST hash (§7). That prevents known exact-parent overlap but cannot exclude semantic near-duplicates or examples seen during the *upstream DrKernel* model's original training.

### 6.3 Run identity, model, computational budget

Two immutable run roots must be distinguished:
- **Original run:** `~/pynova-training-runs/rloo-online-exact2000-v1`
- **Recovered branch:** `~/pynova-training-runs/rloo-onpolicy-docker-recovery-v6`

The executed **original `manifest.json`** and the replayed recovery marker are authoritative where their settings differ from script defaults. The recorded V4 runner `pynova_rloo_online2000_v4_memory_guard.py` used the following configuration in the research audit:

| Property | Final online-RLOO configuration |
|---|---|
| Foundation | `hkust-nlp/drkernel-8b`, revision `990fe42cd4970686b50d9e84f25043270618ed7f` |
| Starting adapter | 21 Nov additional QLoRA SFT, SHA-256 `bfa4e2aeb12ebb7c47e70af11a7761509b044f618f218bd4829624c3e1942c9e` |
| Trainable parameters | PEFT/LoRA adapter; foundation kept 4-bit NF4 with double quantization, BF16 computation and SDPA |
| Frozen training parents | 2,000; seed `20261126` for task shuffle |
| Schedule | **16 tasks per batch × 4 independently sampled candidates** each = up to 64 evaluation records/batch |
| Planned extent | **125** batches, **8,000** candidate generations; planned counts must **not** be reported as completed optimizer updates |
| Sampling | `do_sample=True`, temperature 1.0, top-k 0, top-p 1.0, repetition penalty 1.0, one beam; no output repair |
| Maximum generation | 3,072 generated tokens; overall context 6,144 tokens |
| Generation seed per candidate | `20261126 + global_task_index*100 + rollout_index` (0-based rollout index in code) |
| CUDA correctness worker | Docker image `pynova-gpu-validation:cc-v1` using version-pinned `pynova_rl_gpu_correctness_only_v3.py`; timeout 600 seconds |
| Policy update | AdamW learning rate `1e-6`, weight decay 0, gradient norm clip 1.0; preserve optimizer momentum/state across committed updates |
| Reward/advantage | GPU-correctness 0/1/undefined; 4-candidate leave-one-out (RLOO) within each reference task |
| Training sequence memory cap | Per-attempt reduced cap recorded in each batch's `update_report.json`; complete four-sample groups excluded if too long |

The original run manifest, checkpoint and worker SHA pins must be retained for exact replication; the above table documents audited intent and script behavior but should not be used to fabricate missing environment details or final update counts.

### 6.4 One batch, step by step

The active V4/V6 pipeline implements the following sequence for batch index `b`:

1. **Load the prior policy.** Start with the accepted SFT adapter for `b=0`; otherwise take the preceding committed batch's adapter and optimizer state. Validate the original/frozen task SHA, active adapter SHA, pinned code and worker identity.
2. **Generate four independent completions per task.** Process the next 16 shuffled reference parents. Serialize each task's original structured messages using the Qwen3 chat template with thinking disabled. For every generated completion, save exact **prompt token IDs**, **completion token IDs**, decoded response, reference/parent hashes, starting-adapter hash, seed and token-cap flag. Do not repair, reseed based on results, or inject correctness feedback into these four candidate generations.
3. **Extract candidate Python and apply preflight gates.** Recover code from each output; require a valid `ModelNew`, no disallowed operations and a recognizable Triton import, JIT/autotune definition and launch pattern. These are **static filters**, not successful GPU executions. Invalid candidate responses cannot receive positive reward.
4. **Evaluate against CUDA ground truth.** Within the trusted Docker worker, independently run the PyTorch reference and candidate on multiple seeded inputs and compare structured outputs, dtype/shape/device and numerical equality (worker procedure in §8). The worker is resource-limited and network-disabled, but GPU Docker access is **not** a security VM. Candidate source and result identities are SHA-bound to their respective frozen generation and reference.
5. **Convert outcomes to rewards and construct informative groups.** Assign the binary correctness reward below, excluding environmental/reference failures instead of calling them candidate mistakes. The four candidates for a parent form one RLOO group. Retain groups only when **all four rewards are defined and not all equal**.
6. **Apply a single eligible policy-gradient update.** Re-open the exact stored token sequences, validate their tokenizer boundary, compute completion-only token cross-entropy, multiply by each sample's RLOO advantage, accumulate over retained groups, clip gradient and perform **at most one** AdamW step for that batch. Save adapter, optimizer state and provenance report under a new batch checkpoint. If no informative group survives, record **no update** rather than relabeling failure as learning.
7. **Continue from the newly committed adapter.** Generate the next batch from the **updated** policy, never from a stale post-update rollout. Only a fully committed `update_report.json` advances the chain. Evaluation records alone do **not** demonstrate a gradient update.

The sequence **generation → GPU evaluation → reward → RLOO gradient → next checkpoint → next generation** is the defining distinction from the 150-candidate replay-only pilot.

### 6.5 Reward and mathematical optimization objective

For an output `y` to task `x`, let `C(x,y)` denote the verified numerical CUDA-correctness result and `T(y)` the static requirement that it actually contain a Triton implementation:

\[
r(x,y)=\begin{cases}
1 & \text{if } C(x,y)=1 \text{ and } T(y)=1,\\
0 & \text{if the candidate was validly judged unsuccessful},\\
\text{undefined} & \text{if evaluation was not trustworthy or completion was truncated.}
\end{cases}
\]

The final training reward contained **no latency speedup term, no ChatGPT semantic-review term and no additive static-quality score**. Correctness gate failure is not equivalent to a numerical mismatch: the aggregate reports preserve separate stages and failure statuses.

For four completely scored rollouts `i=1,\ldots,4` of the same reference parent:

\[
A_i=r_i-\frac{1}{3}\sum_{j\ne i}r_j.
\]

For example, rewards `[1,0,0,0]` imply advantages `[+1,-1/3,-1/3,-1/3]`: the winning completion gets positive reinforcement and each loser is relatively discouraged. If all four are `[0,0,0,0]` or all four are `[1,1,1,1]`, every advantage is zero and that parent contributes no useful within-group gradient. If **any** of the four rewards is undefined, the **entire** group is omitted rather than imputing a zero.

The *implemented* training objective is advantage-weighted **mean token cross-entropy on the assistant completion**, with equal total weight per included task group:

\[
L_{\mathrm{batch}}(\theta)=
\frac{1}{|G|}\sum_{g\in G}\frac{1}{4}
\sum_{i=1}^{4} A_{gi}\left[-\frac{1}{|y_{gi}|}
\sum_{t=1}^{|y_{gi}|}\log p_\theta(y_{gi,t}\mid x_g,y_{gi,<t})\right].
\]

Minimizing this surrogate raises the likelihood of positive-advantage completions relative to negative-advantage ones. The per-completion mean length normalization means that long and short valid responses have comparable top-level weight. FP32 cross-entropy was computed in **128-token chunks** to reduce peak GPU memory while maintaining a differentiable objective. The method is a **single-step policy-gradient surrogate**, not a full PPO/trust-region scheme; its execution included no KL penalty, separate learned value critic, model-based reward, or policy-version importance-ratio correction. Strict unbiasedness of the policy-gradient estimator was **not established**.

### 6.6 Memory management and exactly what was optimized

The single RTX 5080 constrained training, especially backward passes through long generated Triton source files. V4 added `filter_groups_for_memory` to drop an **entire four-completion RLOO group** if any one combined prompt-plus-response exceeded the selected training token cap. This avoids silently truncating the winning or losing completion and changing the mathematical comparison. The cap could be decreased on retry after CUDA out-of-memory; the selected cap, excluded group IDs and peak allocated/reserved memory were recorded in batch reports. This introduces a **length-dependent selection bias**: the adapted policy updates preferentially use groups whose *longest* completion fits memory. It does not change the frozen evaluation outcomes, but it does change the effective training data. The exact sequence of caps and exclusions requires the WSL batch artifacts.

In a mixed group the script calculates completion cross-entropy only for assistant tokens, checks saved response bytes against token decoding, and rejects adapter-hash drift. It backpropagates over retained groups, clips gradients to norm 1, uses `torch.optim.AdamW` with LR `1e-6`, and restores optimizer moments after successful previous updates. Intermediate adapters and optimizer checkpoints are written to new names, with the final update report serving as the commit marker. A batch that is processed but has no valid mixed-reward group is **not** evidence of changed weights.

### 6.7 The Docker outage and a genuinely on-policy recovery

The original long run suffered a **systematic Docker Desktop connectivity failure** beginning at **batch 38**. The research audit identified **2,027** evaluation records with explicit Docker API connection failures (e.g. `npipe:////./pipe/dockerDesktopLinuxEngine`), not actual numerical kernel failures. The old process summary listed 74 committed/done batches but **only 38 optimizer updates**, so neither 74 nor 2,027 is an appropriate count of successful RL learning events. Not every ambiguous/failed worker record was Docker-offline (an independent Triton/MLIR abort also occurred).

`pynova_recover_onpolicy_v6.py` created a **new immutable recovery branch**. It detected the first unambiguous Docker-offline batch from saved logs, preserved the prefix **batches 0–37** by symlink, bound each completed prefix update report to a SHA-256 hash, and pinned the trusted V4 runner, correctness-only V3 worker, baseline adapter, original manifest and Docker image identity. **From batch 38 onward**, it used the adapter after the last valid update and **regenerated** candidates under the resumed policy. Merely recycling post-38 candidates from the old broken run would have been off-policy once newer gradient updates changed the actor.

Recovery V6 preflighted Docker/CUDA before generation and evaluation; verified all expected candidate/evaluation identities; stopped on explicit host-launch errors or too many unknown workers; quarantined new branch's Docker-disconnected records; acquired an exclusive runner lock and permitted safe stop only after a committed batch. On memory errors it could retry the training stage with progressively smaller whole-group memory caps; **non-OOM training errors were not silently retried**. The original evidence remained intact, and the recovered run must **not** be mislabeled an uninterrupted original training run.

The evaluated recovered checkpoint was frozen by adapter SHA-256 **`58cb387f3be7bc49c0eeb742caa234409ab390fa63317aa5da460a616d5c4704`** (see §8). The exact last batch index and number of successful optimizer updates represented by that checkpoint **cannot be established solely from the surviving chat/aggregate report**; inspect the V7 benchmark manifest, recovery branch and terminal `update_report.json` files rather than guessing that all 125 planned batches were completed.

### 6.8 What the final RL study did — and did not — establish

The pilot's 38-parent in-sample candidate success improvement motivated further controlled testing but **did not establish transfer**. In the later locally exact-parent-disjoint 50-task development benchmark, the SFT checkpoint achieved **5/49 = 10.2%**, the pilot GPU-only adapter **4/49 = 8.2%**, and the recovered RL adapter **4/49 = 8.2%** (see §10 and §19). The final RL checkpoint therefore did **not** demonstrate improved correctness generalization over SFT. No speedup conclusion follows from final training or final evaluation; the long-run reward and final GPU evaluator were correctness-only.

Interpretation is constrained by limited memory, a sparse binary reward, possible lack of within-group contrast, unequal completion lengths, noisy engineering failures, exact rather than semantic holdout separation, and the absence of a genuinely untouched external test set. **We did not validate all possible kernels** or compare against a train-time GPT-6 policy. This is a tightly defined outcome for this 8B foundation, data preparation, policy-gradient surrogate, training budget and evaluator—not a general verdict that reinforcement learning for kernel generation cannot work.

**Replication checklist for this section:** archive both original and V6 recovery directories, frozen 2,000-task JSONL and checksum, original/recovery manifests, `correctness_only_transition_v3.json`, V4 and V3 worker script bytes/SHA pins, Docker image ID, per-candidate response token traces and evaluations, per-batch memory exclusions, all `update_report.json`, optimizer and adapter weights, and the *evaluated* adapter hash. These have not all been synced to the GitHub repository; report narrative alone is not executable replication.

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

## 17. Original closeout conclusion (historical snapshot)

At the initial closeout, the recovered online-RLOO checkpoint had **not** demonstrated improved development-set correctness over SFT (4/49 versus 5/49), and the frozen GPT-6 candidate set had achieved 44/49. The later V8 unmodified-foundation control and the reconstruction of the November RL pilot's correctness/speed ablations are recorded in §§18–19. The **integrated final interpretation is now §20**; retain this numbered section as a chronology record rather than treating it as the last word.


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

The pilot compared **three separately trained experimental adapters against the same supervised checkpoint**. The reward weights are **verified directly in `pynova_rloo_001_v2.py`**, not merely inferred from the historical description: `WEIGHTS = {"static": 0.10, "semantic": 0.40, "gpu": 0.50}`. The following table spells out the difference.

| Variant | Reward/advantage actually optimized in the one-step pilot | What it encouraged / risk |
|---|---|---|
| **Original SFT** | **No pilot RL update**; fixed 21 Nov SFT adapter | Baseline for the ablation; **not** the unmodified upstream DrKernel foundation |
| **GPU-only RLOO** | `r = 1` only for GPU-verified correct candidate; `0` for validly judged incorrect candidate; undefined otherwise. Within a group, `A_i = r_i − mean(r_others)` | Directly rewards tested correctness. No additional reward for plausible or pretty code; no speed reward |
| **Blended RLOO** | `r = 0.50·r_GPU + 0.40·(ChatGPT_semantic_score/10) + 0.10·static_score`, and the **same leave-one-out baseline** | Can differentiate stylistic/semantic quality among candidates with the same GPU verdict, but a GPU-incorrect candidate can still receive a positive numerical reward from semantic/static scores |
| **Matched Dr.GRPO ablation** | Same 0/1 GPU correctness evidence as GPU-only RLOO; **group-mean** centering `r_i − mean(r_group)` (no standard-deviation normalization), with a **fixed-token-budget** normalization rather than RLOO's per-completion mean CE | Tests a different advantage scale and response-length weighting, not a different trusted correctness signal |

For the blended arm, `static_score` was constrained to [0,1] and `ChatGPT_semantic_score` to [0,10]. **GPU evidence was still mandatory**: if a candidate's GPU reward or semantic review was unavailable, the blended scorer treated its reward as undefined. The fractions 50/40/10 are **reward mixture coefficients**, not an observed split of predictive importance or proof that ChatGPT's reviews were calibrated. The semantic reviewer was an **auxiliary scoring signal**, never execution-ground-truth.

**Example:** if GPU correctness fails but the semantic score is 8/10 and static score 0.8, the blended reward equals `0.50×0 + 0.40×0.8 + 0.10×0.8 = 0.40`. GPU-only assigns `0` to the same validly failed candidate. Thus blended mode can make a wrong but superficially convincing completion preferable to a less polished wrong completion. This is an *objective-function property*, not evidence that such a failure necessarily occurred or caused the observed results.

**Pilot training history and estimator caveats.** The original 150 archived pilot responses and associated source/GPU/semantic records were replayed for **one** conservative adapter optimizer step; the vetted GPU-only RLOO pilot used **12 reward-contrasting groups and 48 active completions**. Its original generation used a modified sampling policy (top-k 20 and repetition penalty 1.06, among other settings), while the policy-gradient loss used **unwarped** model likelihood. Original prompt token IDs/behavior log-probabilities were not preserved exactly. The script therefore labels this a `group_RLOO_with_unwarped_logprob_surrogate` with `on_policy_unbiased_claim=False`: it is **not an unbiased reproduction of the generation policy**. The Dr.GRPO arm for the historical comparison was generated by `pynova_drgrpo_matched150_v1.py`, which audited the *same* 150-evidence set and performed a **matched one-step surrogate** with group-mean centering and fixed 4,096-token denominator. It should not be conflated with a separate exploratory script `pynova_drgrpo_gpu_only_pilot_v1.py`, which contains a clipped multi-epoch PPO-like training routine; the source records here do not establish that the latter trained the reported matched-150 Dr.GRPO adapter.

**Consequent design decision:** Because the blended reward can give credit to objectively incorrect code and the pilot did not demonstrate superior generalization for blended mode, we selected **GPU-only 0/1 rewards** for the eventual larger training effort, and moved to **fresh, exactly recorded generation from each latest adapter** rather than surrogate replay. The full final online procedure, memory restrictions, Docker recovery and rationale are given in §6.

The pilot provided two distinct observations:

1. **Positive in-sample direction:** the GPU-only RLOO arm solved five more scorable candidate attempts and had higher conditional GPU speed ratios than the SFT arm on the 38 training parents. The difference was small, inconclusive and did not imply fewer failures on unseen parent tasks.
2. **No confirmed transfer:** the later distinct-parent development evaluation found **SFT 5/49 (10.2%)**, pilot RL **4/49 (8.2%)**, and recovered RLOO **4/49 (8.2%)**. Its narrower correctness-only protocol did **not** time kernels, and its single-sample task distribution differs from the pilot. Thus one cannot interpret the raw difference between 18.24% and 10.20% as a causal performance decline or proof of task difficulty.

**Scientific conclusion:** The pilot is consistent with the system learning a task-dependent improvement on references already encountered during RL. It is also compatible with sampling variation. In the follow-up benchmark, there was **no evidence** of a corresponding generalized gain over SFT. Describing both findings is more informative than claiming RL was uniformly unsuccessful, or that its early speed metrics demonstrated transferable GPU optimization.

**Reproduction requirements:** Archive \`~/pynova-training-runs/rl-38parent-3arm-8192/\` and the Dr.GRPO ablation's output directory, plus the exact scripts \`pynova_rl_regression_38_v2.py\` and \`pynova_drgrpo_eval_38_v1.py\`, their hashes, 38-parent task manifests, evaluation receipts, response JSONL, per-kernel raw timing distributions and optimizer checkpoint SHAs. The aggregated historical report archived in GitHub **does not substitute** for those primary artifacts.

## 20. Integrated conclusion after the historical RL pilot and V8 base control

**Three empirical findings must be reported together rather than cherry-picked.**

First, supervised fine-tuning changed the end-to-end output behavior of the locally hosted 8B DrKernel foundation. The unmodified model achieved **0/50** passes under this specific generation/extraction/static/GPU pipeline, whereas the additional SFT adapter achieved **5/49**. Because **43/50 base generations failed code extraction**, the outcome is evidence of improved *harness-compatible end-to-end behavior*, not proof that SFT taught GPU programming to a model that previously lacked the ability. The matched SFT-only five wins over base were not conventionally significant under the exact paired test (p=0.0625).

Second, in the **38 previously encountered RL training parents** and four stochastic completions per parent, the GPU-only single-update RLOO pilot produced **32/148 correct**, compared with **27/148** for its matched SFT baseline, while reporting a better conditional geometric-mean speedup ratio (**0.646× versus 0.464×** relative to the `torch.compile` reference). Those are **positive, descriptive in-sample observations**, not independent generalization or proof of a faster system. The paired, parent-cluster bootstrap 95% CI for the correctness difference (**−2.70 to +8.78 percentage points**) crossed zero. The blended and Dr.GRPO ablations likewise had positive but statistically inconclusive correctness differences (§19).

Third, the later **fresh-generation, correctness-only online-RLOO** process used 2,000 frozen training parents with four sampled completions per task, a binary GPU-correctness reward, task-level leave-one-out advantages and sequential LoRA adapter updates. Its execution was interrupted by a Docker outage and recovered by preserving valid early checkpoints and regenerating affected later samples from the updated policy (§6). On the separate 50-task development cohort, it did **not** outperform the SFT checkpoint (**4/49 versus 5/49**); the earlier pilot adapter likewise achieved **4/49**. The GPT-6 candidate set achieved **44/49**, but generation was not blinded or inference-compute-matched.

These results collectively support a narrow conclusion: **we could change the local model's output distribution and obtain suggestive within-training-parent correctness gains, but we did not demonstrate improved correctness generalization from the executed RL procedure.** Neither GPU speed optimization by the final RL system nor model-size-controlled superiority over frontier LLMs was established.

**Why the study matters:** it preserves a full model-development trajectory—training-data selection, verified execution rewards, a positive exploratory pilot, a failed cross-distribution replication, an infrastructure-induced on-policy recovery, and a matched unmodified-base control—instead of reporting only the best-looking intermediate score. A genuinely untouched, provenance-audited external task set, raw artifact archival, audit of the base-model source-extraction mismatch, and measured end-to-end acceleration would be required to support stronger scientific or commercial claims.

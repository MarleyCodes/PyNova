# PY//NOVA — DrKernel corpus-scale SFT/RL integration v1 (2026-11-18)

**Owner:** Training, RL and evaluation. **Dataset owns acquisition, trajectory
extraction, correctness fixtures, independent GPU evidence and split policy.**
Do not regenerate from FINAL, do not run 1-example pilots, do not hand-edit
optimized targets, and do not execute unreviewed generated code.

## 0. Known evidence versus implementation

| Component | Code actually inspected | Evidence of execution | Integrated now |
|---|---|---|---|
| Recovered DrKernel coldstart references | v47 provenance audit, 8,920 records (8,076/405/439) | 8,920 SHA-audited source records; no curated Triton targets in recovered reference export | Dataset owns full message re-extraction; new shared task schema below |
| Source multi-turn trajectories | Official HKUST-NLP coldstart-8k Parquet schema: 10 messages, 5 assistant turns per row | Public dataset has 8,920 five-turn trajectories; exact usable optimized targets/feedback successes **not locally counted** | Await Dataset's exact-source, original-messages export; historic teacher actions cannot be on-policy |
| v46 sampled static-review RLOO (PR #38) | \`training/v46_grouped_rl.py\`, scoring rubric, original token rollouts | **20 sampled completions** (5 parents×4), **20 detailed reviews**, 6 \`no_obvious_risk_identified\`, **3 groups** with differing eligible review rewards; local optimizer state is gitignored, no remote proof of completed v46 adapter update | Reuse \`quality_from_axes\`, \`score_reward\`, \`active_advantages\` unchanged. DrKernel Qwen3 generator + QLoRA updater added here; never call them on <100 train parents |
| Older execution RL / PR #10 | \`training/rl_pilot.py\`, \`autokernel/rl_reward.py\`, \`training/rl_v2_policy.py\` | \`AUTOKERNEL_RL_PILOT.md\` records an actual first one-step Qwen2.5 pilot (2 static-invalid sampled completions, zero candidate GPU launches, 56 changed adapter tensors); PR #10 describes measured-v5 GPU-correct candidates and v2 prospective reward policy | Preserve old code and policies; no invented generalization to DrKernel tasks. \`reduction-train-v2\` and \`SUM_TASK\` are hard-coded: **execution reward not yet ported** |
| v45 audited in-context repair (PR #45) | \`autokernel/native_repair.py\` plus \`drkernel generate --parent-run\` | CPU implementation/test; PR text explicitly reports **no new audited repair execution** | Distinct stage and provenance; **not** policy RL. PR #45 is stacked, not automatically merged in this Training branch |
| One-example QLoRA feasibility (PR #54) | \`drkernel_poc_train.py\`, \`drkernel_poc_eval.py\` | Adapter save/reload and 1/1/2 source review completed; **zero generated-candidate GPU launches** | NF4 loader and trainable LoRA helper reused. Never treat this as evidence of capability gain |
| Native correctness harness (Dataset PR #55) | \`autokernel/native_runner.py\`, \`_native_worker.py\` | Existing vetted native contracts and source-bound approvals; only 4 task contracts in current inventory | **Blocked for corpus-scale pass labels:** existing numerical auditor does not guarantee a Triton kernel actually launched or forbid reference-only fallback |
| New v1 integration (this branch) | \`training/drkernel_corpus_bridge.py\`, \`training/drkernel_policy_rl.py\` | **CPU tests only**; no new QLoRA run, candidate execution, bulk reviewer calls or benchmark | Versioned task join, rubric, RLOO, origin/stale-policy gates, fresh-policy DrKernel sampler and saved-token updater |

Links:
- [v46 PR #38](https://github.com/MarleyCodes/PyNova/pull/38)
- [execution reward v2 PR #10](https://github.com/MarleyCodes/PyNova/pull/10)
- [audited repair PR #45](https://github.com/MarleyCodes/PyNova/pull/45)
- [Dataset PR #55](https://github.com/MarleyCodes/PyNova/pull/55)
- [DrKernel proof of QLoRA feasibility PR #54](https://github.com/MarleyCodes/PyNova/pull/54)
- [coldstart dataset card](https://huggingface.co/datasets/hkust-nlp/drkernel-coldstart-8k)

## 1. Common Dataset task manifest — exact format

Dataset must write **immutable** \`manifest.json\` and exactly three JSONL
files (not the same test partition as train) using
\`pynova_drkernel_corpus_task_manifest_v1\`:

\`\`\`json
{
  "schema_version": "pynova_drkernel_corpus_task_manifest_v1",
  "owner": "Dataset",
  "source_revision": "EXACT_DATASET_REVISION_OR_CONTENT_PIN",
  "required_interface": "triton_python_ModelNew",
  "files": {
    "train": {"path": "train.jsonl", "sha256": "64_HEX_SHA256", "count": 8076},
    "dev": {"path": "dev.jsonl", "sha256": "64_HEX_SHA256", "count": 405},
    "final": {"path": "final.jsonl", "sha256": "64_HEX_SHA256", "count": 439}
  }
}
\`\`\`

**Counts above are upstream reference partition counts, not a claim they have
usable verified targets or execution contracts.** Dataset must fill the
*actual* accepted counts and hashes; this illustrative manifest is not runnable.
Never move already-exposed parent groups to new heldout partitions.

Each JSONL record contains:
\`\`\`json
{
  "task_id": "drkernel:123",
  "parent_task_id": "drkernel:123",
  "task_group_id": "same-task-all-variants",
  "split": "train",
  "reference_python_text": "import torch\n... class Model ...\ndef get_inputs() ...\ndef get_init_inputs() ...",
  "reference_sha256": "64_HEX_SHA256",
  "input_provider": "source_helpers",
  "correctness_contract": {
    "task_id": "drkernel:123",
    "sha256": "64_HEX_SHA256",
    "verifier": "dataset_kernelgym_contract_v1",
    "backend_requirements": {"must_execute_triton": true}
  },
  "target_source": null
}
\`\`\`
\`input_provider="trusted_native_contract"\` is only for Dataset's narrow
native test definitions with \`reference_origin="dataset_native_contract"\`.
Do not invent \`get_inputs\` by executing or guessing source. Source code is
AST-parsed **as inert text**; source itself is never imported by this bridge.
The native task library must independently protect reference fixtures.

Dataset shall also preserve source \`messages\`, five turns, individual
assistant-source hashes, feedback, best-round metadata, original upstream
IDs, provenance and previous-checkpoint exposure in an **adjacent immutable
trajectory archive**. That archive is **not an on-policy rollout batch**.
All variants, repaired samples and teacher siblings of one ancestor must stay
in one split. \`source_sha256\` equality/AST matching is necessary but not
sufficient to rule out semantic leakage.

## 2. Working training connections

\`training.drkernel_corpus_bridge\`:
- CPU-only manifest, SHA, AST, parent, helper, contract audit;
- replay of v46 review policy by importing **its original**
  \`score_reward\`, \`quality_from_axes\`, \`active_advantages\`;
- exact rollout, candidate, reference, contract, prompt, tokenizer,
  policy-adapter and original sampled-token identity. Reject stale and
  historical/external tokens for policy-gradient updates;
- RLOO within each task, no task-spanning baselines or score clipping,
  retaining detailed risk/evidence for all five axes;
- reviewer and execution outcome records **separate**. No reward mixture
  chosen or inferred. Correctness truth must come from Dataset's
  independently replayed auditor with backend launch tracing;
- DEV-only within-parent reviewer ranking versus executed-success concordance.
  If no independently verified labels, return \`insufficient_verified_dev_comparisons\`,
  never a fabricated AUC or mixture.

\`training.drkernel_policy_rl\`:
- supports fresh **DrKernel-8B pinned Qwen3** NF4+rank8 LoRA generation
  directly from frozen base: initial B=0 LoRA policy is saved **before**
  stochastic sampling, rather than requiring a new SFT checkpoint;
  reuses the evaluated v47 DrKernel prompt-B source guidance verbatim;
  optionally starts a new, freshly sampled round from an exact prior
  SFT adapter or a previous one-step RLOO adapter plus source report;
- preserves full sampled token sequences, prompt lengths, response/source
  hashes and frozen generation parameters; 4 samples per task, temperature
  1.0, top-p 1.0, top-k 0; no generated-code execution;
- one *fresh* exact-policy grouped RLOO QLoRA update from original tokens,
  using preexisting v46 \`nll\` and \`active_advantages\`, requires
  at least 10 distinct safe, varying groups after review;
- has a hard input preflight of >=100 distinct TRAIN parents, tokenizer
  and revision checks, GPU free-memory gate, and explicit generation/update
  timing/peak allocated-memory records. A run is not automatically restarted
  on failure; preserve partial rollouts and resume only under a separately
  reviewed deterministic RNG protocol. It never autonomously judges code.

**Limitations not to conceal:** v46's source reviewer was run using ChatGPT
with per-axis evidence; that does not establish GPU correctness or speed.
This first adapter-update connection uses the **unmixed static v46 signal**.
Legacy execution reward v2 needs a new Dataset-owned task-general performance
profile/receipt verifier (it is hard-coded to one reduction task). Do not
port its numerical thresholds by copying code blindly or combine it with
reviewer scores by fiat. Version and test any combined reward policy only
after comparing reviewer rankings with true DEV outcomes. The QLoRA gradient
updater is **implemented and CPU-checked, not yet GPU-integrated/executed**
against a substantial dataset.

## 3. Existing reviewer rubric — unchanged

A: output/extraction \`0..2\` weight 10%;
B: interface/structure \`0..3\` weight 20%;
C: semantic fidelity \`0..5\` weight 45%;
D: backend feasibility \`0..3\` weight 20%;
E: optimization reasoning \`0..2\` weight 5%.

\`Q=100*(.10*A/2+.20*B/3+.45*C/5+.20*D/3+.05*E/2)\`.
Partial credit is allowed even for invalid code, but is **not a correctness
certificate**. Safety triage remains separate: \`blocked\`,
\`needs_manual_review\`, \`not_assessed\` => no policy update; only
\`no_obvious_risk_identified\` yields *eligible reviewer reward*.
The authored review must include concrete source-located evidence per axis.
Do not launch paid or bulk ChatGPT review without operator approval.

## 4. Independent execution and backend check — Dataset blocker

v47 \`native_runner.audit\` verifies source approval, reference worker logs,
host numerical comparison and frozen contract, but the inspected
\`_native_worker.py\` calls \`ModelNew.forward\` without instrumenting Triton
launches. Hence numerical agreement alone can be obtained with a copied
PyTorch reference or an unused \`@triton.jit\` definition; do **not** give
a Triton-execution reward for that.

Dataset must deliver a versioned, independently replayable native result
and backend trace for each **exact** candidate source, including **at least one
actual intended Triton launch on required cases**; prevent automatic
torch-only fallback being counted as Triton optimization. Record candidate
failures separately from reference/harness/timeout/infra failures. All
candidate executions still require source-specific approvals and bounded
isolated workers; no external code on host.

The bridge's generic \`pynova_dataset_native_audited_outcome_v1\` ingestion
is currently **fail-closed**: caller JSON cannot declare its own execution
success. No proposed invented \`verified=true\` field turns a claim into
a reward. Dataset must implement/ship the source-bound independently
replayable proof to lift this gate, with negative tampering tests.

## 5. Three distinct learning mechanisms

1. **In-context repair** (\`autokernel.native_repair\`, PR #45): audit
   previous native run, then feed previous source+feedback into a **new
   generation prompt**. No weights updated, no inherited execution approval.
2. **Rejection-sampling SFT**: Dataset may curate GPU-proven successes
   from verified TRAIN ancestors. Older source only/teacher examples stay
   labeled historical until independently verified. Maintain source and
   parent provenance; assistant-only masking still applies.
3. **Policy-gradient RL** (\`drkernel_policy_rl\`): sample fresh outputs from
   **the exact saved policy**, preserve original tokens, join reviewed rewards,
   use within-task leave-one-out contrasts, update adapter once; then
   next iteration must regenerate from the changed policy.

Never treat previously sampled Qwen2.5 teacher or coldstart solutions as
on-policy DrKernel actions. Combine static and execution reward only after
precommitted DEV analysis; preserve both fields regardless.

## 6. Real scale and throughput, not a new tiny pilot

As-of repository audit:
- 8,920 coldstart rows; 8,076 original train, 405 original validation,
  439 original test references; v47 found 8,071 eligible **unpaired**
  training prompts after filtering.
- 8,920×5 = **44,600 upstream assistant turns in raw trajectories**.
  They are historical, not automatically parseable, correct, novel or
  available as fresh policy-gradient rollouts.
- Dataset PR #55 delivers **one** independently GPU-verified ModelNew train
  example, one DEV and two FINAL native parents; this is insufficient.
- v46 historical: 20 sampled responses with 20 detailed ChatGPT reviews,
  6 safety-eligible responses and 3 parent groups with reward contrasts.
  **No timing estimate** for review is established from that count.
- Eight old \`candidate(x)\` sources have historical suite-pass flags but
  need native interface/evidence revalidation; 60 static-only examples from
  32 IDs are *not* verified labels. Four native contracts only.

**First useful target:** Dataset recovers **all 8,920 complete original
message trajectories** with original 5 turns, then establishes a verified
task+contract manifest with >=100 distinct train parents before any
new model run. Start with source-aware SHA/AST extraction and provenance,
not unbounded GPU generation. Compute actual eligible target ratio and
correctness-case counts, not inflated variant counts.

First full policy batch at the hard gate, if exactly 100 accepted parents
and four answers each: **400 model completions**; worst-case 4096 new tokens
each = **1,638,400 generated tokens**. This is a token *budget*, not a
measured generation time. The user's 16GiB RTX5080 can run only one
generation/execution/update GPU stage at a time. A fresh run writes
\`generation_report.json\` (actual seconds, tokens/sec, VRAM peak),
\`update_report.json\` (seconds, VRAM peak) and separate external reviewer
and Dataset execution records. Do not claim reviewer or execution cost before
their timed receipts exist. Reviewer throughput is **likely** the manual
bottleneck, but must be measured on actual reviewed source count and elapsed
time before any paid bulk judgment.

**Costs/metrics to report per stage once measured:** total unique parents,
attempted/generated tokens, response completeness, model+GPU peak memory,
wall seconds, reviewer seconds per candidate (measured), reviewer eligible
fraction and inter-review consistency, independently GPU-verified correct
fraction (and actual Triton-launch coverage), isolation/setup/worker seconds,
optimizer step seconds, total GPU-hours, successful completions per GPU-hour.
Measure DEV reviewer-vs-execution concordance before a reward mixture is
proposed. Report single-response and audited multi-turn repair separately
on heldout parent families; compare against unchanged frozen DrKernel
at the exact same inference budget, wins/regressions/correctness and cost.

## 7. Copy/paste WSL commands — no tiny GPU experiment

**Now (CPU only):**
\`\`\`bash
(
set -e
cd ~/projects/pynova-drkernel8b-poc
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
git fetch origin feat/drkernel8b-corpus-rl-integration-v1
git worktree add ~/projects/pynova-corpus-rl-integration \
  origin/feat/drkernel8b-corpus-rl-integration-v1
cd ~/projects/pynova-corpus-rl-integration
python -m pytest -q tests/test_drkernel_corpus_rl.py tests/test_drkernel_poc.py
python -m training.drkernel_policy_rl --help
python -m training.drkernel_corpus_bridge --help
)
\`\`\`

**Only after Dataset actually delivers its full versioned manifest**:
\`\`\`bash
(
set -e
cd ~/projects/pynova-corpus-rl-integration
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
DATASET="/replace/with/Dataset-delivered-versioned-corpus"
python -m training.drkernel_corpus_bridge audit --dataset "$DATASET"
)
\`\`\`

**Only after Dataset task auditing, ≥100 TRAIN parent groups and an
operator-approved GPU window**, a fresh on-policy batch can be sampled
(not a smoke/pilot, not background work):
\`\`\`bash
(
set -e
cd ~/projects/pynova-corpus-rl-integration
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
DATASET="/replace/with/Dataset-delivered-versioned-corpus"
OUT="experiments/drkernel-corpus-rl/full-corpus-round-001"
mkdir -p experiments/drkernel-corpus-rl
python -m training.drkernel_policy_rl sample \
 --dataset "$DATASET" --split train --samples-per-task 4 \
 --output "$OUT"
)
\`\`\`

**Review handoff (manual approval for judging required):** v46 score format
per original candidate; add \`rollout_id\`, \`prompt_sha256\`,
\`raw_response_sha256\`. Preserve raw originals; never set
\`verified_correctness\` or \`measured_speedup\` from reviewer opinion.

After scores are available, CPU audit shows a **review-only** update plan:
\`\`\`bash
python -m training.drkernel_corpus_bridge audit \
  --dataset "$DATASET" \
  --rollouts "$OUT/rollouts.jsonl" \
  --reviews "$OUT/reviews-v46.jsonl" \
  --current-step 0 \
  --policy-adapter-sha256 "$(python -c \
  'import json,sys;print(json.load(open(sys.argv[1]))["starting_adapter_sha256"])' \
  "$OUT/policy.json")"
\`\`\`

No automatic optimizer step is run by the audit command.
**Run the update only after** safe reviewed within-task contrasts and
operator assessment of score/execution alignment:
\`\`\`bash
python -m training.drkernel_policy_rl update \
 --dataset "$DATASET" --rollouts "$OUT/rollouts.jsonl" \
 --reviews "$OUT/reviews-v46.jsonl" \
 --output "experiments/drkernel-corpus-rl/full-corpus-round-001-updated"
\`\`\`

There is intentionally **no command to run paid ChatGPT judging in a
bulk loop**, no command to execute unreviewed kernels, and no command to
choose a static/execution reward mixture. Dataset must provide exact
GPU verification before the latter is justified.


## 8. Substantial SFT from the same manifest (no prerequisite to RL)

\`training.drkernel_corpus_sft\` now uses the **same** Dataset task bundle
as direct RL. It accepts only TRAIN targets carrying
\`target_source\`, \`target_sha256\`, and
\`target_evidence_file\` plus its SHA-256 \`target_evidence_sha256\` at the task level. The Dataset-owned immutable
evidence file must have schema
\`pynova_dataset_verified_triton_modelnew_target_v1\`,
correctness pass, exact source+contract identity, original worker-log and
host-comparison identities, source approval, and explicitly audited
actual Triton launches. This is a **Dataset attestation boundary**:
Training checks file bytes and IDs but cannot independently replay the
GPU until Dataset supplies a trusted general native auditor. User-visible
reports MUST say that. Never treat an unaudited self-reported boolean as
a measured speedup/reward.

It reuses \`drkernel_poc_contract.tokenize_target\` for the **actual Qwen3
chat-template assistant-only target mask**, and the completed
\`drkernel_poc_train.load_trainable\` NF4 rank-8 QLoRA model. On a
corpus with >=100 distinct **eligible** train parent IDs, it trains
through the complete cohort with no dropped/truncated samples, saves a
fresh adapter and reports actual GPU memory, seconds and losses. No
feasibility smoke branch, extra checkpoint requirement or SFT dependency
in the direct RL path.

**CPU only** when Dataset delivers validated target receipts:
\`\`\`bash
cd ~/projects/pynova-corpus-rl-integration
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
DATASET="/replace/with/Dataset-delivered-versioned-corpus"
python -m training.drkernel_corpus_sft audit --dataset "$DATASET"
\`\`\`

**Only after the audited source/contract count exceeds the explicit gate
and the user approves a full GPU training run:**
\`\`\`bash
mkdir -p experiments/drkernel-corpus-sft
python -m training.drkernel_corpus_sft train --dataset "$DATASET" \
  --output "experiments/drkernel-corpus-sft/full-corpus-v1" \
  --epochs 1 --accum 2 --max-total-tokens 8192 --lr 0.0001
\`\`\`

No unreviewed source is imported/executed by the SFT trainer. The
\`source-provenance\` receipts and source dataset are preserved unchanged.
A separate frozen base/adapter evaluation under the same DEV/FINAL
inference budgets is still required before claiming improved capability.

# v47 — Reproducible supervised dataset preparation (no invented CUDA labels)

## Scientific scope

Recovered DRKernel corpus: 8,920 source records: 8,076 train, 405 validation,
439 test, according to the local 2026-11-12 audit. The references are largely
PyTorch task descriptions in source-code form. The counts are from the operator
machine; GitHub does not host the full recovered corpus.

**These records are not PyTorch→verified-Triton pairs.** The audit exports
eligible code-to-code RL prompt records but never marks them SFT-ready. Natural
language task descriptions and genuinely sequential single-core Python programs
are future data sources, *not* inferred from the existing corpus.

Existing `autokernel.dataset` already implements the **only** source of SFT
labels currently used here: approved, source-hash-matched, manually curated
training-task candidates that passed their configured container correctness
suite. It does not guarantee universal correctness, optimization superiority,
or adversarially robust safety.

## Training-side feedback analysis and stronger leakage checks

The PR #39 SFT provenance audit now compares normalized Python ASTs across
train/validation/test in addition to exact SHA-256 source and task-group
identities. This catches some formatting-disguised duplicates without
executing upstream code. It does *not* establish semantic/renaming-invariant
decontamination; unresolved near-duplicates still require separate review.

The read-only, CPU-only diagnostic
[`training/v47_feedback_scoring.py`](../training/v47_feedback_scoring.py)
can model explicit size/stride/dtype workload weights, take medians within
independent runs, and block interpretation on any observed correctness failure.
It never verifies GPU receipts, approves candidates, emits RL rewards, or
promotes an SFT label. PR #40/#41 remain exclusively responsible for trusted
GPU evidence. **Do not change their receipt or benchmark formats without
cross-chat coordination.** Read the
[training evidence and numerical failure analysis](V47_TRAINING_FEEDBACK_AND_FAILURE_ANALYSIS.md)
for the 2026-11-13 polynomial experiment, confounding in the exploratory
dtype/stride matrix, BF16/FP16 hypotheses, and proposed verifier handoff.

## Build a reproducible audit on WSL (CPU, no candidate execution)

Preserve any local work (including the previous `model.train()` hotfix)
before switching branches:

```bash
cd ~/projects/autokernel-v40
git status --short
# If you see modifications, commit or stash them yourself before switching.
git fetch origin
git switch --track origin/feat/v47-sft-dataset-preparation
source ~/projects/autokernel/.venv/bin/activate
python -m pytest -q tests/test_v47_sft_dataset.py tests/test_v47_feedback_scoring.py tests/test_v46_grouped_rl.py
python -m training.v47_sft_dataset --output-dir datasets/v47-sft-audit1
cat datasets/v47-sft-audit1/summary.json
```

**Every export requires a new output directory.** Do not overwrite datasets
used by prior experiments. `datasets/` is local data. The program checks
source-manifest/inventory hashes, original split identities and group leakage,
does AST-only source screening, and scans existing `autokernel_runs` evidence
without executing code or starting GPU jobs.

Outputs:
- `drkernel_train_prompts.jsonl`: only eligible **unpaired** train references;
  `eligible_for_sft=false`, no target. Future RL prompt pool only.
- `curation_candidates.jsonl`: local catalog run inventory, including recorded
  configured-suite correctness; not automatically training-eligible.
- `sft_train.jsonl`: empty unless `--curation` is explicitly supplied.
  Curated examples include assistant target code + a task-catalog prompt
  (not necessarily a DRKernel ModelNew interface).
- `summary.json`: split counts, eligibility, rejection reasons, file digests,
  curation count, and dataset readiness status.

## Completed local provenance audit (2026-11-13)

The operator's successful CPU-only run found **8,920** recovered references,
**8,071** eligible unpaired training prompts, **5** rejected risky/classified
train sources, and **no** exact group/source/AST cross-split conflicts.
It separately scanned **365** legacy catalog candidates (**20** configured-suite
passes and **123** provisional pairs), none of which were automatically accepted
as Dr. Kernel SFT targets. **0 curated SFT examples** were exported. See the
[full audit evidence log](research/2026-11-13-v47-sft-corpus-audit.md).

Before selecting a fine-tuning context length, profile the exported prompts.
This is a CPU-only diagnostic; without the optional locally cached Dr. Kernel
tokenizer, the report gives character lengths only and makes **no** token-fit
assertions:

```bash
cd ~/projects/pynova-sft39
AUDIT=$(find datasets -maxdepth 1 -type d -name 'v47-sft-audit-*' \
  -printf '%T@ %p\\n' | sort -nr | head -1 | cut -d' ' -f2-)
test -n "$AUDIT" || exit 1
python -m training.v47_prompt_readiness \
  --dataset "$AUDIT" --output "$AUDIT/prompt_readiness.json"
```

For exact inference-prompt token counts, rerun to a **new** output file with
`--tokenizer-snapshot /path/to/local/drkernel/tokenizer`; this uses
`AutoTokenizer(..., local_files_only=True, trust_remote_code=False)`. Token
budget must reserve room for candidate code and must be adjusted for the
actual chat template and eventual SFT target length. The legacy
`training.qlora_smoke` uses a separately pinned earlier base checkpoint
and its 1,536-token smoke-test limit; **do not mistake it for a production
Dr. Kernel-8B SFT run**.

## If verified examples exist, manually curate them

Inspect the local evidence and source for each proposed inclusion. The
candidate inventory provides evaluated run IDs + SHA identities. Review the
specific run snapshot and its approval and correctness evidence. A positive
recorded finite test-suite result is NOT an assertion of optimization.

Create `datasets/v47-human-curation.json` with explicitly approved
examples, e.g.:

```json
{
  "schema_version": 1,
  "decisions": [
    {
      "run_id": "run-REPLACE_WITH_REVIEWED_ID",
      "sha256": "REPLACE_WITH_EXACT_64_CHARACTER_SHA256",
      "decision": "include_sft",
      "reason": "Personally reviewed matching source, approval, and successful test evidence"
    }
  ]
}
```

The placeholders above are deliberately invalid. It is acceptable to specify
`"decisions": []`, yielding an empty SFT file. Do not fabricate selections
or reasons simply to make a training run start. Create a **new** output:

```bash
python -m training.v47_sft_dataset \
  --output-dir datasets/v47-sft-curated1 \
  --curation datasets/v47-human-curation.json
```

The older, reviewed `autokernel.dataset.export_curated()` gate rechecks
approved source bytes and matching GPU evaluation records for every selection.
Any bad, revoked, or held-out record causes the export to fail.

## QLoRA supervised smoke test only after curation

If `summary.json` reports nonzero `curated_sft_examples`, the existing
training smoke test can consume the actual exported chat-format SFT file:

```bash
python -m training.qlora_smoke \
  --dataset datasets/v47-sft-curated1/sft_train.jsonl --epochs 1
```

This is a short supervised plumbing run, **not** a full SFT curriculum.
The trainer requires a nonempty train-only curated dataset and produces a
local LoRA adapter. Its prompt/target interface differs from the DRKernel
`ModelNew` interface, and the two are not silently combined.

## What we may claim in the paper

- 8,920 recovered PyTorch reference records; 8,076 train / 405 validation /
  439 test (operator's observed counts).
- Full provenance and held-out checks; creation of an unpaired train prompt pool.
- SFT labels only after independent approval, test-suite verification, and
  explicit human curation; report the **actual** resulting label count.
- No natural-language-only or sequential Python benchmark examples are implied
  by the DRKernel input corpus.
- The v46 experiment used static-reward RL and **did not** establish GPU speedups.

Do not state that SFT training was completed, that all 8,076 references have
optimized CUDA targets, or that a tested finite suite proves universal correctness.

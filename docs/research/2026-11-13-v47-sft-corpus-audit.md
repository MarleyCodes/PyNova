# PY//NOVA research log — v47 recovered-reference SFT audit

**Date:** 2026-11-13 (reported from local WSL, Europe/Amsterdam)  
**Source of numbers:** Operator-provided stdout/summary.json, not independently mounted local files in this GitHub change.  
**Code branch:** `feat/v47-sft-dataset-preparation` (draft PR #39).  
**Status:** Successful provenance audit and inert prompt export; **zero positive optimization training targets**.

## Question

Can the recovered Dr. Kernel reference corpus be made reproducible, checked for train/validation/test leakage, and exported into training-side prompts **without inventing optimized Triton supervision**?

## Method

The operator created a detached Git worktree from `origin/feat/v47-sft-dataset-preparation` and ran CPU-only tests followed by `training.v47_sft_dataset`, passing explicit paths for the **local** v40 recovered references and v41 inventory. The audit:

- verifies SHA-256 digests from both parent manifests and per-record source identities;
- enforces unique upstream IDs and unchanged group/split metadata;
- rejects cross-split task-group, exact-source SHA-256 and exact Python AST collisions (the latter ignores comments/formatting, not variable renames or behavioral equivalence);
- screens training-side references for AST-parseable `Model.forward` structure, length bounds, inventory classification and lexical risk;
- exports eligible **unpaired** code-to-code prompts with `eligible_for_sft=false`, no assistant target and no source execution;
- uses the existing legacy `autokernel.dataset.scan` inventory path for historical catalog candidates, without reexecuting them;
- leaves `sft_train.jsonl` empty unless a separate human curation manifest and validated target evidence exists.

The first attempt failed before exporting because `/home/marley/projects/autokernel-v40/autokernel_runs` was absent. An intact legacy run directory was found at `/home/marley/projects/autokernel/autokernel_runs`; the audit was then rerun successfully using that real directory (not a fabricated empty inventory). No GPU, model inference, candidate execution, SFT or RL training was performed.

## Results (reported)

| Metric | Value |
|---|---:|
| Preflight CPU unit tests | **26 passed** |
| Total recovered reference records | **8,920** |
| Train / validation / test | **8,076 / 405 / 439** |
| Eligible inert code-to-code **train prompts** | **8,071** |
| Rejected train references | **5** |
| Rejection cause | Inventory classification / lexical risk |
| Cross-split group leakage detected | **No** |
| Cross-split exact-source leakage detected | **No** |
| Cross-split exact-AST leakage detected | **No** |
| Historical legacy catalog candidates scanned | **365** |
| Legacy candidates passing configured finite suites | **20** |
| Provisional paired inventory records **not used for SFT** | **123** |
| Verified/curated optimized SFT labels exported | **0** |
| Untrusted reference/candidate code executed | **No** |

**Source identities (reported SHA-256)**:

- Recovered reference JSONL: `7702d8d5f7f5f3264d5826afaac16f295a1cf5f9d2f890cbd7ea9e034f097839`
- v41 inventory JSONL: `d0ae0fc6c857e6ecb13f9f43f29626cf3a88fa44d0564678059715e5ffb3a26f`
- Output `drkernel_train_prompts.jsonl`: `c3e9b1fd6955a401aa6f9151aa172590e897ae20f45d589d2476c284d0f46c54`
- Output `curation_candidates.jsonl`: `ed24ff8c747798a563ad8f24c05ec9429ded2e0a88524d025787baef504bb44a`
- Output `sft_train.jsonl` (empty): `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`

**The 20 legacy configured-suite passes are not independently verified Dr. Kernel GPU-positive examples**; they belong to a separate catalog history. The shared historical set of 44,600 candidates, 5,834 interval-selected potential candidates and 3,891 task parents is a *different* corpus/population and cannot be substituted for these 8,920 recovered references or 8,071 audited prompts. Historical H100 performance and correctness are not authenticated training labels.

## What was actually proved—and not proved

The expected SHA chain and split/AST invariants were verified by the local CPU audit, and 8,071 **train-only prompts** were exported reproducibly. That is a useful provenance milestone, **not SFT readiness**. No `ModelNew` optimized completion was verified and curated as a train label.

There is no claim that there are no semantic near duplicates: variable renamings, equivalent mathematical programs, different tensor formulations, and benchmark contamination are not covered by the exact AST hash. A 26-test CPU pass is not evidence that upstream reference code is semantically safe or correct. The exact local paths, manifests and run inventory should be preserved; this GitHub note is a summary, not a substitute for their raw bytes.

## Next steps, within training-chat scope only

1. **Profile prompt lengths and tokenizer budget**, not training labels, with [`training.v47_prompt_readiness`](../../training/v47_prompt_readiness.py). An optional local tokenizer provides exact chat-template token counts without model inference or network access. Character counts alone are *not* token counts. Decide context/output reserve before attempting QLoRA.
2. Review optional possible near-duplicates **read-only**; avoid aggressive approximate deduplication without a documented false-positive policy. Freeze held-out IDs before optimizing prompts.
3. Agree on a **read-only verified-evidence export** with the GPU Verification chat (PR #40/#41), preserving candidate SHA, contract/harness/image IDs, exact tested input domains, numerical failure status, independently observed per-size timings and run identities.
4. Produce human-curated training targets **only after independent verification**. Then compare frozen-baseline generation, verified SFT, and a future separately controlled RL process with identical held-out tests and budgets.
5. Keep PR #38 experimental policy-gradient work separate. No existing reward can automatically promote the legacy 20 suite-passing candidates or the partially correct polynomial kernel.

## Local audit command used

```bash
BASE="$HOME/projects/autokernel-v40"
RUNS="$HOME/projects/autokernel/autokernel_runs"
cd ~/projects/pynova-sft39
OUT="datasets/v47-sft-audit-$(date -u +%Y%m%dT%H%M%SZ)"
python -m training.v47_sft_dataset \
  --references "$BASE/training/v40-references/recovered-20261111/references.jsonl" \
  --inventory "$BASE/training/v41-inventory/audit-20261111/inventory.jsonl" \
  --runs-dir "$RUNS" --output-dir "$OUT"
```

Every run uses a **new output directory**; the script refuses to overwrite earlier datasets. Original manifests and exported file SHA-256 digests should be retained together.

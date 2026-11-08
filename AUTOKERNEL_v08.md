# AutoKernel v0.8 — Trusted task catalog and conservative dataset export

This patch **adds new modules**; it does **not** replace the working v0.7 controller,
Docker worker, approval workflow, or paired benchmark.

## Scope and limitations

- A **versioned catalog of 20 tasks** across elementwise (4), reduction (4), normalization (4), matrix operations (4), and fusion (4).
- Trusted, manually authored PyTorch reference functions for all tasks, tested on CPU.
- A read-only inventory builder that scans the **existing** v0.7 `autokernel_runs/run-*` records and verifies source bytes against recorded SHA-256 hashes.
- Manually gated **SFT** export using exact source approval, matching successful container evaluation, and a human-written curation reason.
- **No automated preference labels:** all v0.7 paired classifications are provisional, not automatic rewards.
- The existing GPU runner still supports **only** `elementwise_polynomial_001`. Other 19 tasks are catalog-only: they are **not** yet evaluated by v0.7. This patch does not make their proposals runnable or verified.
- Nothing in this patch executes model-generated code, downloads models, trains weights or grants execution approval.

### Split design

| Split | Families | Number of tasks |
|---|---|---:|
| Train | Elementwise, reductions, fusion | 12 |
| Validation | Normalization | 4 |
| Held-out test | Matrix operations | 4 |

This is a **pilot split** and by itself cannot prove generalization. Do not train on validation or held-out test task solutions; holdout is by family to reduce leakage.

## Install in WSL Ubuntu

Copy `autokernel_v08_patch.zip` into `/home/marley/projects/autokernel/`.

```bash
cd /home/marley/projects/autokernel
source .venv/bin/activate
backup="$HOME/autokernel_backups/before_v08_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
cp -a autokernel tests "$backup/"
unzip -o autokernel_v08_patch.zip
python -m pytest -q
```

In the supplied sandbox, **107 tests passed, plus five subtests**. The count can differ locally if your v0.7 tests differ from the archive provided.

## 1. Inspect/export the task registry

```bash
python -m autokernel.task_catalog list
python -m autokernel.task_catalog export --output datasets/v08/tasks.jsonl
```

The `runner-ready` flag is currently true for the polynomial task only.

## 2. Build the read-only experiment inventory

```bash
python -m autokernel.dataset --runs-dir autokernel_runs --output-dir datasets/v08
cat datasets/v08/summary.json
```

Outputs:

- `datasets/v08/candidate_inventory.jsonl`: verified snapshot identity, source kind, task split, whether an exact matching candidate evaluation passed its configured suite; **not training-ready**.
- `datasets/v08/paired_inventory.jsonl`: paired records, provisionally described, with **preference training explicitly disabled**.
- `datasets/v08/sft_train.jsonl`: **empty unless explicitly curated**. It is overwritten each export, so stale training labels are not reused.
- `datasets/v08/summary.json`: counts and warnings.

`configured_suite_passed=true` means only that a matching evaluation record reports passing the configured finite test suite. It does not prove universal correctness, authenticity against a malicious local attacker, or GPU performance superiority.

## 3. Optional manual SFT curation

Only after personally checking the source and its correctness record, create e.g. `datasets/v08/curation.json`:

```json
{
  "schema_version": 1,
  "decisions": [
    {
      "run_id": "run-REPLACE_WITH_VERIFIED_RUN",
      "sha256": "REPLACE_WITH_64_HEX_CHARACTER_SOURCE_SHA256",
      "decision": "include_sft",
      "reason": "Reviewed this source and its matching correctness evidence for SFT inclusion"
    }
  ]
}
```

**Do not use the placeholders literally.** Curation requires a real `run_id`, exact 64-hex SHA-256, and matching approved source in the `train` split. Use *zero decisions* initially if you haven't curated anything. The actual default scan **does not require** a curation file.

Then:

```bash
python -m autokernel.dataset --runs-dir autokernel_runs \
  --output-dir datasets/v08 --curation datasets/v08/curation.json
wc -l datasets/v08/sft_train.jsonl
```

This produces chat-format training examples from explicitly curated correct kernels, preserving source kind (`seed` vs `model_generated`). The user prompt is **catalog-derived**, not a claim to reproduce Qwen's original generation prompt. SFT examples are not labeled as proven performance improvements.

Do **not** use the original misleading 1.677x single-run ratio to rank candidate quality. The v0.7 paired result found no established improvement. Future preference training will require independent replication and stricter curation.

## Next milestone (v0.8b / v0.9)

Generalize the GPU correctness runner **per task**, including signatures, input generators, tolerances, and test cases; then gather multiple evaluated candidates from each train family. Keep explicit code review and approval before execution. Only after the dataset passes a quality audit should we do a small QLoRA fine-tuning smoke test.

## Security and provenance caveats

The dataset importer never imports candidate source. It rejects a changed source hash, missing/symlinked snapshots, inconsistent task IDs and unevaluated claims. The source JSONL evaluation records are still locally editable; this is a provenance and consistency check, **not** an adversarially secure proof. Manual approval is not equivalent to secure isolation. v0.7 GPU Docker execution still shares driver interfaces and should be limited to explicitly reviewed candidates.

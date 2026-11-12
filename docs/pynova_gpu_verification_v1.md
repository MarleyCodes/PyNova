# PY//NOVA: RTX 5080 verification and historical candidate review queue

This branch extends the independent, per-source-SHA approved native evaluator from PR #40.
**Neither selection nor staging imports or executes candidate Python.**
Every new GPU execution still requires exact-source inspection, manual approval, and the separate GPU-container-risk acknowledgement. The evaluated result is immutable (one evaluation per directory). Container isolation reduces risk but is not a GPU security VM.

## Candidate status

- 8,920 imported reference tasks, 44,600 historical candidates, 35,680 historically scored.
- 23,947 historical correctness successes and 7,537 historically correct faster-than-reference results **on H100**. These are untrusted ranking hints for verification, not local PyNova labels.
- `drkernel:7665:turn3` source SHA `9009d4aa229c3784bbf31eb04de25f2726a32f910152a6986d7b5bd4950cb68b` passed 18 independent RTX 5080 correctness cases in the v2 run. It is not yet independently performance-verified or eligible for training.

## Observations from local v3 (legacy CUDA-event timing)

- Full historical queue scan: 44,600 candidates, 40,380 training rows; 5,834 historical positives inside the configured 1.10–10.0x range; 21 identity/source-hash rejects; 3,891 unique eligible training parents. The selected 30 were *all unclassified*, because the import omitted family columns. The persisted AST taxonomy fallback is designed to address this; its real corpus distribution has not yet been rechecked.
- Verified benchmark v3 `drkernel:7665:turn3`: `correctness_passed` with an independent audit.
- Median speedup vs `torch.compile`: 4,096: 25.142x; 262,144: 9.543x; 4,194,304: 1.011x.
- Worst individual benchmark round vs `torch.compile`: 18.095x; 1.714x; 0.978x respectively. One 262,144-element candidate round rose to ~62 microseconds while others were ~6 microseconds. Do not claim an optimized training-positive example from this run.
- The CUDA Graph method was introduced to reduce host launch/pacing distortion for repeated small GPU work. It measures **amortized CUDA graph replay latency**, a different methodology from the original event timing; **do not numerically pool v3 and later samples.**
- Independent GPU verification of the new CUDA Graph benchmark path is still required.

## Benchmark improvements

For trusted contract `drkernel_7665_nanmask`, benchmark float32 contiguous inputs containing NaN and infinity at sizes **4,096, 262,144 and 4,194,304**. Each of three benchmark rounds separately runs reference and candidate in restricted GPU Docker processes. For each size, each process:

1. Derives identical deterministic inputs from host-owned contract and seeds (not candidate `get_inputs`).
2. Runs the function before timing; verifies CUDA output shape and dtype; produces a SHA-256 receipt over exact bool output bytes.
3. Warms up on a side CUDA stream, captures 32 fixed-shape calls into a CUDA graph, and measures twenty CUDA-event graph replays; each replay time is divided by 32 to estimate amortized GPU latency for eager PyTorch, `torch.compile` (reference process), or candidate (candidate process). CUDA graph capture can fail for unsupported operations; those records must fail closed, not silently switch timing methodology.
4. Rechecks output determinism and input/state non-mutation.

The host compares matching independent result hashes for **every size and round** before accepting any timing evidence. It also rejects mismatched CUDA graph timing-method metadata. It preserves per-size samples, medians, per-round medians and minimum per-round speedups. The `large_size_10pct_speedup_consistent` field is a **triage indicator**, not proof of a general speedup or authorization for training. Benchmarks can be perturbed by other GPU workloads: close MTG Arena and other GPU consumers before evaluating. CUDA-event timings measure the local fixture, not a general hardware-independent result.

Only the nanmask contract currently has these large fixtures; older `polynomial` and `stateful_affine` contracts preserve their small-fixture timing.

## Read-only historical queue (CPU)

```bash
cd ~/projects/pynova-gpu-pilot-7665
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
DATA=~/projects/autokernel-v40/training/pynova-curated-v1-import-20261112

python -m training.pynova_verification_queue select \
  --tasks "$DATA/tasks.jsonl" \
  --candidates "$DATA/candidates.jsonl" \
  --output ~/projects/pynova-evaluations/verification-review-queue-v1.jsonl \
  --limit 30 --seed 20261109
```

The selected items are bounded to training split, have explicitly positive *historical* feedback with 1.10–10.0 speedup, valid Python AST defining `ModelNew.forward`, and an exact `extracted_code` SHA-256.

Where the source import omits taxonomy metadata, `training/pynova_reference_taxonomy.py` statically inspects **only** `Model.forward` from the trusted reference text, with constructor/module alias resolution. It does not execute the reference. This is a documented **v2-style port**, not a proven byte-for-byte reproduction of the previous inline `pynova_static_taxonomy_v2` experiment. Review its actual family distribution before interpreting stratification. Queue selection permits at most one historical candidate per task parent and round-robins recognized operation families; family labels can also be supplied via `--taxonomy <metadata.jsonl>` if the import lacks family fields. The output is *review-only* and no GPU call can originate from it.

The queue script reports how many candidate records were recognized and rejected. If feedback is in an unexpected textual format or families are absent, inspect the counts and schema first; **do not treat a zero/empty queue as an absence of viable candidates**. The selection script cannot independently attest historical labels or detect all train/test leakage: those require dataset provenance audits.

### Stage only a supported trusted contract

```bash
python -m training.pynova_verification_queue stage \
  --queue ~/projects/pynova-evaluations/verification-review-queue-v1.jsonl \
  --candidates "$DATA/candidates.jsonl" \
  --candidate-id '<exact-selected-id>' \
  --output ~/projects/pynova-evaluations/<new-unique-run-name>
```

Staging currently **refuses all task groups except `drkernel:7665`**, whose independent trusted reference is implemented. Extend `native_contracts.py`, `_native_worker.py`, and tests with a *reviewed* task-specific reference before enabling any other task. The queue itself is not execution approval.

For an explicitly reviewed exact-source snapshot, run `native_runner inspect` then `approve --sha256 ... --reviewed-exact-source`. After accepting GPU execution risk, `evaluate --benchmark --acknowledge-gpu-container-risk` and `audit` produce immutable performance evidence. **Use a new run directory for each harness revision**. Never retroactively change the successful v2 correctness evidence.

## Dataset promotion gate

Do **not** append to curated positive `training_examples.jsonl` merely on historical labels, static acceptance, correct-only evidence, or positive medians. Positive optimization examples additionally require exact provenance, clean independent correctness, stable performance advantage on relevant workloads, anti-leakage review, and explicit curator approval. `training_eligible` remains false in the evaluator and review queue. This change introduces **no automated training promotion and no unattended GPU execution**.

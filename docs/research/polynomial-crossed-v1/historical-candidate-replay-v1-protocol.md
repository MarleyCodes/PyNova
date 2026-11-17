# PY//NOVA — six-case historical candidate replay: isolated GPU protocol

**Protocol date:** 2026-11-17.  
**Status:** implementation and CPU-only tests; **no GPU candidate execution has yet been authorized or performed under this protocol**.  
**Scope:** six already frozen exploratory failure cases (not an unbiased holdout, not a performance estimate).  
**GitHub:** stacked draft PR over `feat/pynova-historical-poly-inputs-v1`; existing experimental evidence is immutable.

## Preflight and historical identity

The operator verified that both original approved candidate copies have source
SHA-256 `11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da`.
Original native approval metadata agree on task `polynomial`, contract
`61296ca6e5c8b5ebf1f71d50b001e578b91f148ec5dd58c2689ec508b9d5ba8e`,
harness `4d5541b871652d8aa9cd649dd108f19372b6ed5afc1d196fb40a4c20e080ac71`
and pinned Docker image `sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5`.

The operator verified **PASS** for the historical benchmark's code SHA
`1cce29e0b112fcc4543cf2835efcdb7d15344c68ad0a2294c587a041c15d779b`,
original Docker image ID, and that the exact image is installed. The original
experiment manifest reports PyTorch `2.15.0+cu132`, Triton `3.9.0`, CUDA
runtime `13.2` on NVIDIA RTX 5080.

Historic approval records are **read as evidence only**. They **do not authorize this new worker**:
the worker and controller differ from the original harness.

## Frozen experiment

Exact six historical failed source lines: 9, 24, 32 (BF16 stride 3
large) and 2465, 5927, 6739 (FP16 stride 2 large). Full historical JSONL
was operator-hash-checked to
`0cbdc0d34cf1212b0515ad2d7eb72885e0298e40d00cf44f926f5fc83dbe7d3e`;
the selected six raw rows have SHA
`669a3fe379db31e0171ecc483442ecd342ee45578b1d03ff38d43b1f65e90223`.

Both workers use the original `torch.randn(n*stride)` CPU generator with
manual seed → CUDA input dtype conversion → `[::stride]` view → in-place
multiply ×50, all **inside the original Docker image**.

1. The **reference** container gets only the trusted worker and immutable
   selection; the candidate is not mounted. It writes complete packed
   input/output tensor bytes, SHA256 digests and a six-case receipt.
2. The **candidate** container gets the same trusted worker, selection,
   and a **separately, manually reviewed** exact historical candidate copy.
   It runs `ModelNew` once per case, requires observed candidate-defined
   Triton JIT launches for each nonempty case, rejects output metadata changes
   and input mutation, and saves complete input/output bytes with SHA256.
3. The **trusted host comparator** verifies output receipts, tensor lengths,
   dtypes, all six source IDs, each case's reconstructed input bytes **identical
   across the two isolated new workers**, then computes **all** mismatching
   elements against the historical exploratory `torch.testing.assert_close`
   tolerances (BF16: `atol=0.05, rtol=0.01`; FP16: `atol=0.02, rtol=0.002`;
   equal NaN and exact infinity semantics). It saves input, candidate and eager
   values and raw low-precision bits at every mismatch, plus all historical
   maximum-error anchor values (including if now matching).
4. `execution/events.jsonl`, `execution/mismatches.jsonl`,
   `execution/summary.json`, separate original binaries, manifest and worker
   logs are append-only. Any failure leaves `failure.json` and refuses a
   rerun into the same target. No benchmark, model update, or training label.

**Not proven:** The historical experiment never persisted its exact original
per-element inputs. Matching its original Docker environment, source and seed
makes reconstruction much stronger, but byte equality to the November 13
*original* input remains unverified. JIT launch instrumentation is a
non-adversarial heuristic, **not hostile-code attestation**; Docker GPU
isolation is **not a VM security boundary**.

## Operator stage 1 — fetch, test, prepare, review (NO candidate execution)

Use the cloned PyNova verification worktree and explicitly activate the venv:

```bash
cd ~/projects/pynova-gpu-pilot-7665
source ~/projects/autokernel-v40/.venv-drkernel/bin/activate
git status --short
git fetch origin feat/pynova-historical-poly-replay-v1
git switch --detach FETCH_HEAD

python -m pytest -q tests/test_historical_poly_candidate_replay.py

HIST="$HOME/projects/autokernel-v40"
RUN="docs/research/polynomial-crossed-v1/historical-candidate-replay-rtx5080-v1"
SRC="$HIST/drkernel-runs/poly-clean-benchmark-20261113-v1/candidate.py"
HIST_EXP="$HIST/experiments/pynova-night-poly-20261113T021408Z-2845"
OLD_APPROVAL="$HIST/drkernel-runs/poly-clean-benchmark-20261113-v1/native_approval.json"

python -m autokernel.historical_poly_candidate_replay prepare \
  --source "$SRC" \
  --selection docs/research/polynomial-crossed-v1/historical-fuzz-selection-v1 \
  --historical-experiment "$HIST_EXP" \
  --historical-approval "$OLD_APPROVAL" \
  --output "$RUN"

cat "$RUN/plan.json"
sha256sum "$RUN/staged/candidate.py" "$RUN/staged/worker.py"
less "$RUN/staged/candidate.py"
less "$RUN/staged/worker.py"
less autokernel/historical_poly_candidate_replay.py
```

Do not approve until **personally reviewing** the exact candidate and the
trusted worker/controller. The original approved source may have unsafe behavior
not visible through hashes. Review the mounting, output, limits and all code
before authorization. Preparing or checking hashes alone **does not authorize**
execution.

## Operator stage 2 — deliberate new approval (NO execution yet)

**Only after review and acceptance of GPU-container risks**, run:

```bash
python -m autokernel.historical_poly_candidate_replay approve \
  --output "$RUN" \
  --source-sha256 11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da \
  --reviewed-exact-source \
  --reviewed-trusted-harness
```

This creates a **new** `approval.json` bound to the immutable staged
source, six selected records, exact pinned image, worker SHA, controller SHA,
and plan SHA. Previous approvals are not reused.

## Operator stage 3 — bounded six-case GPU candidate replay

**Only if separately willing to authorize the run**, execute:

```bash
python -m autokernel.historical_poly_candidate_replay execute \
  --output "$RUN" \
  --acknowledge-gpu-container-risk \
  --timeout 180

cat "$RUN/execution/summary.json"
```

`execute` is the **only** command above that runs the original generated
Triton candidate, in a nonroot, no-network, read-only-root, capability-dropped,
PID/memory/CPU/time-bounded GPU Docker container. It uses the **original pinned
image ID**, with no mutable-tag pull and separate reference/candidate
processes. If it fails, preserve `failure.json`, binary evidence and logs;
**do not rerun into that directory**.

## Publish, review, interpret

The output contains approximately several megabytes of complete raw tensor
bytes; private GitHub may accept them, but inspect the staged diff/size before
pushing.

```bash
git add -- "$RUN"
git diff --cached --stat
git commit -m "Record approved six-case historical Triton candidate replay evidence"
git push origin HEAD:refs/heads/feat/pynova-historical-poly-replay-v1
```

The review must compare (a) observed candidate-vs-reference mismatches and
(b) the original error counts and anchor coordinates **without treating them
as the same run or assuming original-input byte identity**. A six-case
purposefully selected failure diagnosis is **not** an estimate of model
correctness or an eligible positive optimization training set.

Neither `prepare` nor `approve` executes untrusted generated code.
The operator may stop after either stage. There is no autonomous follow-up run.

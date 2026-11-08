# AutoKernel v0.7 — Paired GPU benchmarking

**Goal:** Avoid false claims of autonomous optimization arising from separate-run GPU timing changes (e.g., the Qwen iteration's reported `1.677x` relative to a slower `torch.compile` baseline). Compare **two independently reviewed and approved candidates** directly, on exactly the same input sizes, in **one** restricted Docker GPU container session.

## Safety and interpretation

- This is an **operator-initiated** command, never called by `autokernel.iterate` or `autokernel.__main__`.
- Both exact snapshots must have valid, nonrevoked `review_approval.json` records, exact SHA-256 matches, and static validation. A **separate** `--acknowledge-gpu-container-risk` is mandatory each time.
- The host copies the approved bytes into private temporary files and mounts only those two source files and a pinned worker **read-only**. `--network none`, `--read-only`, `--cap-drop ALL`, `no-new-privileges`, a nonroot UID, CPU/RAM/process limits, and a wall-clock timeout are applied. No project directory, Docker socket, or host results directory is mounted into the container.
- **The container is not a security VM.** Both candidates are executable arbitrary Python, share an interpreter and have GPU driver access. A malicious candidate could tamper with the worker or its measurements. Use dedicated disposable hardware or more robust isolation for adversarial workloads; review only source you trust.
- **Results are provisional, NOT a model-quality claim or training reward.** Bootstrap intervals from nine consecutive rounds are descriptive, not a guarantee of statistical confidence under autocorrelation or nonstationarity. Independent repetitions and controlled GPU state remain necessary. No model weights are trained.

## Installation

Download `autokernel_v07_patch.zip` into `/home/marley/projects/autokernel/` using Windows Explorer at `\\wsl$\Ubuntu\home\marley\projects\autokernel`.

```bash
cd ~/projects/autokernel
source .venv/bin/activate

# Keep backups OUTSIDE the project so pytest doesn't collect duplicate tests.
backup="$HOME/autokernel_backups/before_v07_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
cp -a autokernel tests "$backup/"

unzip -l autokernel_v07_patch.zip
unzip -o autokernel_v07_patch.zip
python -m pytest -q
```

The offline regression suite should report **72 tests passing** (plus five unittest subtests on the local verification system). No GPU or Docker is used by the tests. The **actual GPU worker must still be verified on your RTX 5080**.

## First paired experiment (previous manually optimized versus Qwen iteration)

These candidate run IDs and source SHA-256 hashes were shown in the conversation; **the runner checks them rather than trusting this documentation**.

```bash
cd ~/projects/autokernel
source .venv/bin/activate

parent=autokernel_runs/run-_y0pyqrs
child=autokernel_runs/run-i8ez1ynr
parent_sha=959ce111e14f0e27082da9052b396369a256bccc767b213f95cadf748a5f35b4
child_sha=7911c9f7d96b316094fed81b3ee6e651d9ec7cd6f3f02d24772166cbf5455c77

python -m autokernel.approval verify "$parent"
python -m autokernel.approval verify "$child"
```

If either approval is missing, **inspect** that particular source (`python -m autokernel.approval inspect "$child"`) and decide whether to approve the exact hash. Never approve unseen or changed code.

Close games and GPU-heavy applications. Stop Qwen to reduce GPU interference:

```bash
ollama stop qwen2.5-coder:7b-instruct
```

Only after reviewing **both** code snapshots and accepting the GPU-container limitations, explicitly initiate the pair:

```bash
python -m autokernel.paired_runner "$parent" "$child" \
  --parent-sha256 "$parent_sha" \
  --child-sha256 "$child_sha" \
  --acknowledge-gpu-container-risk \
  --timeout 600
```

Then inspect:

```bash
ls -t "$child"/paired_feedback_*.txt | head -n 1 | xargs -r cat

tail -n 1 "$child/experiment_records.jsonl" | python -m json.tool
```

If the Docker process fails or times out, inspect `paired_worker_*.txt` in the **child** directory; the runner logs failure instead of promoting an optimization.

## Benchmark method

- Both candidates first undergo **the same numerical correctness suite**, including zero elements, irregular lengths, and float32 edge values. No performance result is produced on failure.
- Within each of four input sizes (100K, 1M, 4M, 16M), evaluate nine alternating rounds of **parent → child → child → parent**, then **child → parent → parent → child**. This counterbalanced timing protocol reduces first/last-position bias.
- Every individual observation uses `triton.testing.do_bench_cudagraph(..., rep=30)` as in earlier versions; paired comparisons are not directly comparable to end-to-end application latency.
- Take the median of two samples per variant within each round and calculate a **parent/child execution-time ratio** for that round. The displayed paired speedup is the geometric-scale median of these nine within-round ratios.
- Report a descriptive bootstrap interval over the nine log-ratios. For a *provisionally faster* label, the lower interval bound must exceed **1.03x** AND both candidates' relative timing ranges must be no larger than **15%**. Excessive variation yields `noisy_inconclusive`. An improvement smaller than these thresholds yields `inconclusive`.
- `provisionally_faster` is **not verification of generalization**, nor statistical evidence immune to correlated timing noise. Always repeat on independent runs and across distinct workloads before curation.

The record is added to the **child** run's existing `experiment_records.jsonl` as `paired_container_candidate_evaluation` with `parent_sha256`, `child_sha256`, raw ABBA/BAAB round measurements, a descriptive comparison per size, `optimization_verified: false`, and `training_eligible: false`. A separate `paired_feedback_*.txt` file makes the result easy to read.

## Scope of v0.7

- v0.7 **does not** automatically send paired results back to Ollama; v0.6's `iterate` still uses the candidate's per-run `torch.compile` evaluation. Wiring paired feedback and reward-aware search into model iteration comes after we verify the paired engine on the GPU.
- v0.7 **does not** compare unrelated dtypes/layouts, end-to-end host latency, graph capture cost, or power consumption. The first task is the existing contiguous, 1D float32 polynomial.
- No automated promotion, training dataset curation, or QLoRA fine-tuning is enabled by this patch.

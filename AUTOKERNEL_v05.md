# AutoKernel v0.5 — manually authorized GPU Docker evaluator

**What works:** A reviewed Qwen candidate snapshot can be evaluated manually in your already tested Docker Desktop WSL2 GPU environment. This patch adds *two new modules*, a separate GPU worker, and offline tests. It **does not** modify the existing generation/repair loop, automatically execute generated code, or train Qwen.

## Important security boundary

Python submitted by a model is untrusted. Even when mounted read-only into a container, **the generated module executes arbitrary Python** inside a GPU-enabled container. This provides useful containment, **not a secure adversarial sandbox**: the Linux kernel and NVIDIA GPU driver remain reachable, and a container escape or GPU/driver bug could affect the machine. Manually inspect each exact snapshot and only evaluate code you have personally decided to trust. For stronger isolation, use a disposable dedicated GPU machine or an independently isolated GPU VM. An approval is a review attestation, **not proof of safety**.

This version requires **two independent steps**: approval of the exact file hash and a separate manual acknowledgment for **each** Docker execution. It does not offer automatic approval or automatic evaluation from the Qwen loop. It never mounts your project folder, home directory, Docker socket, or a writable results directory inside the GPU container.

## Install

Copy `autokernel_v05_patch.zip` into:

`/home/marley/projects/autokernel/autokernel_v05_patch.zip`

In the VS Code WSL terminal:

```bash
cd ~/projects/autokernel
source .venv/bin/activate

# Back up *outside the project*, avoiding duplicate pytest modules.
backup="$HOME/autokernel_backups/before_v05_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
cp -a autokernel tests "$backup/"

unzip -l autokernel_v05_patch.zip
unzip -o autokernel_v05_patch.zip
python -m pytest -q
```

Expected with unchanged v0.4 project: **39 passed**. Offline tests mock Docker and never execute model code. The GPU-enabled Docker path has **not been tested on your PC** by the patch author.

## Review an exact candidate

Your earlier run was `run-fzrsc_9w`. If it still exists:

```bash
run=autokernel_runs/run-fzrsc_9w
python -m autokernel.approval inspect "$run"
```

The SHA-256 previously shown for this exact file was:

`7df8c9f40060d4e75b3e4e6763ffa5bdc5b93fa6b27940b2dc6a1eb144739e32`

**Recheck the currently displayed SHA-256 and review all source code before proceeding.** Only if you approve the exact snapshot:

```bash
python -m autokernel.approval approve "$run" \
  --sha256 7df8c9f40060d4e75b3e4e6763ffa5bdc5b93fa6b27940b2dc6a1eb144739e32 \
  --reviewed-source
python -m autokernel.approval verify "$run"
```

If this run is **already approved**, `approve` will reject duplication; just use `verify`. If source hash changed, do not override the check; create a new run and re-review.

## Perform one manually acknowledged container GPU evaluation

Before benchmarking, stop games or GPU-heavy apps:

```bash
ollama stop qwen2.5-coder:7b-instruct
```

Then run **only after manually reviewing and approving the exact source**:

```bash
python -m autokernel.container_runner "$run" \
  --sha256 7df8c9f40060d4e75b3e4e6763ffa5bdc5b93fa6b27940b2dc6a1eb144739e32 \
  --acknowledge-gpu-container-risk \
  --timeout 300
```

You should receive a `status` of `evaluated`, `correctness_failed`, `worker_failed`, or `execution_failed`. **`correctness_failed` is a valid experimental result**, not a broken runner. The version-3 candidate might fail the zero-length tensor test because it launches a zero-sized Triton grid. That is useful feedback, not something to ignore.

To review the latest record and feedback:

```bash
tail -n 1 "$run/experiment_records.jsonl" | python -m json.tool
ls -t "$run"/container_feedback_* | head -n 1 | xargs -r cat
```

The new `experiment_records.jsonl` record includes `record_type=reviewed_container_candidate_evaluation`, `source_sha256`, `image_id`, input sizes, repeated CUDA Graph timings if correctness passes, and `training_eligible=false` until separate dataset curation. The normal Qwen controller does **not** consume the feedback yet.

## Container restrictions / measurements

- The Docker image is the **already-installed** `pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime`, referenced in the container launch by its local immutable image ID.
- Network disabled, root filesystem read-only, capabilities dropped, no new privileges, non-root user, PID/CPU/RAM quotas, and temporary caches under `/tmp`.
- Only an exact, staged source snapshot and the trusted worker are mounted **read-only**; model output is captured by the host process and saved as a bounded log.
- The Python subprocess and Docker container are force-stopped on timeout or excessive output (best effort; GPU driver operations can be difficult to interrupt).
- Docker `--memory` limits **system RAM**, not GPU VRAM. GPU contention can distort microbenchmarks.
- Correctness: float32, contiguous vectors, empty and non-multiple-of-block sizes, deterministic edge values. Failures stop benchmarking. This is a finite test suite, **not proof of universal correctness**.
- Benchmark: CUDA Graph execution time for 100K, 1M, 4M, and 16M elements, compared against `torch.compile` with 5 alternating repetitions per method. Not end-to-end latency; cache and clock effects remain relevant.
- The candidate runs in the same Python interpreter as the worker. A **malicious** candidate could tamper with measurement code/output. This runner is for **manually reviewed, non-adversarial** model output; it is not a trustworthy execution oracle for hostile code.

## What's next

After verifying a real candidate's correctness/error response and benchmark logging, the next version can incorporate the **feedback file** into generation/repair iterations and expand the suite of held-out optimization tasks. Do not fine-tune on unreviewed or unvalidated records; training eligibility remains false by default.

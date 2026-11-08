# AutoKernel v0.6 — feedback-driven code generation (manual GPU approval gate)

**Purpose:** Reuse the existing v0.5 PyTorch/Triton evaluator, Docker worker, and approval system. Read a **reviewed and actually evaluated** previous candidate and its recorded GPU measurements, then ask local Qwen to propose a revised kernel. Repair structural errors within a bounded number of attempts, save source snapshots, and pause **before** execution.

v0.6 does **not** train Qwen, change model weights, execute new model-generated code, automatically approve anything, or automatically launch Docker. It does not silently promote a candidate as faster. Those capabilities require additional work and reliable evaluation.

## Install

Download `autokernel_v06_patch.zip` to:

`/home/marley/projects/autokernel/autokernel_v06_patch.zip`

From your existing WSL Ubuntu terminal:

```bash
cd ~/projects/autokernel
source .venv/bin/activate
backup="$HOME/autokernel_backups/before_v06_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup"
cp -a autokernel tests "$backup/"
unzip -l autokernel_v06_patch.zip
unzip -o autokernel_v06_patch.zip
python -m pytest -q
```

Expected **50 passed** when installed onto the unchanged v0.5 project (39 original tests + 11 v0.6 tests). The tests do not call Ollama or Docker.

## Use actual optimization results to generate v2

Your existing manually optimized source was registered under `autokernel_runs/run-_y0pyqrs`, according to the session. It was evaluated with speedups of roughly 0.892×, 1.076×, 1.066×, and 0.992× for the four benchmark sizes. The implementation verifies and re-reads those measurements; it **does not** trust the numbers typed in this document.

Confirm that the previous source is still approved and unchanged:

```bash
cd ~/projects/autokernel
python -m autokernel.approval verify autokernel_runs/run-_y0pyqrs
```

Preview the exact prompt **without contacting Ollama or creating a new run**:

```bash
python -m autokernel.iterate autokernel_runs/run-_y0pyqrs --prompt-only
```

Now generate and statically repair the next candidate:

```bash
python -m autokernel.iterate autokernel_runs/run-_y0pyqrs --max-attempts 4
```

The model is accessed locally through the existing Ollama HTTP endpoint, just as in the earlier controller. If Ollama was stopped, the Ollama service must be running; it will typically load the requested model when the API is called. The command prints the **new run directory**. No new model code is imported or executed.

Preview its provenance and snapshot:

```bash
latest=$(ls -td autokernel_runs/run-* | head -n 1)
cat "$latest/lineage.json"
python -m autokernel.approval inspect "$latest"
```

If the model fails to pass static validation within four attempts, no `evaluation_request.json` is created; inspect `events.jsonl` and the candidate snapshots.

## Only after individual source review: optional Docker evaluation

**Do not approve a candidate you have not read.** `inspect` prints its full source and SHA-256. The subsequent commands require substituting the **new** hash printed by `inspect` (never reuse an earlier candidate's hash):

```bash
python -m autokernel.approval approve "$latest" \
  --sha256 NEW_FULL_SHA256_HERE --reviewed-source
python -m autokernel.approval verify "$latest"
ollama stop qwen2.5-coder:7b-instruct
python -m autokernel.container_runner "$latest" \
  --sha256 NEW_FULL_SHA256_HERE \
  --acknowledge-gpu-container-risk --timeout 300
```

The Docker runner **executes arbitrary code** in the snapshot, subject to existing restrictions. A GPU-enabled Docker container is **not a security VM**, and `--reviewed-source` / `--acknowledge-gpu-container-risk` are meaningful operator decisions, not guarantees of safety. Use a dedicated disposable GPU machine or a stronger isolation mechanism for genuinely untrusted or adversarial inputs. Do not run a new snapshot without personally deciding it is acceptable.

If the evaluation succeeds or identifies a correctness failure, repeat v0.6 using the new run directory as parent. Each generation step stops before evaluation; there is no unattended execution loop.

## Files and scientific provenance

In the **child** run directory:

- `lineage.json`: previous run ID, snapshot hash, evaluation timestamp/status, and per-size timing summary.
- `attempt-001.prompt.txt`: full local Ollama prompt and benchmark feedback.
- `attempt-001.response.txt`: original Ollama model output.
- `attempt-001.py`: candidate snapshot, SHA-256 recorded in `candidates.jsonl`.
- `events.jsonl`, `candidates.jsonl`, and `evaluation_request.json`: independent records, static validation and blocked evaluation request. Note `evaluation_request.json` exists only after a structural pass.

Each new candidate is `source_kind=model_generated`, with `execution.status=not_run`, `correctness.status=not_tested`, `training_eligible=false` and a `parent_run_id` / `parent_sha256` lineage link.

The parent experiment must have a matching, *reviewed*, nonrevoked SHA-256 and an actual `record_type=reviewed_container_candidate_evaluation` with status `evaluated` or `correctness_failed`. Trusted-fixture results and failed Docker launches are not accepted. Reported speedups are checked against the recorded median timings; malformed/inconsistent results are rejected.

CUDA Graph microbenchmarks exclude substantial host overhead. Differences below a few percent may be noise or hardware state effects; compare candidates on the same device under controlled conditions, with multiple independent runs, before promoting them. Training will require separate curation, additional benchmark tasks, and holdout evaluation.

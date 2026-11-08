# AutoKernel v0.3 — candidate registration and trusted-fixture evaluation

This patch upgrades the existing AutoKernel controller; it **does not** run AI-generated Python.

## What's new

- The controller writes `candidates.jsonl` with **every attempt** (including failed/seeded attempts): source hash, exact snapshot, model provenance, prompt/response file names, static diagnostics and explicit `not_run` / `not_tested` / `not_measured` states.
- On the first structural pass, it writes `evaluation_request.json`, an **inert manifest**, with the exact snapshot SHA-256, `approval=not_granted`, and `status=blocked_no_isolated_runner`.
- It writes `candidate_registered` and `evaluation_pending` events to the existing `events.jsonl`, preserving all previous events and return-code semantics.
- Optional `--benchmark-trusted-fixture` invokes only the existing manually reviewed `evaluate_trusted.py` through the existing `evaluator.py`. Its measurements are recorded as `trusted_fixture_raw.jsonl` and `experiment_records.jsonl`; records explicitly say `model_candidate_evaluated=false`.
- Training eligibility defaults to **false**, including trusted measurements, until a separate curation/held-out evaluation stage exists.
- 15 offline unit tests (10 previous + 5 new). No external dependencies for the *default* generation/validation controller. The optional benchmark requires torch, Triton, CUDA.

## Apply

Make a backup of your WSL project before replacing files:

```bash
cd ~/projects/autokernel
cp -a autokernel autokernel_backup_v02
cp -a tests tests_backup_v02
```

Copy the downloaded `autokernel_v03_patch.tar.gz` into the project directory, e.g. drag and drop into the VS Code WSL Explorer, then:

```bash
cd ~/projects/autokernel
tar -tzf autokernel_v03_patch.tar.gz  # check file list before installing
tar -xzf autokernel_v03_patch.tar.gz
source .venv/bin/activate
python -m pytest -q
```

## Run: static-only (safe default)

```bash
python -m autokernel --max-attempts 4
```

This calls local Ollama (must be running). It writes all attempts to `autokernel_runs/run-.../` and does NOT execute any generated code.

Test the integration without calling Ollama using a seed:

```bash
python -m autokernel --seed generated_candidate_v3.py --max-attempts 1
```

If the seed passes the existing static checks, inspect `evaluation_request.json` and `candidates.jsonl` in the printed run directory. If it fails static checks, no evaluation request is created.

## Optional GPU smoke test: fixed trusted fixture ONLY

```bash
# Stop Ollama before benchmarking, if possible, to reduce GPU interference.
ollama stop qwen2.5-coder:7b-instruct
python -m autokernel --seed generated_candidate_v3.py --max-attempts 1 --benchmark-trusted-fixture
```

This evaluates **only** `evaluate_trusted.py` as loaded by `autokernel/trusted_adapter.py`, never `generated_candidate_v3.py` or any Qwen output. The seed must pass static validation to reach this stage. It does not demonstrate GPU correctness of the seed.

If a model-generated candidate is produced and a GPU smoke test runs in the same session, Ollama may still occupy VRAM and interfere with timing. For clean microbenchmarks, use a separately run trusted evaluation with the model unloaded.

## Training and safety caveats

The AST checker enforces a superficial source shape, not computational correctness or security. `evaluation_request.json` is **not** an authorization or a runnable queue; candidate execution remains disabled. A proper runner needs additional review, explicit candidate-specific approval, isolated execution, timeouts and resource controls. GPU-enabled containers share driver and kernel attack surfaces and are not complete isolation.

The trusted evaluator reports CUDA Graph execution timings on limited test shapes; these numbers are not full end-to-end latency, and the implementation does not establish statistical significance for small speedups. A future training pipeline should include diverse tasks and held-out workloads, additional numerical tests and careful measurement reproducibility.

No training or fine-tuning is performed by this patch.

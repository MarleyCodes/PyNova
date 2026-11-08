# AutoKernel v0.4 — exact-source review gate + timeout-controlled trusted worker

**Scope:** this patch adds an operator review gate for specific generated source snapshots and a timeout-controlled **trusted-fixture-only** subprocess. It does **not** run generated model code; it is **not** a sandbox or a complete isolated runner. The base generation/repair controller remains unchanged and backwards-compatible.

## New modules

- `autokernel/approval.py`: inspect candidate snapshot source (without import), verify SHA-256 against the evaluation request and registry, explicitly attest code review, verify the unchanged approval, revoke approval. Rejects unexpected snapshot names, symlinks, changed source, inconsistent records and unvalidated candidates. Approval metadata **never authorizes execution**.
- `autokernel/trusted_subprocess.py`: launches a fixed trusted fixture through a subprocess with a wall-clock timeout. Does not accept or interpret generated candidate paths. Writes `trusted_worker_status.json`, `trusted_worker_stdout.txt`, `trusted_worker_stderr.txt`, plus the existing trusted adapter's experiment output.
- `autokernel/_trusted_worker.py`: fixed entry point invoked by the parent. `python -I` is Python import isolation, **NOT operating-system or GPU isolation**.
- `tests/test_v04_approval.py`, `tests/test_v04_worker.py`: 13 new offline tests, total 28 tests alongside the existing 15.

## Install safely on your WSL machine

Put `autokernel_v04_patch.zip` in `/home/marley/projects/autokernel/`. In VS Code's Ubuntu terminal:

```bash
cd /home/marley/projects/autokernel
mkdir -p ~/autokernel_backups
cp -a autokernel ~/autokernel_backups/autokernel_before_v04
cp -a tests ~/autokernel_backups/tests_before_v04
unzip -l autokernel_v04_patch.zip
unzip -o autokernel_v04_patch.zip
source .venv/bin/activate
python -m pytest -q
```

Expected: `28 passed` if your existing v0.3 still has 15 passing tests. The patch only **adds** modules and tests; it does not overwrite your v0.3 controller or evaluator.

## Generate an evaluation request without running generated code

```bash
cd ~/projects/autokernel
python -m autokernel --seed generated_candidate_v3.py --max-attempts 1
latest=$(ls -td autokernel_runs/run-* | head -n 1)
```

The seeded source has no model provenance; the request remains inert.

## Inspect before approval (does not run the candidate)

```bash
python -m autokernel.approval inspect "$latest"
```

This prints the entire numbered source and exact SHA-256 hash. **Review the source yourself** (and its semantics, including any dangerous behavior that an AST structure checker might miss). If comfortable recording that review, copy the full SHA-256 shown above into this command:

```bash
python -m autokernel.approval approve "$latest" \
  --sha256 PASTE_THE_FULL_64_CHARACTER_HASH_HERE \
  --reviewed-source
python -m autokernel.approval verify "$latest"
```

This creates an operator review record `review_approval.json` and `approval_events.jsonl`. This is an auditable acknowledgement, not proof of safety. The generated code is **still not executed**.

To revoke the review:

```bash
python -m autokernel.approval revoke "$latest"
```

Revocation is permanent for this run; make a fresh generation/run for a new review.

## Exercise the trusted subprocess/timeout interface on the RTX 5080

```bash
ollama stop qwen2.5-coder:7b-instruct
python -m autokernel.trusted_subprocess "$latest" --timeout 300
cat "$latest/trusted_worker_status.json"
tail -n 1 "$latest/experiment_records.jsonl" | python -m json.tool
```

This benchmarks only `evaluate_trusted.py` through the known trusted adapter (even if the run directory contains an unreviewed Qwen candidate). The worker has a subprocess time limit and its output is recorded. A subprocess is *not* a secure execution environment: it retains access to your OS user account, files and GPU driver. GPU code may still crash the device or driver; use trusted code only at this stage.

## What's **not** implemented yet

- No execution of unreviewed/generated kernels.
- No isolated VM / disposable GPU runner, namespace restrictions or network blocking.
- No secure approval authority (a local operator can edit on-disk review records). This is an integrity/consent workflow for a single-user project, not an adversarial threat boundary.
- No automatic GPU correctness/performance feedback sent to Qwen; the current controller remains static-only.
- No training and no claim of trained-model performance improvement.

**Next:** a genuinely isolated GPU evaluation backend that consumes a candidate with its exact hash and records outputs, followed by feedback integration into the controller. For the strongest isolation, prefer a dedicated disposable GPU machine/VM; GPU-enabled containers share the underlying OS kernel/driver attack surface and are not a perfect boundary. In any future evaluator, recheck the source hash immediately before executing exactly the bytes that were approved, not a mutable filename.

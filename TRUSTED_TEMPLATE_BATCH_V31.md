# AutoKernel v0.31 — Trusted-template batch mode

This is the low-friction alternative to manually reviewing every source file.

The tool automatically checks each source snapshot against the exact, fixed,
trusted template renderer for six allowlisted training tasks. It records
human_source_reviewed=false; it NEVER claims that you reviewed source you
did not review. This is not a general permission to execute AI-generated
Python. Explicit GPU batch authorization remains mandatory.

## Simplest option: one command runs the whole workflow

From your WSL checkout of the new branch (after verifying it is clean):

~~~bash
cd ~/projects/autokernel
git fetch origin
git switch --track origin/feat/v31-trusted-template-auto-authorization
bash scripts/v31_trusted_batch.sh
~~~

The shell entry point first runs the new and full CPU test suites.
If they pass, it automatically creates or resumes verified baseline
snapshots, evaluates the baselines, expands five studies, runs all
pending paired sessions in batches of up to 24, and saves the final
report to training/v31-studies/report-v31.json.

It never attests that you personally reviewed each source. Before
**each** GPU batch, it prints the exact hashes and prompts you to
type RUN followed by that batch's count. Denying confirmation stops
the script without running that batch. This is not background work;
it runs in your current terminal and may execute many GPU sessions.

If the new branch is already tracked locally, use git switch
feat/v31-trusted-template-auto-authorization instead of git switch --track.
Do not discard uncommitted changes.

## Individual steps (optional)

## Setup and test

Run from your existing WSL Ubuntu repository:

~~~bash
cd ~/projects/autokernel
git fetch origin
git switch --track origin/feat/v31-trusted-template-auto-authorization
.venv/bin/python -m pytest -q tests/test_v31_trusted_template_verification.py
.venv/bin/python -m pytest -q
~~~

Stop if tests fail. Do not discard local uncommitted changes.

## 1. Create and verify all five baselines (no GPU)

~~~bash
.venv/bin/python -m autokernel.batch_workflow bootstrap \
  --output training/v31-baseline-seeds \
  --runs-dir autokernel_runs
~~~

Creates five fixed 256/4 training-task kernels and verifies their exact
source and recorded renderer hashes. No GPU execution, no manual review
attestations.

If this workspace already exists from a prior seed operation, use instead:

~~~bash
.venv/bin/python -m autokernel.batch_workflow authorize-seeds \
  --workspace training/v31-baseline-seeds
~~~

## 2. Benchmark all five baselines sequentially

~~~bash
.venv/bin/python -m autokernel.batch_workflow run-baselines-guided \
  --workspace training/v31-baseline-seeds \
  --max-runs 5
~~~

This shows a pinned operation plan and prompts for explicit confirmation
by typing RUN followed by the displayed number (for example RUN 5).
It then runs up to five approved baseline GPU evaluations sequentially
using restricted Docker. It will stop, preserve evidence and NOT silently
retry if one fails. Docker/GPU is not a security VM.

## 3. Prepare and verify all 15 variants at once (no GPU)

Once all five baseline GPU evaluations succeeded:

~~~bash
.venv/bin/python -m autokernel.batch_workflow expand \
  --workspace training/v31-baseline-seeds \
  --output-root training/v31-studies \
  --runs-dir autokernel_runs \
  --config 128:4 --config 512:4 --config 1024:4
~~~

This prepares five independent v0.29 tuning studies and verifies the
exact sources of their 15 candidates automatically.

If the study directory already exists from an earlier prepare operation,
use this to verify those existing snapshots instead:

~~~bash
.venv/bin/python -m autokernel.batch_workflow authorize-studies \
  --study-root training/v31-studies
~~~

## 4. Execute the paired study in bounded batches

Close DOS2 and other GPU-intensive applications first.

~~~bash
.venv/bin/python -m autokernel.batch_workflow run-studies-guided \
  --study-root training/v31-studies \
  --max-runs 24
~~~

The tool displays the planned exact source hashes and asks for the
batch-specific confirmation (RUN 24, or the actual pending count). It
executes up to 24 reviewed paired GPU benchmarks sequentially. Repeat
this command for subsequent batches; completed sessions are omitted
when re-planning. Five tasks with two negative controls and three
sessions per three variants require up to 55 pairs, or three successful
batches of at most 24, assuming none is stopped by a failed/noisy run.

Any failed correctness, failed negative control, unexpected execution
or noisy paired session stops the batch rather than automatically
retrying or hiding evidence.

## 5. Report (no GPU)

~~~bash
.venv/bin/python -m autokernel.batch_workflow report-studies \
  --study-root training/v31-studies
~~~

The old v0.29 scoring and noise policies remain in effect, and all
results remain observational and training_eligible=false. A Qwen versus
systematic-search comparison and RL rewards require separate work.

## Safety and verification policy

The canonical-template verification route only accepts:
- registered source_kind trusted_template_parameter_proposal;
- intact exact-source SHA-256 registered evaluation request and candidate;
- exact identity with the hand-written renderer for a supported TRAIN task;
- matching renderer checksum and supported template version;
- approved integer block_size and num_warps with fixed-template code;
- provenance origins v31_batch_baseline_seed or
  v29_preregistered_parameter_grid;
- no revocation, conflicting review record or altered source.

Records explicitly say candidate_trusted_template_verification,
human_source_reviewed=false, execution_authorized=false, and
training_eligible=false.

Model-authored Python, unsupported/holdout tasks and altered renderer
files do not qualify. Human per-file review is still required for
other arbitrary model-generated candidates. Restrictive GPU Docker
is not a full isolation or security boundary.

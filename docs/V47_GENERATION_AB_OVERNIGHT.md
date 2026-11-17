# PY//NOVA — overnight Dr. Kernel generation A/B experiment

Status: Training-side research only, on draft PR #39. Neither generated-source execution nor GPU correctness/performance benchmarking. No change to PRs #38, #40 or #41.

## Question and design

Does supplementing the original audited Dr. Kernel generation prompt with numerical-layout instructions improve the rate of complete, syntactically well-formed ModelNew classes?

This measures only generation behavior, NOT correctness, speed, or supervised-label eligibility.

The code is in training/v47_generation_ab.py. It checks the exported 8,071-record inert train-only dataset against its SHA-256 manifest, samples 256 unique task groups from four character-length quartiles (64 per bin, seed 20261114), and generates both prompt variants for each task. Arm A is the original prompt. Arm B is the same prompt/reference with additional instructions to preserve intermediate low-precision rounding, NaN/Inf, noncontiguous/empty tensors and state, while avoiding unnecessary copies and fallback. The arm order is randomized within pairs.

The experiment uses the locally cached immutable Dr. Kernel-8B revision 990fe42cd4970686b50d9e84f25043270618ed7f with runtime NF4 4-bit quantization. Model loads once; greedy decoding, up to 2,048 output tokens, 8,192 total context budget. Up to 512 outputs within eight hours; NO scheduled pauses. It stops on runtime error.

Each generated response is inert text stored as a distinct file. Append-only results.jsonl records model/dataset identity, task, arm, stratum, prompt and response SHA-256, exact token counts, EOS vs truncation, AST-only ModelNew/forward structural status and wall time. An experiment manifest and summary.json are also saved. An exclusive lock prevents concurrent writers and matching --resume skips completed outputs. There is no generated code import, candidate compilation, trusted evaluator, training step, reward or automatic label promotion.

## Completed 2026-11-14 research result

The operator finished all **512/512** generations in about **6.4 hours**.
On 256 matched tasks, structural ModelNew passes were **150/256 (58.59%)**
for the original prompt and **188/256 (73.44%)** for the numerical/layout
prompt: **+14.84 percentage points** in the marginal pass rate. Missing-ModelNew
outputs fell from **63 to 30**. Token limits were **34 vs 30**.
The [permanent methods and results report](research/2026-11-14-drkernel-generation-ab-results.md)
records source identity, uncertainty and the *lack of GPU correctness evidence*.
The [read-only paired statistics script](../training/v47_generation_ab_analysis.py)
must be run on original local results before making any paired hypothesis claim.

## Interpretation and next steps

After the run, compare paired A vs B structural-pass and truncation counts within prompt-length quartiles. Do not treat the time-series as independent tasks or use static pass as correctness. Changing instructions also changes prompt length; these data cannot isolate a specific rule's effect. Actual numerical and performance effects require independently audited GPU evaluation owned by PR #40/#41.

Operator launch from the PR #39 worktree with the venv in ~/projects/autokernel-v40/.venv-drkernel, on a dedicated idle GPU:

1. Fetch origin/feat/v47-sft-dataset-preparation and detach to latest commit without deleting local data.
2. Run CPU tests in tests/test_v47_generation_ab.py.
3. Select the most recent datasets/v47-sft-audit-* directory containing the audited prompts.
4. Invoke python -u -m training.v47_generation_ab --dataset DATASET --output NEW_OUTPUT --pairs 256 --hours 8 --max-new-tokens 2048 --max-context 8192.
5. For unattended operation, use nohup and redirect stdout/stderr to a persistent log, then confirm preflight/model_loaded. Ensure Windows will not sleep. A detached shell does not prevent Windows sleep.
6. Next day, inspect output/summary.json and output/results.jsonl. Retain original raw responses and manifest. Never overwrite prior outputs.

Offline pinned snapshot is mandatory: the runner fails rather than auto-downloading or substituting models. An incomplete experiment remains analyzable as a partial dataset and should not be relabeled a success.

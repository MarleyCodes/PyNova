# Multi-task QLoRA RL pilot v0.21 — static structure only

## Why this exists

The catalog v2 has 50 eligible training tasks, but those tasks are **not**
50 verified GPU kernels. In the first Ollama collection, 1/10 candidate
proposals passed the old structural checks. The sole nominal pass
(`elementwise_sincos_sum_027`, run `run-o1zd7iu6`) contained two
defects that the original validator missed:

- `indices = indices[indices < n]` (unsupported dynamic boolean filtering
  of Triton tensor lanes); and
- a kernel launch missing the required `BLOCK_SIZE: tl.constexpr` argument.

The static checker now flags these patterns. This pilot learns from the
**structural validation signal** across multiple task families without
automatically running generated code. It does **not** produce performance
rewards or demonstrate GPU correctness.

## What is, and is not, reinforcement learning here

- Uses **on-policy** Qwen2.5-Coder-7B-Instruct generation from the local
  Hugging Face checkpoint in `training/base_checkpoint.json`, not Ollama's
  decoded responses. Exact completion-token trajectories and their
  old negative log-likelihoods are recorded.
- Samples tasks only from the 50 eligible catalog-v2 training tasks.
  Reserved RL holdouts are excluded. Tasks are sampled once per batch;
  each task gets 2–4 independent completions.
- Assigns a **fixed prospective structural penalty**. Zero means only
  that AST-based checks passed, never correctness or speed. Defect count
  and the number of distinct defect types determine the penalty in [-1, 0].
- Uses a within-task, AST-duplicate-aware centered baseline; informative
  tasks contribute equal total weight. The update is one REINFORCE
  gradient step on a 4-bit QLoRA adapter. If no task has distinguishable
  rewards from different AST groups, the update is skipped.
- Hashes saved sources and manifests, checks source/token agreement and
  the initial adapter before updating, and does not overwrite a completed
  batch. Keeps an exact adapter reload check.
- **Never imports, evaluates, compiles, or runs generated Triton kernels**.
  CUDA is used only for model inference/training. There is no Docker
  execution, manual approval, or performance benchmark in this pilot.

The original 10 Ollama samples cannot be used as truthful on-policy
REINFORCE trajectories for this Hugging Face model: the token
probabilities and sampling policy were not captured. They can still
inform prompt design and static-check improvements.

## Local trial (RTX 5080, WSL)

First run structural regression tests in the regular virtual environment:

```bash
cd ~/projects/autokernel
source .venv/bin/activate
python -m pytest -q tests/test_autokernel.py tests/test_v21_multitask_static_rl.py
python -m pytest -q
```

Dry-run the task selection with no GPU/model load:

```bash
python -m training.multitask_rl_static plan \
  --task elementwise_sincos_sum_027 \
  --task reduction_min_009 --limit 2 --per-task 3 --seed 20261109
```

Then activate the same training environment used for the earlier
`training.rl_pilot`. The commands below assume
`.venv-training/bin/python` exists and the pinned base checkpoint is
cached in the directory recorded by `base_checkpoint.json`.

```bash
.venv-training/bin/python -m training.multitask_rl_static rollout \
  --task elementwise_sincos_sum_027 \
  --task reduction_min_009 --limit 2 --per-task 3 \
  --seed 20261109 --max-new-tokens 1024 \
  --output training/rl-pilot-multitask-static-v1
```

The rollout uses the GPU for Qwen inference, **not for candidate
execution**. It writes candidate sources, initial LoRA weights and a
`rollout.json` provenance manifest.

Score the structural defects without loading the model:

```bash
python -m training.multitask_rl_static score \
  --output training/rl-pilot-multitask-static-v1
```

Inspect `scores.json` and the generated source snapshots. If the
`weight_plan.status` is `ready`, perform one training update:

```bash
.venv-training/bin/python -m training.multitask_rl_static update \
  --output training/rl-pilot-multitask-static-v1
```

If the plan is `skipped`, `update` writes a skipped report and
does not modify weights. The report does not claim a model improvement.
For a fresh on-policy batch, provide
`--adapter <previous-output>/updated_adapter` at rollout time and
use a **new** output directory. Do not retroactively alter rewards.

## What should be measured next

Use a frozen task/prompt panel and the same decoding budget to compare
the base model with the updated adapter: initial structural pass rate,
rates of each defect type, truncated generations, and **separately**
human-reviewed GPU correctness and performance. Do not treat static
validity improvements as GPU optimization success.

The future full multi-task GPU reward requires independent human-approved
container evaluations, per-task shape profiles, correctness gates,
independent paired timing sessions, and noise-aware scoring. Do not
reuse the historical row-sum performance reward for new task families
without new validation. Do not weaken the manual approval protocol
to enable unattended generation/execution.

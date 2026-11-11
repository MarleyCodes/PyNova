# AutoKernel v0.38 — 10-hour on-policy structural REINFORCE pilot

## First, the scientific distinction

The v0.37 **GPU correctness evaluator** passed its first eight calibration
fixtures (five expected-correct and three deliberately incorrect). It is
**not** safe or scientifically justified to execute a large batch of unreviewed
Qwen-generated Python unattended inside GPU-enabled Docker. Approval is bound
to exact reviewed source hashes and each launch requires explicit authorization.

The v0.38 experiment therefore performs actual on-policy REINFORCE updates
using feedback from the **general AST/entrypoint/Triton preflight validator**.
This is real RL on a proxy reward, but it is **NOT GPU-correctness RL**.
A syntactically correct module can declare an unused Triton kernel and return
a PyTorch result. It can receive the best structural reward without any proof
that it uses Triton or is mathematically correct or fast. Consequently, do
not optimize this reward indefinitely, or interpret it as code quality.

### Data

- RL task catalog: **50 distinct TRAIN-split task IDs**. The protocol checks
  there are exactly 50, no reserved RL holdouts and no validation/test IDs.
- Default **2 independent passes**, **2 fresh stochastic trajectories per
  task per pass**, **200 total rollouts planned**, divided into 20 batches
  of 5 tasks. Each batch can produce one REINFORCE LoRA update, depending
  on whether sampled implementations exhibit within-task reward contrast.
- The original DR.Kernel v0.34 SFT JSONL data is **not** itself a set of
  verified reward-labeled RL trajectories. This experiment does not replay
  those examples as fake rewards.
- Held-out matched prompts: the eight frozen v0.35 validation/test tasks,
  never used for RL reward gradients. Both arms are generated with identical
  prompts, base snapshot and decoding settings.
- Default checkpoint: pinned local **Qwen2.5-Coder-7B-Instruct, QLoRA**.
  This is the existing local smaller-than-frontier model. A 3B or 1.5B
  checkpoint can be substituted only if locally present and explicitly
  pinned in a separate checkpoint config; no models are downloaded here.

### Reward policy `v38_general_validator_reinforce_v1`

| Observed static property | Structural reward |
| --- | --- |
| Python invalid | -1.00 |
| Incorrect `candidate(...)` argument interface | -0.80 |
| No recognizable `@triton.jit` | -0.55 |
| General-review-eligible and JIT found, but suspicious API patterns | -0.12 each, capped at -0.45 |
| General-review-eligible and JIT found, no suspicious API patterns | 0.00 (neutral, **not** proof of correctness) |

Per-task centered, AST-duplicate-aware advantage from existing
`training/rl_v2_policy.py`. No automatic GPU execution of model output.
LoRA updates are saved per 5-task batch; skipped updates are documented.
The trainer uses sequence negative log-likelihood weighted by centered
advantages, not supervised target labels. Limited experiment lacks
KL regularization, safety proof, and a reliable correctness reward.

## Run tonight on RTX 5080

Only start the training when you can spare GPU VRAM. Exit Cyberpunk and any
other large GPU task. In WSL Ubuntu:

```bash
cd ~/projects/autokernel-v37
git fetch origin
git worktree add ../autokernel-v38 origin/feat/v38-overnight-general-reinforce
cd ../autokernel-v38
source ~/projects/autokernel/.venv/bin/activate

bash scripts/v38_overnight.sh --tests
bash scripts/v38_overnight.sh --plan
bash scripts/v38_overnight.sh --run --hours 10
```

No additional Docker review approval is requested for model training because
generated candidate code is **never executed**. Only the actual Qwen model
forward/backward passes run on CUDA.

`--run` creates `training/v38-runs/overnight-<UTC>/`. Its
`overnight.log` records each phase's output; see it in another terminal:

```bash
tail -f training/v38-runs/overnight-*/overnight.log
```

The runner budgets approximately ten hours, stops before starting a batch
if less than 25 minutes remain, and enforces a timeout on each subprocess.
Elapsed runtime **cannot be guaranteed**: the data and model determine
throughput. Under resource errors the runner fails rather than making up
results. Work from completed batches remains in place.

The runner does **not** silently resume an interrupted partial trajectory:
it preserves its source snapshots for investigation. If a complete rollout
and score files were saved, you can resume remaining phases without
regenerating or changing the on-policy samples.

To inspect a report (replace folder name):

```bash
python -m training.v38_overnight status \
  --run-dir training/v38-runs/overnight-EXACT_ID
```

To resume a complete or recoverable stopped experiment with identical
configuration and a fresh ten-hour budget:

```bash
python -m training.v38_overnight run \
  --run-dir training/v38-runs/overnight-EXACT_ID \
  --hours 10 --resume
```

For a shorter one-pass run, specify `--passes 1` **at initial creation**
and use that identical value on resumption. The default two passes attempt
to use a long idle window without promising that all 200 rollouts finish.

## After training: matched before/after outputs

If all batches complete and enough time remains, the runner performs a
matched **base-versus-final-adapter held-out GENERATION** pass. No generated
code is executed. Check:

```bash
python -m training.v38_compare report \
  --run-dir training/v38-runs/overnight-EXACT_ID
```

Otherwise, after all training batches complete, run manually:

```bash
python -m training.v38_compare generate \
  --run-dir training/v38-runs/overnight-EXACT_ID
```

The output is `heldout-comparison/` and is compatible with the existing
v0.36/v0.37 review-preparation code:

```bash
python -m training.v36_revalidate \
  training/v38-runs/overnight-EXACT_ID/heldout-comparison \
  --prepare-review
```

This merely prepares **inert** exact-hash review requests. For each
model-generated source, personally inspect the full code before deciding
whether to approve; each GPU correctness launch remains a separate explicit
operator action via `autokernel.general_container_runner`.

To establish a real improvement claim, compare base versus trained
success rates on held-out *GPU correctness* with all eligible cases counted,
paired by task; account for untested or rejected cases. Use repeated seeds
and more than eight tasks before drawing general conclusions. The structural
pass rate by itself is insufficient, and no timings are measured here.

## Security, data validity, and limitations

- Generated source is always treated as **data**. No Python import/eval/exec
  of generated source and no GPU kernel launch from Qwen responses.
- LoRA runs use a pinned local Hugging Face checkpoint and can modify GPU
  memory, so do not run simultaneously with games.
- Qwen model generation and RL gradients may still exhaust memory or cause
  environment failures. The runner logs failures and leaves previous batch
  checkpoints untouched.
- v0.38 doesn't train from **real GPU correctness reward**. The new v0.37
  correctness evaluator is used only after human review in a subsequent
  evaluation phase, not in the unattended gradient loop.
- Despite calibration success, v0.37 Docker GPU code execution is not a
  security boundary against adversarial or deliberately malicious source.
- The initial test set is tiny. No positive change in optimization ability
  should be inferred from structural pass rates or from training loss alone.

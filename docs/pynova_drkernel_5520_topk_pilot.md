# PY//NOVA Dr. Kernel 5520: independent top-k + Softplus verification

## Original reviewed specification

User-supplied recovered reference, summarized precisely:

```python
class Model(torch.nn.Module):
    def __init__(self, k_value):
        super().__init__()
        self.k_value = k_value

    def forward(self, x):
        x = torch.topk(x, self.k_value, dim=1)[0]
        x = torch.nn.Softplus()(x)
        return x
```

Historical instance: `drkernel:5520:turn2` (H100-reported ~10x speedup, unverified locally). Original `get_inputs` creates a 16×32 random float tensor with `k=5`. This is a **nontrivial, input-dependent order-statistics problem**, unlike the constant-output examples `drkernel:8227` and `drkernel:4574`.

## Exact independent semantics

Given a rank-two finite floating-point tensor `x` of shape `[batch, width]` and integer `1 <= k <= width`, return `softplus(topk(x, k, dim=1, sorted=True).values)` with shape `[batch,k]`. Default PyTorch Softplus is `beta=1, threshold=20`; preserve input dtype, device, ordering of the sorted top-k *values*, constructor `k_value`, and input immutability. Ties may select arbitrary *indices* but equal values must yield equal sorted output values.

The reference is hand-specified in `autokernel/_native_worker.py`. It does **not** import or execute candidate-provided `Model`, `get_inputs` or `get_init_inputs`.

## First correctness-only fixture matrix

- 36 deterministic tests: 12 shapes/layouts × float32, float16, bfloat16
- `k` values 1, 5, 8 and 16; zero-row batch, exact width `k`, irregular widths (17, 32, 128, 256), batches up to 64
- stride-two columns and real transposed 2D layouts, exact ties, near-ties, negative and large finite values
- Independent expected 2D output shape, dtype, flattened element count and sorted nonnegative Softplus outputs
- Host compares candidate vs reference under explicit dtype-specific numerical tolerances. Exact input bitwise equality and constructor/state preservation are required.
- 18 parameterized host adversarial receipt scenarios and 15 independently audited end-to-end fake-runner negative scenarios, plus CPU reference/layout tests. The latter **do not substitute for 12 real wrong-code GPU calibration examples**.

## Explicit limitations and next gates

- Only finite inputs are currently covered. NaN and ±inf need safe tagged nonfinite JSON representation and a reviewed policy for PyTorch top-k ordering before being added.
- Correctness under inference-mode deterministic inputs is not a promise about gradients, arbitrary widths, other devices, concurrency, or architecture-specific performance.
- **No GPU candidate evaluated or approved** in this PR. The historical candidate must be inspected in full, source SHA cross-checked, and exact-source approved by the operator prior to Docker GPU evaluation.
- `execute(..., benchmark=True)` for this task is **blocked** until realistic, size-dependent, separately audited performance fixtures are approved. There must be no fallback to the old six-element timing.
- A passing evaluation is `correctness_passed` only; **no positive optimization label**, no SFT export and no RL reward is authorized by this PR.

## Operator runbook

After updating the dedicated isolated Git worktree to this PR head, run CPU tests:

```bash
python -m pytest -q tests/test_pynova_native_topk.py tests/test_pynova_verification_queue.py tests/test_v47_native.py
```

To produce a queue pinned to the revised contract, use a new unique output filename:

```bash
DATA=~/projects/autokernel-v40/training/pynova-curated-v1-import-20261112
python -m training.pynova_verification_queue select \
  --tasks "$DATA/tasks.jsonl" --candidates "$DATA/candidates.jsonl" \
  --output ~/projects/pynova-evaluations/verification-review-queue-v3.jsonl \
  --limit 30 --seed 20261109
```

Before staging `drkernel:5520:turn2`, confirm it appears in the new queue; if not, explicitly reselect this candidate through a reviewed process rather than editing the JSONL to insert an unauthorized ID. Staging only copies the source and does not grant execution.

```bash
python -m training.pynova_verification_queue stage \
  --queue ~/projects/pynova-evaluations/verification-review-queue-v3.jsonl \
  --candidates "$DATA/candidates.jsonl" \
  --candidate-id drkernel:5520:turn2 \
  --output ~/projects/pynova-evaluations/drkernel-5520-turn2-correctness-v1
```

Inspect the staged source and run `native_runner inspect`; only after an exact review, matching SHA and risk acceptance should the operator use `approve` and `evaluate` **without** `--benchmark`. Preserve the resulting immutable logs and use `native_runner audit` for all correctness claims.

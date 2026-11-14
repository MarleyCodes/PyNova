# PY//NOVA — four-pair task semantics frozen before answer inspection

**Freeze commit:** `c2e304f649ade3c4d65cfde340d38baa26d98e82`  
**Frozen machine-readable artifact:** [frozen-contracts-v1.json](frozen-contracts-v1.json)  
**Source:** Four original PyTorch references in [evidence](evidence/manifest.json), reviewed **before reading any A/B response source**.  
**Status:** Contract *semantics and 48 predeclared fixtures* frozen. This is not yet a GPU-ready approved execution harness. Neither original nor candidate source has been imported or executed. The 8 model responses were already generated and frozen before these fixture seeds were chosen.

All cases have distinct declared seeds and the same input, constructor, mode, reference state and comparison policy for both original A and B. Any source-based amendment requires a new contract revision and written, auditable justification; never alter this frozen v1 to rescue a failing candidate. Existing historical 5520 approvals cannot be reused.

## Task-by-task independent semantics

### `drkernel:5026` — maximum over two meshgrid coordinates
Reference uses `torch.meshgrid(x,y)` and then **binary** `torch.max(xx,yy)`. With PyTorch's current default **`indexing='ij'`**, independent reference semantics for 1-D x and y are `torch.maximum(x[:,None],y[None,:])`; output `[len(x), len(y)]`, not a scalar reduction or a matrix with `xy` axis order. The task's original example `x=[1,2,3]`, `y=[4,5,6]` is explicitly included. Twelve finite input cases span unequal lengths, empty axes, strided 1-D storage, float32/float16/bfloat16 and negative/large/tie inputs. Correct maximum selection is exact for these finite same-dtype values; require equality after cast. No network, filesystem, candidate provided input constructor or fallback is allowed.

### `drkernel:2605` — batched triangular zeroing then axes 0/1 swap
Original performs `torch.triu(x)` on the **last two dimensions** of a 3-D tensor `x[B,M,N]`, then `torch.transpose(x,0,1)`. Independent reference computes `torch.where(col>=row,x,zeros_like(x)).transpose(0,1)` with shape `[M,B,N]`. Twelve finite cases cover rectangular/square/empty-batch, irregular dimensions, float32/float16/bfloat16, strides and transpose views. State parameter `input_size` is stored but *not used* by `forward`; candidate constructor still must accept the same argument. No input mutation; output memory layout need not match PyTorch's returned transpose unless it affects observable numerical outputs.

### `drkernel:1202` — InstanceNorm3d + Mish with train/eval state
The original constructor defaults `num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True`. Forward applies `nn.InstanceNorm3d` followed by `nn.Mish`. The trusted oracle constructs its own framework modules; it never imports the upstream class. Twelve cases vary shape, dtype, spatial view, eps, momentum, `affine`, `track_running_stats`, and **both training and evaluation modes**. Running mean/var/other buffers and affine state are part of the contract; in training with tracking they may update, whereas evaluation with tracking uses stored statistics. The evaluator must compare complete state after forward, *not* impose a global `state_mutation=False` rule. InstanceNorm calculates per-instance statistics across spatial dimensions with biased variance. An unconditional `.eval()` adapter is **not sufficient** for this task. This is a serious implementation gate, not an optional speedup test.

### `drkernel:7202` — Linear → remainder → ReLU → learned bias
Original constructs `nn.Linear(in_features,out_features)` and an **additional** `nn.Parameter(torch.randn(bias_shape))`. Forward first computes linear including its own bias; then `torch.remainder` (Python modulus / floor-division sign semantics), `relu`, and finally adds separate learned `bias`. Twelve cases vary row/batch rank, shapes, dtypes, divisors including negative/fractional values, seeded distinct model state, and strided inputs. Check all three parameters (`linear.weight`, `linear.bias`, `bias`), constructor arguments and nonmutation; no constant weights or bias replacement. The oracle must not silently swap `torch.fmod` for `remainder`.

## Shared runner requirements

- Use `autokernel.ab_pilot_semantics` as reusable, trusted oracle and deterministic fixture builder, but **do not use it as an execution permission**.
- Before GPU invocation, preserve independent reference/worker isolation, exact reviewed source approval, copied source/contract/harness/image IDs, immutable raw receipts, bounded Docker and explicit opt-in.
- Apply identical tests to arms A and B; structurally invalid originals remain delivery failures, including the truncated-but-parseable 1202-A.
- The pilot's finite numeric domain explicitly excludes NaN/Inf, arbitrary ranks, gradients and timings. Out-of-domain behavior is **unknown**, not a numerical failure.
- For every source candidate, record exact input/output values on error and distinguish execution/infrastructure failures from independently demonstrated numerical mismatches.
- Correctness comparison must preserve operation order and staged rounding rather than reverse-engineering the generated code's approach. For 1202 and 7202, numerical tolerances are declared by dtype in the JSON but **must be independently checked for sufficient tightness** against the trusted PyTorch oracle before approval; changes require versioned rationale.
- Performance is **disabled** in this contract; any speedup needs a separate calibrated benchmark protocol and explicit promotion. Metadata `training_eligible=false`.

## Documentation basis

- [PyTorch `meshgrid` current `ij` default](https://docs.pytorch.org/docs/stable/generated/torch.meshgrid.html); future default change warning
- [PyTorch `InstanceNorm3d` state and train/eval behavior](https://docs.pytorch.org/docs/stable/generated/torch.nn.InstanceNorm3d.html)
- [PyTorch `remainder` sign-of-divisor semantics](https://docs.pytorch.org/docs/stable/generated/torch.remainder.html)

The analysis and source-review ordering matters: version v1 was authored exclusively from the four independently fetched original references and documented PyTorch semantics, prior to inspecting any A/B generated code.

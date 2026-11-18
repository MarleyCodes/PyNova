# PY//NOVA — static review of the full frozen Makora 200 cohort (2026-11-18)

**Review only; no candidate GPU executions, no code-source approvals, no correctness or performance labels.**

Source: `review/makora-frozen200-v1` branch,
`review-bundles/makora-frozen200-v1/index.json` plus
`chunks/chunk-00.jsonl` through `chunks/chunk-19.jsonl`.
All 20 chunks (10 source pairs each) were fetched and source identity/hash
**fields** matched their index records. This review did not recompute the
cryptographic SHA256 of each raw chunk. The exporter/CI established its own
local checks; the operator's original source-bound audit-input SHA was
`899e9fae7b6889e3b13b3ca6b5d8b444d8628584b3919af12d01c99a3ea65d6e`.

## Cohort facts and static structural findings

| Characteristic | Count | Evidence type |
|---|---:|---|
| Original frozen source pairs | 200 | GitHub index + 20 JSONL chunks, 10 records each |
| Distinct reference parents | 200 | GitHub index/rows |
| Static code-screen clear | 192 | AST screen; **not** safe-to-run attestation |
| Static code-screen flagged | 8 | all eight are `unsafe_call:getattr`; this may be ordinary introspection rather than malicious code |
| Statically recognized input shapes | 175 | simple `torch.rand/randn/zeros/ones` AST patterns only |
| Unresolved input shapes | 25 | **not** necessarily small or invalid; could be enormous |
| Recognized inputs >=128 MiB FP32 | 94 of 175 | excludes outputs, state, workspaces, copies |
| At least one candidate Triton JIT declaration | 200 | does not establish actual launches or kernel participation |
| Candidate CUDA stream constructors | 5 | potential multi-stream scheduling complexity |
| Reference source with common stateful layer types | at least 149 | approximate regex: `nn.Linear`, conv, batch norm, param, etc.; this is not a definitive state-dict schema check |

Dataset family labels: other 67, matmul 34, activation 33, convolution
19, reduction 18, normalization 17, softmax 11, elementwise 1.
**Family labels alone are not workload complexity or memory profiles.**

## Confirmed source-level blockers and limitations

1. **Hard 128 MiB reference fixture limit:** the current evaluator
   `training.makora_gpu_audit.execute` rejects any serialized
   `case-XX.pt` over 128 MiB; 94 known input estimates already reach/exceed
   128 MiB, regardless of output, model state, init args and intermediate
   allocations. The threshold is a deliberate resource cap, not a label of
   optimized-solution incorrectness.
2. **Low input bytes do not imply feasible output:** case 52 has operands
   `(32768, 32)` and `(32, 32768)`; case 133 has operands
   `(32768, 64)` and `(64, 32768)`. Both produce
   `(32768, 32768)` FP32 outputs, exactly **4 GiB** each. Their static
   input estimates are 8 and 16 MiB. The source pair for 52 also uses
   Triton autotuning; evaluation must avoid treating its compiled tunings
   as a correctness oracle.
3. **Small vision input, large network:** case 119 is a ResNet-style
   architecture (BasicBlock, conv/batch norm, residual network), even
   though family is `activation` and input is ~1.15 MiB. Case 15 also
   requires examining full architecture; cannot pick pilots by input size.
4. **Complex state transfer:** case 112 constructs
   `self.network = nn.Sequential(...)` in reference, versus
   `self.layers = nn.ModuleList(...); self.final = nn.Linear(...)`
   in candidate. Naive exact-key `state_dict()` load refuses it.
   Such refusal is **state-mapping infrastructure failure**, not a
   proven numerical error. Case 10 registers a derived
   `fused_weight` buffer in the candidate, and its cached value
   must be invalidated or recomputed after loading authoritative
   parameters.
5. **Stochastic source semantics:** case 54 generates random hidden
   states inside reference `forward` when none are provided. Separate
   process executions require explicit reference/candidate RNG contract
   and deterministic state; naïve numerical mismatch would be invalid.
6. **GPU resource complexity:** case 0 input is `(32,64,256,256)`
   (~512 MiB FP32) and transposed-convolution output is
   `(32,64,513,513)` (~2.01 GiB FP32). It uses multiple streams.
   It should not be the first live evaluator validation case.
7. **Unresolved AST shapes can be enormous:** e.g. GELU case 8 and
   ReLU case 102 set `batch_size=4096`, `dim=393216`
   (6 GiB input FP32), beyond the current fixture cap. The
   exported shape estimator only recognizes some literal constructors.
8. **Static vetoes are conservative, not guilt:** the eight
   candidates at indexes 7, 12, 16, 25, 35, 99, 128, 190 are
   flagged exclusively for `getattr` calls. These require manual review;
   do not conflate `getattr` itself with exploit execution or mathematical
   incorrectness.

## Auditor correctness limits (must address before trusting 200-case labels)

- **No independent fixture semantics:** the current reference container
  invokes upstream Makora `get_inputs` and `Model`. Agreement shows
  source reference consistency on those fixtures, not semantic correctness
  outside the supplied task definition. Preserve that evidence scope.
- **No universal tolerance:** `rtol=atol=2e-3` for everything is
  inadequate for strict equality, integer outputs, matmuls, and reductions.
  Missing dtype/shape-aware policies could cause false positives or negatives.
- **GPU launch attribution:** JITFunction.run tracing plus *any* CUDA
  profiler events does not prove candidate outputs depend on the Triton
  kernel rather than fallback PyTorch. Record kernel identities/events
  and require task-appropriate trace linkage; acknowledge limits.
- **State-dict key mismatch:** needs explicit compatible mapping or
  `infrastructure_failure`; never promote partial tensor agreement.
- **Serialization overhead:** current worker serializes whole
  inputs, model state and reference outputs to `torch.save` for each
  case. Three copies + PyTorch/cuDNN workspaces can be much larger than
  the static input estimate. Use strictly bounded reference fixtures and
  output comparison/streamed checks, not simple binary pass/fail.
- **Reference CUDA mode:** both programs are placed in eval mode.
  This does not validate training-mode semantics; future training-mode
  claims must be separately specified. Multi-stream candidate activity
  requires synchronization and source review.
- **Safety:** even network-disabled, read-only Docker with GPU access
  is not a strong isolation boundary for hostile code. AST screening
  is only triage. Never bulk-authorize GPU runs from this report.
- **Pretraining exposure:** the frozen release still identifies overlap
  audits missing for DrKernel RL, validation, and existing evaluation
  tasks. Do not reinterpret test/dev as unexposed independent benchmarks.

## Order of work

1. Keep all **200 original source pairs and 200 parent IDs frozen**.
   Export a machine-readable review inventory with source hash,
   estimated input/output/state/peak size, state contract, stochasticity,
   candidate launch chain and operator review status.
2. Introduce a **resource preflight** that can classify `unsupported/
   over_budget` without running or marking candidates incorrect. Separate
   peak resource, fixture serialization and unsupported state schemas.
3. Implement task-specific state transfer and deterministic fixture/RNG
   contracts before semantic scoring; introduce independent held-out
   shapes where scientifically appropriate. Never silently replace
   the original Makora evaluation shape while claiming original-test
   equivalence.
4. Improve Triton GPU activity attribution, task-specific tolerances,
   independent raw receipts and instrumentation error handling.
5. **Only then** start explicitly reviewed, exact-source approved,
   bounded GPU test launches on a manageable case, then cohort-scale
   evaluation. Observe GPU memory and timeout, preserving infra failures.
6. Do not run training until the frozen 200 audit has robust evidence.
   The 2060 SFT pairs are from only 207 parents; 9 DEV and 6 FINAL
   parents are too small for strong generalization claims.

This report is a *static review and triage*, not an executable
quality audit. No model or GPU improvements have been demonstrated.

# AutoKernel v0.41 — model-aware correctness pilot (DESIGN / STATIC INVENTORY ONLY)

This research milestone deliberately **does not** execute recovered DR.Kernel
source, execute generated candidates, benchmark GPUs, or award correctness RL
rewards. It does not modify the v0.37 GPU runner or weaken exact-source human
approval, one-shot GPU-launch acknowledgment, or receipt checks.

## Verified architecture findings (from existing code)

- `autokernel/_general_container_worker.py` calls the imported
  `candidate(*inputs)` and expects **one CUDA `torch.Tensor`**.
- `autokernel/general_workloads.py` provides frozen task-catalog cases with
  reference signatures and a canonical JSON SHA-256 workload identity.
- `autokernel/general_container_runner.py` provides per-source approval,
  restricted Docker invocation, exact candidate/suite hashes and bounded
  evidence records. Docker with GPU access is **not** a strong security
  boundary for adversarial generated code.
- `autokernel/verified_correctness.py` audits previously authorized GPU
  receipts but grants no unattended RL reward eligibility.

DR.Kernel upstream original references can be `class Model(nn.Module)` with
`__init__`, `forward`, `get_inputs` and `get_init_inputs`; some include
parameters, buffers, helper functions and model-specific output structures.
**Do not adapt them by silently discarding constructor arguments or state.**

## AST inventory (read-only)

Run on the already recovered local corpus, never on arbitrary executed Python:

```bash
cd ~/projects/autokernel-v40
source ~/projects/autokernel/.venv/bin/activate
python -m pytest -q tests/test_v41_reference_inventory.py
mkdir -p training/v41-inventory
python -m training.v41_reference_inventory \
  --recovery training/v40-references/recovered-20261111 \
  --output training/v41-inventory/audit-20261111
```

The `--output` directory must not already exist. The command checks the
recovery manifest, full `references.jsonl` SHA, record counts, split counts,
unique task-group hashes, reference source SHA and v0.34-compatible AST task
hashes before writing output. There are no candidate imports or GPU calls.

Outputs:

- `summary.json`: corpus-wide counts by recovered split and *lexical* AST
  characteristics, digest of the input and of the inventory.
- `inventory.jsonl`: per-reference `Model` count, base names, `forward`/
  constructor signatures, generator presence, literal return structures,
  potential state, random calls, callable initialization expressions,
  imports and high-risk function calls.

The lexical flags are **triage signals**, not semantic proofs. In particular,
static inspection cannot establish whether a model is truly state-free,
whether a return value is a tensor, whether a call is malicious, whether two
pieces of source implement the same operation, or whether an output is correct.
A `model_interface_present_unreviewed` classification only means a familiar
shape of AST was found, *not* that the code is trustworthy or runnable.

The recovered `split` labels reflect the original v0.34 curation. The
proposed v0.39 leakage-aware resplitting was **not run**, so these labels
are **not** sufficient evidence of held-out independence. Any comparative
model evaluation must independently establish disjoint tasks and semantic
near-duplicate controls.

No real 8,920-record inventory results are claimed until the above local
command has run and its `summary.json` is inspected.

## Proposed versioned model-aware correctness contract

The next pilot should introduce a *distinct* `model_...` worker profile;
existing `candidate(...)` tasks and their workload SHA semantics are not
modified. A task becomes eligible for **manual** execution only after an
independent review freezes all fields below:

1. **Identity**: `drkernel:<id>`, pinned HF commit, original Python source
   SHA-256, AST task group, source split and independently specified
   task-contract version. Do not infer tasks' train/test splits from names.
2. **Entrypoint**: reviewed original `Model.__init__`/`Model.forward`
   signatures. Proposed candidate convention: `ModelNew(nn.Module)` whose
   constructor and `forward` accept the *same* semantics. Confirm the actual
   task/prompt convention before enforcing `ModelNew` in the validator.
3. **Trusted inputs**: frozen declarative positional/keyword initialization
   values, shapes/dtypes/strides/layouts, deterministic seeds, and explicit
   input value distributions. Do **not** call unreviewed `get_inputs()` or
   `get_init_inputs()` to discover these at runtime.
4. **Parameter state**: declare `stateless` *only after semantic review*.
   For stateful problems, snapshot the trusted reference's parameters and
   buffers and define an explicit reviewed mapping or equivalence relation to
   the candidate representation. Seeding both constructors alone is **not**
   enough when their random-number consumption or registration order differs.
5. **Semantics**: exact output structure (tensor/tuple/list/dict, leaves and
   key order policy); shapes, dtype/device, alias/copy behavior and input/
   parameter mutation policy. Initial pilot is **forward inference only**;
   autograd is untested unless explicitly added to a suite.
6. **Numerics**: justified `atol`, `rtol`, NaN/Inf policy, float-mode settings,
   nondeterminism handling, repeated-run policy, and well-defined edge cases.
   Tolerances are set by reviewed math and calibration, not guessed or learned
   from candidate outputs.
7. **Evidence**: frozen canonical JSON test-suite digest, reference digest,
   candidate SHA, approval/launch identities, per-case/per-leaf verdicts,
   worker status and log. Infrastructure failures are *ungraded*; syntax
   validity never gives positive mathematical correctness evidence.
8. **Security**: exact source review for **both** the original reference and
   candidate, independent GPU execution authorization, bounded logging,
   restricted image, no network and no unattended execution. GPU Docker is
   not a security VM, so increasing throughput of arbitrary source is **not**
   approved by this milestone.

A possible draft contract shape (not an execution-ready manifest):

```json
{
  "version": "model_correctness_contract_proposal_v1",
  "status": "unreviewed_execution_prohibited",
  "task_id": "drkernel:0",
  "split": "train",
  "source_reference_sha256": "<exact pinned hash>",
  "task_group_id": "<exact pinned AST group hash>",
  "reference_entrypoint": "Model",
  "candidate_entrypoint_proposal": "ModelNew",
  "state_policy": "requires_independent_review",
  "reference_constructor": "<reviewed signature>",
  "reference_forward": "<reviewed signature>",
  "cases": "<manually authored versioned cases; no code expressions>",
  "tolerances": "<per-output reviewed policy>",
  "human_reviewed": false,
  "execution_authorized": false,
  "gpu_correctness_verified": false,
  "training_eligible": false
}
```

Strings in angle brackets above are placeholders, **not executable** values.
No candidate should consume this draft without a separate explicit review and
activation protocol.

## Suggested small pilot order

- **`drkernel:0`** — `torch.relu(x) * 2`; prioritize basic shape/layout/
  negative/zero/finite-input and mutation checks. Reference sample has
  `requires_grad=True`; establish explicit inference-only semantics first.
- **`drkernel:612`** — `torch.nn.functional.mish(x)` then scaling; test
  negative and large-magnitude inputs, edge shape/layout, numerical tolerance.
- **`drkernel:366`** — softmax on dimension 1 *before* removing channel 1;
  check proper normalization over all original channels, output shape and
  noncontiguous input. A plausible but incorrect implementation that drops
  the channel *before* normalizing must fail.
- **`drkernel:1037`** — use later as a mandatory stateful calibration task;
  do not pretend seeded constructors imply identical parameter tensors.

For each, review the actual pinned original source independently and add a
hand-written correct baseline and deliberately incorrect controls. Only when
these controls pass/fail for the right reasons inside the existing manual
GPU-approval pathway should the model-aware worker be proposed for larger use.

## Explicit limitations

The inventory cannot determine mathematical correctness, runtime resource
safety, input domains, support for structured output values constructed via
variables, or dynamic state created by helper functions. The initial
calibration and all 8,920 actual records remain unexecuted in this milestone.
The corpus inventory is descriptive, not evidence of model improvement.

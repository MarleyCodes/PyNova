# AutoKernel v0.28 — correctness-first kernel generation

## Why the architecture changed

The first Qwen2.5-Coder-14B REINFORCE step changed LoRA weights, but our
frozen held-out test showed 4/15 static passes vs 5/15 beforehand. A separate
manual review of four previously static-passing training candidates found
fundamental defects: temporary CUDA pointers, a wrong return tensor, invented
GELU arithmetic, runtime bounds in tl.arange, and incorrect column-flip
indexing. **Static syntax success was not a suitable RL success criterion.**

v0.28 is an opt-in architecture experiment, not a retroactive change to RL
rewards or the frozen evaluations. The prior versioned static validator and
historical scores are left untouched.

Instead of asking Qwen to write unrestricted Python/Triton source, v0.28
offers **trusted mathematical and memory-access templates**. Qwen proposes
only two bounded integer launch parameters:

~~~json
{"block_size": 256, "num_warps": 4}
~~~

The renderer contains the kernel math, output ownership, masks, strides, and
launch structure. The output is still **not GPU-verified**. Human review and
deliberate restricted-Docker execution are required. This pilot trades broad
expressivity for auditable, narrowly controlled optimization.

## Initial task coverage

- elementwise_abs_015 — absolute value
- elementwise_square_016 — square
- elementwise_cube_017 — cube
- elementwise_relu_006 — ReLU
- reduction_max_abs_010 — maximum absolute value per row
- tensor_flip_columns_003 — reverse matrix columns

The three original frozen RL holdouts are EXCLUDED.
**Exact GELU is not supported** until we verify a numerically compatible
trusted implementation. No general matrix multiplication or arbitrary
fusion generation is implied.

The unary template supports noncontiguous 1D input using explicit strides.
The matrix templates support noncontiguous 2D inputs with separate row/column
strides and correctly allocate contiguous outputs. Empty cases have
explicit guards; reduction rejects an empty reduced dimension and widths
above 8192. Generated Python depends only on the trusted template and two
validated integers.

Supported values:
- block_size: 128, 256, 512, 1024, 2048
- num_warps: 1, 2, 4, 8
- block_size >= 32 * num_warps

## Local setup and CPU-only tests

From the existing repository (check and preserve local changes first):

~~~bash
cd ~/projects/autokernel
git status --short
git fetch origin
git switch --track origin/feat/correctness-first-generation-v28

.venv/bin/python -m pytest -q tests/test_v28_correctness_first.py
.venv/bin/python -m pytest -q
~~~

If you already have that tracking branch, use git switch followed by
git pull --ff-only. Do not reset unrelated files.

## Preview the renderer without generating a run

~~~bash
.venv/bin/python -m autokernel.correctness_first tasks

.venv/bin/python -m autokernel.correctness_first plan \
  --task elementwise_abs_015 --block-size 256 --num-warps 4
~~~

Neither command loads an LLM or executes source.

## First correctness-first candidate (no LLM required)

~~~bash
.venv/bin/python -m autokernel.correctness_first generate \
  --task elementwise_abs_015 \
  --block-size 256 --num-warps 4 \
  --runs-dir autokernel_runs
~~~

The result contains one normal autokernel_runs/run-* directory with:
- attempt-001.py: deterministic trusted template
- candidates.jsonl: statically validated, but UNAPPROVED source registration
- evaluation_request.json: inert request, not an execution job
- constrained_provenance.json: task, proposal origin, template version,
  source SHA-256 and explicit not-yet-evaluated fields

## Let our trained Qwen 14B select the two numbers

~~~bash
.venv-training/bin/python -m autokernel.correctness_first generate \
  --task elementwise_abs_015 \
  --hf-checkpoint training/local_checkpoints/qwen25-coder-14b.json \
  --hf-adapter training/rl-pilot-14b-all50-v23/updated_adapter \
  --runs-dir autokernel_runs
~~~

This loads the pinned 14B QLoRA adapter and asks it for a **bare JSON object**.
It cannot insert source code: replies containing extra prose, code fences,
unrecognized keys, unsafe numbers, invalid values or duplicate JSON keys
are rejected **before** any run is created. The adapter was trained for
full-source generation; it may not reliably follow this new JSON protocol.
Failure to produce strict JSON is a safe refusal, not a model-quality verdict.

Alternatively, if a local Ollama Qwen model is installed:

~~~bash
.venv/bin/python -m autokernel.correctness_first generate \
  --task elementwise_abs_015 \
  --ollama-model qwen2.5-coder:7b-instruct \
  --runs-dir autokernel_runs
~~~

Or supply a strict JSON file with --proposal-json.

## Mandatory manual review and GPU evidence

The tool prints an actual RUN_DIR and SHA256. Inspect it with:

~~~bash
.venv/bin/python -m autokernel.approval inspect RUN_DIR
~~~

Personally review the exact source, verify the hash and understand the risk.
If you choose to authorize the reviewed source:

~~~bash
.venv/bin/python -m autokernel.approval approve RUN_DIR \
  --sha256 REAL_SHA256 --reviewed-source
~~~

**Only after separate consent**, execute a GPU correctness and benchmark
attempt in the existing restricted Docker runner:

~~~bash
.venv/bin/python -m autokernel.container_runner RUN_DIR \
  --sha256 REAL_SHA256 \
  --timeout 300 \
  --acknowledge-gpu-container-risk
~~~

Docker with GPU passthrough is not a security VM. This pilot will not approve
or execute any generated code for you. Numerical correctness is verified only
for the registered test cases. Timing superiority requires replicated,
noise-controlled experiments.

## What this does NOT yet demonstrate

- No new RL weight update or improvement in Qwen.
- No GPU correctness or performance result until reviewed local execution.
- No general proof that trusted templates implement their PyTorch references
  across all inputs; machine-checked syntax does not prove mathematics.
- No universal ability to synthesize arbitrary Triton kernels.
- No automatic preference label from one noisy timing run.

Next, evaluate a small set of these trusted-template candidates against the
existing PyTorch/torch.compile correctness/benchmark harness, then compare
several launch configurations using multiple independent GPU sessions. Use
those training-split observations to design a correctness-gated,
noise-aware future reward. Keep the original RL holdouts frozen.

# AutoKernel static loop (historical documentation)

> **PyNova migration:** This page documents the original AutoKernel/Ollama static loop and preserves its historical commands and directory names. The active project is **PY//NOVA — Ignite the Machine**, in [MarleyCodes/PyNova](https://github.com/MarleyCodes/PyNova). See [README.md](README.md) and [migration notes](docs/PYNOVA_MIGRATION.md) for current Dr. Kernel usage. The \`autokernel\` Python package remains available for compatibility.

From a VS Code terminal connected to WSL:

```bash
cd /home/marley/projects/autokernel
source .venv/bin/activate
ollama list
python -m unittest discover -s tests -v
python -m autokernel --max-attempts 4
```

Ollama must be reachable at `http://localhost:11434` with
`qwen2.5-coder:7b-instruct` installed. To start from an existing source file:

```bash
python -m autokernel --seed generated_candidate.py --max-attempts 4
```

The limit includes the initial generation or seed. Each run prints its own
directory under `autokernel_runs/`. Read `events.jsonl` for the outcome and
line-numbered diagnostics. Each completed attempt has a numbered source
snapshot. Model calls also save their prompts and raw responses. Treat snapshots
and model responses as untrusted text. Exit codes are 0 for structural pass,
1 for exhausted attempts, 2 for errors and 130 for interruption.

The checks look for the expected imports, wrapper, launch and masked Triton
operations. The AST patterns are heuristics. They do not establish that the
mask computes correct bounds, that the candidate returns the expected values,
or that it is safe to import.

## Future GPU stage

Keep the static CLI separate from the runner. Require explicit user approval
for a reviewed snapshot hash and a specific isolated runner configuration
before importing or launching that snapshot. Recheck the hash inside the
runner. New repairs produce new hashes and require separate approval.

Prefer a disposable dedicated GPU machine or a disposable VM with dedicated
GPU passthrough where supported. Use a pinned runtime and trusted harness,
an unprivileged worker, network disabled, no host workspace mounts or
credentials, and a read-only candidate staged into the worker. Use bounded
scratch space and limits for wall time, process count, CPU and RAM. The
supervisor should kill the whole worker on timeout and capture bounded
output. GPU memory pressure and GPU hangs need separate handling, including
a recovery path for a wedged device. A GPU container shares its environment's
kernel and exposes the GPU driver interface, so it is an imperfect security
boundary even with restrictive container settings.
[Docker Engine security](https://docs.docker.com/engine/security/) and
[NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit/).

Use a trusted PyTorch reference and check shape, dtype, device, numerical
tolerance and input preservation across empty, single-element, block-boundary,
odd-sized, large and strided inputs. Synchronize CUDA to surface asynchronous
errors. Keep candidate results and logs untrusted. Only benchmark after
correctness checks pass. Separate first-call compilation from warmed-up CUDA
event timings and compare the candidate with the PyTorch reference under the
same inputs and timing conditions. Log the snapshot hash, runner configuration,
GPU and software versions, case outcomes and timing samples.


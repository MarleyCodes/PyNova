# Offline warp sweep and direct sibling comparison

AutoKernel now supports a deterministic **launch-parameter sweep** for
reviewed and independently GPU-evaluated kernels that have exactly one explicit
integer-literal `num_warps` in the `candidate(x)` wrapper.

No model inference is needed for these substitutions. The generator changes
only the `num_warps` literal, statically validates each result and writes a
**new unapproved run** with source SHA-256, standard blocked evaluation request
and lineage. It never imports generated code, executes Docker, approves source
or benchmarks automatically.

## 1. Prepare warp variants

```bash
cd ~/projects/autokernel
source .venv/bin/activate
python -m autokernel.warp_sweep autokernel_runs/run-441r7sk0 \
  --warps 1 2 4 8 16
```

The sweep skips an exact copy of the parent and previously approved same-task
candidates. With the existing approved 1/2/4/8-warp reduction kernels, only
the 16-warp candidate might be new. Do not approve or execute it without
inspecting the complete source. Multiple/dynamic warp keywords are refused.

## 2. Compare two already reviewed siblings directly

The original `paired_runner` insists that the second run's lineage points to
the first. Use the new **explicit** mode only when both reviewed kernels have
the same exact reviewed original parent and task:

```bash
python -m autokernel.paired_runner \
  autokernel_runs/run-6fmzpl30 \
  autokernel_runs/run-4mzz_k3w \
  --parent-sha256 7ce5469535a325f376ddbf2360bb7fd1a8c6053eae6c33df103ae21aa0d9540e \
  --child-sha256 5101762ec55d018a7bc6400603720d110da6b3b4d8828993475b4bd05dfa6ea2 \
  --compare-siblings \
  --acknowledge-gpu-container-risk --timeout 600
```

This produces a direct 4-warp versus 2-warp comparison.

```bash
python -m autokernel.paired_runner \
  autokernel_runs/run-6fmzpl30 \
  autokernel_runs/run-7pisf4z0 \
  --parent-sha256 7ce5469535a325f376ddbf2360bb7fd1a8c6053eae6c33df103ae21aa0d9540e \
  --child-sha256 145cea707a01e88db6937d4fdd5ebeeb69762115518c6c690702fa1bbd4c4789 \
  --compare-siblings \
  --acknowledge-gpu-container-risk --timeout 600
```

The CLI's parent/child arguments mean **reference/candidate** in sibling mode.
The recorded `comparison_mode` identifies this explicitly.

Both exact source approvals are required and their common original parent
must still be reviewed and hash-matched. The previous strict parent-child
behavior remains default. Results stay provisional; bootstrap intervals are
descriptive, and no automatic performance reward or training label is set.
GPU-enabled Docker is not a security VM.

## 3. After benchmarking

Repeat promising direct pairs in independent sessions and control the GPU
background load. Shape-dependent launch dispatch must be validated across
more than the four pilot shapes before it becomes a general optimization rule.

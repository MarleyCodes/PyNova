# PY//NOVA

**IGNITE THE MACHINE.**

**PyNova** is an experimental AI-assisted Python optimization project. Its initial focus is generating, validating and benchmarking Triton GPU implementations of PyTorch workloads; future directions include general Python optimization and multithreaded CPU code.

> **Research status:** Correctness and speedups must be independently verified on explicitly specified test domains. Static code-review scores, plausible generated code and low language-model loss do not establish working optimizations.

## Current development

The latest model-integration, correctness-evaluation and dataset-curation work is on the active development branch:

**[Browse the PyNova development branch](https://github.com/MarleyCodes/PyNova/tree/feat/v46-grouped-20-rl-pilot)**

For that branch's detailed setup and safety status, consult the [full development README](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/README.md) and [v47 Dr. Kernel plan](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/docs/V47_DRKERNEL_PIVOT.md).

```bash
git clone https://github.com/MarleyCodes/PyNova.git
cd PyNova
git switch feat/v46-grouped-20-rl-pilot
```

The primary specialist is [Dr. Kernel-8B](https://huggingface.co/hkust-nlp/drkernel-8b). It is being integrated under a native `ModelNew` contract with explicit approvals and independent correctness checks. No general GPU-speedup claim is implied by this choice.

## Name migration

Previously known as **AutoKernel**. The GitHub repository is now `MarleyCodes/PyNova`, while historical source paths, experiment IDs and the internal `autokernel` package are preserved for reproducibility. The development branch also provides a new compatible `python -m pynova` entry point.

**Brand:** PY//NOVA  
**Tagline:** *Ignite the Machine.*

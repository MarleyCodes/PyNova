# PY//NOVA

**IGNITE THE MACHINE.**

*AI-assisted Python optimization through generation, independent verification, and hardware-measured iteration.*

PyNova is a research project working toward optimized Python implementations, including GPU kernels (Triton/CUDA) and, eventually, CPU parallelization. The initial practical scope is **PyTorch reference → correct Triton implementation** on an NVIDIA RTX 5080.

> **Experimental status.** A generated implementation is *not* verified just because it parses or contains a Triton kernel. Only independently approved, isolated execution and numerical testing can establish correctness on a defined input domain. Benchmark claims require comparable, repeated timings against strong baselines such as `torch.compile`. The first local Dr. Kernel-8B generation reached the 4,096-token limit without completing; it was not executed or counted as a success.

## Current architecture

- **Generator:** pinned [Dr. Kernel-8B](https://huggingface.co/hkust-nlp/drkernel-8b) (Qwen3-8B-based) using a native `ModelNew` interface.
- **Evaluator:** source/contract checks, explicit approvals, independent reference comparisons and isolated GPU execution when authorized.
- **Optimization loop (in progress):** generate → validate → benchmark → repair → independently remeasure.
- **Training roadmap:** curate locally verified solution and repair trajectories, then compare SFT/rejection sampling against frozen-model search before considering execution-reward RL.
- **Baseline:** original Qwen2.5-Coder-7B; the earlier KernelBook SFT adapter is kept as a diagnostic artifact, not the default model.

The model checkpoint and historical experiments remain pinned and are not overwritten by the rebrand.

## Use the active development branch

The repository default branch is `main`; current Dr. Kernel development is on `feat/v46-grouped-20-rl-pilot`. Historical branch names are preserved so existing commits and experiments remain traceable.

```bash
git clone https://github.com/MarleyCodes/PyNova.git
cd PyNova
git switch feat/v46-grouped-20-rl-pilot
python3 -m venv .venv-drkernel
source .venv-drkernel/bin/activate
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install 'transformers>=4.51,<5' accelerate bitsandbytes huggingface_hub
python -m pynova profile
python -m pynova download
```

To generate an **inert** candidate (generation alone does not authorize running it):

```bash
python -m pynova generate --task polynomial \
  --output drkernel-runs/first-try --max-new-tokens 1024
```

Use a **new output directory** for each attempt. If generation terminates with `token_limit`, inspect its `generation.json` and `response.txt` rather than executing incomplete source. The generator currently enforces a 4,096-token output ceiling. Use [response handling documentation](docs/drkernel-response-handling.md) for diagnostics.

### Compatibility

The original import package and CLI remain supported:

```bash
python -m autokernel profile
```

The new branded entry point is:

```bash
python -m pynova profile
```

These call the same implementation. We are **not** renaming the `autokernel/` module, historical `training/` artifacts or old experiment paths in place; doing so would break import compatibility and reproducibility.

## Research documentation

- [Dr. Kernel model pivot and native correctness workflow](docs/V47_DRKERNEL_PIVOT.md)
- [GitHub rebrand and local migration](docs/PYNOVA_MIGRATION.md)
- [Dr. Kernel output validation and failure recording](docs/drkernel-response-handling.md)
- [Experimental v46 static reward scoring](docs/V46_EXPERIMENTAL_STATIC_REWARD.md)
- [KernelBook SFT A/B findings](docs/KERNELBOOK_AB_EVALUATION.md)

The repository contains legacy reports under the **AutoKernel** name. They are preserved as historical scientific records; their old filenames and identifiers do not imply that the project still uses the old brand.

## Responsible performance claims

Do not treat syntax checks, LLM-as-judge scores, provisional timings or low validation loss as evidence of numerical correctness or speedup. Keep evaluation data and training data separated by task ancestry, and retain all raw run artifacts and provenance. Generated Python and GPU code are untrusted.

**Brand:** PY//NOVA  
**Project/repository:** PyNova / [MarleyCodes/PyNova](https://github.com/MarleyCodes/PyNova)  
**Tagline:** *Ignite the Machine.*

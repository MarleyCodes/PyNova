# PY//NOVA

```text
╔═════════════════════════════════════════════════════════════════════════════════╗
║  ·  .       ·         .           ·              .         ·                    ║
║                                                                                 ║
║  ██████╗ ██╗   ██╗        //     ███╗   ██╗ ██████╗ ██╗   ██╗  █████╗           ║
║  ██╔══██╗╚██╗ ██╔╝       //      ████╗  ██║██╔═══██╗██║   ██║ ██╔══██╗          ║
║  ██████╔╝ ╚████╔╝       //       ██╔██╗ ██║██║   ██║██║   ██║ ███████║          ║
║  ██╔═══╝   ╚██╔╝       //        ██║╚██╗██║██║   ██║╚██╗ ██╔╝ ██╔══██║          ║
║  ██║        ██║       //         ██║ ╚████║╚██████╔╝ ╚████╔╝  ██║  ██║          ║
║  ╚═╝        ╚═╝      //          ╚═╝  ╚═══╝ ╚═════╝   ╚═══╝   ╚═╝  ╚═╝          ║
║                                                                                 ║
║                  [  I G N I T E   T H E   M A C H I N E  ]                      ║
║                                                                                 ║
║          GENERATE  //  REVIEW  //  VERIFY  //  BENCHMARK  //  REPAIR            ║
║                                                                                 ║
╚═════════════════════════════════════════════════════════════════════════════════╝
```

**AI-assisted Python optimization, grounded in correctness and measured performance.**

**PY//NOVA** is an experimental, locally run AI research project aimed at turning a natural-language request or ordinary Python implementation into **faster Python**. The initial research focus is generating **Triton GPU kernels** from PyTorch references on an NVIDIA RTX 5080; multithreaded CPU optimization is a longer-term goal.

The core principle: **a convincing-looking kernel is not an optimization until it produces the right answers and is measured against a strong baseline.**

## The loop

```text
  [ prompt / Python source ]
              |
              v
    [ local code generator ]
              |
              v
      [ candidate source ] ----> [ static review: advisory only ]
              |
         human approval
              |
              v
    [ isolated GPU evaluation ]
              |
      +-------+-------+
      |               |
      v               v
 [ correctness ]  [ performance ]
      |               |
      +-------+-------+
              |
              v
   [ audited, size-specific evidence ]
              |
       [ repair / curation ]
              |
       [ future SFT / RL ]
```

We keep **generation, code-quality scoring, execution verification and training eligibility separate**. Generated code is untrusted. Source review alone cannot prove numerical correctness or speedup, and historical benchmark labels do not automatically become training targets.

## Research status

The first locally reviewed Dr. Kernel-8B polynomial candidate passed **12/12 tests in its original declared correctness contract**. An extended exploratory test exposed numerical disagreements for certain low-precision, large-value inputs; the candidate has **not** been promoted as a positive optimization training example.

A larger RTX 5080 experiment with **95,442** valid CUDA Graph comparisons found a **0.993× median latency ratio versus `torch.compile`** across its sampled configurations: some large contiguous cases were meaningfully faster, while small and strided cases were slower. That is **workload-dependent parity overall**, not a general model-performance claim. The exploratory test contained **190,896** cases, of which **94.97% passed**. Results were reconciled against local raw records with zero reported discrepancies.

[Read the complete methods, per-size results and numerical limitations](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/docs/research/2026-11-13-polynomial-validation-and-benchmark.md).

> [!IMPORTANT]
> **Research prototype.** No claim of general optimization superiority, universally correct generated code, or completed execution-reward RL training is implied. Independent GPU Verification and training-data curation are ongoing.

## Start exploring

The default branch is a project landing page. The current Dr. Kernel implementation and evaluator are on **`feat/v46-grouped-20-rl-pilot`**:

```bash
git clone https://github.com/MarleyCodes/PyNova.git
cd PyNova
git switch feat/v46-grouped-20-rl-pilot
```

For environment setup, pinned model downloads, source approval and bounded Docker evaluation, follow the [development README](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/README.md) and the [Dr. Kernel native workflow](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/docs/V47_DRKERNEL_PIVOT.md). The engine retains its historical `autokernel` Python package for compatibility, with a `pynova` CLI entry point.

## Research and development

- **[Experiment registry](https://github.com/MarleyCodes/PyNova/blob/feat/v46-grouped-20-rl-pilot/docs/research/README.md):** reproducible methods, observed results, caveats and evidence provenance.
- **[SFT data provenance — draft PR #39](https://github.com/MarleyCodes/PyNova/pull/39):** source/holdout leakage checks, verified-target gating and training-side scoring.
- **[GPU verification and candidate review — draft PR #41](https://github.com/MarleyCodes/PyNova/pull/41):** independent CUDA verification, candidate curation and size-specific measurement.
- **[Experimental RL research — draft PR #38](https://github.com/MarleyCodes/PyNova/pull/38):** separate policy-gradient pilot; source-quality diagnostics are not execution-based rewards.

---

**PY//NOVA** / *Ignite the Machine.*  
**Research goal:** **Generate. Verify. Measure. Improve.**

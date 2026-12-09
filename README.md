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

# PY//NOVA

**AI-driven Python optimization through supervised fine-tuning, reinforcement learning, and GPU-verified code generation.**

*Ignite the Machine — Generate. Verify. Measure. Improve.*

## Project overview

**PY//NOVA** is an independent AI research project investigating whether specialized language models can automatically generate efficient, functionally correct implementations of computational workloads.

The long-term objective is to transform natural-language instructions or unoptimized Python code into faster implementations using **GPU acceleration (CUDA/Triton)** or parallel CPU execution.

The current research focuses on translating PyTorch reference implementations into optimized Triton GPU kernels by combining:

- Supervised fine-tuning (SFT) with QLoRA.
- Reinforcement learning (RLOO and Dr.GRPO).
- Automated GPU correctness evaluation and execution-based rewards.
- Dataset curation, provenance tracking, and reproducible benchmarking.

All local model training and GPU evaluation were conducted on a consumer **NVIDIA RTX 5080 (16 GB VRAM)**.

## Training dataset

The training dataset was constructed from two publicly available research datasets:

1. **[HKUST DrKernel Coldstart](https://huggingface.co/datasets/hkust-nlp/drkernel-coldstart-8k)** — PyTorch reference implementations, generated Triton kernels, execution feedback, and multi-step code-repair trajectories.
2. **[Makora Triton GPU Latency](https://huggingface.co/datasets/makora-ai/triton-gpu-latency)** — Additional GPU kernel implementations and performance-related data.

The source data was transformed into supervised examples that teach the model either to generate a Triton implementation directly or to repair an unsuccessful implementation using previous code and execution feedback.

Candidate examples underwent structural validation, deduplication, provenance checks, and Docker-based GPU correctness testing.

| Dataset metric | Count |
|---|---:|
| Initial SFT candidate examples | 10,788 |
| GPU smoke-test evaluations | 6,060 |
| Accepted SFT examples | **4,902** |
| Distinct PyTorch reference tasks | **2,007** |
| Packed supervised training windows | **8,952** |

The accepted examples consisted of **3,804 code-repair examples**, **1,051 direct-generation examples**, and **47 Makora examples**.

GPU smoke-test acceptance required matching the reference implementation on the tested inputs. It does not guarantee correctness for every possible input.

## Training methodology

### 1. Supervised fine-tuning (SFT)

Starting from the pretrained **[DrKernel-8B](https://huggingface.co/hkust-nlp/drkernel-8b)** model, additional supervised fine-tuning was performed using **4-bit QLoRA**, allowing an 8-billion-parameter model to be adapted on consumer GPU hardware.

The training procedure used:

- 4-bit NF4 quantization and low-rank adapters (LoRA).
- Assistant-only causal language-model loss.
- Packed training windows with a maximum context length of 1,536 tokens.
- 4,476 optimizer updates.

The objective was to improve the model's ability to generate structurally valid, functionally correct Triton implementations and repair previous mistakes.

### 2. Reinforcement learning (RL)

Following SFT, several reinforcement learning approaches were investigated to determine whether execution feedback could improve code-generation reliability.

**Methods investigated:**

| Method | Approach |
|---|---|
| RLOO | Grouped policy-gradient optimization with leave-one-out reward baselines |
| Blended-reward RLOO | Combining GPU correctness with auxiliary code-quality feedback |
| Dr.GRPO | Group-relative policy optimization with execution-based feedback |

For the subsequent online RLOO experiment, a larger catalog of 74,696 reference tasks was filtered to a conservative, provenance-matched cohort of **2,000 distinct tasks**.

The training pipeline generated four candidate solutions per task, evaluated them against their PyTorch references in isolated Docker GPU workers, and used correctness outcomes to calculate relative advantages for policy updates.

The final online RL reward was deliberately simplified to **binary GPU correctness**. Execution speed was not part of this reward.

This experiment investigated whether verified execution feedback could improve the probability of producing correct GPU code, rather than merely code that appeared plausible.

### 3. Evaluation and benchmarking

Generated implementations were subjected to static code checks and GPU execution inside resource-limited Docker containers.

The evaluator compared generated implementations against trusted PyTorch references, checking numerical outputs, tensor shapes, data types, and execution outcomes.

Training-task results were separated from development-benchmark results to reduce direct training-set leakage.

## Research results

### Five-model GPU correctness benchmark

Five model variants were compared on the same frozen set of **50 development tasks**, with one submitted candidate per task.

![PY//NOVA five-arm GPU correctness benchmark](research/2026-12-07-pynova-closeout/figures/five_arm_correctness.svg)

| Model | GPU-correct solutions | Success rate |
|---|---:|---:|
| **GPT-6** (external reference) | **44 / 49** | **89.8%** |
| **Additional SFT / QLoRA** | **5 / 49** | **10.2%** |
| RL pilot (RLOO) | 4 / 49 | 8.2% |
| Recovered online RL (RLOO) | 4 / 49 | 8.2% |
| Unmodified DrKernel-8B | 0 / 50 | 0.0% |

*The four non-base model arms shared one unscored task due to an infrastructure issue. The unmodified base was evaluated on all 50 tasks. The local model arms used a 4,096-token generation limit.*

### Key findings

**Supervised fine-tuning improved the observed end-to-end success rate relative to the unmodified model.** However, the base model failed source extraction on 43 of 50 tasks, so this comparison does not isolate improvements in numerical reasoning or kernel-generation competence.

**Reinforcement learning did not demonstrate a consistent improvement over SFT.** Earlier in-sample RL experiments showed small numerical gains, but the differences were not statistically conclusive. On the separate development benchmark, both RL checkpoints performed slightly worse than SFT.

**GPT-6 substantially outperformed the locally trained models**, achieving 89.8% end-to-end correctness. This provides a useful external reference for the remaining gap, although its interactive generation procedure differed from automated local inference.

These findings suggest that improving dataset quality, generation reliability, and the effectiveness of execution-based training remains more important than simply increasing RL training iterations.

### Experimental limitations

This was an exploratory single-workstation study, not a publication-grade benchmark.

The final comparison measured **functional correctness, not execution speed**. The development set was disjoint from local SFT/RL training by exact task structure, but independence from the foundation model's original training data has not been established. Sample sizes were limited, and the GPT-6 inference procedure was not fully matched to local inference.

Consequently, the results should not be interpreted as proof of general model superiority or validated performance on arbitrary unseen programs.

The complete methodology, checkpoint identities, evaluation details, statistical comparisons, and limitations are documented in the **[research closeout report](research/2026-12-07-pynova-closeout/REPORT.md)**.

## Technical experience and research scope

PY//NOVA encompasses the complete experimental machine-learning workflow, including:

- **Machine learning:** PyTorch, Transformers, QLoRA, PEFT, SFT, policy-gradient reinforcement learning.
- **GPU programming:** CUDA, Triton, GPU kernel execution, numerical correctness validation.
- **Data engineering:** Dataset extraction, transformation, deduplication, provenance auditing, and data-quality filtering.
- **Infrastructure:** Python, Linux/WSL2, Docker, NVIDIA GPU environments.
- **Research methodology:** Controlled experiments, checkpoint comparison, reproducible evaluation, statistical analysis, and failure investigation.

## Future directions

The next research phase focuses on improving correctness and generalization, expanding independent evaluation datasets, and investigating more effective reward functions and training strategies.

The longer-term goal remains an AI system capable of automatically converting ordinary Python workloads into correct, efficient parallel CPU or GPU implementations, with performance improvements demonstrated through reproducible benchmarks.

---

**PY//NOVA — Generate. Verify. Measure. Improve.**

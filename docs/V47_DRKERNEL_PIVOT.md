# PY//NOVA v47: Dr. Kernel default, correctness first

> **Project rename (2026-11-12):** The GitHub repository is now [MarleyCodes/PyNova](https://github.com/MarleyCodes/PyNova). The Python engine remains \`autokernel\` for historical compatibility; \`python -m pynova\` is an equivalent branded entry point on the active development branch. Original experiment paths, checkpoint pins and recorded results have not been renamed. See [migration instructions](PYNOVA_MIGRATION.md).

## Status (2026-11-12)

Implemented on `feat/v46-grouped-20-rl-pilot`, based on `52df1d3`.
Inspected remote main at `15acee6`; this work does not merge the older experimental branch into main.
Existing uncommitted `training/v46_grouped_rl.py` and `training/v41-inventory/` are untouched.

The default `python -m autokernel` reports the new profile; `generate` generates native
ModelNew code. Top-level generate/repair scripts use the same profile.
Historical search/iterate CLIs now require `--legacy`. Historical programmatic
training APIs and `training/base_checkpoint.json` retain their Qwen pins.
The v46 static RL pilot remains **experimental**: its rewards establish neither
numerical correctness nor performance. No training is started by v47.

Implemented: pinned generation with runtime NF4 quantization; constructor/state-aware
adapter; explicit source/contract/harness/image-bound approvals; separate candidate
and reference containers; host numerical verification; optional repeated CUDA-event
timing against eager PyTorch/library and torch.compile; audited solution/repair export;
exact, AST-normalized, group-connected contamination quarantine; CPU CI.

**Not yet validated:** HF weights have not been downloaded by this task; no model inference,
candidate GPU execution, Docker smoke, VRAM fit or RTX 5080 timing has been performed.
Only two native trusted contracts are enabled. This is a first native evaluation milestone,
not arbitrary support for 8,920 recovered architectures. No training-ready local dataset
exists until independently evaluated runs and a reviewed full provenance inventory exist.

## Model pin, license and prompting

- Model: `hkust-nlp/drkernel-8b`.
- Immutable revision: `990fe42cd4970686b50d9e84f25043270618ed7f`, verified with the
  [HF API](https://huggingface.co/api/models/hkust-nlp/drkernel-8b) on 2026-11-12.
- Architecture: Qwen3ForCausalLM, base Qwen/Qwen3-8B-Base; BF16 published weights.
- [Pinned card](https://huggingface.co/hkust-nlp/drkernel-8b/blob/990fe42cd4970686b50d9e84f25043270618ed7f/README.md)
  describes SFT then execution-feedback RL.
- **Derivative license unspecified:** the inspected card has no license field and
  that revision lists no LICENSE. The [base card](https://huggingface.co/Qwen/Qwen3-8B-Base)
  declares Apache-2.0; that does not establish derivative or training-data licensing.
- Chat template comes from the pinned tokenizer. Task text supplies Model,
  get_inputs and get_init_inputs and asks for ModelNew. Our compact zero-shot prompt
  preserves this native interface; it is **not** a reproduction of the card's recommended
  fixed one-shot prompt or a claim of matching its reported benchmark quality.
  Repair turns append previous source and evaluation feedback. Full messages are saved.
- No `trust_remote_code`, pickle model weights, executing generated source on the host,
  silently converted `candidate(...)` interface, or changes to old checkpoint pins.

## Pull, download, runtime quantization and generation smoke (WSL bash)

These are operator commands, not a report of completed GPU tests. The 16 GB GPU motivates
NF4 and a bounded token count; actual fit is not guaranteed. Close other GPU workloads first.
The complete BF16 snapshot is downloaded to disk before quantizing in memory.

```bash
cd ~/projects/autokernel-v40
git pull --ff-only origin feat/v46-grouped-20-rl-pilot
python3 -m venv .venv-drkernel
source .venv-drkernel/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'transformers>=4.51,<5' accelerate bitsandbytes huggingface_hub
python -m pip freeze > drkernel-environment.txt
python -m autokernel profile
python -m autokernel download
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); print(torch.ones(1, device="cuda")+1)'
python -m autokernel generate --task polynomial --output drkernel-runs/poly-001 --max-new-tokens 1024
```

PyTorch 2.7 introduced [Blackwell/CUDA 12.8 support](https://pytorch.org/blog/pytorch-2-7/).
The above dependency combination is an installation starting point, not a tested lockfile.
[Transformers NF4 documentation](https://huggingface.co/docs/transformers/quantization/bitsandbytes)
describes the runtime quantization used here. Generate requires an already cached exact
snapshot and never silently downloads weights. Quantization is in memory, not a persisted GGUF.
1024 tokens is a smoke budget and can truncate a valid solution; retain its response and retry
in a fresh directory with up to 4096 tokens. An OOM is a hardware/runtime failure, not model quality.

## Review and isolated correctness/benchmark smoke

Docker with NVIDIA GPU access must already work under WSL. Use a PyTorch/Triton image
with compiler support for torch.compile. The following image is a proposed baseline
and has not been pulled or tested by this task. Approval pins its resolved local image ID,
not the mutable tag. The native CLI accepts `--image-id` so historical runner images stay unchanged.

```bash
docker pull pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel
IMAGE_ID=$(docker image inspect --format '{{.Id}}' pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel)
python -m autokernel.native_runner inspect drkernel-runs/poly-001 --task polynomial --image-id "$IMAGE_ID"
less drkernel-runs/poly-001/candidate.py
SHA=$(sha256sum drkernel-runs/poly-001/candidate.py | cut -d' ' -f1)
# Run this ONLY after personally reviewing all source and the trusted harness:
python -m autokernel.native_runner approve drkernel-runs/poly-001 --task polynomial --image-id "$IMAGE_ID" --sha256 "$SHA" --reviewed-exact-source
# This explicitly authorizes bounded GPU container launches:
python -m autokernel.native_runner evaluate drkernel-runs/poly-001 --acknowledge-gpu-container-risk --benchmark --timeout 300
python -m autokernel.native_runner audit drkernel-runs/poly-001
```

Remove `--benchmark` for correctness alone. Each run permits one evaluation; retain failures.
Create `RUN/revoked` to revoke it. Changed source, contracts or evaluator require a fresh
run/review. Approvals do not authorize unrelated sources or future checkpoints.

Two worker processes have separate containers; the reference never mounts/imports candidate code.
The host compares their bounded numerical payloads. Docker is restricted to read-only mounts,
no network, dropped capabilities, nonroot UID, memory/PID/CPU/time/output limits and private tmpfs.
GPU Docker is not a security VM. A reviewed candidate can still spoof its own output/timing or
attack shared GPU resources; this is stronger local evidence, not hostile-code attestation.
Host files are local evidence, not signed remote attestations.

Contracts cover polynomial and stateful affine; FP32/FP16; contiguous and stride-2 inputs;
empty/odd sizes; zero, negative, alternating and large values; fixed seeds; explicit tolerances.
Native constructor args/kwargs and state_dict names must match. Parameter vs buffer registration,
shape and dtype are checked. The stateful test uses nondefault state. Input/state mutations fail.
Arbitrary nested outputs, alias contracts, training-mode behavior, gradients, BF16, NaN/Inf inputs,
large throughput workloads and general upstream architecture review remain future extensions.

Correctness must pass before timing. Three rounds alternate container launch order with 5 warmups
and 20 CUDA-event samples per implementation per round. All raw samples and environment metadata
are retained. The benchmark is a 257-element FP32 fixture, **not** representative throughput.
Compile/setup are excluded; startup/cold-cache costs are not compared. Baseline compile failures
abstain from reporting successful performance. Statuses distinguish correctness mismatch,
candidate execution failure, reference failure and infrastructure failure (including timeouts).
No structural score is used as correctness or speed evidence.

## Repair and optimization trajectories

```bash
python -m autokernel generate --task polynomial \
  --parent drkernel-runs/poly-001/candidate.py \
  --feedback drkernel-runs/poly-001/native_result.json \
  --output drkernel-runs/poly-002 --max-new-tokens 2048
```

Review and evaluate poly-002 separately. Generation saves model pin, source hash, messages and
parent/feedback hashes. Export re-audits the parent's independent logs, task, source and feedback.
Numeric/execution-failing parents may form repair pairs; infrastructure failures cannot.
The final target must pass every local contract case. Correctness alone does not imply speedup.

## Dataset pivot and evidence

The hash-verified local recovered manifest identifies **the same coldstart repository**,
`hkust-nlp/drkernel-coldstart-8k@cba0ef06a5b1e3c307b7acfa8b6acb7a46578105`.
It contains 8,920 references: train 8,076, validation 405, test 439. Thus these are not an
independent second corpus. See V47_RECOVERED_PROVENANCE_AUDIT.json: the current exact/AST/group
audit found one duplicate component, no cross-split reference components and no parse failures.
This does not establish absence of trajectory-target or semantic overlap. All 8,920 upstream
references remain quarantined for primary training. Raw KernelBook is preserved for research.

Initial SFT data: **only local independently verified successful solution/repair pairs from
user train task groups**. No immediate training on KernelBook, upstream targets or heldout
references. A task and all its variants/trajectory steps belong to one split.

The exporter requires a normalized JSONL provenance inventory. Each row has:
`id`, `source`, authoritative `split` (train/validation/test), `task_group_id`,
and code-text fields such as `reference`, `solution`, `parent`, `target`,
`completion`, `python_reference_text` or `original_python_code`.
Retain upstream repo/revision and original IDs alongside these fields.
Inventory all trajectory steps individually, including targets, not just first references.
Source names are `local`, `drkernel_recovered`, `drkernel_coldstart`, and optionally
`kernelbook`. Prefix IDs to keep source identities distinct.
Local rows use `native:polynomial` / `native:stateful_affine` task groups and the exact reference
text from the native prompt. Inventory completeness and licensing require provenance review;
merely supplying a few representative rows cannot establish corpus-level cleanliness.

```bash
python -m training.native_dataset audit --inventory provenance.jsonl --output overlap-report.json
python -m training.native_dataset export --inventory provenance.jsonl \
  --runs drkernel-runs/poly-001 drkernel-runs/poly-002 --output training/native-exports/initial
```

Both tools read code as inert text/AST only. Components connect exact code, normalized AST
(including identifier renaming), and task-group IDs across reference/target/parent fields.
Cross-split components, every upstream component and missing/unparseable code are quarantined.
The exporter refuses missing upstream/heldout inventory categories and checks current candidate
and parent source against heldout/quarantined targets. It re-audits local raw evidence, not
caller-supplied correctness booleans, then writes train.jsonl, manifest and quarantine reasons.
Malformed evidence yields zero eligible examples rather than a training reward.

Remaining dataset work: normalize the complete upstream five-turn trajectory inventory, verify
all original IDs/revisions and full target overlap, independently review additional trusted task
contracts, collect approved GPU runs, then review an eligible dataset before any new training.
AST normalization detects syntactic variants, not all semantic duplicates. Prior model pretraining
and specialist RL exposure also mean these local fixtures are not evidence of unseen-task generalization.


"""Exploratory QLoRA SFT on staged KernelBook PyTorch->Triton examples.

Targets are unverified TorchInductor-generated code, NOT independently checked
correctness/performance. This trainer treats them as inert strings and never
imports, compiles, or executes candidate/reference programs.

Reuses the repository's pinned local Qwen2.5-Coder-7B-Instruct checkpoint and
4-bit NF4 + rank-8 LoRA loader. Validation is for loss monitoring only.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from training.rl_pilot import load_model, resolve_checkpoint

ROOT = Path("training/sft-data")
PIN = Path("training/base_checkpoint.json")
GRAD_ACCUMULATION = 8


def file_sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def to_training_example(tok, row: dict, max_length: int) -> dict | None:
    """Mask user/prompt tokens, supervise only assistant completion and EOS."""
    prompt, completion = row.get("prompt"), row.get("completion")
    if not isinstance(prompt, str) or not isinstance(completion, str):
        raise ValueError("Missing prompt/completion strings")
    if not prompt.strip() or not completion.strip():
        raise ValueError("Empty prompt/completion")
    user = [{"role": "user", "content": prompt}]
    conversation = user + [{"role": "assistant", "content": completion}]
    prefix = tok.apply_chat_template(user, tokenize=True, add_generation_prompt=True)
    tokens = tok.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=False
    )
    if tokens[:len(prefix)] != prefix:
        raise ValueError("Chat template prefix does not match completed conversation")
    if len(tokens) > max_length or len(tokens) <= len(prefix):
        return None
    labels = [-100] * len(prefix) + tokens[len(prefix):]
    assert len(labels) == len(tokens)
    if not any(label != -100 for label in labels):
        return None
    return {"input_ids": tokens, "attention_mask": [1] * len(tokens),
            "labels": labels}


class CodeDataset(Dataset):
    def __init__(self, path: Path, tokenizer, max_length: int):
        if not path.is_file():
            raise FileNotFoundError(f"Dataset missing: {path}")
        samples, dropped = [], 0
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                try:
                    record = to_training_example(tokenizer, row, max_length)
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
                if record is None:
                    dropped += 1
                else:
                    samples.append(record)
        if not samples:
            raise ValueError(f"No usable examples in {path}")
        self.samples = samples
        print(f"{path}: {len(samples)} retained, {dropped} longer than "
              f"{max_length} tokens/empty", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate(samples):
    # Variable-length examples with microbatch=1: no padding required.
    if len(samples) != 1:
        raise ValueError("This script requires microbatch=1")
    return {k: torch.tensor([v], dtype=torch.long)
            for k, v in samples[0].items()}


def log_cuda_memory(stage: str, device, **details):
    # A CUDA error can also make telemetry fail. Preserve the original traceback.
    try:
        mib = 1024 ** 2
        details.update(
            allocated_mib=round(torch.cuda.memory_allocated(device) / mib, 1),
            reserved_mib=round(torch.cuda.memory_reserved(device) / mib, 1),
            peak_allocated_mib=round(torch.cuda.max_memory_allocated(device) / mib, 1),
            peak_reserved_mib=round(torch.cuda.max_memory_reserved(device) / mib, 1),
        )
        free, total = torch.cuda.mem_get_info(device)
        details.update(device_free_mib=round(free / mib, 1),
                       device_total_mib=round(total / mib, 1))
    except Exception as error:
        details["memory_query_error"] = str(error)
    print(json.dumps({"stage": stage, **details}), file=sys.stderr, flush=True)


class SFTTrainer(Trainer):
    last_train_tokens = None

    def training_step(self, model, inputs, *args, **kwargs):
        self.last_train_tokens = inputs["input_ids"].shape[-1]
        return super().training_step(model, inputs, *args, **kwargs)


class CudaMemoryCallback(TrainerCallback):
    def __init__(self, every_steps: int):
        self.every_steps = every_steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.every_steps == 0:
            log_cuda_memory("optimizer_step", args.device, step=state.global_step)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path,
                        default=ROOT / "sft-experiment-train.jsonl")
    parser.add_argument("--validation", type=Path,
                        default=ROOT / "sft-experiment-val.jsonl")
    parser.add_argument("--context", type=int, default=3072)
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="-1: full epoch, positive integer: bounded smoke/pilot")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--eval-samples", type=int, default=32,
                        help="Stable first N held-out samples for periodic loss checks")
    parser.add_argument("--cuda-memory-steps", type=int, default=0,
                        help="Log CUDA memory every N optimizer steps (0 disables periodic logs)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args(argv)

    if not 512 <= args.context <= 4096:
        parser.error("Context must be 512..4096 tokens for this GPU experiment")
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be -1 or positive")
    if args.cuda_memory_steps < 0:
        parser.error("--cuda-memory-steps must be nonnegative")
    if not math.isfinite(args.epochs) or args.epochs <= 0 or not 1 <= args.eval_samples <= 290:
        parser.error("Invalid --epochs or --eval-samples")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for local QLoRA SFT")
    device = torch.device("cuda:0")  # Same device as the pinned model loader.
    print(json.dumps({
        "stage": "sft_config",
        "device": torch.cuda.get_device_name(device),
        "capability": torch.cuda.get_device_capability(device),
        "torch_cuda": torch.version.cuda,
        "versions": {package: version(package) for package in
                     ("torch", "transformers", "accelerate", "peft", "bitsandbytes")},
        "cuda_launch_blocking": os.environ.get("CUDA_LAUNCH_BLOCKING", "0"),
        "context": args.context,
        "max_steps": args.max_steps,
        "gradient_accumulation_steps": GRAD_ACCUMULATION,
        "trainer_seed": args.seed,
        "adapter_init_seed": 42,  # load_model seeds adapter initialization.
    }), flush=True)

    checkpoint = resolve_checkpoint(PIN)
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False
    )
    train = CodeDataset(args.train, tokenizer, args.context)
    valid = CodeDataset(args.validation, tokenizer, args.context)
    if args.eval_samples < len(valid):
        valid.samples = valid.samples[:args.eval_samples]
    print(f"Validation loss monitored on {len(valid)} fixed held-out examples.",
          flush=True)

    # Reproducibility receipt. Do not overwrite an existing run.
    output = args.output
    receipt = {
        "status": "exploratory_unverified_sft",
        "base_model": checkpoint["model"],
        "base_revision": checkpoint["revision"],
        "train_path": str(args.train),
        "validation_path": str(args.validation),
        "train_sha256": file_sha256(args.train),
        "validation_sha256": file_sha256(args.validation),
        "training_samples": len(train),
        "validation_monitoring_samples": len(valid),
        "max_seq_length": args.context,
        "max_steps": args.max_steps,
        "epochs": args.epochs,
        "seed": args.seed,
        "reward_or_gpu_correctness_measured": False,
    }
    receipt_path = output / "sft_manifest.json"
    if args.resume:
        if not receipt_path.is_file():
            raise ValueError("No manifest for requested resume")
        previous = json.loads(receipt_path.read_text(encoding="utf-8"))
        if previous != receipt:
            raise ValueError("Dataset/configuration changed since last checkpoint")
        checkpoint_dir = get_last_checkpoint(str(output))
        if checkpoint_dir is None:
            raise ValueError("No Trainer checkpoint available to resume")
    else:
        if output.exists():
            raise ValueError(f"Output already exists: {output}; choose a new path")
        output.mkdir(parents=True)
        with receipt_path.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, indent=2)
            stream.write("\n")
        checkpoint_dir = None

    # Fresh rank-8, q_proj/v_proj QLoRA adapter, separate from v46 RL weights.
    log_cuda_memory("before_model_load", device)
    try:
        _, model, pinned = load_model(checkpoint_path=PIN)
    except RuntimeError:
        log_cuda_memory("model_load_failed", device)
        raise
    log_cuda_memory("after_model_load", device)
    if pinned != checkpoint:
        raise ValueError("Pinned base model changed before training")
    model.train()  # REQUIRED: preserves gradient checkpointing during backward
    model.config.use_cache = False

    # Periodic validation for full runs; smoke runs focus on testing backprop.
    do_eval = args.max_steps == -1 or args.max_steps > 10
    kw = {}
    if "eval_strategy" in inspect.signature(TrainingArguments).parameters:
        kw["eval_strategy"] = "steps" if do_eval else "no"
    else:
        kw["evaluation_strategy"] = "steps" if do_eval else "no"

    config = TrainingArguments(
        output_dir=str(output),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=5e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        optim="adamw_torch",
        bf16=True,
        max_grad_norm=1.0,
        logging_steps=10,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=50,
        eval_steps=50,
        save_total_limit=2,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=args.seed,
        data_seed=args.seed,
        **kw,
    )
    callbacks = [CudaMemoryCallback(args.cuda_memory_steps)] if args.cuda_memory_steps else []
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=train,
        eval_dataset=valid if do_eval else None,
        data_collator=collate,
        callbacks=callbacks,
    )
    try:
        result = trainer.train(resume_from_checkpoint=checkpoint_dir)
    except RuntimeError:
        log_cuda_memory(
            "training_failed", device, completed_steps=trainer.state.global_step,
            last_train_tokens=trainer.last_train_tokens,
        )
        raise
    log_cuda_memory("training_complete", device, step=trainer.state.global_step)
    trainer.save_model(str(output / "final_adapter"))
    trainer.save_state()
    print(json.dumps({
        "status": "sft_completed",
        "optimizer_steps": trainer.state.global_step,
        "train_loss": result.training_loss,
        "final_adapter": str(output / "final_adapter"),
        "verified_correctness": False,
        "measured_speedup": False,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()

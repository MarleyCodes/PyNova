"""Bounded DrKernel-8B QLoRA SFT: audit, single-step smoke, one pilot.

Uses the exact pinned model and the Dataset-owned verified target manifest.
No original or generated kernel code is imported or executed. SFT loss
is never interpreted as evidence of executable GPU-kernel correctness.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import time

from training.drkernel_poc_contract import load, sha, tokenize_target
from training.v47_generation_ab import MODEL, REVISION

CONFIG = {
    "quantization": "nf4_double_quant",
    "compute_dtype": "bfloat16",
    "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
    "lora_modules": "all-linear", "weight_decay": 0.01,
    "gradient_checkpointing": "non_reentrant",
    "training_type": "supervised_assistant_only",
    "seed": 20261117,
}


def save(path: Path, obj) -> None:
    with Path(path).open("x", encoding="utf-8") as file:
        file.write(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def snapshot_path():
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig
    root = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    config = AutoConfig.from_pretrained(root, local_files_only=True,
                                       trust_remote_code=False)
    if config.model_type != "qwen3":
        raise ValueError(f"Expected pinned Qwen3 architecture, got {config.model_type}")
    if root.name != REVISION:
        raise ValueError("Local snapshot does not resolve to pinned HF revision")
    return root, config


def tokenizer_for(root):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True,
                                        trust_remote_code=False)
    if not tok.chat_template:
        raise ValueError("Pinned DrKernel tokenizer lacks chat template")
    return tok


def load_model(root):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, trust_remote_code=False,
        quantization_config=quant, device_map={"": 0},
        dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    if model.config.model_type != "qwen3":
        raise ValueError("Loaded base is not Qwen3")
    model.config.use_cache = False
    return model


def load_trainable(root):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model = load_model(root)
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = get_peft_model(model, LoraConfig(
        r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        target_modules=CONFIG["lora_modules"],
        task_type="CAUSAL_LM", bias="none",
    ))
    return model


def test_saved_adapter(root, adapter_path, expected):
    """Fresh base + PEFT reload; verify *all* stored adapter tensors."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    serialized = load_file(str(adapter_path / "adapter_model.safetensors"))
    if set(expected) != set(serialized):
        raise ValueError("Saved adapter key set differs from trained adapter")
    if not all(torch.equal(expected[k], serialized[k])
               for k in expected):
        raise ValueError("Saved adapter tensor mismatch")

    base = load_model(root)
    reloaded = PeftModel.from_pretrained(
        base, str(adapter_path), is_trainable=False,
        local_files_only=True,
    )
    restored = get_peft_model_state_dict(reloaded)
    if set(restored) != set(expected) or not all(
            torch.equal(restored[k].detach().cpu(), expected[k])
            for k in expected):
        raise ValueError("Adapter save/reload failed exact tensor check")
    del reloaded, base
    gc.collect()
    torch.cuda.empty_cache()
    return len(expected)


def prepare_examples(tokenizer, items, max_tokens):
    encoded = []
    failures = []
    for row in items:
        try:
            encoded.append(tokenize_target(tokenizer, row, max_tokens))
        except ValueError as exc:
            failures.append(str(exc))
    if failures:
        raise ValueError(
            f"Refusing to silently truncate/skip {len(failures)} train targets. "
            "First errors: " + " | ".join(failures[:8]))
    return encoded


def training_run(args):
    import torch
    from peft import get_peft_model_state_dict

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise ValueError("Pilot requires the local RTX5080 CUDA capability 12.0")
    if "RTX 5080" not in torch.cuda.get_device_name(0):
        raise ValueError("Wrong GPU")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("Output must be a new immutable run directory")

    audit, rows = load(args.dataset, require_budget=not args.feasibility)
    if args.feasibility and audit["schema_version"] != "pynova_modelnew_correctness_sft_delivery_v1":
        raise ValueError("--feasibility is only for Dataset PR53's fixed 1/1/2 cohort")
    root, config = snapshot_path()
    tok = tokenizer_for(root)
    encoded = prepare_examples(tok, rows["train"], args.max_tokens)

    # This pilot uses one predeclared configuration; dev/final never enter training.
    torch.manual_seed(CONFIG["seed"])
    random.Random(CONFIG["seed"]).shuffle(encoded)
    if args.phase == "smoke":
        encoded = encoded[:1]
        steps, accumulation = 1, 1
    else:
        steps = min(args.steps, math.ceil(len(encoded) / args.accum))
        accumulation = args.accum
    args.output.mkdir()
    report = {
        "status": "initialized",
        "phase": args.phase,
        "model": MODEL, "revision": REVISION,
        "model_architecture": config.model_type,
        "dataset_manifest_sha256": audit["manifest_sha256"],
        "dataset_splits_sha256": audit["split_sha256"],
        "feasibility_only": bool(args.feasibility),
        "not_evidence_of_generalizable_improvement": bool(args.feasibility),
        "data_verified_train_receipt_count": audit["verified_train_receipts_recorded"],
        "configured_optimizer_steps": steps,
        "accumulation": accumulation,
        "learning_rate": args.lr,
        "max_tokens": args.max_tokens,
        "no_target_truncation": True,
        "assistant_only_labels_verified": True,
        "all_train_target_tokenizations_complete": True,
        "frozen_base_comparison_required": True,
        "dev_used_for_training": False,
        "final_used_for_training_or_checkpoint_selection": False,
        "generated_candidate_code_executed": False,
        "dataset_correctness_independently_reverified_by_training": False,
        "training_config": CONFIG,
        "max_minutes": args.minutes,
        "attempts": [{"name": "drkernel_poc_fixed_qlora_v1",
                      "lr": args.lr, "steps": steps, "accum": accumulation,
                      "max_tokens": args.max_tokens}],
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    save(args.output / "initial_manifest.json", report)
    model = load_trainable(root)
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not params:
        raise ValueError("PEFT left no trainable parameters")
    chosen = next(((n, p) for n, p in params if "lora_B" in n), None)
    if chosen is None:
        raise ValueError("Cannot locate trainable LoRA B projection")
    initial = chosen[1].detach().cpu().clone()
    optimizer = torch.optim.AdamW([p for _, p in params], lr=args.lr, weight_decay=0.01)
    model.train()
    start = time.monotonic()
    losses = []
    completed, seen = 0, set()
    for step in range(steps):
        if step > 0 and time.monotonic() - start > args.minutes * 60:
            break
        optimizer.zero_grad(set_to_none=True)
        count = min(accumulation, max(0, len(encoded) - step * accumulation))
        if count == 0:
            break
        for j in range(count):
            position = step * accumulation + j
            item = encoded[position]
            ids = torch.tensor([item["input_ids"]], device="cuda", dtype=torch.long)
            labels = torch.tensor([item["labels"]], device="cuda", dtype=torch.long)
            # Explicit full-length 1-row supervised sequence, no padding/truncation.
            value = model(input_ids=ids, labels=labels).loss
            if not torch.isfinite(value):
                raise ValueError("Nonfinite supervised loss")
            (value / count).backward()
            losses.append(float(value.detach()))
            seen.add(item["task_id"])
        torch.nn.utils.clip_grad_norm_(
            [p for _, p in params], 1.0, error_if_nonfinite=True)
        optimizer.step()
        completed += 1
        if completed in (1, steps) or completed % 10 == 0:
            print(json.dumps({"step": completed, "planned": steps,
                              "last_loss": losses[-1],
                              "train_examples_seen": len(seen)}), flush=True)

    if not completed or torch.equal(initial, chosen[1].detach().cpu()):
        raise ValueError("LoRA adapter B did not update")
    model.eval()
    adapter_path = args.output / "adapter"
    model.save_pretrained(adapter_path, safe_serialization=True)
    tok.save_pretrained(adapter_path)
    adapter_digest = sha((adapter_path / "adapter_model.safetensors").read_bytes())
    # Free the entire trainable 8B model and optimizer before creating a
    # fresh 4-bit base for save/reload; 16 GB cannot hold both copies.
    state = {k: v.detach().cpu().clone()
             for k, v in get_peft_model_state_dict(model).items()}
    del model, optimizer, params, chosen, initial, value, ids, labels
    gc.collect()
    torch.cuda.empty_cache()
    adapter_tensor_count = test_saved_adapter(root, adapter_path, state)
    report.update({
        "status": ("smoke_passed" if args.phase == "smoke" else
                   "trained_full_cohort" if len(seen) == len(rows["train"])
                   else "trained_partial_cohort"),
        "optimizer_steps_completed": completed,
        "train_examples_seen": len(seen),
        "train_examples_available": len(rows["train"]),
        "loss_initial": losses[0],
        "loss_final": losses[-1],
        "adapter_sha256": adapter_digest,
        "adapter_save_reload_exact": True,
        "adapter_tensors_reloaded": adapter_tensor_count,
        "lora_B_changed_from_initial": True,
        "peak_gpu_allocated_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 2),
        "elapsed_minutes": round((time.monotonic()-start)/60, 2),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "capability_improvement_proven": False,
        "awaiting_paired_executable_correctness": True,
    })
    save(args.output / "report.json", report)
    print(json.dumps({"status": report["status"],
                      "adapter": str(adapter_path),
                      "adapter_sha256": adapter_digest,
                      "steps": completed,
                      "examples_seen": len(seen),
                      "adapter_save_reload_exact": True,
                      "capability_improvement_proven": False}, indent=2), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("audit", "smoke", "train"))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--minutes", type=int, default=180)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--feasibility", action="store_true",
                   help="Allow only Dataset PR53 fixed 1/1/2 diagnostic, never the full POC claim")
    a = p.parse_args(argv)
    if a.phase == "audit":
        info, _ = load(a.dataset, require_budget=False)
        print(json.dumps(info, indent=2))
        return
    if (a.output is None or not 512 <= a.max_tokens <= 8192
            or not 5 <= a.minutes <= 360
            or not 1 <= a.steps <= 100
            or not 1 <= a.accum <= 8
            or not 1e-6 <= a.lr <= 3e-4):
        p.error("Missing output or out-of-bounds single-configuration pilot settings")
    training_run(a)


if __name__ == "__main__":
    main()

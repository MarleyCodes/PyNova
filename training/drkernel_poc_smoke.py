"""Synthetic plumbing-only real DrKernel-8B QLoRA smoke on RTX 5080.

A single hand-authored short *text* sample verifies the tokenizer, strict
assistant label masking, adapter parameter update and fresh save/reload.
This sample is NOT Dataset training data or an SFT correctness label, and
none of its Python is ever imported or executed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path

from training.drkernel_poc_contract import build_prompt, tokenize_target, check_target, sha
from training.drkernel_poc_train import (
    CONFIG, load_trainable, save, snapshot_path, test_saved_adapter,
    tokenizer_for,
)
from training.v47_generation_ab import MODEL, REVISION

SOURCE = """import torch
import torch.nn as nn
class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return torch.abs(x) + 1.0
def get_inputs():
    return [torch.randn(7)]
def get_init_inputs():
    return []
"""
TARGET = """import torch
import torch.nn as nn
import triton
import triton.language as tl
@triton.jit
def plus_abs_kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(X + offsets, mask=offsets < N, other=0.0)
    tl.store(Y + offsets, tl.abs(values) + 1.0, mask=offsets < N)
class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        plus_abs_kernel[(triton.cdiv(x.numel(), 128),)](x, out, x.numel(), 128)
        return out
"""


def sample():
    check_target(TARGET)
    return {
        "task_id": "synthetic:plumbing_only_not_a_Dataset_task",
        "prompt": build_prompt(SOURCE),
        "target_source": TARGET,
    }


def run(args):
    import torch
    from peft import get_peft_model_state_dict

    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("Smoke output must be an unused directory")
    row = sample()
    snapshot, config = snapshot_path()
    tokenizer = tokenizer_for(snapshot)
    ids = tokenize_target(tokenizer, row, args.max_tokens)
    if args.check_only:
        print(json.dumps({
            "status": "synthetic_mask_and_full_target_tokenization_passed",
            "model": MODEL, "revision": REVISION,
            "architecture": config.model_type,
            "prefix_tokens": ids["prefix_tokens"],
            "complete_target_tokens": ids["target_tokens"],
            "complete_total_tokens": ids["total_tokens"],
            "no_dataset_examples_claimed": True,
            "gpu_model_loaded": False,
        }, indent=2))
        return

    if (not torch.cuda.is_available()
            or torch.cuda.get_device_capability(0) != (12, 0)
            or "RTX 5080" not in torch.cuda.get_device_name(0)):
        raise ValueError("Expected 16GB RTX 5080 CUDA")
    args.output.mkdir()
    torch.manual_seed(CONFIG["seed"])
    model = load_trainable(snapshot)
    params = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    selected = next(((name, p) for name, p in params if "lora_B" in name), None)
    if selected is None:
        raise ValueError("LoRA B weights missing")
    before = selected[1].detach().cpu().clone()
    model.train()
    model.config.use_cache = False
    optimizer = torch.optim.AdamW([p for _, p in params], lr=1e-4)
    optimizer.zero_grad(set_to_none=True)
    x = torch.tensor([ids["input_ids"]], device="cuda", dtype=torch.long)
    labels = torch.tensor([ids["labels"]], device="cuda", dtype=torch.long)
    loss = model(input_ids=x, labels=labels).loss
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite synthetic smoke loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for _, p in params], 1.0, error_if_nonfinite=True)
    if not torch.isfinite(norm):
        raise ValueError("Nonfinite LoRA gradient norm")
    optimizer.step()
    changed = not torch.equal(before, selected[1].detach().cpu())
    if not changed:
        raise ValueError("One real optimizer step did not update adapter")
    adapter = args.output / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    tokenizer.save_pretrained(adapter)
    adapter_digest = sha((adapter / "adapter_model.safetensors").read_bytes())
    state = {k: v.detach().cpu().clone()
             for k, v in get_peft_model_state_dict(model).items()}
    loss_float = float(loss.detach().cpu())
    norm_float = float(norm.detach().cpu())
    peak = round(torch.cuda.max_memory_allocated(0) / 2**30, 2)
    del model, optimizer, params, selected, before, x, labels, loss, norm
    gc.collect()
    torch.cuda.empty_cache()
    count = test_saved_adapter(snapshot, adapter, state)
    result = {
        "status": "synthetic_plumbing_smoke_passed",
        "model": MODEL, "revision": REVISION,
        "architecture": config.model_type,
        "source_reference_sha256": sha(SOURCE.encode()),
        "synthetic_target_sha256": sha(TARGET.encode()),
        "prompt_sha256": sha(row["prompt"].encode()),
        "prefix_tokens": ids["prefix_tokens"],
        "target_tokens": ids["target_tokens"],
        "all_target_tokens_trained": True,
        "all_prompt_labels_masked": True,
        "lora_B_changed_after_step": True,
        "gradient_norm": norm_float,
        "synthetic_loss": loss_float,
        "adapter_sha256": adapter_digest,
        "adapter_save_reload_exact": True,
        "adapter_tensors_verified": count,
        "peak_gpu_gib": peak,
        "gpu": torch.cuda.get_device_name(0),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_dataset_examples_used": 0,
        "gpu_candidate_correctness_evaluated": False,
        "portfolio_capability_improvement_evidence": False,
        "source_or_generated_kernel_executed": False,
    }
    save(args.output / "report.json", result)
    print(json.dumps(result, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args(argv)
    if not 512 <= a.max_tokens <= 8192:
        p.error("--max-tokens outside supported context limits")
    run(a)


if __name__ == "__main__":
    main()

"""Pin a Hugging Face checkpoint and smoke-test 4-bit QLoRA on the local GPU.

'pin' explicitly downloads model files. 'check' never downloads and NEVER
imports, compiles, or executes generated Triton candidate programs.
"""
import argparse
import json
import math
from pathlib import Path

from training.rl_pilot import load_model, nll, resolve_checkpoint


def pin(*, model_id, output, revision=None):
    """Download once and record an immutable full-SHA model snapshot."""
    if not model_id.startswith("Qwen/"):
        raise ValueError("Explicit Qwen Hugging Face model ID required")
    if output.exists() or output.is_symlink():
        raise ValueError("Checkpoint config already exists; refusing overwrite")
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(repo_id=model_id, revision=revision)
    sha = info.sha
    if not isinstance(sha, str) or len(sha) != 40:
        raise ValueError("Hub did not resolve an immutable commit SHA")
    snapshot = Path(snapshot_download(repo_id=model_id, revision=sha)).resolve()
    if snapshot.name != sha:
        raise ValueError("Downloaded snapshot directory does not match commit SHA")
    data = {"model": model_id, "revision": sha, "snapshot": str(snapshot)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    print(json.dumps(data, indent=2))
    return data


def check(*, checkpoint_path, tokens, output):
    """Run a non-trivial LoRA forward/backward/optimizer step at a realistic sequence length."""
    if type(tokens) is not int or not 128 <= tokens <= 4096:
        raise ValueError("tokens must be between 128 and 4096")
    if output.exists() or output.is_symlink():
        raise ValueError("Preflight report already exists; refusing overwrite")
    checkpoint = resolve_checkpoint(checkpoint_path)
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA smoke test")
    torch.manual_seed(20261109)
    # This command is a fresh Python process. CUDA allocator peaks start at
    # zero and include the model load automatically. Calling
    # reset_peak_memory_stats before CUDA initialization fails on some
    # PyTorch/WSL/driver combinations ("Invalid device argument").
    # Avoid the unnecessary reset and record the natural process peak.
    tokenizer, model, loaded = load_model(checkpoint_path=checkpoint_path)
    if loaded != checkpoint:
        raise ValueError("Checkpoint changed during load")
    model.config.use_cache = False
    model.train()
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("Model has no trainable LoRA parameters")
    # LoRA B matrices receive gradients immediately, unlike zero-initialized
    # LoRA A gradients in the first optimization step.
    chosen = next(((n, p) for n, p in trainable if "lora_B" in n), trainable[0])
    before = chosen[1].detach().cpu().clone()
    vocab_size = min(int(tokenizer.vocab_size), int(model.config.vocab_size))
    token_ids = torch.randint(1, vocab_size, (tokens,), dtype=torch.long).tolist()
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=1e-6,
                                  weight_decay=0.)
    optimizer.zero_grad(set_to_none=True)
    loss = nll(model, token_ids, tokens // 2)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite gradient smoke-test loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(
        [p for _, p in trainable], 1.0, error_if_nonfinite=True)
    optimizer.step()
    changed = not torch.equal(before, chosen[1].detach().cpu())
    if not changed:
        raise RuntimeError("QLoRA optimizer did not change the inspected adapter tensor")
    result = {
        "status": "passed", "checkpoint": checkpoint,
        "tokens": tokens, "gradient_norm": float(norm),
        "loss": float(loss.detach()),
        "trainable_parameters": sum(p.numel() for _, p in trainable),
        "updated_parameter_name": chosen[0],
        "parameter_changed": changed,
        "max_allocated_gib": round(torch.cuda.max_memory_allocated(0) / 2**30, 3),
        "max_reserved_gib": round(torch.cuda.max_memory_reserved(0) / 2**30, 3),
        "device_total_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 3),
        "generated_kernel_executed": False,
        "quality_improvement_demonstrated": False,
        "limitations": "Synthetic teacher-forced sequence and one update; not full rollout or throughput proof.",
    }
    if not all(math.isfinite(result[key]) for key in
               ("gradient_norm", "loss", "max_allocated_gib", "max_reserved_gib")):
        raise ValueError("Non-finite preflight result")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    pin_parser = phases.add_parser("pin", help="Network download and SHA-pin HF weights")
    pin_parser.add_argument("--model", default="Qwen/Qwen2.5-Coder-14B-Instruct")
    pin_parser.add_argument("--revision", help="Optional explicit Hugging Face revision")
    pin_parser.add_argument("--output", type=Path, required=True)
    check_parser = phases.add_parser("check", help="Offline local QLoRA GPU forward/backward")
    check_parser.add_argument("--checkpoint", type=Path, required=True)
    check_parser.add_argument("--tokens", type=int, default=1536)
    check_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.phase == "pin":
        pin(model_id=args.model, revision=args.revision, output=args.output)
    elif args.phase == "check":
        check(checkpoint_path=args.checkpoint, tokens=args.tokens,
              output=args.output)


if __name__ == "__main__":
    main()

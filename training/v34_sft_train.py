"""v0.34 first QLoRA fine-tuning on final corrected Triton implementations.

Downloaded code is parsed as inert data, never imported or executed.
Held-out next-token loss is not a verified code-quality or GPU-speed metric.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_data(directory):
    root = Path(directory)
    m = json.loads((root / "manifest.json").read_text(encoding="utf8"))
    if (m.get("version") != "autokernel_curated_sft_v1"
            or "drkernel" not in m.get("sources", [])
            or m.get("performance_reward_eligible") is not False):
        raise ValueError("Unknown dataset or unsuitable reward provenance")
    groups = {}
    for name in ("train", "validation"):
        p = root / (name + ".jsonl")
        if p.is_symlink() or not p.is_file():
            raise ValueError("Missing or symlinked split")
        if sha(p) != m["splits"][name]["sha256"]:
            raise ValueError("Dataset checksum mismatch for " + name)
        with p.open(encoding="utf8") as f:
            groups[name] = {json.loads(s)["task_group_id"] for s in f}
    if groups["train"] & groups["validation"]:
        raise ValueError("Training/validation group contamination")
    return m


def code_only(response):
    if not isinstance(response, str) or not 40 <= len(response) <= 150000:
        return None
    # One fenced code segment is allowed; no eval/exec of external code.
    extracts = [response.strip()] + [s.strip() for s in re.findall(
        r"\x60{3}(?:python|py)?\s*\n(.*?)\x60{3}", response,
        flags=re.IGNORECASE | re.DOTALL)]
    for src in extracts:
        if "@triton.jit" not in src or "def " not in src:
            continue
        try:
            ast.parse(src)
        except (SyntaxError, ValueError):
            continue
        return src
    return None


def normalize(row, min_gain=1.0):
    if row.get("source") != "drkernel":
        return None, "other_source"
    meta = row.get("metadata", {})
    gain = meta.get("reported_final_speedup") if isinstance(meta, dict) else None
    if (not isinstance(meta, dict) or
            meta.get("performance_reward_eligible") is not False):
        return None, "untrusted_metadata"
    if (type(gain) not in (int, float) or not math.isfinite(gain)
            or gain < min_gain):
        return None, "unknown_or_slower"
    messages = row.get("messages")
    if (not isinstance(messages, list) or len(messages) < 2
            or messages[0].get("role") != "user"
            or messages[-1].get("role") != "assistant"):
        return None, "bad_conversation"
    task = messages[0].get("content")
    code = code_only(messages[-1].get("content"))
    if not isinstance(task, str) or not 30 <= len(task) <= 40000 or code is None:
        return None, "bad_task_or_code"
    return {
        "id": row["id"], "group": row["task_group_id"],
        "prompt": ("Write correct, efficient Triton Python for this "
                   "PyTorch programming task. Return complete Python "
                   "code only.\n\n" + task),
        "answer": code
    }, "accepted"


def load_rows(root, split, min_gain):
    items, stats = [], Counter()
    with (Path(root) / (split + ".jsonl")).open(encoding="utf8") as handle:
        for line in handle:
            row, status = normalize(json.loads(line), min_gain)
            stats[status] += 1
            if row is not None:
                items.append(row)
    return items, dict(stats)


def tokenized(tokenizer, item, length):
    prompt = [{"role": "user", "content": item["prompt"]}]
    full = prompt + [{"role": "assistant", "content": item["answer"]}]
    prefix = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(
        full, tokenize=True, add_generation_prompt=False)
    if ids[:len(prefix)] != prefix:
        raise ValueError("Chat template changed assistant boundary")
    if len(ids) > length or len(ids) - len(prefix) < 16:
        return None
    return {"ids": ids, "labels": [-100] * len(prefix) + ids[len(prefix):],
            "target_tokens": len(ids) - len(prefix), "group": item["group"]}


def tokenize_all(tokenizer, items, length):
    seq = [tokenized(tokenizer, x, length) for x in items]
    return [x for x in seq if x is not None], sum(x is None for x in seq)


def evaluate(model, examples):
    import torch
    model.eval()
    total, count = 0.0, 0
    with torch.inference_mode():
        for row in examples:
            ids = torch.tensor([row["ids"]], device="cuda")
            labels = torch.tensor([row["labels"]], device="cuda")
            loss = model(input_ids=ids, labels=labels).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite held-out loss")
            total += float(loss) * row["target_tokens"]
            count += row["target_tokens"]
    return total / count


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                          encoding="utf8")


def train(args):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from training.rl_pilot import resolve_checkpoint
    m = verify_data(args.dataset)
    pinned = resolve_checkpoint(args.checkpoint)
    if not torch.cuda.is_available():
        raise ValueError("A CUDA GPU is required for QLoRA")
    raw_train, train_filters = load_rows(args.dataset, "train", args.min_gain)
    raw_val, val_filters = load_rows(args.dataset, "validation", args.min_gain)
    tokenizer = AutoTokenizer.from_pretrained(
        pinned["snapshot"], local_files_only=True)
    tr, tr_skipped = tokenize_all(tokenizer, raw_train, args.max_tokens)
    val, val_skipped = tokenize_all(tokenizer, raw_val, args.max_tokens)
    random.Random(args.seed).shuffle(tr)
    random.Random(args.seed + 1).shuffle(val)
    tr, val = tr[:args.max_train], val[:args.max_eval]
    if len(tr) < 30 or len(val) < 4:
        raise ValueError(
            f"Insufficient eligible examples: train={len(tr)}, val={len(val)}; "
            f"overlong={tr_skipped}/{val_skipped}; filters={train_filters}. "
            "Review data quality rather than quietly lowering gates.")
    out = args.output
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("Output must be new, parent must exist")
    out.mkdir()
    torch.manual_seed(args.seed)
    result = {
        "status": "running", "purpose": "first actual pretrained-model adaptation",
        "pinned_base": pinned,
        "manifest_sha256": sha(args.dataset / "manifest.json"),
        "train_sha256": m["splits"]["train"]["sha256"],
        "validation_sha256": m["splits"]["validation"]["sha256"],
        "train_source_filter": train_filters,
        "validation_source_filter": val_filters,
        "train_samples": len(tr), "validation_samples": len(val),
        "train_overlong": tr_skipped, "validation_overlong": val_skipped,
        "steps": args.steps, "accumulation": args.accum,
        "max_tokens": args.max_tokens, "seed": args.seed,
        "performance_reward_verified": False,
        "note": "Held-out teacher-forced loss is NOT proof of better GPU code."
    }
    save(out / "report.json", result)
    print(f"Training candidates: {len(tr)}; validation: {len(val)}", flush=True)
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(
        pinned["snapshot"], local_files_only=True,
        trust_remote_code=False, quantization_config=quant,
        device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa")
    base.config.use_cache = False
    result["base_val_nll"] = evaluate(base, val)
    save(out / "report.json", result)
    print(f"Frozen base held-out NLL: {result['base_val_nll']:.4f}",
          flush=True)
    base = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules="all-linear", task_type="CAUSAL_LM", bias="none"))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    losses = []
    idx = 0
    model.train()
    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(args.accum):
            sample = tr[idx % len(tr)]
            idx += 1
            ids = torch.tensor([sample["ids"]], device="cuda")
            labels = torch.tensor([sample["labels"]], device="cuda")
            loss = model(input_ids=ids, labels=labels).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            (loss / args.accum).backward()
            losses.append(float(loss.detach()))
        torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (1, args.steps) or step % 10 == 0:
            print(f"Step {step}/{args.steps}: loss="
                  f"{sum(losses[-args.accum:])/args.accum:.4f}",
                  flush=True)
    model.eval()
    result["adapted_val_nll"] = evaluate(model, val)
    result["val_nll_delta"] = (
        result["base_val_nll"] - result["adapted_val_nll"])
    result["train_start_loss"] = sum(losses[:args.accum]) / args.accum
    result["train_end_loss"] = sum(losses[-args.accum:]) / args.accum
    result["gpu"] = torch.cuda.get_device_name()
    result["peak_memory_gib"] = round(
        torch.cuda.max_memory_allocated() / 2**30, 2)
    model.save_pretrained(out / "adapter", safe_serialization=True)
    tokenizer.save_pretrained(out / "adapter")
    result["adapter_sha256"] = sha(
        out / "adapter" / "adapter_model.safetensors")
    result["status"] = "complete"
    save(out / "report.json", result)
    print(f"Validation NLL: base={result['base_val_nll']:.4f}; "
          f"adapted={result['adapted_val_nll']:.4f}", flush=True)
    print(f"Saved adapter: {out / 'adapter'}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path,
                   default=Path("training/base_checkpoint.json"))
    p.add_argument("--output", type=Path)
    p.add_argument("--audit-only", action="store_true")
    p.add_argument("--min-gain", type=float, default=1.0)
    p.add_argument("--max-train", type=int, default=600)
    p.add_argument("--max-eval", type=int, default=12)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--steps", type=int, default=60)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20261110)
    a = p.parse_args(argv)
    if a.audit_only:
        verify_data(a.dataset)
        for split in ("train", "validation"):
            examples, counts = load_rows(a.dataset, split, a.min_gain)
            print(f"{split}: {len(examples)} eligible Triton code examples; "
                  f"rejects={sum(v for k,v in counts.items() if k != 'accepted')}")
        return
    if (a.output is None or not 0.5 <= a.min_gain <= 100
            or not 1 <= a.steps <= 2000 or not 1 <= a.accum <= 32
            or not 256 <= a.max_tokens <= 4096 or
            not 30 <= a.max_train <= 100000 or
            not 4 <= a.max_eval <= 256 or not 1e-6 <= a.lr <= 5e-4):
        p.error("Invalid pilot settings or missing output path")
    train(a)


if __name__ == "__main__":
    main()

"""Paired completion loss and static generation for the KernelBook SFT run."""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re

from autokernel.general_validation import inspect_general
from autokernel.ollama import extract_source
from training.kernelbook_examples import file_sha256, to_training_example
from training.rl_pilot import resolve_checkpoint

CONTEXT = 2048
PIN = Path("training/base_checkpoint.json")
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
RUN = Path("training/sft-runs/kernelbook-2048-v1")
SUITE = Path(__file__).with_name("kernelbook_ab_tasks.json")
LICENSE = "https://huggingface.co/datasets/GPUMODE/KernelBook/blob/main/LICENSE"
MATCH_FIELDS = ("id", "repo_name", "prompt", "completion")
SEED = 20261112
MAX_NEW = 1024


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_records(path):
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or any(
                    not isinstance(row.get(key), str) or not row[key].strip()
                    for key in MATCH_FIELDS
                ):
                    raise ValueError("Required record fields are missing or empty")
                if row["id"] in ids:
                    raise ValueError("Duplicate record ID")
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            ids.add(row["id"])
            yield row


def matches_key(row, field):
    value = row[field].strip()
    if field == "repo_name":
        value = value.casefold()
    return hashlib.sha256(value.encode("utf-8")).digest()


def assistant_span(example, eos):
    """Return the target span through the last assistant EOS, excluding framing."""
    start = example["labels"].count(-100)
    tokens = example["input_ids"]
    if not 0 < start < len(tokens) or eos not in tokens[start:]:
        raise ValueError("Expected a masked prefix and assistant EOS")
    end = len(tokens) - tokens[::-1].index(eos)
    if end <= start + 1 or eos in tokens[start:end - 1]:
        raise ValueError("Unexpected assistant EOS inside the reference completion")
    return start, end


def validation_plan(tokenizer, manifest):
    seen = {field: set() for field in MATCH_FIELDS}
    train_path = Path(manifest["train_path"])
    valid_path = Path(manifest["validation_path"])
    for path, field in ((train_path, "train_sha256"),
                        (valid_path, "validation_sha256")):
        if file_sha256(path) != manifest[field]:
            raise ValueError(f"Dataset differs from SFT manifest: {path}")

    n_train = 0
    for row in read_records(train_path):
        if to_training_example(tokenizer, row, CONTEXT) is None:
            continue
        n_train += 1
        for field in MATCH_FIELDS:
            seen[field].add(matches_key(row, field))
    if n_train != manifest["training_samples"]:
        raise ValueError(f"Training count differs from SFT manifest: {n_train}")

    plan = []
    dropped = 0
    for row in read_records(valid_path):
        example = to_training_example(tokenizer, row, CONTEXT)
        if example is None:
            dropped += 1
            continue
        start, end = assistant_span(example, tokenizer.eos_token_id)
        plan.append({
            "id": row["id"],
            "monitored": len(plan) < manifest["validation_monitoring_samples"],
            "train_matches": [field for field in MATCH_FIELDS
                              if matches_key(row, field) in seen[field]],
            "input_ids": example["input_ids"][:end],
            "target_start": start,
        })
    if not plan or len(plan) < manifest["validation_monitoring_samples"]:
        raise ValueError("Validation split has fewer retained rows than monitored")
    return plan, dropped, seen["prompt"]


def aggregate(rows):
    tokens = sum(row["tokens"] for row in rows)
    if not tokens:
        return None
    nll = math.fsum(row["nll"] for row in rows)
    cross_entropy = nll / tokens
    return {"records": len(rows), "tokens": tokens, "nll": nll,
            "cross_entropy_nats": cross_entropy, "perplexity": math.exp(cross_entropy)}


def summarize_loss(rows):
    clean = [row for row in rows if not row["train_matches"]]
    return {
        "full_validation_diagnostic": aggregate(rows),
        "no_detected_exact_train_overlap": aggregate(clean),
        "no_detected_exact_train_overlap_unmonitored": aggregate(
            [row for row in clean if not row["monitored"]]),
    }


def generation_plan(tokenizer, seen):
    tasks = read_json(SUITE)
    plan = []
    for task in tasks:
        prompt = task["prompt"]
        if matches_key(task, "prompt") in seen:
            raise ValueError(f"Generation prompt also in SFT training: {task['id']}")
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True,
            add_generation_prompt=True, truncation=False,
        )
        if not tokens or len(tokens) + MAX_NEW > CONTEXT:
            raise ValueError(f"Generation would exceed context: {task['id']}")
        plan.append({**task, "input_ids": tokens, "seed": SEED + len(plan)})
    if not plan or len({task["id"] for task in plan}) != len(plan):
        raise ValueError("Expected unique generation task IDs")
    return plan


def load_arm(snapshot, adapter, torch):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
    )
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    return model.eval()


def completion_nll(logits, ids, start):
    from torch.nn import functional as F

    # A position predicts its successor. Cast only small target blocks to FP32.
    parts = []
    for offset in range(start, ids.size(1), 32):
        end = min(offset + 32, ids.size(1))
        parts.append(F.cross_entropy(logits[offset - 1:end - 1].float(),
                                     ids[0, offset:end], reduction="sum").item())
    return math.fsum(parts)


def score(model, example, torch):
    ids = torch.tensor([example["input_ids"]], device="cuda:0", dtype=torch.long)
    start = example["target_start"]
    logits = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                   use_cache=False).logits[0]
    nll = completion_nll(logits, ids, start)
    if not math.isfinite(nll):
        raise ValueError(f"Nonfinite NLL for {example['id']}")
    return {key: example[key] for key in ("id", "monitored", "train_matches")} | {
        "tokens": ids.size(1) - start, "nll": nll,
    }


def stopped_completion(tokens, stop_ids):
    stopped = bool(tokens and tokens[-1] in stop_ids)
    return (tokens[:-1] if stopped else tokens,
            "eos" if stopped else "max_new_tokens")


def generate(model, task, tokenizer, decoding, torch):
    from transformers import set_seed

    set_seed(task["seed"])
    ids = torch.tensor([task["input_ids"]], device="cuda:0", dtype=torch.long)
    generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                               generation_config=decoding, use_model_defaults=False)
    tokens = generated[0, ids.size(1):].tolist()
    body, finish = stopped_completion(tokens, decoding.eos_token_id)
    raw = tokenizer.decode(body, skip_special_tokens=False,
                           clean_up_tokenization_spaces=False)
    source = extract_source(raw, allow_surrounding_prose=True) if raw.strip() else ""
    return {"id": task["id"], "seed": task["seed"], "finish": finish,
            "output_token_ids": tokens, "output": raw, "extracted_source": source,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "static": inspect_general(source, task["parameters"], task["id"])}


def publish(path, data, *, jsonl=False):
    pending = path.with_suffix(path.suffix + ".partial")
    with pending.open("x", encoding="utf-8", newline="\n") as stream:
        for row in data if jsonl else [data]:
            stream.write(json.dumps(row, ensure_ascii=True, allow_nan=False) + "\n")
    pending.rename(path)


def verify_inputs(pin, adapter, manifest_path):
    checkpoint = resolve_checkpoint(pin)
    manifest = read_json(manifest_path)
    if (checkpoint["model"], checkpoint["revision"]) != (MODEL, REVISION):
        raise ValueError("Expected the original pinned Qwen2.5-Coder-7B-Instruct")
    if (manifest["base_model"], manifest["base_revision"], manifest["max_seq_length"]) != (
        MODEL, REVISION, CONTEXT
    ):
        raise ValueError("SFT manifest does not match the pinned 2048-token experiment")

    config = read_json(adapter / "adapter_config.json")
    base = config.get("base_model_name_or_path", "")
    if (config.get("peft_type") != "LORA" or
            config.get("revision") not in (None, REVISION) or
            (base != MODEL and Path(base).name != REVISION)):
        raise ValueError("Adapter config does not match the pinned base")
    fingerprints = {name: file_sha256(adapter / name)
                    for name in ("adapter_config.json", "adapter_model.safetensors")}
    return checkpoint, manifest, fingerprints


def run_arms(args, checkpoint, tokenizer, plan, metadata):
    import torch
    from transformers import GenerationConfig, set_seed

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Evaluation requires a CUDA GPU with BF16 support")
    stop_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    if None in stop_ids or len(set(stop_ids)) != 2 or tokenizer.pad_token_id is None:
        raise ValueError("Expected Qwen chat stop tokens and pad token")
    decoding = GenerationConfig(
        do_sample=False, num_beams=1, max_new_tokens=MAX_NEW, use_cache=True,
        eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id,
    )
    metadata.update(
        device=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
        versions={p: version(p) for p in
                  ("torch", "transformers", "peft", "bitsandbytes", "accelerate")},
        generation_config=decoding.to_diff_dict() if args.phase == "generate" else None,
    )
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    publish(args.output / "manifest.json", metadata)

    results = {}
    static_by_arm = {}
    for arm, adapter in (("base", None), ("sft", args.adapter)):
        model = None
        current = "model load"
        try:
            print(f"{arm}: loading on cuda:0", flush=True)
            set_seed(SEED)
            torch.cuda.reset_peak_memory_stats(0)
            model = load_arm(checkpoint["snapshot"], adapter, torch)
            rows = []
            with torch.inference_mode():
                for index, item in enumerate(plan, 1):
                    current = f"{index}/{len(plan)} ({item['id']})"
                    if index == 1 or index % 25 == 0:
                        print(f"{arm}: {current}", flush=True)
                    row = (score(model, item, torch) if args.phase == "loss"
                           else generate(model, item, tokenizer, decoding, torch))
                    rows.append(row)
            peak = torch.cuda.max_memory_allocated(0)
        except torch.cuda.OutOfMemoryError as error:
            raise RuntimeError(
                f"CUDA OOM in {arm} during {current}. Free VRAM and rerun with a fresh "
                "output path to preserve the identical context and workload."
            ) from error
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
        publish(args.output / f"{arm}.jsonl", rows, jsonl=True)
        results[arm] = {"peak_allocated_mib": round(peak / 2**20, 1)}
        if args.phase == "loss":
            results[arm].update(summarize_loss(rows))
        else:
            fields = ("python_syntax", "candidate_signature", "triton_evidence")
            static_by_arm[arm] = {
                row["id"]: {field: row["static"][field] for field in fields}
                for row in rows
            }
            for field in fields:
                results[arm][field] = sum(row["static"][field] for row in rows)

    if args.phase == "loss":
        comparisons = {
            group: results["sft"][group]["cross_entropy_nats"] - base["cross_entropy_nats"]
            for group, base in results["base"].items()
            if group != "peak_allocated_mib" and base is not None
        }
        comparison = {"sft_minus_base_cross_entropy_nats": comparisons}
    else:
        comparison = {"paired_static": [
            {"id": task["id"], **{arm: rows[task["id"]] for arm, rows in static_by_arm.items()}}
            for task in plan
        ]}
    publish(args.output / "summary.json", {"status": "complete", "arms": results,
                                           **comparison,
                                           "gpu_correctness": "not_tested",
                                           "performance": "not_measured"})
    print(f"Complete: {args.output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "loss", "generate"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--adapter", type=Path, default=RUN / "final_adapter")
    parser.add_argument("--sft-manifest", type=Path, default=RUN / "sft_manifest.json")
    parser.add_argument("--checkpoint", type=Path, default=PIN)
    args = parser.parse_args()
    if args.phase != "preflight" and (args.output is None or args.output.exists()):
        parser.error("Choose a fresh --output path")
    checkpoint, manifest, fingerprints = verify_inputs(
        args.checkpoint, args.adapter, args.sft_manifest,
    )
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False,
    )
    if tokenizer.eos_token_id != tokenizer.convert_tokens_to_ids("<|im_end|>"):
        raise ValueError("Expected the Qwen assistant end-of-message token")
    plan, dropped, seen = validation_plan(tokenizer, manifest)
    metadata = {
        "phase": args.phase, "base_model": MODEL, "base_revision": REVISION,
        "arms": {"base": {"adapter": None},
                 "sft": {"adapter": str(args.adapter), "sha256": fingerprints}},
        "train_sha256": manifest["train_sha256"],
        "validation_sha256": manifest["validation_sha256"],
        "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_sha256": file_sha256(Path(checkpoint["snapshot"]) / "tokenizer.json"),
        "context": CONTEXT, "base_seed": SEED,
        "validation_plan_sha256": hashlib.sha256(
            json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "inference": "NF4 double quantization, BF16 compute, SDPA, batch size one",
        "kernelbook_license": LICENSE,
        "license_scope": "Local research; dataset and upstream code terms require review before redistribution.",
        "validation": {
            "retained": len(plan), "expected_from_run_notes": 279, "context_dropped": dropped,
            "monitored": sum(row["monitored"] for row in plan),
            "exact_overlap_records": sum(bool(row["train_matches"]) for row in plan),
            "exact_overlap_by_field": dict(Counter(field for row in plan
                                                  for field in row["train_matches"])),
            "clean_unmonitored": sum(not row["train_matches"] and not row["monitored"]
                                     for row in plan),
            "scope": "Exact stripped text, ID and repository checks against retained SFT training rows. Semantic overlap and Qwen pretraining exposure are unknown.",
        },
    }
    if args.phase in ("preflight", "generate"):
        tasks = generation_plan(tokenizer, seen)
        metadata["generation_tasks"] = tasks
        metadata["task_suite_sha256"] = file_sha256(SUITE)
        metadata["task_provenance"] = (
            "Newly authored specs frozen in this change, with no reference code or "
            "prior model-output selection. Related public problems may exist."
        )
    if args.phase == "preflight":
        print(json.dumps({**metadata, "generation_tasks": [
            {"id": task["id"], "prompt_tokens": len(task["input_ids"])}
            for task in tasks
        ]}, indent=2))
        return
    run_arms(args, checkpoint, tokenizer, plan if args.phase == "loss" else tasks,
             metadata)


if __name__ == "__main__":
    main()

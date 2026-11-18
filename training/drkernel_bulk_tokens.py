"""Full-corpus DrKernel-8B chat-template/assistant mask length audit and packing.

Never executes or imports target code; never truncates, samples, or silently
drops a target. Profiling includes ALL Dataset-selected train rows. The
Dataset-owned manifest is read-only and checked before every operation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from training.drkernel_bulk_contract import (
    SCHEMA, audit, check_record, load_manifest, rows, sha,
)
from training.drkernel_poc_train import snapshot_path, tokenizer_for

PROFILE_VERSION = "pynova_drkernel_bulk_full_token_profile_v1"
PACK_VERSION = "pynova_drkernel_bulk_token_pack_v1"
BUCKETS = (1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 32768)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def pinned_tokenizer():
    root, config = snapshot_path()
    tok = tokenizer_for(root)
    if not tok.chat_template:
        raise ValueError("DrKernel pinned tokenizer template is missing")
    template_hash = sha(str(tok.chat_template).encode("utf-8"))
    return tok, {
        "model_path_revision": root.name,
        "model_type": config.model_type,
        "tokenizer_class": tok.__class__.__name__,
        "tokenizer_vocab_size": len(tok),
        "chat_template_sha256": template_hash,
        "eos_token_id": tok.eos_token_id,
        "pad_token_id": tok.pad_token_id,
        "template_kwargs": {},
        "assistant_mask_strategy": "exact_chat_prefix_minus_100",
    }


def tokenize(tok, row):
    """Validate actual tokenizer's assistant boundary; include entire target."""
    messages = row["messages"]
    prefix = tok.apply_chat_template(
        messages[:1], tokenize=True, add_generation_prompt=True
    )
    complete = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False
    )
    if not isinstance(prefix, list) or not isinstance(complete, list):
        raise ValueError("Actual tokenizer did not return flat token IDs")
    if not prefix or complete[:len(prefix)] != prefix:
        raise ValueError(
            f"Assistant loss boundary mismatch for {row['pair_id']}; "
            "inspect actual checkpoint template, do not guess or mask incorrectly"
        )
    n_assistant = len(complete) - len(prefix)
    if n_assistant < 16:
        raise ValueError(f"Missing assistant supervision: {row['pair_id']}")
    return complete, len(prefix), n_assistant


def percentile(values, q):
    seq = sorted(values)
    if not seq:
        return None
    return seq[max(0, min(len(seq)-1, int((len(seq)-1)*q + .999999)))]


def profile(args):
    data = audit(args.dataset)
    manifest, manifest_hash, paths = load_manifest(args.dataset)
    tok, tokenizer_meta = pinned_tokenizer()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("Output must be new, with an existing parent")
    args.output.mkdir()

    lengths_path = args.output / "lengths.jsonl"
    totals, prompts, assistants = [], [], []
    distribution = Counter()
    source_counts = Counter()
    quality_counts = Counter()
    token_totals_source = Counter()
    max_pair = None
    with lengths_path.open("x", encoding="utf-8") as output:
        for i, row in enumerate(rows(paths["train"]), 1):
            item = check_record(row, "train")
            ids, prompt_n, assistant_n = tokenize(tok, row)
            total = len(ids)
            if max_pair is None or total > max_pair["total_tokens"]:
                max_pair = {"pair_id": row["pair_id"], "total_tokens": total}
            totals.append(total)
            prompts.append(prompt_n)
            assistants.append(assistant_n)
            source_counts[item["source"]] += 1
            quality_counts[item["quality"]] += 1
            token_totals_source[item["source"]] += total
            for limit in BUCKETS:
                if total <= limit:
                    distribution[str(limit)] += 1
            entry = {
                "pair_id": row["pair_id"], "task_id": row["task_id"],
                "source_dataset": item["source"],
                "label_quality": item["quality"],
                "target_sha256": item["target_sha"],
                "prefix_tokens": prompt_n,
                "assistant_loss_tokens": assistant_n,
                "total_tokens": total,
            }
            output.write(json.dumps(entry, sort_keys=True) + "\n")
            if i % 1000 == 0:
                print(json.dumps({"tokenized": i, "running_assistant_loss_tokens":
                                  sum(assistants)}), flush=True)

    report = {
        "schema_version": PROFILE_VERSION,
        "dataset_schema_version": SCHEMA,
        "dataset_manifest_sha256": manifest_hash,
        "dataset_train_file_sha256": manifest["splits"]["train"]["sha256"],
        "tokenizer": tokenizer_meta,
        "training_pairs": len(totals),
        "training_unique_ancestry_tasks": data["split_unique_task_ancestors"]["train"],
        "training_unique_target_sources": data["train_unique_target_sources"],
        "train_label_quality": dict(quality_counts),
        "train_sources": dict(source_counts),
        "total_full_chat_tokens": sum(totals),
        "total_assistant_loss_tokens": sum(assistants),
        "total_prompt_tokens": sum(prompts),
        "total_training_tokens_per_full_epoch": sum(totals),
        "percentiles_full_sequence_tokens": {
            "p50": percentile(totals, .50), "p90": percentile(totals, .90),
            "p95": percentile(totals, .95), "p99": percentile(totals, .99),
            "max": max(totals) if totals else None,
        },
        "percentiles_assistant_tokens": {
            "p50": percentile(assistants, .50), "p90": percentile(assistants, .90),
            "p95": percentile(assistants, .95),
            "p99": percentile(assistants, .99),
            "max": max(assistants) if assistants else None,
        },
        "eligible_count_at_full_context_limits": {
            str(n): distribution[str(n)] for n in BUCKETS
        },
        "over_4096_full_sequences": len(totals)-distribution["4096"],
        "over_8192_full_sequences": len(totals)-distribution["8192"],
        "over_16384_full_sequences": len(totals)-distribution["16384"],
        "max_pair": max_pair,
        "training_tokens_by_source": dict(token_totals_source),
        "lengths_sha256": hashlib.sha256(lengths_path.read_bytes()).hexdigest(),
        "every_example_tokenized": True,
        "all_targets_complete": True,
        "solutions_truncated": 0,
        "examples_silently_dropped": 0,
        "gpu_code_executed": False,
        "gpu_training_performed": False,
        "source_evidence": data,
    }
    write_json(args.output / "profile.json", report)
    print(json.dumps({
        "status": "full_corpus_tokenized_without_truncation",
        "training_pairs": len(totals),
        "distinct_task_ancestors": report["training_unique_ancestry_tasks"],
        "source_mix": dict(source_counts),
        "quality_mix": dict(quality_counts),
        "full_tokens": sum(totals),
        "assistant_loss_tokens": sum(assistants),
        "p95": report["percentiles_full_sequence_tokens"]["p95"],
        "p99": report["percentiles_full_sequence_tokens"]["p99"],
        "max": report["percentiles_full_sequence_tokens"]["max"],
        "over_4096": report["over_4096_full_sequences"],
        "over_8192": report["over_8192_full_sequences"],
        "output": str(args.output),
    }, indent=2), flush=True)


def pack(args):
    data = audit(args.dataset)
    m, m_sha, paths = load_manifest(args.dataset)
    profile_file = args.profile / "profile.json"
    lengths_file = args.profile / "lengths.jsonl"
    profile_raw = profile_file.read_bytes()
    report = json.loads(profile_raw)
    if (report.get("schema_version") != PROFILE_VERSION
            or report.get("dataset_manifest_sha256") != m_sha
            or report.get("dataset_train_file_sha256") !=
            m["splits"]["train"]["sha256"]
            or hashlib.sha256(lengths_file.read_bytes()).hexdigest()
            != report.get("lengths_sha256")):
        raise ValueError("Bulk profile does not match the frozen Dataset corpus")
    if (report["training_pairs"] < args.min_pairs
            or report["training_unique_ancestry_tasks"] < args.min_ancestors
            or report["training_unique_ancestry_tasks"] !=
            data["split_unique_task_ancestors"]["train"]):
        raise ValueError("Refusing tiny train dataset; acquire substantial corpus first")
    tok, tokenizer_meta = pinned_tokenizer()
    if tokenizer_meta != report["tokenizer"]:
        raise ValueError("Pinned tokenizer/template changed since full token audit")
    max_len = report["percentiles_full_sequence_tokens"]["max"]
    if max_len is None or max_len > args.max_seq_tokens:
        raise ValueError(
            f"{report['training_pairs']} curated pairs need max {max_len} "
            f"tokens; chosen cap={args.max_seq_tokens}. NO silent trimming or "
            "overlength exclusion. Dataset must publish a new explicitly "
            "filtered manifest or increase a memory-calibrated context limit.")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("Output must be new, with existing parent")
    args.output.mkdir()
    length_rows = iter(rows(lengths_file))
    dest = args.output / "tokenized-train.jsonl"
    with dest.open("x", encoding="utf-8") as out:
        for i, row in enumerate(rows(paths["train"]), 1):
            info = check_record(row, "train")
            ids, prefix, assistant = tokenize(tok, row)
            expected = next(length_rows, None)
            if (expected is None or expected["pair_id"] != info["pair_id"]
                    or expected["total_tokens"] != len(ids)
                    or expected["prefix_tokens"] != prefix
                    or expected["assistant_loss_tokens"] != assistant
                    or expected["target_sha256"] != info["target_sha"]):
                raise ValueError("Per-pair tokenization drift since full audit")
            out.write(json.dumps({
                "pair_id": info["pair_id"], "task_id": info["task_id"],
                "task_ancestry_id": row["task_ancestry_id"],
                "source_dataset": info["source"], "label_quality": info["quality"],
                "target_sha256": info["target_sha"],
                "input_ids": ids, "prefix_length": prefix,
                "assistant_loss_tokens": assistant,
            }, separators=(",", ":"), ensure_ascii=False) + "\n")
            if i % 1000 == 0:
                print(json.dumps({"packed": i}), flush=True)
    if next(length_rows, None) is not None:
        raise ValueError("Extra length-profile records")
    receipt = {
        "schema_version": PACK_VERSION,
        "dataset_manifest_sha256": m_sha,
        "profile_sha256": sha(profile_raw),
        "tokenizer": tokenizer_meta,
        "max_seq_tokens": args.max_seq_tokens,
        "train_pairs": report["training_pairs"],
        "unique_task_ancestors": report["training_unique_ancestry_tasks"],
        "full_epoch_chat_tokens": report["total_full_chat_tokens"],
        "assistant_loss_tokens": report["total_assistant_loss_tokens"],
        "source_counts": report["train_sources"],
        "label_quality_counts": report["train_label_quality"],
        "tokenized_train_sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        "no_truncation": True,
        "no_source_executed": True,
        "status": "ready_for_memory_calibration_not_training",
    }
    write_json(args.output / "pack_manifest.json", receipt)
    print(json.dumps({"status": receipt["status"],
                      "train_pairs": receipt["train_pairs"],
                      "full_epoch_chat_tokens": receipt["full_epoch_chat_tokens"],
                      "assistant_loss_tokens": receipt["assistant_loss_tokens"],
                      "pack_manifest": str(args.output / "pack_manifest.json")},
                     indent=2), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify-checkpoint", "audit", "profile", "pack"))
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--profile", type=Path)
    p.add_argument("--max-seq-tokens", type=int, default=8192)
    p.add_argument("--min-pairs", type=int, default=1000)
    p.add_argument("--min-ancestors", type=int, default=500)
    args = p.parse_args(argv)
    if args.action == "verify-checkpoint":
        m, digest, paths = load_manifest(args.dataset)
        tok, meta = pinned_tokenizer()
        print(json.dumps({"dataset_manifest_sha256": digest,
                          "pinned_model": m["checkpoint"],
                          "tokenizer": meta,
                          "model_weights_not_loaded": True}, indent=2))
    elif args.action == "audit":
        print(json.dumps(audit(args.dataset), indent=2))
    elif args.action == "profile":
        if args.output is None:
            p.error("--output required for profile")
        profile(args)
    elif args.action == "pack":
        if (args.output is None or args.profile is None
                or not 256 <= args.max_seq_tokens <= 131072):
            p.error("--output, --profile, valid --max-seq-tokens required")
        pack(args)


if __name__ == "__main__":
    main()

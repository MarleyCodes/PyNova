"""Bulk DrKernel-8B QLoRA trainer, strictly gated on Dataset + VRAM preflight.

Training does not run automatically. Default is a CPU-only, read-only plan.
--execute-training is a separate explicit action requiring >=1000 actual pairs,
>=500 disjoint ancestry tasks, a full-token pack, and actual RTX 5080 memory
calibration sufficient for the *longest* observed complete example.

No generated Triton code is ever imported or executed. Loss is not evidence
of executable GPU-kernel correctness.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import time

from training.drkernel_bulk_contract import audit, file_sha, sha
from training.drkernel_bulk_tokens import pinned_tokenizer, PACK_VERSION
from training.drkernel_bulk_memory import SCHEMA as MEMORY_SCHEMA
from training.drkernel_poc_train import (
    CONFIG as LORA_CONFIG, load_trainable, snapshot_path,
)

VERSION = "pynova_drkernel8b_bulk_qlora_training_v1"


def verify_preflight(args):
    data = audit(args.dataset)
    pack_path = args.pack / "pack_manifest.json"
    meta_raw = pack_path.read_bytes()
    meta = json.loads(meta_raw)
    memory_raw = (args.memory / "memory_profile.json").read_bytes()
    memory = json.loads(memory_raw)
    _, tokenizer_meta = pinned_tokenizer()
    if (meta.get("schema_version") != PACK_VERSION
            or meta.get("dataset_manifest_sha256") !=
            data["dataset_manifest_sha256"]
            or meta.get("train_pairs") != data["train_unique_pairs"]
            or meta.get("unique_task_ancestors") !=
            data["split_unique_task_ancestors"]["train"]
            or meta.get("tokenizer") != tokenizer_meta
            or file_sha(args.pack / "tokenized-train.jsonl")
            != meta.get("tokenized_train_sha256")):
        raise ValueError("Token pack, source manifest or pinned tokenizer changed")
    if (meta["train_pairs"] < args.min_pairs
            or meta["unique_task_ancestors"] < args.min_ancestors):
        raise ValueError("No tiny training run. Acquire many unique tasks and pairs")
    if (memory.get("schema_version") != MEMORY_SCHEMA
            or memory.get("dataset_manifest_sha256") !=
            data["dataset_manifest_sha256"]
            or memory.get("pack_manifest_sha256") != sha(meta_raw)
            or memory.get("no_optimizer_step") is not True
            or memory.get("no_adapter_update") is not True
            or memory.get("status") != "calibration_finished"
            or memory.get("entire_corpus_length_fits_tested_ceiling") is not True
            or memory.get("max_tested_fitting_tokens", 0) <
            memory.get("longest_corpus_sequence_tokens", math.inf)
            or not memory.get("measurements")
            or any(not m.get("fits_conservative_budget", False)
                   for m in memory["measurements"])):
        raise ValueError("RTX 5080 activation/VRAM calibration not sufficient")
    if meta["max_seq_tokens"] < memory["longest_corpus_sequence_tokens"]:
        raise ValueError("Token pack would truncate an observed complete solution")
    if (not 1 <= args.epochs <= 4 or not 1 <= args.accum <= 16
            or not 1e-6 <= args.lr <= 3e-4
            or not 1 <= args.max_hours <= 72):
        raise ValueError("Invalid training duration/hyperparameter bounds")
    if (data["train_label_quality"].get("upstream_reported", 0) > 0
            and args.execute_training
            and not args.acknowledge_upstream_reported):
        raise ValueError(
            "Source-reported correctness is NOT GPU verification. "
            "Explicit --acknowledge-upstream-reported required")
    steps_per_epoch = math.ceil(meta["train_pairs"] / args.accum)
    return data, meta, memory, {
        "schema_version": VERSION,
        "status": "ready_not_started",
        "dataset_manifest_sha256": data["dataset_manifest_sha256"],
        "packed_manifest_sha256": sha(meta_raw),
        "memory_calibration_sha256": sha(memory_raw),
        "model_revision": memory["model_revision"],
        "model": "hkust-nlp/drkernel-8b",
        "tokenizer": tokenizer_meta,
        "train_pairs": meta["train_pairs"],
        "distinct_train_ancestry_tasks": meta["unique_task_ancestors"],
        "distinct_train_target_sources": data["train_unique_target_sources"],
        "training_chat_tokens_per_epoch": meta["full_epoch_chat_tokens"],
        "assistant_loss_tokens_per_epoch": meta["assistant_loss_tokens"],
        "source_counts": meta["source_counts"],
        "label_quality_counts": meta["label_quality_counts"],
        "longest_complete_sequence_tokens":
            memory["longest_corpus_sequence_tokens"],
        "max_measured_fitting_sequence_tokens":
            memory["max_tested_fitting_tokens"],
        "training_config": {
            **LORA_CONFIG, "epochs": args.epochs, "microbatch": 1,
            "gradient_accumulation": args.accum, "lr": args.lr,
            "adamw": "torch.optim.AdamW",
            "max_hours": args.max_hours, "shuffle_seed": args.seed,
            "steps_per_epoch": steps_per_epoch,
            "planned_optimizer_steps": steps_per_epoch * args.epochs,
        },
        "source_reported_not_equivalent_to_gpu_verified": True,
        "source_subset_accuracies_not_yet_measured": True,
        "candidate_code_executed": False,
        "evaluation_set_used_for_training": False,
        "model_improvement_proven": False,
    }


def offsets(path):
    result = []
    with path.open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            result.append(pos)
    return result


def run(args, plan):
    import torch
    if args.output is None or args.output.exists() or args.output.is_symlink():
        raise ValueError("Use --output with a NEW training directory")
    if not args.output.parent.is_dir():
        raise ValueError("Create the run parent directory first")
    if not torch.cuda.is_available() or "RTX 5080" not in torch.cuda.get_device_name(0):
        raise ValueError("Requires the measured RTX 5080 GPU")
    root, _ = snapshot_path()
    if root.name != plan["model_revision"]:
        raise ValueError("DrKernel pinned checkpoint drift")

    run_dir = args.output
    run_dir.mkdir()
    plan["status"] = "initialized_not_improvement_evidence"
    plan["started_utc"] = datetime.now(timezone.utc).isoformat()
    (run_dir / "initial_plan.json").write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model = load_trainable(root)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr,
                                  weight_decay=LORA_CONFIG["weight_decay"])
    model.train()
    torch.cuda.reset_peak_memory_stats(0)
    lines = offsets(args.pack / "tokenized-train.jsonl")
    if len(lines) != plan["train_pairs"]:
        raise ValueError("Packed file count changed")
    order = list(range(len(lines)))
    seen = set()
    sources = Counter()
    label_qualities = Counter()
    assistant_tokens_seen = 0
    full_tokens_seen = 0
    completed_steps = 0
    completed_epochs = 0
    losses = []
    start = time.monotonic()
    status = "in_progress"

    with (args.pack / "tokenized-train.jsonl").open("rb") as packed:
        for epoch in range(args.epochs):
            random.Random(args.seed + epoch).shuffle(order)
            for start_idx in range(0, len(order), args.accum):
                if (time.monotonic() - start) >= args.max_hours * 3600:
                    status = "partial_time_budget"
                    break
                group = order[start_idx:start_idx+args.accum]
                optimizer.zero_grad(set_to_none=True)
                step_losses = []
                for idx in group:
                    packed.seek(lines[idx])
                    row = json.loads(packed.readline())
                    ids = torch.tensor([row["input_ids"]], dtype=torch.long,
                                       device="cuda")
                    labels = ids.clone()
                    prefix = row["prefix_length"]
                    if not 0 < prefix < ids.size(1):
                        raise ValueError("Missing assistant-only supervision")
                    labels[:, :prefix] = -100
                    loss = model(input_ids=ids, labels=labels).loss
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Nonfinite bulk supervised objective")
                    (loss / len(group)).backward()
                    step_losses.append(float(loss.detach()))
                    seen.add(row["pair_id"])
                    sources[row["source_dataset"]] += 1
                    label_qualities[row["label_quality"]] += 1
                    assistant_tokens_seen += row["assistant_loss_tokens"]
                    full_tokens_seen += len(row["input_ids"])
                    del loss, labels, ids
                torch.nn.utils.clip_grad_norm_(
                    params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                completed_steps += 1
                losses.append(sum(step_losses)/len(step_losses))
                if completed_steps == 1 or completed_steps % 100 == 0:
                    print(json.dumps({
                        "optimizer_step": completed_steps,
                        "total_planned": plan["training_config"]["planned_optimizer_steps"],
                        "unique_pairs_seen": len(seen),
                        "assistant_tokens_seen": assistant_tokens_seen,
                        "mean_step_loss": losses[-1],
                    }), flush=True)
            if status != "in_progress":
                break
            completed_epochs += 1

    if not completed_steps:
        raise ValueError("No bulk optimizer update completed")
    adapter_path = run_dir / "adapter"
    model.save_pretrained(adapter_path, safe_serialization=True)
    digest = file_sha(adapter_path / "adapter_model.safetensors")
    report = {
        **plan,
        "status": ("full_corpus_epochs_complete"
                   if completed_epochs == args.epochs
                   else status),
        "adapter_sha256": digest,
        "epochs_completed": completed_epochs,
        "optimizer_steps_completed": completed_steps,
        "unique_pairs_seen": len(seen),
        "unique_pairs_available": len(lines),
        "source_exposures_seen": dict(sources),
        "label_quality_exposures_seen": dict(label_qualities),
        "full_chat_tokens_seen": full_tokens_seen,
        "assistant_loss_tokens_seen": assistant_tokens_seen,
        "loss_first_step": losses[0],
        "loss_last_step": losses[-1],
        "peak_gpu_allocated_gib": round(
            torch.cuda.max_memory_allocated(0)/2**30, 3),
        "peak_gpu_reserved_gib": round(
            torch.cuda.max_memory_reserved(0)/2**30, 3),
        "elapsed_hours": round((time.monotonic()-start)/3600, 3),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "model_improvement_proven": False,
        "independent_heldout_executable_correctness_pending": True,
    }
    with (run_dir / "report.json").open("x") as f:
        f.write(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print(json.dumps({
        "status": report["status"],
        "train_pairs_seen": len(seen),
        "adapter_sha256": digest,
        "loss_not_correctness": True,
        "report": str(run_dir / "report.json"),
    }, indent=2))
    del model, optimizer, params
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--pack", required=True, type=Path)
    p.add_argument("--memory", required=True, type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--execute-training", action="store_true",
                   help="Explicit consent to launch a substantial QLoRA run")
    p.add_argument("--acknowledge-upstream-reported", action="store_true")
    p.add_argument("--min-pairs", type=int, default=1000)
    p.add_argument("--min-ancestors", type=int, default=500)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=6e-5)
    p.add_argument("--max-hours", type=float, default=24)
    p.add_argument("--seed", type=int, default=20261118)
    args = p.parse_args(argv)
    _, _, _, plan = verify_preflight(args)
    if not args.execute_training:
        print(json.dumps({
            **plan, "training_not_started": True,
            "next": ("After review, supply --execute-training "
                     "--acknowledge-upstream-reported --output <new-dir>"),
        }, indent=2))
        return
    run(args, plan)


if __name__ == "__main__":
    main()

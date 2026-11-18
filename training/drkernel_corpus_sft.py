"""Corpus-scale SFT through Dataset's verified ModelNew labels (no tiny pilot).

Consumes the SAME versioned parent-disjoint task manifest as direct RL.
Dataset owns target acquisition, correctness and backend evidence; this
module checks exact immutable receipts and never imports generated Python.
Dataset attestations are not claimed as independently re-executed by Training.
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

from training.drkernel_corpus_bridge import (
    load_task_bundle, read, obj, digest, safe_child, require_sha,
)
from training.drkernel_poc_contract import tokenize_target, check_target
from training.drkernel_poc_train import (
    load_trainable, snapshot_path, tokenizer_for, CONFIG,
)
from training.drkernel_policy_rl import gpu_preflight, prompt_for, MIN_PARENTS
from training.v47_generation_ab import MODEL, REVISION

EVIDENCE_VERSION = "pynova_dataset_verified_triton_modelnew_target_v1"
TRAIN_VERSION = "pynova_drkernel8b_full_corpus_sft_v1"


def verified_rows(task_bundle: Path):
    manifest, tasks, digest_manifest = load_task_bundle(task_bundle)
    eligible = []
    sources = set()
    for row in tasks["train"]:
        src = row.get("target_source")
        proof_name = row.get("target_evidence_file")
        expected_sha = row.get("target_sha256")
        if src is None or proof_name is None or expected_sha is None:
            continue
        require_sha(expected_sha, "target source")
        if not isinstance(src, str) or digest(src.encode("utf-8")) != expected_sha:
            raise ValueError("ModelNew target source SHA mismatch")
        check_target(src)  # source AST only, never imports generated modules
        evidence_raw = read(safe_child(task_bundle, proof_name),
                            2 * 1024 * 1024)
        if digest(evidence_raw) != row.get("target_evidence_sha256"):
            raise ValueError("Dataset manifest did not pin the original GPU evidence bytes")
        evidence = obj(evidence_raw)
        if (evidence.get("schema_version") != EVIDENCE_VERSION
                or evidence.get("task_id") != row["task_id"]
                or evidence.get("candidate_source_sha256") != expected_sha
                or evidence.get("contract_sha256") !=
                row["correctness_contract"]["sha256"]
                or evidence.get("status") != "correctness_passed"
                or evidence.get("source_approved") is not True
                or evidence.get("dataset_native_audit_passed") is not True
                or evidence.get("actual_triton_launch_trace_verified") is not True
                or type(evidence.get("triton_launch_count")) is not int
                or evidence["triton_launch_count"] < 1
                or type(evidence.get("cases_attempted")) is not int
                or evidence["cases_attempted"] < 1):
            raise ValueError("Incomplete Dataset-owned correctness/backend receipt")
        for k in ("worker_sha256", "original_worker_logs_sha256",
                  "independent_host_comparison_sha256"):
            require_sha(evidence.get(k), k)
        if expected_sha in sources:
            raise ValueError("Duplicate source target; do not inflate train count")
        sources.add(expected_sha)
        eligible.append({
            "task_id": row["task_id"],
            "parent_task_id": row["parent_task_id"],
            "target_source": src,
            "target_sha256": expected_sha,
            "prompt": prompt_for(row),
            "evidence_sha256": digest(evidence_raw),
        })
    independent_parents = {x["parent_task_id"] for x in eligible}
    return manifest, digest_manifest, eligible, independent_parents


def train(args):
    import torch
    manifest, manifest_sha, eligible, parents = verified_rows(args.dataset)
    if len(parents) < MIN_PARENTS:
        raise ValueError(
            f"Only {len(parents)} independently verified eligible TRAIN parents; "
            f"need at least {MIN_PARENTS}. No one-example GPU experiment.")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("SFT output must be a fresh directory")
    root, _ = snapshot_path()
    tokenizer = tokenizer_for(root)
    # Reuse existing actual DrKernel chat-template assistant-only masking.
    encoded = [tokenize_target(tokenizer, row, args.max_total_tokens)
               for row in eligible]  # any over-length target is fatal
    random.Random(args.seed).shuffle(encoded)
    gpu = gpu_preflight(torch)
    model = load_trainable(root)
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Frozen base/no QLoRA parameters")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    model.train()
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(0)
    total_steps = args.epochs * math.ceil(len(encoded)/args.accum)
    args.output.mkdir()
    start = time.monotonic()
    losses, steps, seen = [], 0, set()
    for epoch in range(args.epochs):
        for start_idx in range(0, len(encoded), args.accum):
            batch = encoded[start_idx:start_idx+args.accum]
            optimizer.zero_grad(set_to_none=True)
            for row in batch:
                ids = torch.tensor([row["input_ids"]], device="cuda", dtype=torch.long)
                labels = torch.tensor([row["labels"]], device="cuda", dtype=torch.long)
                loss = model(input_ids=ids, labels=labels).loss
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite assistant-only SFT objective")
                (loss/len(batch)).backward()
                losses.append(float(loss.detach()))
                seen.add(row["task_id"])
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            if steps % 20 == 0 or steps == total_steps:
                print(json.dumps({"sft_steps": steps, "planned": total_steps,
                                  "unique_examples_seen": len(seen),
                                  "elapsed_seconds": round(time.monotonic()-start, 3)}),
                      flush=True)
    adapter = args.output / "adapter"
    model.save_pretrained(adapter, safe_serialization=True)
    report = {
        "schema_version": TRAIN_VERSION, "status": "completed_full_corpus_SFT",
        "model": MODEL, "revision": REVISION,
        "dataset_task_manifest_sha256": manifest_sha,
        "dataset_source_revision": manifest["source_revision"],
        "source_targets_verified_by_dataset_not_reexecuted_by_training": True,
        "distinct_verified_parent_count": len(parents),
        "source_examples": len(eligible),
        "training_examples_seen": len(seen),
        "steps": steps, "epochs": args.epochs, "accum": args.accum,
        "learning_rate": args.lr,
        "no_target_truncation": True,
        "assistant_only_labels": True,
        "train_parent_only": True,
        "dev_final_used_for_training": False,
        "source_code_executed_during_training": False,
        "adapter_sha256": digest(read(
            adapter/"adapter_model.safetensors", 256*1024*1024)),
        "loss_initial": losses[0], "loss_final": losses[-1],
        "gpu_preflight": gpu,
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated(0)/2**30,
        "update_wall_seconds": round(time.monotonic()-start, 3),
        "correctness_improvement_established": False,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    with (args.output/"report.json").open("x") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"status": report["status"],
                      "verified_parent_count": len(parents),
                      "adapter_sha256": report["adapter_sha256"],
                      "report_file": str(args.output/"report.json")}, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "train"))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--max-total-tokens", type=int, default=8192)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=20261118)
    a = p.parse_args(argv)
    if not 1 <= a.epochs <= 3 or not 1 <= a.accum <= 8:
        p.error("Bounded full-corpus SFT epochs=1..3 and accumulation=1..8")
    if not 512 <= a.max_total_tokens <= 8192 or not 1e-6 <= a.lr <= 3e-4:
        p.error("Invalid token or optimizer configuration")
    if a.action == "audit":
        _, task_sha, eligible, parents = verified_rows(a.dataset)
        print(json.dumps({
            "status": "corpus_SFT_audit_only_no_GPU",
            "task_manifest_sha256": task_sha,
            "eligible_source_targets": len(eligible),
            "distinct_parent_count": len(parents),
            "training_gate_open": len(parents) >= MIN_PARENTS,
            "dataset_attestations_not_independently_reexecuted_by_training": True,
        }, indent=2))
        return
    if a.output is None:
        p.error("--output required to train")
    train(a)


if __name__ == "__main__":
    main()

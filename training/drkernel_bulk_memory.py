"""RTX 5080 calibration for a substantial, pretokenized DrKernel corpus.

Performs REAL forward/backward activations on actual corpus token sequences,
but NO optimizer step, NO checkpoint update, and NO generated Triton execution.
Never runs on the old one-example SFT proof-of-concept.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

from training.drkernel_bulk_contract import audit, file_sha
from training.drkernel_bulk_tokens import pinned_tokenizer, PACK_VERSION
from training.drkernel_poc_train import load_trainable, snapshot_path

SCHEMA = "pynova_drkernel_5080_bulk_activation_calibration_v1"


def packed(args):
    pack_blob = (args.pack / "pack_manifest.json").read_bytes()
    meta = json.loads(pack_blob)
    data = audit(args.dataset)
    if (meta.get("schema_version") != PACK_VERSION
            or meta.get("dataset_manifest_sha256") !=
            data["dataset_manifest_sha256"]
            or meta.get("train_pairs", 0) < 1000
            or meta.get("unique_task_ancestors", 0) < 500
            or file_sha(args.pack / "tokenized-train.jsonl")
            != meta.get("tokenized_train_sha256")):
        raise ValueError("Pack not substantial or not bound to frozen Dataset")
    _, tok = pinned_tokenizer()
    if tok != meta["tokenizer"]:
        raise ValueError("Tokenizer changed since packed corpus")
    return meta, file_sha(args.pack / "pack_manifest.json")


def candidates(pack_file: Path, probe_max: int):
    """Read all sample lengths; keep only four real representative sequences."""
    import json
    eligible = []
    all_lengths = []
    with pack_file.open("rb") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            n = len(row["input_ids"])
            all_lengths.append(n)
            if n <= probe_max:
                eligible.append((n, i))
    if not eligible:
        raise ValueError("All corpus sequences exceed memory probe token cap")
    order = sorted(eligible)
    selections = set()
    for q in (0.5, 0.9, 0.99, 1.0):
        idx = min(len(order)-1, int((len(order)-1)*q))
        selections.add(order[idx][1])
    # Stream through pack one more time to keep only the selected tensors.
    examples = []
    with pack_file.open("rb") as f:
        for i, line in enumerate(f):
            if i in selections:
                examples.append(json.loads(line))
    examples.sort(key=lambda x: len(x["input_ids"]))
    return examples, max(all_lengths), len(all_lengths)


def calibrate(args):
    import torch
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("New calibration output required")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise ValueError("Calibration requires the user's RTX 5080")
    if "RTX 5080" not in torch.cuda.get_device_name(0):
        raise ValueError("Wrong accelerator")
    meta, pack_sha = packed(args)
    if not 256 <= args.max_probe_tokens <= 32768 or not 1 <= args.headroom_gib <= 6:
        raise ValueError("Invalid calibration cap/headroom")
    examples, longest, n = candidates(
        args.pack / "tokenized-train.jsonl", args.max_probe_tokens)
    output = args.output
    output.mkdir()
    path = output / "memory_profile.json"
    device = torch.cuda.get_device_properties(0)
    gpu_total = device.total_memory
    model_root, config = snapshot_path()
    model = load_trainable(model_root)
    trainable = [p for p in model.parameters() if p.requires_grad]
    # torch AdamW keeps 2 fp32 states per LoRA parameter (conservative upper
    # bound for optimizer state, not measured until an optimizer step occurs).
    estimated_opt = sum(p.numel() for p in trainable) * 8
    model.train()
    measurements = []
    status = "in_progress"
    for entry in examples:
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)
        tokens = len(entry["input_ids"])
        try:
            ids = torch.tensor([entry["input_ids"]], dtype=torch.long, device="cuda")
            prefix = entry["prefix_length"]
            labels = ids.clone()
            labels[:, :prefix] = -100
            out = model(input_ids=ids, labels=labels)
            loss = out.loss
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite calibration loss")
            loss.backward()
            torch.cuda.synchronize()
            allocated = torch.cuda.max_memory_allocated(0)
            reserved = torch.cuda.max_memory_reserved(0)
            estimated_total = reserved + estimated_opt + int(args.headroom_gib*2**30)
            measure = {
                "pair_id": entry["pair_id"], "tokens": tokens,
                "peak_allocated_gib": round(allocated/2**30, 3),
                "peak_reserved_gib": round(reserved/2**30, 3),
                "optimizer_state_estimated_gib": round(estimated_opt/2**30, 3),
                "headroom_gib": args.headroom_gib,
                "projected_peak_plus_headroom_gib": round(estimated_total/2**30, 3),
                "fits_conservative_budget": bool(estimated_total < gpu_total),
                "optimizer_step_executed": False,
            }
            measurements.append(measure)
            print(json.dumps({"measurement": measure}), flush=True)
            del out, loss, ids, labels
            if not measure["fits_conservative_budget"]:
                status = "budget_limit_reached"
                break
        except torch.cuda.OutOfMemoryError:
            measurements.append({
                "pair_id": entry["pair_id"], "tokens": tokens,
                "status": "out_of_memory", "optimizer_step_executed": False,
            })
            status = "out_of_memory"
            break
    if status == "in_progress":
        status = "calibration_finished"
    model.zero_grad(set_to_none=True)
    del model, trainable
    gc.collect()
    torch.cuda.empty_cache()
    supported = [r["tokens"] for r in measurements
                 if r.get("fits_conservative_budget") is True]
    report = {
        "schema_version": SCHEMA,
        "status": status,
        "dataset_manifest_sha256": meta["dataset_manifest_sha256"],
        "pack_manifest_sha256": pack_sha,
        "train_pairs": n,
        "longest_corpus_sequence_tokens": longest,
        "max_probe_tokens": args.max_probe_tokens,
        "device_name": device.name,
        "total_gpu_gib": round(gpu_total/2**30, 3),
        "estimated_optimizer_state_gib": round(estimated_opt/2**30, 3),
        "headroom_gib": args.headroom_gib,
        "model_revision": model_root.name,
        "model_architecture": config.model_type,
        "max_tested_fitting_tokens": max(supported, default=0),
        "entire_corpus_length_fits_tested_ceiling": (
            bool(supported) and longest <= max(supported)),
        "measurements": measurements,
        "no_optimizer_step": True,
        "no_adapter_update": True,
        "no_generated_code_executed": True,
        "no_model_capability_claim": True,
    }
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print(json.dumps({
        "status": status,
        "max_tested_fitting_tokens": report["max_tested_fitting_tokens"],
        "longest_corpus_sequence_tokens": longest,
        "all_corpus_lengths_covered": report["entire_corpus_length_fits_tested_ceiling"],
        "report": str(path),
    }, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--pack", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--max-probe-tokens", type=int, default=8192)
    p.add_argument("--headroom-gib", type=float, default=2)
    calibrate(p.parse_args(argv))


if __name__ == "__main__":
    main()

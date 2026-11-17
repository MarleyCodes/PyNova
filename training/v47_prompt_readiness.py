"""Read-only diagnostic profile of exported unpaired DRKernel training prompts.

Never executes generated code, calls a model, scans private GPU receipts,
promotes candidates, or creates targets. Optional tokenizer loading is strictly
local and for context-length diagnostics only, not evidence of SFT readiness.

Usage:
  python -m training.v47_prompt_readiness \
    --dataset datasets/v47-sft-audit-YYYYMMDD... --output /tmp/prompt-profile.json

  python -m training.v47_prompt_readiness \
    --dataset datasets/v47-sft-audit-YYYYMMDD... \
    --tokenizer-snapshot /path/to/locally-cached/tokenizer \
    --context-budget 4096 --reserved-target-tokens 1024 \
    --output /tmp/prompt-profile-tokenized.json
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics


VERSION = "v47_drkernel_prompt_readiness_v1"


def _regular(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("Missing or symlinked file: " + str(p))
    return p


def _hash(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def _distribution(values):
    if not values:
        raise ValueError("No prompts to profile")
    a = sorted(values)
    def pct(p):
        return a[round((len(a) - 1) * p / 100)]
    return {"count": len(a), "min": a[0], "p25": pct(25), "median": statistics.median(a),
            "p75": pct(75), "p90": pct(90), "p95": pct(95), "p99": pct(99), "max": a[-1]}


def summarize(dataset, *, tokenizer=None, context_budget=4096,
              reserved_target_tokens=1024):
    """Check output identity and summarize length/size, without changing it.

    The optional tokenizer must expose `apply_chat_template`, using a single
    user instruction plus assistant generation marker to estimate inference
    prompt length. This deliberately DOES NOT estimate unknown SFT completions.
    """
    if not (type(context_budget) is int and type(reserved_target_tokens) is int
            and context_budget > 0 and 0 < reserved_target_tokens < context_budget):
        raise ValueError("Invalid context budget/reservation")
    folder = Path(dataset)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("Dataset directory absent/symlinked")
    manifest = json.loads(_regular(folder / "summary.json").read_text(encoding="utf-8"))
    if manifest.get("version") != "v47_curated_sft_dataset_preparation_v1":
        raise ValueError("Unexpected dataset manifest version")
    if manifest.get("curated_sft_examples") != 0:
        raise ValueError("Diagnostic is for unpaired prompts only")
    raw = _regular(folder / "drkernel_train_prompts.jsonl")
    expected_hash = manifest.get("files_sha256", {}).get("drkernel_train_prompts.jsonl")
    actual_hash = _hash(raw)
    if actual_hash != expected_hash:
        raise ValueError("Prompt bytes differ from dataset manifest")
    counts = Counter()
    lengths_chars = []
    lengths_bytes = []
    lengths_tokens = []
    unique_ids = set()
    unique_groups = set()
    with raw.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError("Blank prompt record at line " + str(line_number))
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Malformed prompt record")
            if (row.get("split") != "train" or row.get("mode") != "code_to_code"
                    or row.get("supervised_target_available") is not False
                    or row.get("eligible_for_sft") is not False
                    or row.get("candidate_code_executed") is not False):
                raise ValueError("Record not an unpaired, inert training prompt")
            prompt = row.get("prompt")
            uid = row.get("task_id")
            group = row.get("task_group_id")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Missing prompt")
            if not isinstance(uid, str) or not uid or uid in unique_ids:
                raise ValueError("Invalid/duplicate task_id")
            if not isinstance(group, str) or not group:
                raise ValueError("Invalid group")
            unique_ids.add(uid)
            unique_groups.add(group)
            lengths_chars.append(len(prompt))
            lengths_bytes.append(len(prompt.encode("utf-8")))
            if tokenizer is not None:
                tokens = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True, add_generation_prompt=True
                )
                if not isinstance(tokens, list) or not all(type(t) is int for t in tokens):
                    raise ValueError("Tokenizer did not return integer token IDs")
                count = len(tokens)
                lengths_tokens.append(count)
                if count > context_budget - reserved_target_tokens:
                    counts["prompts_over_context_after_output_reserve"] += 1
                if count > context_budget:
                    counts["prompts_over_total_context"] += 1
    if len(unique_ids) != manifest.get("drkernel", {}).get("eligible_code_input_prompts"):
        raise ValueError("Mismatch between audited prompt count and source records")
    out = {
        "version": VERSION,
        "status": "prompt_length_diagnostic_only",
        "manifest_sha256": _hash(folder / "summary.json"),
        "prompts_sha256": actual_hash,
        "records": len(unique_ids),
        "task_groups": len(unique_groups),
        "prompt_chars": _distribution(lengths_chars),
        "prompt_utf8_bytes": _distribution(lengths_bytes),
        "tokenizer_used": tokenizer is not None,
        "context_budget": context_budget,
        "reserved_target_tokens": reserved_target_tokens,
        "measured_chat_template_token_counts": _distribution(lengths_tokens) if lengths_tokens else None,
        "prompts_over_context_after_output_reserve": (
            counts["prompts_over_context_after_output_reserve"] if tokenizer is not None else None),
        "prompts_over_total_context": (
            counts["prompts_over_total_context"] if tokenizer is not None else None),
        "curated_targets_created": 0,
        "training_ready": False,
        "limitations": [
            "Source prompts are unpaired; no verified target labels exist",
            "Character length is not an estimate of tokenizer tokens",
            "Chat-template token budget is for generation prompts only, not an SFT sequence",
            "No semantic near-duplicate search or benchmark decontamination is performed",
            "This diagnostic does not touch GPU receipts or curation gates",
        ],
    }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True,
                   help="NEW JSON output path; refuses overwrite")
    p.add_argument("--tokenizer-snapshot", type=Path,
                   help="Optional existing local tokenizer folder; no internet access")
    p.add_argument("--context-budget", type=int, default=4096)
    p.add_argument("--reserved-target-tokens", type=int, default=1024)
    args = p.parse_args(argv)
    tokenizer = None
    if args.tokenizer_snapshot is not None:
        snapshot = args.tokenizer_snapshot
        if snapshot.is_symlink() or not snapshot.is_dir():
            p.error("Tokenizer snapshot must be an existing non-symlink local directory")
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            p.error("Install transformers to tokenize with a local cached snapshot: " + str(exc))
        tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), local_files_only=True, trust_remote_code=False
        )
    try:
        out = summarize(args.dataset, tokenizer=tokenizer,
                        context_budget=args.context_budget,
                        reserved_target_tokens=args.reserved_target_tokens)
        if args.output.is_symlink():
            raise ValueError("Refusing symlink destination")
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(out, stream, indent=2)
            stream.write("\n")
    except (ValueError, OSError, TypeError, KeyError) as exc:
        p.exit(2, f"Prompt profiling refused: {exc}\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

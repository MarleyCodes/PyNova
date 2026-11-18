"""Immutable CPU-only staging of an actual DrKernel POC response for native review.

This does not authorize execution or run candidates. The existing Dataset
native_runner owns source approval, bounded Docker evaluation and raw receipts.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path


def extract_response(raw: str) -> tuple[str, str]:
    """Extract exactly one complete Python module from untrusted text.

    Follow the established native DrKernel extraction policy: parse raw
    Python first, otherwise accept precisely one fully closed Python fence
    even when surrounded by model commentary. Never join multiple fences,
    repair incomplete Python, execute/import source or discard provenance.
    """
    stripped = raw.strip()
    if not stripped:
        raise ValueError("Empty response")
    try:
        ast.parse(stripped)
    except SyntaxError:
        pass
    else:
        return stripped, "raw_python"

    blocks = []
    opened = None
    lines = []
    for line in raw.splitlines():
        marker = re.fullmatch(r" {0,3}(`{3,}|~{3,})([^\r\n]*)", line)
        if opened is None:
            if marker:
                fence, label = marker.groups()
                opened = (fence, label.strip().lower())
                lines = []
        elif (marker and marker[1][0] == opened[0][0]
              and len(marker[1]) >= len(opened[0])
              and not marker[2].strip()):
            blocks.append((opened[1], "\n".join(lines)))
            opened = None
        else:
            lines.append(line)
    if opened is not None:
        raise ValueError("Unclosed code fence; incomplete response")
    if len(blocks) > 1:
        raise ValueError("Multiple code fences; ambiguous response")
    if not blocks:
        raise ValueError("Expected raw Python or one closed Python code fence")
    label, source = blocks[0]
    if label not in ("", "python", "python3", "py"):
        raise ValueError("Only a Python-labeled or unlabeled code fence is accepted")
    source = source.strip()
    if not source:
        raise ValueError("Empty Python code fence")
    ast.parse(source)
    return source, "single_python_fence"


def validate_source(source: str) -> None:
    tree = ast.parse(source)
    classes = [node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "ModelNew"]
    if len(classes) != 1 or not any(
            isinstance(node, ast.FunctionDef) and node.name == "forward"
            for node in classes[0].body):
        raise ValueError("Expected exactly one top-level ModelNew.forward")


from training.drkernel_poc_contract import load, regular, sha
from training.drkernel_poc_eval import load_generation, read_train

NATIVE_TASK = {
    "drkernel_7665_nanmask": "drkernel_7665_nanmask",
    "stateful_affine": "stateful_affine",
    "drkernel_5520_topk_softplus": "drkernel_5520_topk_softplus",
}
MAX_SOURCE_BYTES = 1_000_000


def extract_exact(raw: bytes) -> tuple[bytes, str]:
    """Only source normalization is strip/one terminal newline, like drkernel.py."""
    if not raw or len(raw) > MAX_SOURCE_BYTES:
        raise ValueError("Empty or oversize response")
    text = raw.decode("utf-8")
    src, extraction = extract_response(text)   # pure text / AST, no import
    validate_source(src)                        # pure AST, no execution
    encoded = (src + "\n").encode("utf-8")
    if len(encoded) > MAX_SOURCE_BYTES:
        raise ValueError("Extracted candidate too large")
    return encoded, extraction


def stage(args):
    if args.split not in ("dev", "final"):
        raise ValueError("Only frozen development or final task definitions")
    audit, rows = load(args.dataset, require_budget=not args.feasibility)
    report, report_sha = read_train(args.trained_run, audit)
    if args.feasibility and audit["schema_version"] != "pynova_modelnew_correctness_sft_delivery_v1":
        raise ValueError("Feasibility staging is only valid for Dataset PR53")
    if args.split == "final":
        from training.drkernel_poc_eval import selection_valid
        if args.dev_selection is None:
            raise ValueError("Frozen final tasks require DEV selection")
        selection_valid(args.dev_selection, audit, report)
    by_task = {item["task_id"]: item for item in rows[args.split]}
    if args.task_id not in by_task or args.task_id not in NATIVE_TASK:
        raise ValueError("Task is not a registered frozen native contract")
    row = by_task[args.task_id]
    generated, results_sha = load_generation(
        args.generations, args.split, args.arm,
        audit, report, report_sha, rows[args.split],
    )
    result = generated[args.task_id]
    if result.get("status") != "structural_pass":
        raise ValueError(
            f"Unusable generation status: {result.get('status')}. "
            "Record structural/compile failure; do not invent a native run."
        )
    raw = regular(args.generations / "responses" /
                  (args.task_id.replace(":", "-") + ".txt"), MAX_SOURCE_BYTES)
    candidate, method = extract_exact(raw)
    meta = {
        "version": "pynova_drkernel_poc_native_stage_v1",
        "status": "staged_not_approved_not_executed",
        "split": args.split,
        "arm": args.arm,
        "task_id": args.task_id,
        "native_task": NATIVE_TASK[args.task_id],
        "dataset_manifest_sha256": audit["manifest_sha256"],
        "heldout_dataset_split_sha256": audit["split_sha256"][args.split],
        "heldout_native_contract_sha256": row["evaluation_contract_sha256"],
        "full_train_report_sha256": report_sha,
        "adapter_sha256": report["adapter_sha256"],
        "generation_results_sha256": results_sha,
        "prompt_sha256": row["prompt_sha256"],
        "original_raw_response_sha256": sha(raw),
        "extraction": method,
        "exact_candidate_sha256": sha(candidate),
        "source_extracted_without_repair": True,
        "candidate_bytes_are_extracted_source_plus_terminal_newline": True,
        "candidate_execution_authorized": False,
        "candidate_executed": False,
        "benchmark_executed": False,
        "training_eligible": False,
        "feasibility_only": bool(args.feasibility),
        "instructions": (
            "Inspect candidate.py; use Dataset PR53's existing "
            "python -m autokernel.native_runner inspect/approve/evaluate "
            "with the exact source and pinned image IDs. "
            "Approval is source-specific and not implied by this staging."
        ),
    }
    out = args.output
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise ValueError("Output must be a new directory; preserve originals")
    out.mkdir()
    for name, data in (
            ("candidate.py", candidate),
            ("original_response.txt", raw),
            ("stage.json", (json.dumps(meta, sort_keys=True, indent=2,
                                     allow_nan=False) + "\n").encode("utf-8"))):
        with (out / name).open("xb") as f:
            f.write(data)
    print(json.dumps({"staged": str(out),
                      "raw_response_sha256": meta["original_raw_response_sha256"],
                      "native_candidate_sha256": meta["exact_candidate_sha256"],
                      "candidate_execution_authorized": False,
                      "candidate_executed": False}, indent=2, sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--trained-run", required=True, type=Path)
    parser.add_argument("--generations", required=True, type=Path)
    parser.add_argument("--split", choices=("dev", "final"), required=True)
    parser.add_argument("--arm", choices=("base", "adapter"), required=True)
    parser.add_argument("--task-id", choices=tuple(NATIVE_TASK), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dev-selection", type=Path)
    parser.add_argument("--feasibility", action="store_true")
    stage(parser.parse_args(argv))


if __name__ == "__main__":
    main()

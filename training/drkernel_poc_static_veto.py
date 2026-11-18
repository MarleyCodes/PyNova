"""CPU-only exact-source static safety veto for the first paired DEV generation.

This is *not* a GPU correctness result and does NOT run/import generated
source. A narrowly scoped AST witness plus the two source SHA identities
establish an unsafe multidimensional pointer index for the frozen DEV task.
Every other candidate is unclassified and must use a separate reviewed path.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from training.drkernel_poc_contract import load, regular, json_object, sha
from training.drkernel_poc_eval import ARMS, load_generation, read_train
from training.drkernel_poc_stage import extract_exact

SCHEMA = "pynova_drkernel_poc_static_safety_veto_v1"
TASK = "drkernel_7665_nanmask"
KNOWN_SOURCES = {
    "base": "e8a0a03e7aebfe8f57be19d0d61a598b745a97f04c690849a4a2f734ade9aa0a",
    "adapter": "68a4e6b618c0cfefe94928e1f72550e7895a008417ea91703044576f10040c2a",
}
REASON = "flattened_multidim_stride0_out_of_bounds"
WITNESS = {
    "frozen_contract_input_shape": [2, 3],
    "contiguous_stride0": 3,
    "numel": 6,
    "last_logical_offset": 5,
    "computed_pointer_offset": 15,
    "last_valid_contiguous_storage_offset": 5,
    "proof": "offs=5 < n=6 but offs*x.stride(0)=15 >= 6",
}


def is_name(expr, name):
    return isinstance(expr, ast.Name) and expr.id == name


def matches_index(node):
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return False
    if not is_name(node.targets[0], "idx"):
        return False
    mul = node.value
    return (isinstance(mul, ast.BinOp) and isinstance(mul.op, ast.Mult)
            and is_name(mul.left, "offs") and is_name(mul.right, "x_stride"))


def loads_index(node):
    if not isinstance(node, ast.Call):
        return False
    if not (isinstance(node.func, ast.Attribute)
            and is_name(node.func.value, "tl") and node.func.attr == "load"
            and node.args):
        return False
    ptr = node.args[0]
    return (isinstance(ptr, ast.BinOp) and isinstance(ptr.op, ast.Add)
            and is_name(ptr.left, "x_ptr") and is_name(ptr.right, "idx"))


def masks_logical_offsets(node):
    if not isinstance(node, ast.Assign) or len(node.targets) != 1:
        return False
    if not is_name(node.targets[0], "mask"):
        return False
    comparison = node.value
    return (isinstance(comparison, ast.Compare) and
            is_name(comparison.left, "offs") and
            len(comparison.ops) == 1 and
            isinstance(comparison.ops[0], ast.Lt) and
            len(comparison.comparators) == 1 and
            is_name(comparison.comparators[0], "n_elements"))


def has_stride0_arg(node):
    return (isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "stride"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in ("x", "x_contig")
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and type(node.args[0].value) is int
            and node.args[0].value == 0)


def evidence_from_ast(source: bytes) -> dict:
    """Recognize only the witnessed pointer formula, not all unsafe kernels."""
    tree = ast.parse(source.decode("utf-8"))
    jit = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef):
            continue
        is_jit = any(isinstance(d, ast.Attribute)
                     and is_name(d.value, "triton") and d.attr == "jit"
                     for d in fn.decorator_list)
        if not is_jit:
            continue
        nodes = list(ast.walk(fn))
        if not (any(matches_index(n) for n in nodes)
                and any(loads_index(n) for n in nodes)
                and any(masks_logical_offsets(n) for n in nodes)):
            continue
        # The logical mask protects offs<n, not the multiplied pointer.
        jit.append(fn)
    models = [node for node in tree.body if isinstance(node, ast.ClassDef)
              and node.name == "ModelNew"]
    if len(models) != 1:
        raise ValueError("ModelNew class identity not unique")
    forward = next((n for n in models[0].body
                    if isinstance(n, ast.FunctionDef) and n.name == "forward"), None)
    if forward is None:
        raise ValueError("ModelNew.forward missing")
    def launch_name(call):
        if not isinstance(call, ast.Call):
            return None
        # Triton JIT invokes as kernel[(grid,)](args...), i.e. ast.Subscript.
        callee = call.func
        if isinstance(callee, ast.Subscript):
            callee = callee.value
        return callee.id if isinstance(callee, ast.Name) else None

    calls = [
        (fn, node) for fn in jit for node in ast.walk(forward)
        if launch_name(node) == fn.name
        and any(has_stride0_arg(arg) for arg in node.args)
    ]
    if len(calls) != 1:
        raise ValueError("No unique evidence of the exact unsafe Triton launch")
    fn, invocation = calls[0]
    if not (WITNESS["computed_pointer_offset"]
            > WITNESS["last_valid_contiguous_storage_offset"]):
        raise ValueError("Static witness is not out of bounds")
    return {
        "rule_id": REASON,
        "kernel_name": fn.name,
        "kernel_source_line": fn.lineno,
        "launch_source_line": invocation.lineno,
        "witness": WITNESS,
        "gpu_executed": False,
        "candidate_compiled": False,
        "result_origin": "independent_training_static_source_review",
    }


def verify_stage(stage: Path, arm: str, original: dict, contract_sha: str,
                 split: str = "dev") -> tuple[bytes, dict, str]:
    stage_raw = regular(stage / "stage.json", 200000)
    meta = json_object(stage_raw)
    raw = regular(stage / "original_response.txt", 1000000)
    candidate = regular(stage / "candidate.py", 1000000)
    extracted, _ = extract_exact(raw)
    if (meta.get("version") != "pynova_drkernel_poc_native_stage_v1"
            or meta.get("status") != "staged_not_approved_not_executed"
            or meta.get("split") != split or meta.get("arm") != arm
            or meta.get("task_id") != TASK
            or meta.get("original_raw_response_sha256") != sha(raw)
            or meta.get("exact_candidate_sha256") != sha(candidate)
            or meta.get("heldout_native_contract_sha256") != contract_sha
            or meta.get("candidate_executed") is not False
            or meta.get("candidate_execution_authorized") is not False
            or meta.get("training_eligible") is not False
            or candidate != extracted
            or sha(raw) != original["response_sha256"]
            or meta.get("prompt_sha256") != original["prompt_sha256"]):
        raise ValueError("Static-review staged source/provenance changed")
    if sha(candidate) != KNOWN_SOURCES[arm]:
        raise ValueError("Not the previously reviewed exact DEV candidate source")
    return candidate, evidence_from_ast(candidate), sha(stage_raw)


def make_receipt(arm: str, original: dict, contract_sha: str,
                 candidate: bytes, analysis: dict, stage_sha: str):
    return {
        "schema_version": SCHEMA,
        "split": "dev", "task_id": TASK, "arm": arm,
        "status": "static_safety_rejection",
        "raw_response_sha256": original["response_sha256"],
        "prompt_sha256": original["prompt_sha256"],
        "extracted_candidate_sha256": sha(candidate),
        "evaluation_contract_sha256": contract_sha,
        "stage_metadata_sha256": stage_sha,
        "analysis": analysis,
        "cases_attempted": 0,
        "gpu_executed": False,
        "candidate_compiled": False,
        "gpu_correctness_verified": False,
        "source_correctness_repaired": False,
        "classification": "pre_execution_safety_veto_not_a_gpu_test_result",
    }


def record(args):
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("Static outcome requires a new immutable evidence directory")
    audit, splits = load(args.dataset, require_budget=False)
    if (audit.get("schema_version") != "pynova_modelnew_correctness_sft_delivery_v1"
            or audit["split_counts"] != {"train": 1, "dev": 1, "final": 2}):
        raise ValueError("Veto applies only to Dataset's current 1/1/2 feasibility cohort")
    train, train_sha = read_train(args.trained_run, audit)
    contracts = {r["task_id"]: r["evaluation_contract_sha256"]
                 for r in splits["dev"]}
    contract = contracts[TASK]
    files = {"base": (args.base, args.stage_base),
             "adapter": (args.adapter, args.stage_adapter)}
    receipts = []
    for arm, (generated, stage) in files.items():
        rows, _ = load_generation(
            generated, "dev", arm, audit, train, train_sha, splits["dev"])
        original = rows[TASK]
        if original.get("status") != "structural_pass":
            raise ValueError("Expected complete structurally valid response")
        candidate, analysis, stage_sha = verify_stage(
            stage, arm, original, contract)
        receipts.append(make_receipt(arm, original, contract,
                                     candidate, analysis, stage_sha))

    args.output.mkdir()
    result_rows = []
    for proof in receipts:
        arm = proof["arm"]
        name = f"static-veto-{arm}.json"
        serialized = (json.dumps(proof, sort_keys=True, indent=2,
                                 allow_nan=False) + "\n").encode("utf-8")
        with (args.output / name).open("xb") as f:
            f.write(serialized)
        result_rows.append({
            "task_id": TASK, "arm": arm,
            "status": "static_safety_rejection",
            "response_sha256": proof["raw_response_sha256"],
            "prompt_sha256": proof["prompt_sha256"],
            "evaluation_contract_sha256": contract,
            "receipt_file": name,
            "receipt_sha256": sha(serialized),
        })
    with (args.output / "results.jsonl").open("x") as f:
        for line in result_rows:
            f.write(json.dumps(line, sort_keys=True) + "\n")
    print(json.dumps({
        "status": "static_review_complete_no_gpu_execution",
        "task": TASK,
        "outcomes": {x["arm"]: x["status"] for x in result_rows},
        "results": str(args.output / "results.jsonl"),
        "gpu_executed": False,
        "model_improvement_claimed": False,
    }, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--trained-run", required=True, type=Path)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--adapter", required=True, type=Path)
    p.add_argument("--stage-base", required=True, type=Path)
    p.add_argument("--stage-adapter", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    record(p.parse_args(argv))


if __name__ == "__main__":
    main()

"""Record the first PyNova SFT FINAL cohort without executing generated source.

Only the exactly pinned 2026-11-18 1/1/2 feasibility pilot is supported.
All four outcomes are non-execution findings. This is *not* Dataset GPU
correctness evidence, a GPU execution receipt, or a population-level score.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path

from training.drkernel_poc_contract import load, regular, sha, json_object
from training.drkernel_poc_eval import load_generation, read_train, selection_valid
from training.drkernel_poc_stage import extract_exact

VERSION = "pynova_drkernel_first_final_nonexecution_review_v1"
TASKS = ("stateful_affine", "drkernel_5520_topk_softplus")
EXPECTED = {
    ("base", "stateful_affine"): (
        "structural_pass",
        "c26695fb94dd37b2099a24d3f0335398f4e836bd9c5e05e362b706a6b5b8fa01",
    ),
    ("adapter", "stateful_affine"): (
        "missing_unique_ModelNew",
        "a3ca60ad8fa72d4b1d91c02b9502743202812ff3964e8de4ab12a288aefd1010",
    ),
    ("base", "drkernel_5520_topk_softplus"): (
        "token_limit",
        "81142f505b7bdfc1de5075330243dc3a2d45b4a26bf1e3754d23d71563a58687",
    ),
    ("adapter", "drkernel_5520_topk_softplus"): (
        "token_limit",
        "b9c2045f88468e1ead539b219d7035e58871e5f746815ad57c1a652458185094",
    ),
}
EXTRACTED_BASE_SOURCE_SHA = (
    "776ab7c38d113f1d8ad49dc4cd616fca8337ccd2ef53d44d0835e2e04dd2afde"
)
REASON = "direct_call_of_triton_jit_kernel_without_launch_grid"


def is_name(n, value):
    return isinstance(n, ast.Name) and n.id == value


def invalid_triton_launch(source: bytes):
    """Tightly scoped AST witness for *this* frozen source, not a general linter."""
    tree = ast.parse(source.decode("utf-8"))
    kernels = [
        fn for fn in ast.walk(tree)
        if isinstance(fn, ast.FunctionDef)
        and fn.name == "_scale_bias_kernel"
        and any(isinstance(d, ast.Attribute)
                and is_name(d.value, "triton") and d.attr == "jit"
                for d in fn.decorator_list)
    ]
    if len(kernels) != 1:
        raise ValueError("Missing or ambiguous frozen Triton JIT")
    kernel = kernels[0]
    ncols = next((a for a in kernel.args.args if a.arg == "n_cols"), None)
    if ncols is None or ncols.annotation is not None:
        raise ValueError("Frozen n_cols runtime argument mismatch")
    uses_dynamic_range = any(
        isinstance(c, ast.Call)
        and isinstance(c.func, ast.Attribute)
        and is_name(c.func.value, "tl") and c.func.attr == "arange"
        and len(c.args) == 2 and is_name(c.args[1], "n_cols")
        for c in ast.walk(kernel)
    )
    if not uses_dynamic_range:
        raise ValueError("Frozen invalid tl.arange witness disappeared")
    models = [n for n in tree.body
              if isinstance(n, ast.ClassDef) and n.name == "ModelNew"]
    if len(models) != 1:
        raise ValueError("Expected frozen ModelNew")
    forwards = [n for n in models[0].body
                if isinstance(n, ast.FunctionDef) and n.name == "forward"]
    if len(forwards) != 1:
        raise ValueError("Expected frozen forward method")
    direct = [
        n for n in ast.walk(forwards[0]) if isinstance(n, ast.Call)
        and is_name(n.func, "_scale_bias_kernel")
    ]
    launched = [
        n for n in ast.walk(forwards[0])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Subscript)
        and is_name(n.func.value, "_scale_bias_kernel")
    ]
    if len(direct) != 1 or launched:
        raise ValueError("Not the frozen direct-call failure")
    return {
        "reason": REASON,
        "direct_call_source_line": direct[0].lineno,
        "jit_def_source_line": kernel.lineno,
        "additional_untested_issue": "tl.arange_uses_non_constexpr_n_cols",
        "prediction": "Python/Triton runtime rejection before GPU kernel launch",
        "prediction_not_observed_execution": True,
        "source_executed": False,
    }


def record(args):
    audit, splits = load(args.dataset, require_budget=False)
    if (audit.get("schema_version") != "pynova_modelnew_correctness_sft_delivery_v1"
            or audit.get("split_counts") !=
            {"train": 1, "dev": 1, "final": 2}):
        raise ValueError("Only frozen 1/1/2 dataset feasibility cohort permitted")
    train, train_sha = read_train(args.trained_run, audit)
    selection = selection_valid(args.dev_selection, audit, train)
    if selection["selected_arm"] != "base":
        raise ValueError("Frozen DEV selection changed")
    if set(r["task_id"] for r in splits["final"]) != set(TASKS):
        raise ValueError("Frozen FINAL tasks changed")
    manifest_by_uid = {r["task_id"]: r for r in splits["final"]}
    generated = {}
    generation_sha = {}
    for arm, path in (("base", args.base), ("adapter", args.adapter)):
        generated[arm], generation_sha[arm] = load_generation(
            path, "final", arm, audit, train, train_sha, splits["final"])

    outcomes = []
    for uid in TASKS:
        for arm in ("base", "adapter"):
            row = generated[arm][uid]
            blob = regular(
                (args.base if arm == "base" else args.adapter)
                / "responses" / (uid + ".txt"), 1024 * 1024)
            if (row.get("status"), sha(blob)) != EXPECTED[(arm, uid)]:
                raise ValueError("Frozen FINAL generation status/source changed")
            if row.get("generated_code_executed") is not False:
                raise ValueError("Unexpected generated source execution")
            outcome = {
                "task_id": uid,
                "arm": arm,
                "prompt_sha256": row["prompt_sha256"],
                "evaluation_contract_sha256": row["evaluation_contract_sha256"],
                "raw_response_sha256": row["response_sha256"],
                "model_generation_status": row["status"],
                "source_execution_performed": False,
                "gpu_correctness_verified": False,
                "training_eligible": False,
            }
            if (arm, uid) == ("base", "stateful_affine"):
                stage = args.stage_base
                metadata = json_object(regular(stage / "stage.json", 200000))
                saved_raw = regular(stage / "original_response.txt", 1024*1024)
                source = regular(stage / "candidate.py", 1024*1024)
                extracted, _ = extract_exact(saved_raw)
                if (saved_raw != blob or source != extracted
                        or sha(source) != EXTRACTED_BASE_SOURCE_SHA
                        or metadata.get("version") !=
                        "pynova_drkernel_poc_native_stage_v1"
                        or metadata.get("split") != "final"
                        or metadata.get("arm") != "base"
                        or metadata.get("task_id") != "stateful_affine"
                        or metadata.get("exact_candidate_sha256") != sha(source)
                        or metadata.get("original_raw_response_sha256") != sha(blob)
                        or metadata.get("prompt_sha256") != row["prompt_sha256"]
                        or metadata.get("heldout_native_contract_sha256") !=
                        row["evaluation_contract_sha256"]
                        or metadata.get("candidate_executed") is not False
                        or metadata.get("candidate_execution_authorized") is not False):
                    raise ValueError("Frozen staged FINAL source identity invalid")
                outcome["status"] = "static_invalid_triton_launch"
                outcome["candidate_sha256"] = sha(source)
                outcome["stage_metadata_sha256"] = sha(regular(stage / "stage.json"))
                outcome["static_source_review"] = invalid_triton_launch(source)
            else:
                # Token limit / missing class are generation-level outcomes,
                # not compiler tests or GPU execution failures.
                outcome["status"] = row["status"]
                outcome["classification"] = "generation_failed_before_executable_candidate"
            outcomes.append(outcome)

    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("Write only to a fresh immutable report path")
    statuses = Counter(x["status"] for x in outcomes)
    result = {
        "schema_version": VERSION,
        "split": "final",
        "feasibility_only": True,
        "dataset_manifest_sha256": audit["manifest_sha256"],
        "training_report_sha256": train_sha,
        "adapter_sha256": train["adapter_sha256"],
        "dev_selection_sha256": sha(regular(args.dev_selection, 200000)),
        "dev_selected_arm": "base",
        "final_used_for_training_or_checkpoint_selection": False,
        "frozen_generation_results_sha256": generation_sha,
        "outcomes": outcomes,
        "counts": dict(statuses),
        "parent_tasks": 2,
        "model_responses": 4,
        "gpu_executed_cases": 0,
        "gpu_verified_successes": 0,
        "non_execution_outcomes_only": True,
        "cannot_claim_observed_gpu_correctness_failure": True,
        "cannot_claim_model_generalization": True,
        "adapter_improvement_demonstrated": False,
        "classification": "source_review_and_generation_failures_only",
        "note": (
            "This source-review report is not independent Dataset GPU "
            "correctness evidence. It records no compiled/generated kernel "
            "execution and makes no numerical correctness or speed claims."
        ),
    }
    with args.output.open("x") as f:
        f.write(json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n")
    print(json.dumps({
        "status": "final_non_execution_review_recorded",
        "outcome_counts": dict(statuses),
        "gpu_executed_cases": 0,
        "adapter_improvement_demonstrated": False,
        "report_file": str(args.output),
    }, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--trained-run", type=Path, required=True)
    p.add_argument("--dev-selection", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--stage-base", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    record(p.parse_args(argv))


if __name__ == "__main__":
    main()

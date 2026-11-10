"""Summarize v0.35 external, review-gated GPU evaluation receipts.

Reads only first independent Docker evaluation for each predeclared model/task.
Never executes generated code, never fabricates missing observations or rewards.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from training.v35_compare import read_json, sha_bytes


def summarize(root):
    root = Path(root)
    manifest = read_json(root / "manifest.json")
    if manifest.get("version") != "v35_base_adapter_generation_v1":
        raise ValueError("Unknown experiment version")
    valid_tasks = set(manifest["task_ids"])
    results = []
    for path in sorted((root / "outputs").glob("*/*/result.json")):
        row = read_json(path)
        if (row.get("task") not in valid_tasks or
                row.get("model") not in ("base", "adapted")
                or path.parts[-3:-1] != (row["task"], row["model"])):
            raise ValueError("An output belongs to a different task or model")
        source = path.parent / "candidate.py"
        if source.is_symlink() or not source.is_file():
            raise ValueError("Missing generated source snapshot")
        if sha_bytes(source.read_bytes()) != row["source_sha256"]:
            raise ValueError("Generated source changed since scoring manifest")
        status = "no_reviewable_candidate"
        tests_passed = False
        geomean = None
        reviews = 0
        run_dir = row.get("reviewable_run")
        if run_dir is not None:
            folder = Path(run_dir)
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError("Invalid recorded review directory")
            if sha_bytes((folder / "attempt-001.py").read_bytes()) != row["source_sha256"]:
                raise ValueError("Approved snapshot hash differs from recorded model output")
            journal = folder / "experiment_records.jsonl"
            if journal.is_file():
                lines = journal.read_text(encoding="utf8").splitlines()
                if lines:
                    records = [json.loads(x) for x in lines]
                    for receipt in records:
                        if (receipt.get("task_id") != row["task"]
                                or receipt.get("source_sha256") != row["source_sha256"]):
                            raise ValueError("Wrong task or hash in GPU evaluation journal")
                    reviews = len(records)
                    # Pre-register first result, never pick a favorable retry.
                    receipt = records[0]
                    status = receipt.get("status", "invalid_receipt")
                    tests_passed = (
                        status == "evaluated"
                        and receipt.get("correctness", {}).get("passed") is True)
                    if tests_passed:
                        vals = []
                        for measure in receipt.get("benchmarks", []):
                            ratio = measure.get("speedup_vs_compiled")
                            if type(ratio) not in (float, int) or not math.isfinite(ratio) or ratio <= 0:
                                raise ValueError("Invalid benchmark ratio")
                            vals.append(ratio)
                        if not vals:
                            raise ValueError("Evaluation marked passed without benchmarks")
                        geomean = math.exp(sum(math.log(x) for x in vals) / len(vals))
                else:
                    status = "not_evaluated"
            else:
                status = "not_evaluated"
        results.append({
            "task": row["task"], "model": row["model"], "split": row["split"],
            "static_gate_passed": row["static"]["auto_kernel_static"],
            "status": status, "correct": tests_passed,
            "geomean_speedup_vs_torch_compile": geomean,
            "docker_evaluation_count": reviews,
            "source_sha256": row["source_sha256"],
        })
    models = {}
    for model in ("base", "adapted"):
        model_rows = [r for r in results if r["model"] == model]
        models[model] = {
            "generated": len(model_rows),
            "eligible_for_review": sum(r["static_gate_passed"] for r in model_rows),
            "correct": sum(r["correct"] for r in model_rows),
            "gpu_evaluated": sum(r["status"] in ("evaluated","correctness_failed",
                                              "candidate_load_failed") for r in model_rows),
            "not_evaluated_or_unavailable": sum(
                r["status"] in ("no_reviewable_candidate","not_evaluated")
                for r in model_rows),
        }
    comparable = []
    by_task = defaultdict(dict)
    for row in results:
        by_task[row["task"]][row["model"]] = row
    for task, pair in sorted(by_task.items()):
        if (len(pair) != 2 or not pair["base"]["correct"]
                or not pair["adapted"]["correct"]):
            continue
        a, b = pair["base"], pair["adapted"]
        comparable.append({
            "task": task, "base_vs_compiled": a["geomean_speedup_vs_torch_compile"],
            "adapted_vs_compiled": b["geomean_speedup_vs_torch_compile"],
            "exploratory_relative_gain": (
                b["geomean_speedup_vs_torch_compile"] /
                a["geomean_speedup_vs_torch_compile"]),
        })
    return {
        "version": "v35_gpu_score_v1", "model_results": models,
        "tasks_with_both_correct": comparable,
        "valid_gpu_supported_task_count": sum(
            bool(manifest["gpu_runner_supported"][t]) for t in valid_tasks),
        "all_gpu_supported_tasks_evaluated": all(
            len(by_task[t]) == 2 and all(
                x["status"] in ("evaluated","correctness_failed","candidate_load_failed")
                for x in by_task[t].values())
            for t in valid_tasks if manifest["gpu_runner_supported"][t]),
        "model_improvement_proven": False,
        "note": (
            "First-source GPU correctness is meaningful for attempted cases; "
            "no reliable performance claim from tiny/noisy paired-uncontrolled "
            "samples, and unsupported matmul tasks remain unverified. "
            "Do not convert these results into training rewards."),
        "per_candidate": results,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path)
    a = p.parse_args(argv)
    result = summarize(a.experiment)
    output = a.experiment / "gpu_score.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for model, stats in result["model_results"].items():
        print(f"{model}: {stats['correct']} correct, "
              f"{stats['gpu_evaluated']} GPU evaluated, "
              f"{stats['eligible_for_review']} reviewable source files")
    print("Both-model-correct tasks:", len(result["tasks_with_both_correct"]))
    print("GPU score details:", output)
    print("No demonstrated model advantage yet without adequate held-out tests.")


if __name__ == "__main__":
    main()

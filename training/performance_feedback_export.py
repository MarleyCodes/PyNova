"""Read-only, training-only paired GPU feedback export.

Includes verified hashes, recorded shape-wise paired ratios and noise flags,
but NEVER emits automatic training-preference labels. All paired outcomes are
provisional; independent replication and human curation remain necessary.
No generated Python is imported or executed here.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from autokernel.approval import inspect, verify
from autokernel.dataset import _jsonl, DatasetError, RUN_RE
from autokernel.paired_stats import summarise_rounds
from autokernel.task_catalog import (
    BY_ID, CATALOG_VERSION, EVALUATIONS, RESERVED_RL_HOLDOUT,
    paired_benchmark_profile,
)


def collect(runs_dir: Path):
    rows = []
    for run in sorted(Path(runs_dir).iterdir()):
        if not run.is_dir() or run.is_symlink() or not RUN_RE.fullmatch(run.name):
            continue
        records_path = run / "experiment_records.jsonl"
        for record in _jsonl(records_path):
            if record.get("record_type") != "paired_container_candidate_evaluation":
                continue
            task_id = record.get("task_id")
            task = BY_ID.get(task_id)
            if (task is None or task.split != "train"
                    or task_id in RESERVED_RL_HOLDOUT
                    or task_id not in EVALUATIONS or not task.runner_supported):
                continue
            if record.get("child_run_id") != run.name:
                continue
            parent_run = Path(runs_dir) / str(record.get("parent_run_id"))
            if not (parent_run.is_dir() and not parent_run.is_symlink()
                    and RUN_RE.fullmatch(parent_run.name)):
                continue
            try:
                parent = inspect(parent_run)
                child = inspect(run)
                parent_review = verify(parent_run)
                child_review = verify(run)
            except (ValueError, OSError):
                continue
            if (record.get("parent_sha256") != parent["sha256"]
                    or record.get("child_sha256") != child["sha256"]
                    or record.get("parent_sha256") != parent_review["source_sha256"]
                    or record.get("child_sha256") != child_review["source_sha256"]
                    or parent["request"]["task_id"] != task_id
                    or child["request"]["task_id"] != task_id):
                continue
            correct = record.get("correctness")
            if (record.get("status") != "evaluated" or
                    record.get("process_returncode") != 0 or
                    not isinstance(correct, dict) or correct.get("passed") is not True):
                continue
            profile = record.get("benchmark_profile", "default")
            try:
                expected, version = paired_benchmark_profile(task_id, profile)
            except ValueError:
                continue
            from autokernel.task_catalog import EVALUATION_VERSION
            counts = correct.get("tests_passed")
            minimum = len(EVALUATIONS[task_id].correctness_cases(task)) + len(expected)
            if (record.get("benchmark_profile_version") != version
                    or record.get("evaluation_version") != EVALUATION_VERSION
                    or not isinstance(counts, dict)
                    or any(type(counts.get(k)) is not int or counts[k] < minimum
                           for k in ("parent", "child"))
                    or not isinstance(record.get("benchmarks"), list)
                    or len(record["benchmarks"]) != len(expected)):
                continue
            summaries = []
            try:
                for measurement, shape in zip(record["benchmarks"], expected):
                    if (measurement.get("input_shape") != list(shape)
                            or measurement.get("input_size") != math.prod(shape)
                            or measurement.get("dtype") != task.dtype):
                        raise ValueError("Mismatched workload")
                    summary = summarise_rounds(measurement["paired_rounds"])
                    ratio = summary["paired_speedup_parent_over_child"]
                    if not math.isfinite(ratio) or ratio <= 0:
                        raise ValueError("Invalid timing ratio")
                    summaries.append({
                        "input_shape": list(shape),
                        "paired_speedup_parent_over_child": ratio,
                        "noise_gate_passed": summary["noise_gate_passed"],
                    })
            except (ValueError, TypeError, KeyError, IndexError):
                continue
            rows.append({
                "schema_version": 1, "catalog_version": CATALOG_VERSION,
                "record_type": "paired_gpu_feedback_provisional",
                "task_id": task_id, "split": "train",
                "parent_run_id": parent_run.name, "child_run_id": run.name,
                "parent_sha256": parent["sha256"], "child_sha256": child["sha256"],
                "record_sha256": hashlib.sha256(json.dumps(
                    record, sort_keys=True, separators=(",", ":"),
                    allow_nan=False).encode()).hexdigest(),
                "evaluation_version": record.get("evaluation_version"),
                "benchmark_profile": profile,
                "session": record.get("timestamp"),
                "gpu": record.get("worker_metadata", {}).get("gpu"),
                "shapes": summaries, "all_noise_gates_passed":
                    all(x["noise_gate_passed"] for x in summaries),
                "preference_training_eligible": False,
                "performance_superiority_proven": False,
                "note": "Provisional descriptive feedback, no automatic preference label.",
            })
    return rows


def export(runs_dir: Path, output: Path):
    output = Path(output)
    if output.is_symlink() or output.exists():
        raise ValueError("Feedback export already exists")
    rows = collect(runs_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    return {"sessions": len(rows), "tasks": len({x["task_id"] for x in rows}),
            "output": str(output), "unreviewed_preference_labels": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    try:
        print(json.dumps(export(args.runs_dir, args.output), indent=2))
    except (ValueError, OSError, DatasetError) as exc:
        p.exit(2, f"Feedback export refused: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

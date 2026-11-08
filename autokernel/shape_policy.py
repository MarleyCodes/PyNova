"""Offline, conservative shape-bucket policy fitting and held-out audit.

Consumes only exact-hash-reviewed paired GPU records. It does not import,
execute, approve, schedule or train on candidate source, and never emits a
runnable dispatcher. All conclusions are provisional.
"""

import argparse
import ast
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

from .approval import ApprovalError, inspect, verify
from .iterate import FeedbackError, _evaluation_records
from .paired_stats import InvalidMeasurements, summarise_rounds
from .records import now_utc
from .task_catalog import (
    EVALUATION_VERSION, PAIRED_PROFILE_VERSION, REDUCTION_TRAIN_PROFILE,
    REDUCTION_VALIDATION_PROFILE, SUM_TASK, paired_benchmark_profile,
)

POLICY_SCHEMA = 1
MIN_GAIN = 1.03
MIN_SHAPE_GAIN = 1.01
MAX_SHAPE_REGRESSION = 0.98
MAX_POLICY_BYTES = 131_072


class PolicyError(ValueError):
    pass


def width_bucket(shape: tuple[int, int]) -> int:
    width = shape[-1]
    if type(width) is not int or width <= 0:
        raise PolicyError("Expected positive reduction width")
    return 1 << (width - 1).bit_length()


def _warps(source: str) -> int:
    """Read an explicit launch parameter from source AST; never import it."""
    tree = ast.parse(source)
    wrappers = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "candidate"]
    if len(wrappers) != 1:
        raise PolicyError("Expected one candidate wrapper")
    values = [kw.value for call in ast.walk(wrappers[0]) if isinstance(call, ast.Call)
              for kw in call.keywords if kw.arg == "num_warps"]
    if len(values) != 1 or not isinstance(values[0], ast.Constant):
        raise PolicyError("Expected a single explicit integer warp count")
    value = values[0].value
    if type(value) is not int or value not in (1, 2, 4, 8, 16):
        raise PolicyError("Unrecognized warp count")
    return value


def _checked_run(path: Path) -> dict:
    details = inspect(path)
    approval = verify(path)
    if approval["source_sha256"] != details["sha256"]:
        raise PolicyError("Reviewed source identity changed")
    if details["request"]["task_id"] != SUM_TASK:
        raise PolicyError("The policy pilot only supports reduction_sum_001")
    details["warps"] = _warps(details["source"])
    return details


def _session_data(reference: dict, candidate: dict, profile: str) -> list[dict]:
    """Load and validate exact paired rounds, preserving session separation."""
    shapes, version = paired_benchmark_profile(SUM_TASK, profile)
    rows = _evaluation_records(candidate["run_dir"])
    sessions = []
    timestamps = set()
    hardware = set()
    for record in rows:
        if (record.get("record_type") != "paired_container_candidate_evaluation"
                or record.get("benchmark_profile") != profile
                or record.get("parent_sha256") != reference["sha256"]
                or record.get("child_sha256") != candidate["sha256"]):
            continue
        if (record.get("comparison_mode") != "shared_parent_siblings"
                or record.get("parent_run_id") != reference["run_dir"].name
                or record.get("child_run_id") != candidate["run_dir"].name
                or record.get("task_id") != SUM_TASK
                or record.get("status") != "evaluated"
                or record.get("evaluation_version") != EVALUATION_VERSION
                or type(record.get("benchmark_profile_version")) is not int
                or record["benchmark_profile_version"] != version
                or not isinstance(record.get("correctness"), dict)
                or record["correctness"].get("passed") is not True
                or not isinstance(record["correctness"].get("tests_passed"), dict)
                or any(type(record["correctness"]["tests_passed"].get(label)) is not int
                       or record["correctness"]["tests_passed"][label] < 10
                       for label in ("parent", "child"))
                or record.get("training_eligible") is not False
                or record.get("optimization_verified") is not False):
            raise PolicyError("Inconsistent paired evaluation metadata")
        stamp = record.get("timestamp")
        if not isinstance(stamp, str):
            raise PolicyError("Missing paired session timestamp")
        try:
            ts = datetime.fromisoformat(stamp)
        except ValueError as exc:
            raise PolicyError("Invalid paired session timestamp") from exc
        if ts.tzinfo is None or stamp in timestamps:
            raise PolicyError("Repeated or timezone-naive paired session timestamp")
        timestamps.add(stamp)
        gpu = record.get("worker_metadata", {}).get("gpu")
        image = record.get("image_id")
        if not isinstance(gpu, str) or not gpu or not isinstance(image, str) or not image:
            raise PolicyError("Missing paired session GPU/image metadata")
        hardware.add((gpu, image))
        benches = record.get("benchmarks")
        if not isinstance(benches, list) or len(benches) != len(shapes):
            raise PolicyError("Unexpected paired benchmark shape coverage")
        values = {}
        for row, shape in zip(benches, shapes):
            if (not isinstance(row, dict)
                    or row.get("input_shape") != list(shape)
                    or row.get("input_size") != math.prod(shape)
                    or row.get("dtype") != "float32"):
                raise PolicyError("Unexpected benchmark shape/dtype/size")
            try:
                stats = summarise_rounds(row.get("paired_rounds"))
            except InvalidMeasurements as exc:
                raise PolicyError("Invalid paired timing rounds") from exc
            values[shape] = {
                "ratio": stats["paired_speedup_parent_over_child"],
                "noise_gate": stats["noise_gate_passed"],
                "outcome": stats["outcome"],
            }
        sessions.append({"timestamp": stamp, "values": values,
                         "gpu": gpu, "image_id": image})
    if len(hardware) > 1:
        raise PolicyError("Cannot pool sessions from different GPU or Docker images")
    return sessions


def _evidence(sessions: list[dict], shapes: list[tuple[int, int]],
              min_repeats: int) -> dict:
    if len(sessions) < min_repeats:
        return {"eligible": False, "reason": "insufficient_session_repeats",
                "sessions": len(sessions)}
    per_shape = {}
    stable = True
    for shape in shapes:
        ratios = [s["values"][shape]["ratio"] for s in sessions]
        noise = [s["values"][shape]["noise_gate"] for s in sessions]
        stable = stable and all(noise)
        per_shape[f"{shape[0]}x{shape[1]}"] = {
            "median_speedup": statistics.median(ratios),
            "min_session_speedup": min(ratios),
            "noise_gate_all_sessions": all(noise),
        }
    speedups = [v["median_speedup"] for v in per_shape.values()]
    geometric_mean = math.exp(statistics.mean(math.log(v) for v in speedups))
    eligible = (
        stable and len(shapes) >= 2 and
        geometric_mean >= MIN_GAIN and
        all(v >= MIN_SHAPE_GAIN for v in speedups) and
        all(v["min_session_speedup"] >= 1 for v in per_shape.values())
    )
    return {
        "eligible": eligible,
        "reason": ("qualified_provisional" if eligible else
                   "noise_regression_insufficient_gain_or_shape_coverage"),
        "sessions": len(sessions),
        "geomean_speedup": geometric_mean,
        "per_shape": per_shape,
    }


def _save_new(output: Path, obj: dict):
    if output.is_symlink():
        raise PolicyError("Output may not be a symlink")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, allow_nan=False)
        handle.write("\n")


def fit(reference_run: Path, candidate_runs: list[Path], output: Path,
        min_repeats: int = 2) -> dict:
    if type(min_repeats) is not int or not 2 <= min_repeats <= 10:
        raise PolicyError("min_repeats must be between 2 and 10")
    if not candidate_runs or len(candidate_runs) > 8:
        raise PolicyError("Provide 1–8 explicitly reviewed candidate runs")
    reference = _checked_run(reference_run)
    candidates = [_checked_run(run) for run in candidate_runs]
    if len({c["sha256"] for c in candidates}) != len(candidates):
        raise PolicyError("Duplicate candidate source hashes")
    if any(c["sha256"] == reference["sha256"] or c["warps"] == reference["warps"]
           for c in candidates):
        raise PolicyError("Candidate must have a different warp count than reference")
    if len({c["warps"] for c in candidates}) != len(candidates):
        raise PolicyError("Candidate warp counts must be distinct")

    shapes, _ = paired_benchmark_profile(SUM_TASK, REDUCTION_TRAIN_PROFILE)
    grouped = {}
    for shape in shapes:
        grouped.setdefault(width_bucket(shape), []).append(shape)
    sessions = {c["warps"]: _session_data(reference, c, REDUCTION_TRAIN_PROFILE)
                for c in candidates}
    choices = {}
    bucket_evidence = {}
    for bucket, members in sorted(grouped.items()):
        entries = {str(reference["warps"]): {"eligible": True,
                                            "geomean_speedup": 1.0,
                                            "reason": "reference_fallback"}}
        for candidate in candidates:
            entries[str(candidate["warps"])] = _evidence(
                sessions[candidate["warps"]], members, min_repeats)
        qualified = [(int(warps), e["geomean_speedup"])
                     for warps, e in entries.items()
                     if int(warps) != reference["warps"] and e["eligible"]]
        selected = max(qualified, key=lambda x: x[1])[0] if qualified else reference["warps"]
        choices[str(bucket)] = selected
        bucket_evidence[str(bucket)] = {
            "training_shapes": [list(s) for s in members],
            "candidates": entries,
            "selected_warps": selected,
        }

    result = {
        "schema_version": POLICY_SCHEMA,
        "record_type": "provisional_warp_bucket_policy",
        "created_at": now_utc(), "task_id": SUM_TASK,
        "train_profile": REDUCTION_TRAIN_PROFILE,
        "validation_profile": REDUCTION_VALIDATION_PROFILE,
        "evaluation_version": EVALUATION_VERSION,
        "benchmark_profile_version": PAIRED_PROFILE_VERSION,
        "reference": {"run_id": reference["run_dir"].name,
                      "sha256": reference["sha256"], "warps": reference["warps"]},
        "candidates": [{"run_id": c["run_dir"].name, "sha256": c["sha256"],
                        "warps": c["warps"],
                        "training_sessions": len(sessions[c["warps"]])} for c in candidates],
        "required_repeats": min_repeats,
        "selection_gates": {
            "min_geomean_speedup": MIN_GAIN,
            "min_per_shape_median": MIN_SHAPE_GAIN,
            "min_per_shape_session": 1.0,
            "min_shapes_per_bucket": 2,
            "no_noisy_sessions": True,
        },
        "width_bucket_warps": choices,
        "bucket_evidence": bucket_evidence,
        "training_eligible": False, "policy_deployed": False,
        "held_out_validation_completed": False,
        "performance_verified": False,
    }
    _save_new(output, result)
    return result


def validate_held_out(policy_path: Path, reference_run: Path,
                      candidate_runs: list[Path], output: Path) -> dict:
    if policy_path.is_symlink() or not policy_path.is_file():
        raise PolicyError("Policy must be a regular file")
    with policy_path.open("rb") as handle:
        data = handle.read(MAX_POLICY_BYTES + 1)
    if len(data) > MAX_POLICY_BYTES:
        raise PolicyError("Policy file exceeds size limit")
    try:
        policy = json.loads(data)
    except (UnicodeError, ValueError) as exc:
        raise PolicyError("Invalid policy JSON") from exc
    if (not isinstance(policy, dict)
            or policy.get("schema_version") != POLICY_SCHEMA
            or policy.get("record_type") != "provisional_warp_bucket_policy"
            or policy.get("train_profile") != REDUCTION_TRAIN_PROFILE
            or policy.get("validation_profile") != REDUCTION_VALIDATION_PROFILE
            or policy.get("held_out_validation_completed") is not False
            or policy.get("policy_deployed") is not False):
        raise PolicyError("Not an unvalidated provisional policy")
    reference = _checked_run(reference_run)
    ref = policy.get("reference", {})
    if (ref.get("run_id") != reference["run_dir"].name
            or ref.get("sha256") != reference["sha256"]
            or ref.get("warps") != reference["warps"]):
        raise PolicyError("Policy reference does not match reviewed snapshot")
    candidates = [_checked_run(c) for c in candidate_runs]
    listed = policy.get("candidates")
    if not isinstance(listed, list) or len(candidates) != len(listed):
        raise PolicyError("Validation candidate identities differ from frozen policy: every original candidate source is required")
    found = {(c["run_dir"].name, c["sha256"], c["warps"]) for c in candidates}
    expected = {(c["run_id"], c["sha256"], c["warps"]) for c in listed}
    if found != expected or len(found) != len(candidates):
        raise PolicyError("Validation candidate identities differ from frozen policy")
    repeats = policy.get("required_repeats")
    if type(repeats) is not int or not 2 <= repeats <= 10:
        raise PolicyError("Invalid frozen repeat requirement")

    shapes, _ = paired_benchmark_profile(SUM_TASK, REDUCTION_VALIDATION_PROFILE)
    sessions = {c["warps"]: _session_data(reference, c, REDUCTION_VALIDATION_PROFILE)
                for c in candidates}
    rules = policy.get("width_bucket_warps")
    if not isinstance(rules, dict) or not rules:
        raise PolicyError("Missing frozen selection rules")
    permitted = {reference["warps"]} | {c["warps"] for c in candidates}
    if any(type(v) is not int or v not in permitted for v in rules.values()):
        raise PolicyError("Frozen rule selects an unknown warp count")
    results = []
    # Even a reference-fallback bucket needs fresh held-out correctness evidence.
    # Require complete repeated paired sessions for every candidate, not just
    # the candidate selected by the frozen policy.
    incomplete = any(len(sessions[c["warps"]]) < repeats for c in candidates)
    for shape in shapes:
        bucket = width_bucket(shape)
        selected = rules.get(str(bucket), reference["warps"])
        if selected == reference["warps"]:
            ratios = [1.0]
            status = "reference_fallback"
        else:
            data = sessions[selected]
            if len(data) < repeats:
                incomplete = True
                ratios = []
                status = "missing_repeated_validation_measurements"
            elif not all(s["values"][shape]["noise_gate"] for s in data):
                incomplete = True
                ratios = [s["values"][shape]["ratio"] for s in data]
                status = "noisy_validation_measurements"
            else:
                ratios = [s["values"][shape]["ratio"] for s in data]
                status = "measured_provisional"
        results.append({"shape": list(shape), "bucket": bucket,
                        "selected_warps": selected,
                        "speedup_vs_reference": statistics.median(ratios) if ratios else None,
                        "status": status})
    usable = [r["speedup_vs_reference"] for r in results if r["speedup_vs_reference"] is not None]
    complete = not incomplete and len(usable) == len(results)
    overall = math.exp(statistics.mean(math.log(v) for v in usable)) if complete else None
    worst = min(usable) if complete else None
    verdict = ("insufficient_validation" if not complete else
               "provisionally_favorable" if overall >= MIN_GAIN and worst >= MAX_SHAPE_REGRESSION else
               "provisionally_not_favorable")
    result = {
        "schema_version": POLICY_SCHEMA,
        "record_type": "held_out_warp_policy_report",
        "created_at": now_utc(), "task_id": SUM_TASK,
        "frozen_policy_file": str(policy_path),
        "reference_sha256": reference["sha256"],
        "training_profile": REDUCTION_TRAIN_PROFILE,
        "held_out_profile": REDUCTION_VALIDATION_PROFILE,
        "required_repeats": repeats,
        "shapes": results,
        "geomean_speedup_vs_reference": overall,
        "worst_shape_speedup_vs_reference": worst,
        "verdict": verdict,
        "policy_deployed": False, "training_eligible": False,
        "performance_verified": False,
        "independent_replication_required": True,
    }
    _save_new(output, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--reference-run", type=Path, required=True)
    fit_parser.add_argument("--candidate-runs", type=Path, nargs="+", required=True)
    fit_parser.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument("--min-repeats", type=int, default=2)
    val_parser = sub.add_parser("validate")
    val_parser.add_argument("--policy", type=Path, required=True)
    val_parser.add_argument("--reference-run", type=Path, required=True)
    val_parser.add_argument("--candidate-runs", type=Path, nargs="+", required=True)
    val_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.mode == "fit":
            result = fit(args.reference_run, args.candidate_runs,
                         args.output, args.min_repeats)
            print("Provisional width-bucket policy:", result["width_bucket_warps"])
            print("Validation not run; policy not deployed or training-eligible.")
        else:
            result = validate_held_out(args.policy, args.reference_run,
                                       args.candidate_runs, args.output)
            print("Held-out audit:", result["verdict"])
            print("Geomean speedup versus reference:",
                  result["geomean_speedup_vs_reference"])
            print("All findings remain provisional; no code deployed or trained.")
        print("Report:", args.output)
    except (PolicyError, ApprovalError, FeedbackError, OSError,
            InvalidMeasurements, SyntaxError, ValueError, TypeError) as exc:
        parser.exit(2, f"Offline policy analysis refused: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

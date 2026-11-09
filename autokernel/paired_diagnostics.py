"""v0.30: read-only paired-ratio diagnostics for reviewed GPU benchmark evidence.

This supplements (does not replace or silently revise) the pre-registered
v0.29 noise gates. Its exploratory thresholds were chosen AFTER inspecting
the v0.29 same-source control, so they are NOT confirmatory and must NOT be
used to validate a winner or create reinforcement-learning labels.

Never imports, compiles, executes, launches, approves, or rewards GPU code.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

from .approval import verify
from .paired_stats import InvalidMeasurements, ROUNDS, summarise_rounds
from .template_tuning import _checked_manifest, _sessions, _summarize_record

VERSION = "exploratory_paired_ratio_diagnostics_v1"
# These thresholds are diagnostic flags, not prospectively validated policy.
SELF_CONTROL_MAX_RATIO_ERROR = 0.05
MAX_ROUND_RATIO_SPREAD = 0.10


def _ratio_rounds(rounds):
    """Compute round-wise ratios using the exact paired_stats median convention."""
    if not isinstance(rounds, list) or len(rounds) != ROUNDS:
        raise InvalidMeasurements("Missing the prescribed nine paired rounds")
    # Reuse the full counterbalance, positive-value and log-ratio validation.
    legacy = summarise_rounds(rounds)
    ratios, parent, child = [], [], []
    for i, row in enumerate(rounds):
        order = row["order"]
        timings = row["timings_us"]
        p = statistics.median([value for label, value in zip(order, timings)
                               if label == "parent"])
        c = statistics.median([value for label, value in zip(order, timings)
                               if label == "child"])
        # summarise_rounds has already established positive finite samples.
        ratios.append(p / c)
        parent.append(p)
        child.append(c)
    if not all(math.isfinite(x) and x > 0 for x in ratios):
        raise InvalidMeasurements("Invalid or nonfinite within-round ratio")
    return legacy, ratios, parent, child


def diagnose_shape(benchmark, *, identical_source):
    """Diagnostic only: absolute drift vs within-round relative instability."""
    if not isinstance(benchmark, dict):
        raise ValueError("Missing paired benchmark")
    legacy, ratios, parent, child = _ratio_rounds(benchmark.get("paired_rounds"))
    median_ratio = statistics.median(ratios)
    span = max(ratios) / min(ratios) - 1.0
    max_deviation = max(abs(x / median_ratio - 1.0) for x in ratios)
    departures = [i + 1 for i, ratio in enumerate(ratios)
                  if abs(ratio - 1.0) > SELF_CONTROL_MAX_RATIO_ERROR]
    result = {
        "input_shape": benchmark.get("input_shape"),
        "input_size": benchmark.get("input_size"),
        "paired_median_speedup": round(median_ratio, 6),
        "paired_ratio_min": round(min(ratios), 6),
        "paired_ratio_max": round(max(ratios), 6),
        "paired_ratio_max_min_spread_pct": round(span * 100, 3),
        "max_within_round_deviation_from_paired_median_pct":
            round(max_deviation * 100, 3),
        "parent_median_us": round(statistics.median(parent), 6),
        "child_median_us": round(statistics.median(child), 6),
        "parent_absolute_relative_range_pct":
            round(legacy["parent_relative_range"] * 100, 3),
        "child_absolute_relative_range_pct":
            round(legacy["child_relative_range"] * 100, 3),
        "legacy_absolute_noise_gate_passed": legacy["noise_gate_passed"],
        "exploratory_relative_spread_warning": span > MAX_ROUND_RATIO_SPREAD,
        "all_round_ratios": [round(x, 6) for x in ratios],
    }
    if identical_source:
        result.update({
            "self_comparison_max_ratio_error_pct":
                round(max(abs(x - 1.0) for x in ratios) * 100, 3),
            "self_comparison_rounds_outside_5pct": departures,
            "exploratory_self_comparison_warning": bool(departures),
            "legacy_pass_but_relative_self_control_failed":
                legacy["noise_gate_passed"] and bool(departures),
        })
    else:
        result["exploratory_self_comparison_warning"] = None
    return result


def diagnose_session(row, *, identical_source, manifest):
    """Validate task/shape/correctness evidence first, then perform diagnostics."""
    parsed = _summarize_record(row, manifest)
    if parsed["status"] != "evaluated":
        return {"status": parsed["status"], "shapes": [],
                "no_optimization_claim": True}
    shape_rows = [
        diagnose_shape(bench, identical_source=identical_source)
        for bench in row["benchmarks"]
    ]
    return {
        "status": "evaluated",
        "timestamp": row["timestamp"],
        "gpu": parsed["gpu"],
        "image_id": parsed["image_id"],
        "shapes": shape_rows,
        "shape_count": len(shape_rows),
        "legacy_gate_passed_for_all_shapes":
            all(x["legacy_absolute_noise_gate_passed"] for x in shape_rows),
        "exploratory_relative_warning_for_any_shape":
            any(x["exploratory_relative_spread_warning"] for x in shape_rows),
        "exploratory_self_control_warning_for_any_shape":
            (any(x["exploratory_self_comparison_warning"] for x in shape_rows)
             if identical_source else None),
        "legacy_pass_but_self_control_failed_shape_count":
            (sum(x["legacy_pass_but_relative_self_control_failed"]
                 for x in shape_rows) if identical_source else None),
        "no_optimization_claim": True,
    }


def report(experiment):
    """Read existing v0.29 study data. Never re-rank v0.29 post hoc."""
    manifest, baseline, candidates = _checked_manifest(experiment)
    controls = _sessions(
        baseline["run_dir"], manifest=manifest,
        parent_hash=baseline["sha256"], child_hash=baseline["sha256"],
        child_run_id=baseline["run_dir"].name)
    checked_controls = [
        diagnose_session(row, identical_source=True, manifest=manifest)
        for row in controls
    ]
    candidates_out = []
    for candidate, path in candidates:
        sessions = _sessions(
            path, manifest=manifest, parent_hash=baseline["sha256"],
            child_hash=candidate["source_sha256"], child_run_id=path.name)
        if sessions:
            actual_approval = verify(path)
            if actual_approval["source_sha256"] != candidate["source_sha256"]:
                raise ValueError("Candidate source approval has changed")
        candidates_out.append({
            "run_id": candidate["run_id"],
            "config": candidate["config"],
            "sessions": [
                diagnose_session(row, identical_source=False, manifest=manifest)
                for row in sessions
            ],
        })
    count = sum(s["legacy_pass_but_self_control_failed_shape_count"] or 0
                for s in checked_controls if s["status"] == "evaluated")
    return {
        "version": VERSION, "study_manifest_version": manifest["version"],
        "task_id": manifest["task_id"],
        "baseline_sha256": baseline["sha256"],
        "existing_control_sessions": len(checked_controls),
        "controls": checked_controls, "candidates": candidates_out,
        "shapes_with_legacy_pass_but_relative_self_control_warning": count,
        "exploratory_thresholds": {
            "identical_source_max_absolute_ratio_error": SELF_CONTROL_MAX_RATIO_ERROR,
            "max_ratio_span_fraction": MAX_ROUND_RATIO_SPREAD,
        },
        "interpretation": "Retrospective diagnostic of existing runs. "
            "Relative warnings were defined after observing v0.29 control data.",
        "rules_updated_for_existing_study": False,
        "new_gpu_execution": False,
        "training_eligible": False,
        "optimization_verified": False,
        "next": "Use this evidence to preregister and validate a revised measurement "
                "protocol on NEW negative controls before tuning or model training.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(report(args.experiment), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

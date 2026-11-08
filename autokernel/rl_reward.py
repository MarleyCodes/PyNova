"""Versioned experimental RL rewards. Does not execute code or modify old records."""
import math
import statistics
from .paired_stats import summarise_rounds
from .task_catalog import SUM_TASK, paired_benchmark_profile

VERSION = "reduction_reward_pilot_v1_review_v1"
LEGACY_VERSION = "reduction_reward_pilot_v1"
PROFILE = "reduction-train-v2"


def reward(sessions, *, parent_hash, child_hash, static_failed=False,
           review_rejected=False):
    """None means abstain, not zero reward. Invalid or rejected source gets -1."""
    if static_failed and review_rejected:
        raise ValueError("A static failure cannot also be a manual review rejection")
    if static_failed:
        if sessions:
            raise ValueError("Static failure must not have GPU evidence")
        return {"version": VERSION, "value": -1.0, "reason": "static_rejection"}
    if review_rejected:
        if sessions:
            raise ValueError("Manually rejected source must never have GPU evidence")
        return {"version": VERSION, "value": -1.0, "reason": "manual_source_review_rejection"}
    if len(sessions) != 2:
        return {"version": VERSION, "value": None, "reason": "need_two_sessions"}
    stamps = set()
    hardware = set()
    for r in sessions:
        if (r.get("task_id") != SUM_TASK or r.get("benchmark_profile") != PROFILE
                or r.get("parent_sha256") != parent_hash
                or r.get("child_sha256") != child_hash
                or r.get("record_type") != "paired_container_candidate_evaluation"):
            raise ValueError("Reward evidence identity/profile mismatch")
        if r.get("status") in ("execution_failed", "worker_failed"):
            return {"version": VERSION, "value": None, "reason": "execution_or_reference_failure"}
        if r.get("benchmark_profile_version") != 2 or r.get("evaluation_version") != 1:
            raise ValueError("Reward version mismatch")
        stamps.add(r.get("timestamp"))
        hardware.add((r.get("image_id"), r.get("worker_metadata", {}).get("gpu")))
    if len(stamps) != 2 or None in stamps or len(hardware) != 1 or any(
            not all(v) for v in hardware):
        raise ValueError("Repeated sessions or inconsistent hardware")
    # Infrastructure errors and timeouts are abstentions, never guessed penalties.
    for r in sessions:
        c = r.get("correctness", {})
        if r.get("status") == "correctness_failed" and c.get("failed_candidate") == "child":
            return {"version": VERSION, "value": -1.0, "reason": "child_correctness_or_compile_failure"}
        if r.get("status") != "evaluated" or c.get("passed") is not True:
            return {"version": VERSION, "value": None, "reason": "execution_or_reference_failure"}
        if any(type(c.get("tests_passed", {}).get(k)) is not int or
               c["tests_passed"][k] < 22 for k in ("parent", "child")):
            raise ValueError("Incomplete correctness coverage")
    expected = [list(s) for s in paired_benchmark_profile(SUM_TASK, PROFILE)[0]]
    measurements = []
    for r in sessions:
        rows = r.get("benchmarks", [])
        if not isinstance(rows, list) or len(rows) != len(expected):
            raise ValueError("Incomplete training shape coverage")
        for row, shape in zip(rows, expected):
            if (not isinstance(row, dict)
                    or row.get("input_shape") != shape
                    or row.get("input_size") != math.prod(shape)
                    or row.get("dtype") != "float32"):
                raise ValueError("Training benchmark shape, size or dtype mismatch")
        measurements.append([summarise_rounds(x["paired_rounds"]) for x in rows])
    if not all(x["noise_gate_passed"] for rows in measurements for x in rows):
        return {"version": VERSION, "value": None, "reason": "noisy_timing"}
    ratios = [statistics.median([rows[i]["paired_speedup_parent_over_child"]
                                 for rows in measurements]) for i in range(len(expected))]
    gm = math.exp(statistics.mean(math.log(x) for x in ratios))
    worst = min(x["paired_speedup_parent_over_child"] for rows in measurements for x in rows)
    # Correctness credit is distinct from speed credit. Only repeatable broad
    # gains >=3% with no >2% per-shape regression earn a positive speed component.
    if gm >= 1.03 and worst >= .98:
        speed = min(.75, math.log(gm))
    elif gm <= 1/1.03:
        speed = max(-.75, math.log(gm))
    else:
        speed = 0.
    return {"version": VERSION, "value": .25 + speed, "reason": "correct_with_bounded_speed_component",
            "correctness_component": .25, "speed_component": speed,
            "geomean_ratio": gm, "worst_session_shape_ratio": worst,
            "provisional": True}

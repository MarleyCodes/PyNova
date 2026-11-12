"""v0.29: preregister a manual, paired, replicated trusted-template tuning study.

NEVER loads/imports generated candidate Python, executes GPU code, runs
Docker, approves a snapshot, or ranks a result without evidence. Reuses
existing approved hash-gated paired_runner and 9-round ABBA/BAAB protocol.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics

from .approval import inspect, verify
from .correctness_first import build_candidate
from .correctness_templates import SUPPORTED, check_parameters, render, VERSION as TEMPLATE_VERSION
from .dataset import _jsonl, RUN_RE
from .iterate import load_parent
from .paired_stats import summarise_rounds, InvalidMeasurements
from .records import now_utc
from .task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION, paired_benchmark_profile

VERSION = "trusted_template_paired_study_v1"
DEFAULT_PAIRS = ((128, 4), (512, 4), (1024, 4))
MIN_CANDIDATE_SESSIONS = 3
MIN_CONTROL_SESSIONS = 2
CONTROL_SHAPE_TOLERANCE = 1.05
CONTROL_GEOMEAN_TOLERANCE = 1.03
MIN_PRACTICAL_GAIN = 1.03


def _regular_json(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size > 128_000:
        raise ValueError(f"Missing, symlinked or oversized JSON: {p}")
    obj = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object")
    return obj


def _baseline(path):
    """Require a real reviewed, successful v0.28 template candidate."""
    details, latest, _ = load_parent(Path(path))
    if latest["status"] != "evaluated" or latest.get("process_returncode") != 0:
        raise ValueError("Baseline needs a successful independent GPU evaluation")
    task_id = details["request"]["task_id"]
    if task_id not in SUPPORTED:
        raise ValueError("Tuning requires one of the supported TRAIN template tasks")
    meta = _regular_json(details["run_dir"] / "constrained_provenance.json")
    if (meta.get("task_id") != task_id
            or meta.get("template_version") != TEMPLATE_VERSION
            or meta.get("source_sha256") != details["sha256"]
            or details["record"].get("source_kind") != "trusted_template_parameter_proposal"):
        raise ValueError("Baseline is not the intended v0.28 trusted template")
    params = meta.get("proposal")
    if not isinstance(params, dict) or set(params) != {"block_size", "num_warps"}:
        raise ValueError("Malformed baseline parameters")
    expected = render(task_id, **params)
    if details["source"].encode("utf-8") != expected.encode("utf-8"):
        raise ValueError("Baseline source no longer matches canonical trusted template")
    return details, latest, params


def configs_from_args(values, *, task_id, baseline):
    """Preregister a small set, before seeing paired candidate outcomes."""
    result = []
    values = values or [f"{block}:{warps}" for block, warps in DEFAULT_PAIRS]
    if len(values) > 6:
        raise ValueError("At most six candidate configurations per pilot")
    for value in values:
        if not isinstance(value, str) or value.count(":") != 1:
            raise ValueError("Config must be BLOCK:WARPS, e.g. 512:4")
        a, b = value.split(":")
        if not a.isdecimal() or not b.isdecimal():
            raise ValueError("Launch values must be positive decimal integers")
        params = check_parameters(task_id, int(a), int(b))
        if params == baseline:
            raise ValueError("Config matches baseline; use a distinct candidate")
        if params in result:
            raise ValueError("Repeated candidate configuration")
        result.append(params)
    return result


def study_plan(baseline, config_values=()):
    details, evaluated, params = _baseline(baseline)
    task = details["request"]["task_id"]
    planned = configs_from_args(config_values, task_id=task, baseline=params)
    expected_shapes, profile_version = paired_benchmark_profile(task, "default")
    return {
        "version": VERSION, "task_id": task, "benchmark_profile": "default",
        "benchmark_profile_version": profile_version,
        "baseline_run_id": details["run_dir"].name,
        "baseline_run_dir": str(details["run_dir"]),
        "baseline_source_sha256": details["sha256"],
        "baseline_parameters": params,
        "baseline_evaluation_timestamp": evaluated["timestamp"],
        "template_version": TEMPLATE_VERSION,
        "benchmark_shapes": [list(shape) for shape in expected_shapes],
        "candidates": planned,
        "required_candidate_sessions": MIN_CANDIDATE_SESSIONS,
        "required_control_sessions": MIN_CONTROL_SESSIONS,
        "gpu_executed_by_planner": False,
        "manual_review_required_for_every_variant": True,
        "training_eligible": False,
    }


def prepare(baseline, output, *, runs_dir, config_values=(), paired_study_id=None):
    """Write one checksummed study manifest and unapproved candidate snapshots."""
    out = Path(output)
    runs_dir = Path(runs_dir)
    if out.exists() or out.is_symlink() or not out.parent.is_dir() or out.parent.is_symlink():
        raise ValueError("Study directory must be new, with existing regular parent")
    if runs_dir.is_symlink() or (runs_dir.exists() and not runs_dir.is_dir()):
        raise ValueError("Unsafe run root")
    plan = study_plan(baseline, config_values)
    out.mkdir()
    rows = []
    try:
        for params in plan["candidates"]:
            source = render(plan["task_id"], **params)
            expected = hashlib.sha256(source.encode("utf-8")).hexdigest()
            # The existing v0.28 builder registers an unapproved SHA-256 snapshot,
            # without any Python import or Docker activity.
            from contextlib import redirect_stdout
            from io import StringIO
            with redirect_stdout(StringIO()):
                item = build_candidate(
                    task_id=plan["task_id"], proposal_text=json.dumps(params),
                    runs_dir=runs_dir, origin="v29_preregistered_parameter_grid",
                )
            if item["source_sha256"] != expected:
                raise ValueError("New candidate hash differs from pinned template")
            rows.append({
                "config": params, "run_dir": item["run_dir"],
                "run_id": Path(item["run_dir"]).name,
                "source_sha256": expected,
                "source_reviewed": False, "gpu_executed": False,
            })
        manifest = {
            **plan, "created_at": now_utc(),
            "candidates": rows,
            "selection_outcome": "pre_registered_before_paired_gpu_results",
            "comparison_protocol": "paired_cuda_graph_abba_v1",
            "control_protocol": "2 same-source parent=child sessions",
            "training_eligible": False,
            "optimization_verified": False,
        }
        if paired_study_id is not None:
            manifest["paired_study_id"] = paired_study_id
        manifest_bytes = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
        (out / "manifest.json").write_bytes(manifest_bytes)
        (out / "manifest.sha256").write_text(
            hashlib.sha256(manifest_bytes).hexdigest() + "\n", encoding="ascii")
    except BaseException:
        # Never erase created run folders (audit trail); leave a readable note.
        (out / "INCOMPLETE.txt").write_text(
            "Study creation failed. Some unapproved candidate runs may remain; "
            "do not treat this directory as a valid study.\n", encoding="utf-8")
        raise
    return manifest


def _checked_manifest(directory):
    p = Path(directory)
    manifest_path = p / "manifest.json"
    checksum_path = p / "manifest.sha256"
    manifest = _regular_json(manifest_path)
    if (checksum_path.is_symlink() or not checksum_path.is_file()
            or checksum_path.stat().st_size > 100):
        raise ValueError("Study manifest checksum missing, symlinked or oversized")
    digest = checksum_path.read_text(encoding="ascii").strip()
    if (len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest)
            or hashlib.sha256(manifest_path.read_bytes()).hexdigest() != digest):
        raise ValueError("Study manifest SHA-256 checksum differs")
    if (manifest.get("version") != VERSION
            or manifest.get("benchmark_profile") != "default"
            or manifest.get("selection_outcome") != "pre_registered_before_paired_gpu_results"):
        raise ValueError("Unrecognized template tuning experiment")
    baseline, evaluated, params = _baseline(manifest["baseline_run_dir"])
    if (manifest.get("task_id") != baseline["request"]["task_id"]
            or manifest.get("baseline_run_id") != baseline["run_dir"].name
            or manifest.get("baseline_source_sha256") != baseline["sha256"]
            or manifest.get("baseline_parameters") != params
            or manifest.get("baseline_evaluation_timestamp") != evaluated["timestamp"]
            or manifest.get("template_version") != TEMPLATE_VERSION):
        raise ValueError("Baseline identity or template version changed")
    if manifest.get("required_candidate_sessions") != MIN_CANDIDATE_SESSIONS or (
            manifest.get("required_control_sessions") != MIN_CONTROL_SESSIONS):
        raise ValueError("Study's pre-registered repetition policy changed")
    shapes, version = paired_benchmark_profile(manifest["task_id"], "default")
    if (manifest.get("benchmark_profile_version") != version
            or manifest.get("benchmark_shapes") != [list(x) for x in shapes]):
        raise ValueError("Study workload differs from trusted benchmark profile")
    candidates = manifest.get("candidates")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 6:
        raise ValueError("Invalid candidate list")
    expected_config = configs_from_args([
        f"{c['config']['block_size']}:{c['config']['num_warps']}" for c in candidates
    ], task_id=manifest["task_id"], baseline=params)
    verified = []
    for c, config in zip(candidates, expected_config):
        if c["config"] != config:
            raise ValueError("Candidate config differs")
        path = Path(c["run_dir"])
        if path.is_symlink() or not RUN_RE.fullmatch(path.name) or path.name != c["run_id"]:
            raise ValueError("Candidate run path is unsafe or inconsistent")
        item = inspect(path)
        if (item["sha256"] != c["source_sha256"]
                or item["request"]["task_id"] != manifest["task_id"]
                or item["record"]["source_kind"] != "trusted_template_parameter_proposal"
                or item["source"].encode("utf-8") != render(
                    manifest["task_id"], **config).encode("utf-8")):
            raise ValueError("Unapproved candidate source or task has changed")
        provenance = _regular_json(path / "constrained_provenance.json")
        if (provenance.get("source_sha256") != c["source_sha256"]
                or provenance.get("proposal") != config
                or provenance.get("template_version") != TEMPLATE_VERSION
                or provenance.get("source_origin") != "trusted_constant_template_not_model_python"
                or provenance.get("origin") != "v29_preregistered_parameter_grid"):
            raise ValueError("Candidate provenance differs from study")
        verified.append((c, path))
    if len({c["source_sha256"] for c, _ in verified}) != len(verified):
        raise ValueError("Duplicate candidate source hash")
    return manifest, baseline, verified


def _start_time(manifest):
    started = datetime.fromisoformat(manifest["created_at"])
    if started.tzinfo is None:
        raise ValueError("Study timestamp lacks timezone")
    return started


def _sessions(run_dir, *, manifest, parent_hash, child_hash, child_run_id):
    """Filter only in-window exact identity studies; refuse metadata inconsistencies."""
    records = _jsonl(Path(run_dir) / "experiment_records.jsonl")
    found = []
    for row in records:
        if (row.get("record_type") != "paired_container_candidate_evaluation"
                or row.get("paired_study_id") != manifest.get("paired_study_id")):
            continue
        if not (row.get("parent_sha256") == parent_hash
                and row.get("child_sha256") == child_hash
                and row.get("parent_run_id") == manifest["baseline_run_id"]
                and row.get("child_run_id") == child_run_id):
            continue
        ts = datetime.fromisoformat(row["timestamp"])
        if ts.tzinfo is None:
            raise ValueError("Paired record has timezone-naive timestamp")
        if ts < _start_time(manifest):
            continue
        profile_version = row.get("benchmark_profile_version")
        # A runner failure can occur before the worker identifies its profile.
        missing_failed_profile = (profile_version is None and
                                  row.get("status") in ("execution_failed", "worker_failed"))
        if (row.get("task_id") != manifest["task_id"]
                or row.get("benchmark_profile") != "default"
                or (profile_version != manifest["benchmark_profile_version"]
                    and not missing_failed_profile)
                or row.get("comparison_mode") != "ordinary_reviewed_pair"
                or row.get("parent_source_kind") != "trusted_template_parameter_proposal"
                or row.get("child_source_kind") != "trusted_template_parameter_proposal"
                or row.get("training_eligible") is not False
                or row.get("optimization_verified") is not False):
            raise ValueError("Paired measurement has inconsistent experimental identity")
        found.append(row)
    stamps = [x["timestamp"] for x in found]
    if len(stamps) != len(set(stamps)):
        raise ValueError("Duplicate paired measurement timestamps")
    return found


def _summarize_record(row, manifest):
    """Validate real paired evidence and recover shape-wise paired statistics."""
    if row.get("status") == "correctness_failed":
        correct = row.get("correctness", {})
        if (row.get("process_returncode") != 0
                or not isinstance(correct, dict) or correct.get("passed") is not False
                or row.get("benchmarks") != []
                or correct.get("failed_candidate") not in ("parent", "child")):
            raise ValueError("Malformed paired correctness failure evidence")
        return {"status": correct["failed_candidate"] + "_correctness_failed",
                "shapes": [], "gpu": None, "image_id": None}
    if row.get("status") != "evaluated":
        if row.get("status") not in ("execution_failed", "worker_failed"):
            raise ValueError("Unknown paired session status")
        return {"status": row["status"], "shapes": [],
                "gpu": None, "image_id": None}
    expected, version = paired_benchmark_profile(manifest["task_id"], "default")
    correct = row.get("correctness", {})
    if (row.get("process_returncode") != 0
            or row.get("evaluation_version") != EVALUATION_VERSION
            or not isinstance(correct, dict) or correct.get("passed") is not True
            or not isinstance(correct.get("tests_passed"), dict)
            or not isinstance(row.get("benchmarks"), list)
            or len(row["benchmarks"]) != len(expected)):
        raise ValueError("Successful paired evidence is incomplete or inconsistent")
    min_cases = len(EVALUATIONS[manifest["task_id"]].correctness_cases(
        BY_ID[manifest["task_id"]])) + len(expected)
    if any(type(correct["tests_passed"].get(who)) is not int
           or correct["tests_passed"][who] < min_cases
           for who in ("parent", "child")):
        raise ValueError("Paired correctness test count insufficient")
    gpu = row.get("worker_metadata", {}).get("gpu")
    image = row.get("image_id")
    if (not isinstance(gpu, str) or not gpu
            or not isinstance(image, str) or not image.startswith("sha256:")):
        raise ValueError("Paired evidence does not identify GPU and container image")
    shapes = []
    for bench, shape in zip(row["benchmarks"], expected):
        if (bench.get("input_shape") != list(shape)
                or bench.get("input_size") != math.prod(shape)
                or bench.get("dtype") != BY_ID[manifest["task_id"]].dtype):
            raise ValueError("Paired benchmark shape differs from pre-registered workload")
        try:
            stat = summarise_rounds(bench["paired_rounds"])
        except (InvalidMeasurements, ValueError, KeyError, TypeError) as exc:
            raise ValueError("Paired timing rounds invalid") from exc
        shapes.append({
            "shape": list(shape),
            "speedup": stat["paired_speedup_parent_over_child"],
            "noise_gate": stat["noise_gate_passed"],
            "parent_relative_range": stat["parent_relative_range"],
            "child_relative_range": stat["child_relative_range"],
        })
    return {"status": "evaluated", "shapes": shapes, "gpu": gpu, "image_id": image}


def _geomean(values):
    if not values or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("Nonfinite or nonpositive benchmark ratio")
    return math.exp(statistics.mean(math.log(v) for v in values))


def _evaluate_control(rows, manifest):
    records = [_summarize_record(row, manifest) for row in rows]
    if len(records) < MIN_CONTROL_SESSIONS:
        return {"status": "awaiting_control_sessions",
                "sessions": len(records), "target": MIN_CONTROL_SESSIONS}, set()
    if any(r["status"] != "evaluated" for r in records):
        return {"status": "control_execution_failure", "sessions": len(records)}, set()
    if any(not all(s["noise_gate"] for s in r["shapes"]) for r in records):
        return {"status": "control_noisy", "sessions": len(records)}, set()
    hardware = {(r["gpu"], r["image_id"]) for r in records}
    if len(hardware) != 1:
        return {"status": "control_hardware_mismatch", "sessions": len(records)}, set()
    gm = [_geomean([s["speedup"] for s in r["shapes"]]) for r in records]
    all_shape = [s["speedup"] for r in records for s in r["shapes"]]
    if (any(not 1/CONTROL_GEOMEAN_TOLERANCE <= x <= CONTROL_GEOMEAN_TOLERANCE for x in gm)
            or any(not 1/CONTROL_SHAPE_TOLERANCE <= x <= CONTROL_SHAPE_TOLERANCE for x in all_shape)):
        return {"status": "control_bias_or_drift",
                "sessions": len(records), "geomean_speedups": gm}, set()
    return {
        "status": "control_passed", "sessions": len(records),
        "geomean_speedups": [round(x, 6) for x in gm],
        "same_source": True,
    }, hardware


def _evaluate_candidate(rows, manifest, *, control, control_hardware):
    entries = [_summarize_record(row, manifest) for row in rows]
    result = {"sessions": len(entries), "required_sessions": MIN_CANDIDATE_SESSIONS,
              "status": "pending", "per_shape_median_speedup": [],
              "median_session_geomean_speedup": None}
    if not entries:
        result["status"] = "not_measured"
        return result
    if any(row["status"] == "parent_correctness_failed" for row in entries):
        result["status"] = "baseline_correctness_failed"
        return result
    if any(row["status"] == "child_correctness_failed" for row in entries):
        result["status"] = "correctness_failed"
        return result
    if any(row["status"] != "evaluated" for row in entries):
        result["status"] = "execution_failure_or_incomplete"
        return result
    if any(not all(s["noise_gate"] for s in row["shapes"]) for row in entries):
        result["status"] = "noisy_inconclusive"
        return result
    if len({(row["gpu"], row["image_id"]) for row in entries}) != 1:
        result["status"] = "hardware_mismatch"
        return result
    if len(entries) < MIN_CANDIDATE_SESSIONS:
        result["status"] = "needs_independent_sessions"
        return result
    if control["status"] != "control_passed":
        result["status"] = "awaiting_valid_negative_control"
        return result
    if {(row["gpu"], row["image_id"]) for row in entries} != control_hardware:
        result["status"] = "control_candidate_hardware_mismatch"
        return result

    per_shape = [statistics.median(row["shapes"][i]["speedup"] for row in entries)
                 for i in range(len(entries[0]["shapes"]))]
    session_gm = [_geomean([s["speedup"] for s in row["shapes"]]) for row in entries]
    aggregate = statistics.median(session_gm)
    result.update({
        "median_session_geomean_speedup": round(aggregate, 6),
        "per_shape_median_speedup": [round(x, 6) for x in per_shape],
        "session_geomeans": [round(x, 6) for x in session_gm],
    })
    # Prospective, conservative descriptive decision. No statistical
    # significance, generalization or training reward is inferred.
    if (aggregate >= MIN_PRACTICAL_GAIN
            and all(x > 1.0 for x in session_gm)
            and all(x >= 0.98 for x in per_shape)
            and sum(x >= 1.01 for x in per_shape) >= 3):
        result["status"] = "provisionally_promising"
    else:
        result["status"] = "inconclusive_or_slower"
    return result


def report(directory):
    manifest, baseline, candidates = _checked_manifest(directory)
    base = baseline["run_dir"]
    parent_hash = baseline["sha256"]
    controls = _sessions(base, manifest=manifest, parent_hash=parent_hash,
                         child_hash=parent_hash, child_run_id=base.name)
    control, hardware = _evaluate_control(controls, manifest)
    results = []
    for candidate, path in candidates:
        sessions = _sessions(path, manifest=manifest, parent_hash=parent_hash,
                             child_hash=candidate["source_sha256"],
                             child_run_id=path.name)
        if sessions:
            verified = verify(path)
            if verified["source_sha256"] != candidate["source_sha256"]:
                raise ValueError("Candidate approval changed")
        outcome = _evaluate_candidate(sessions, manifest, control=control,
                                      control_hardware=hardware)
        results.append({
            "config": candidate["config"], "run_dir": str(path),
            "source_sha256": candidate["source_sha256"], **outcome,
        })
    ranking = sorted([
        {"config": x["config"], "median_session_geomean_speedup":
         x["median_session_geomean_speedup"], "source_sha256": x["source_sha256"]}
        for x in results if x["status"] == "provisionally_promising"
    ], key=lambda x: -x["median_session_geomean_speedup"])
    return {
        "version": VERSION, "status": "observational_study_only",
        "baseline_run_dir": str(base), "baseline_sha256": parent_hash,
        "task_id": manifest["task_id"], "negative_control": control,
        "candidates": results, "provisional_order_only": ranking,
        "gpu_executed_by_report": False, "automatic_source_approval": False,
        "independent_validation_still_required": True,
        "multiple_comparisons_not_corrected": True,
        "training_eligible": False, "optimization_verified": False,
        "note": "Candidate selection and the benchmark workloads were known beforehand. "
                "Single-study selection can overfit those shapes. No winner is verified.",
    }


def commands(directory):
    """Print operator commands but NEVER execute, approve, or schedule them."""
    manifest, baseline, candidates = _checked_manifest(directory)
    b = baseline["run_dir"]
    ph = baseline["sha256"]
    lines = [
        "# Commands shown for manual execution only; this command runs NO GPU work.",
        "# Separate exact-source review/approval remains mandatory for each variant.",
        "# Same-source negative control: two independent GPU sessions.",
    ]
    def cmd(parent, child, parent_hash, child_hash):
        return (
            f".venv/bin/python -m autokernel.paired_runner {shlex.quote(str(parent))} "
            f"{shlex.quote(str(child))} --parent-sha256 {parent_hash} "
            f"--child-sha256 {child_hash} --benchmark-profile default "
            f"--timeout 600 --acknowledge-gpu-container-risk"
        )
    for i in range(MIN_CONTROL_SESSIONS):
        lines.append(f"# Control session {i + 1}:")
        lines.append(cmd(b, b, ph, ph))
    for candidate, path in candidates:
        sha = candidate["source_sha256"]
        lines.extend([
            f"# {candidate['config']}: review exact source and separately approve.",
            f".venv/bin/python -m autokernel.approval inspect {shlex.quote(str(path))}",
            "# Review the actual printed source before proceeding:",
            f".venv/bin/python -m autokernel.approval approve "
            f"{shlex.quote(str(path))} --sha256 {sha} --reviewed-source",
        ])
        for i in range(MIN_CANDIDATE_SESSIONS):
            lines.append(f"# Candidate session {i + 1}:")
            lines.append(cmd(b, path, ph, sha))
    lines.extend([
        "# Analyze only after the necessary controls and independent sessions.",
        f".venv/bin/python -m autokernel.template_tuning report "
        f"--experiment {shlex.quote(str(directory))}",
    ])
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for c in ("plan", "prepare"):
        q = sub.add_parser(c)
        q.add_argument("--baseline", type=Path, required=True)
        q.add_argument("--config", action="append", default=[],
                       help="BLOCK:WARPS, e.g. --config 512:4; repeat (max six)")
        if c == "prepare":
            q.add_argument("--output", required=True, type=Path)
            q.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
    for c in ("commands", "report"):
        q = sub.add_parser(c)
        q.add_argument("--experiment", required=True, type=Path)
    a = p.parse_args(argv)
    if a.command == "plan":
        print(json.dumps(study_plan(a.baseline, a.config), indent=2))
    elif a.command == "prepare":
        result = prepare(a.baseline, a.output, runs_dir=a.runs_dir,
                         config_values=a.config)
        print(json.dumps({
            "status": "unapproved_variants_prepared",
            "experiment": str(a.output / "manifest.json"),
            "candidates": result["candidates"],
            "candidate_executed": False,
            "next": "Run commands to inspect operator-only steps; "
                    "no review or GPU execution was automated.",
        }, indent=2))
    elif a.command == "commands":
        print(commands(a.experiment))
    else:
        print(json.dumps(report(a.experiment), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

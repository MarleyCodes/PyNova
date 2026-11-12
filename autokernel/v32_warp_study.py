"""AutoKernel v0.32: preregistered, resumable six-config warp/tile exploration.

This is a *measuring* experiment, not reinforcement learning:
- Five preexisting train-only tasks and the exact v0.31 baseline kernels.
- Six deterministic trusted-template launch configurations per task.
- Two independent same-source negative controls and three paired candidate
  sessions per task, through the existing v0.29 / v0.31 evaluator.
- All GPU executions still require an explicitly acknowledged caller.
- No arbitrary model-authored Python, no claim of training-eligible rewards.
- Candidate-only timing noise excludes that candidate; failed/noisy control,
  correctness, provenance or runner integrity stops the campaign.
- It never automatically retries any failed or noisy measurement.

The local Ollama/Qwen comparison is deliberately deferred until AFTER this
GPU data collection to avoid loading another GPU workload during timings.
"""
import argparse
import json
from pathlib import Path
import tempfile
from uuid import uuid4

from . import batch_workflow as batch
from . import template_tuning as tuning
from .overnight_guard import _canonical
from .paired_stats import MAX_RELATIVE_RANGE
from .records import now_utc

VERSION = "v32_preregistered_warp_tile_exploration_v1"
BASELINE_PARAMS = {"block_size": 256, "num_warps": 4}
CONFIGS = (
    (128, 1),
    (256, 1),
    (512, 1),
    (256, 2),
    (512, 2),
    (1024, 2),
)
CONFIG_ARGS = tuple(f"{b}:{w}" for b, w in CONFIGS)
TASKS = tuple(sorted(batch.DEFAULT_TASKS))
N_CONTROL = tuning.MIN_CONTROL_SESSIONS
N_CANDIDATE = tuning.MIN_CANDIDATE_SESSIONS
MAX_PAIRED_SESSIONS = len(TASKS) * (N_CONTROL + len(CONFIGS) * N_CANDIDATE)
MAX_BATCH = batch.MAX_BATCH_RUNS


def _baseline_roster(workspace):
    manifest = batch._read_seed(workspace)
    rows = manifest["baselines"]
    if len(rows) != len(TASKS) or {r["task_id"] for r in rows} != set(TASKS):
        raise ValueError("v0.32 is restricted to the exact five v0.31 TRAIN tasks")
    for row in rows:
        detail, record, params = tuning._baseline(row["run_dir"])
        if (detail["sha256"] != row["source_sha256"]
                or params != BASELINE_PARAMS
                or record.get("status") != "evaluated"
                or row.get("task_id") != detail["request"]["task_id"]):
            raise ValueError("v0.32 baseline source, GPU evidence or parameters changed")
        _canonical(row["run_dir"], row["source_sha256"])
    return rows


def validate(workspace, study_root):
    """No GPU. Strictly verify the entire fixed experiment and prior evidence."""
    rows = _baseline_roster(workspace)
    source = {item["task_id"]: item for item in rows}
    studies = batch._studies(study_root)
    if len(studies) != len(TASKS):
        raise ValueError("v0.32 study roster is incomplete")
    observed = [manifest["task_id"] for _, manifest, _, _ in studies]
    if sorted(observed) != list(TASKS):
        raise ValueError("v0.32 study task identity differs")
    summary = []
    recorded = 0
    study_ids = set()
    for path, manifest, baseline, candidates in studies:
        task = manifest["task_id"]
        expected_base = source[task]
        if "paired_study_id" in manifest:
            study_id = manifest["paired_study_id"]
            if (not isinstance(study_id, str) or len(study_id) != 32
                    or any(c not in "0123456789abcdef" for c in study_id)
                    or study_id in study_ids):
                raise ValueError(f"Invalid or duplicate paired study ID for {task}")
            study_ids.add(study_id)
        if (Path(baseline["run_dir"]).resolve() != Path(expected_base["run_dir"]).resolve()
                or baseline["sha256"] != expected_base["source_sha256"]
                or manifest.get("baseline_parameters") != BASELINE_PARAMS
                or manifest.get("required_control_sessions") != N_CONTROL
                or manifest.get("required_candidate_sessions") != N_CANDIDATE):
            raise ValueError(f"v0.32 baseline/session policy differs for {task}")
        if len(candidates) != len(CONFIGS):
            raise ValueError(f"v0.32 requires exactly six configs for {task}")
        found = set()
        recorded_candidates = {}
        for item, candidate in candidates:
            params = item["config"]
            cfg = (params["block_size"], params["num_warps"])
            found.add(cfg)
            _canonical(candidate, item["source_sha256"])
            history = tuning._sessions(
                candidate, manifest=manifest,
                parent_hash=baseline["sha256"],
                child_hash=item["source_sha256"], child_run_id=candidate.name)
            if len(history) > N_CANDIDATE:
                raise ValueError("v0.32 candidate has unexpected extra sessions")
            recorded_candidates[candidate.name] = len(history)
            recorded += len(history)
        if found != set(CONFIGS):
            raise ValueError(f"v0.32 parameter grid changed for {task}")
        control_history = tuning._sessions(
            baseline["run_dir"], manifest=manifest,
            parent_hash=baseline["sha256"],
            child_hash=baseline["sha256"],
            child_run_id=baseline["run_dir"].name)
        if len(control_history) > N_CONTROL:
            raise ValueError("v0.32 has unexpected extra negative controls")
        recorded += len(control_history)
        summary.append({
            "task_id": task, "study": str(path),
            "manifest_sha256": batch._manifest_digest(path),
            "paired_study_id": manifest.get("paired_study_id"),
            "recorded_controls": len(control_history),
            "control_evidence": [
                {
                    "timestamp": row["timestamp"],
                    "log_file": row.get("log_file"),
                    "failure": row.get("failure"),
                    **tuning._summarize_record(row, manifest),
                }
                for row in control_history
            ],
            "recorded_candidates": recorded_candidates,
        })
    plan = batch.study_plan(study_root)
    if recorded + plan["planned_gpu_runs"] > MAX_PAIRED_SESSIONS:
        raise ValueError("v0.32 exceeded preregistered total evaluation budget")
    return {
        "version": VERSION,
        "task_ids": list(TASKS),
        "configs": [{"block_size": b, "num_warps": w} for b, w in CONFIGS],
        "max_paired_gpu_sessions": MAX_PAIRED_SESSIONS,
        "recorded_paired_sessions": recorded,
        "planned_paired_gpu_sessions": plan["planned_gpu_runs"],
        "blocked": plan["blocked"],
        "excluded_noisy_candidates": plan["excluded_noisy_candidates"],
        "gpu_executed_by_validation": False,
        "training_eligible": False,
        "optimization_verified": False,
        "studies": summary,
    }


def prepare(workspace, study_root, runs_dir):
    """Create or safely resume a 5-task six-config preregistered study root."""
    rows = _baseline_roster(workspace)
    root = Path(study_root)
    runs_dir = Path(runs_dir)
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError("Study root must be a real directory")
    if not root.parent.is_dir() or root.parent.is_symlink():
        raise ValueError("Study root parent must already exist")
    if runs_dir.is_symlink() or (runs_dir.exists() and not runs_dir.is_dir()):
        raise ValueError("Run root is not a regular directory")
    # When recovering from interrupted preparation, existing candidate files
    # are checked by tuning._checked_manifest. New tasks are created only
    # after all five baselines have independently passed preflight.
    root.mkdir(exist_ok=True)
    targets = {r["task_id"]: r for r in rows}
    extra_dirs = {p.name for p in root.iterdir() if p.is_dir()} - set(TASKS)
    if extra_dirs or any(p.is_symlink() for p in root.iterdir()):
        raise ValueError("Unexpected study directory or symlink in v0.32 root")
    for task in TASKS:
        dest = root / task
        item = targets[task]
        if dest.exists():
            # Validate the entire existing preregistration before reuse.
            manifest, base, candidates = tuning._checked_manifest(dest)
            if (manifest["task_id"] != task
                    or Path(base["run_dir"]).resolve() != Path(item["run_dir"]).resolve()
                    or base["sha256"] != item["source_sha256"]
                    or {(x["config"]["block_size"], x["config"]["num_warps"])
                        for x, _ in candidates} != set(CONFIGS)):
                raise ValueError(f"Existing v0.32 study {task} does not match fixed plan")
        else:
            tuning.prepare(
                item["run_dir"], dest, runs_dir=runs_dir,
                config_values=CONFIG_ARGS, paired_study_id=uuid4().hex,
            )
    batch.authorize_studies(root)  # No source-by-source review or GPU.
    return validate(workspace, root)


def execute(workspace, study_root, *, acknowledged=False, max_batch=24):
    """Explicitly scoped GPU campaign; use script with bounded CLI opt-in."""
    if acknowledged is not True:
        raise ValueError("--acknowledge-gpu-container-risk is required")
    if type(max_batch) is not int or not 1 <= max_batch <= MAX_BATCH:
        raise ValueError("Batch size must be 1..24")
    history = []
    for _ in range(MAX_PAIRED_SESSIONS + 1):
        scope = validate(workspace, study_root)
        if scope["blocked"]:
            raise ValueError("v0.32 study blocked: " + "; ".join(scope["blocked"]))
        if scope["planned_paired_gpu_sessions"] == 0:
            return {
                "version": VERSION,
                "status": "completed_eligible_runs",
                "batches": history,
                "final_scope": scope,
                "training_eligible": False,
                "optimization_verified": False,
            }
        plan = batch.study_plan(study_root)
        print(f"v0.32 paired GPU batch: {min(max_batch, plan['planned_gpu_runs'])} "
              f"planned, {scope['recorded_paired_sessions']}/{MAX_PAIRED_SESSIONS} "
              "sessions recorded", flush=True)
        record = batch.run_studies(
            study_root, expected_hash=plan["plan_sha256"],
            execute=True, ack=True, max_runs=max_batch, strict_controls=True,
        )
        if not record["executed"]:
            raise RuntimeError("No GPU session completed in a nonempty plan; refusing loop")
        history.append({
            "executed": len(record["executed"]),
            "noise_excluded": record.get("excluded_noisy_run_ids", []),
            "skipped_noisy_repetitions": len(
                record.get("skipped_noisy_repetitions", [])),
        })
    raise RuntimeError("Exceeded bounded v0.32 run iterations")


def _write_report(path, content):
    path = Path(path)
    if path.is_symlink() or not path.parent.is_dir():
        raise ValueError("Unsafe or missing report directory")
    # Preserve an existing prior report until the next complete write.
    with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, prefix=".v32-report-",
            suffix=".tmp", encoding="utf-8", delete=False) as out:
        temp_path = Path(out.name)
        out.write(content)
    temp_path.replace(path)


def _render_markdown(data):
    """Human-readable companion to the machine-readable scientific report."""
    lines = [
        "# AutoKernel v0.32 — preregistered warp/tile study",
        "",
        f"Generated: {data['generated_at']}",
        f"Status: **{data['status']}**",
        "",
        "Candidate ratios are the median of session geometric means against",
        "the same-task 256-block, 4-warp baseline. Higher is faster.",
        "",
        "## Same-source controls",
        "",
        "| Task | Sessions | Outcome | Session ratios |",
        "| --- | ---: | --- | --- |",
    ]
    for study, scope in zip(data["results"], data["scope"]["studies"]):
        control = study["result"]["negative_control"]
        status = control["status"]
        evidence = scope["control_evidence"]
        if any(not shape["noise_gate"] for row in evidence for shape in row["shapes"]):
            status = "control_noisy"
        elif any(row["status"] != "evaluated" for row in evidence):
            status = "control_execution_failure"
        ratios = ", ".join(f"{ratio:.6f}×" for ratio in control.get("geomean_speedups", []))
        lines.append(f"| {study['task_id']} | {control['sessions']} | {status} | {ratios or '—'} |")
    for scope in data["scope"]["studies"]:
        for row in scope["control_evidence"]:
            for shape in row["shapes"]:
                if not shape["noise_gate"]:
                    lines.append(
                        f"\n- {scope['task_id']} at {row['timestamp']}, shape {shape['shape']}. "
                        f"Timing ranges were {shape['parent_relative_range']:.2%} and "
                        f"{shape['child_relative_range']:.2%} against the "
                        f"{data['max_relative_timing_range']:.0%} limit.")
    lines += [
        "",
        "## Candidate outcomes",
        "",
        "| Task | Block | Warps | Sessions | Status | Observed speedup |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for study in data["results"]:
        task = study["task_id"]
        for candidate in study["result"]["candidates"]:
            c = candidate["config"]
            gain = candidate.get("median_session_geomean_speedup")
            ratio = f"{gain:.6f}×" if gain is not None else "not reliable"
            lines.append(
                f"| {task} | {c['block_size']} | {c['num_warps']} | "
                f"{candidate['sessions']} | {candidate['status']} | {ratio} |")
    lines += [
        "",
        "## Study integrity",
        "",
        f"- Recorded paired sessions: {data['scope']['recorded_paired_sessions']}",
        f"- Pending sessions in plan: {data['scope']['planned_paired_gpu_sessions']}",
        f"- Excluded noisy candidates: {len(data['scope']['excluded_noisy_candidates'])}",
        "- Blocking conditions: " + ("; ".join(data["scope"]["blocked"]) or "none"),
        "- Control protocol: two same-source independent sessions per task",
        "- Candidate protocol: three independent paired sessions per candidate",
        "- Timing protocol: nine counterbalanced ABBA/BAAB rounds per session",
        "- Minimum practical gain for provisional interest: 3%",
        "- Training reward eligibility: **false**",
        "- Independently verified optimization: **false**",
        "- Holdout validation: **not performed**",
        "- Multiple-comparisons adjustment: **not performed**",
        "",
        "Noisy and incomplete candidates have unresolved speedups.",
        "",
        "See the accompanying JSON and original "
        "autokernel_runs/run-*/experiment_records.jsonl for detailed "
        "shape-wise evidence, source SHA-256 and container metadata.",
        "See docs/RESEARCH_REPORT_2026-11-10.md for earlier v0.31 data",
        "and the overall research rationale.",
        "",
    ]
    return "\n".join(lines)


def report(workspace, study_root, output):
    output = Path(output)
    if output.suffix != ".json":
        raise ValueError("Report output must have a .json suffix")
    markdown_path = output.with_suffix(".md")
    if markdown_path.is_symlink():
        raise ValueError("Unsafe Markdown report path")
    summary = validate(workspace, study_root)
    studies = batch.report_studies(study_root)
    output_data = {
        "version": VERSION,
        "generated_at": now_utc(),
        "status": ("observation_complete_with_exclusions"
                   if not summary["blocked"] and
                   summary["planned_paired_gpu_sessions"] == 0
                   else "partial_or_blocked_observation"),
        "scope": summary,
        "results": studies["studies"],
        "paired_method": "9 within-session counterbalanced ABBA/BAAB rounds",
        "practical_gain_threshold": tuning.MIN_PRACTICAL_GAIN,
        "max_relative_timing_range": MAX_RELATIVE_RANGE,
        "negative_control_shape_tolerance": tuning.CONTROL_SHAPE_TOLERANCE,
        "negative_control_geomean_tolerance": tuning.CONTROL_GEOMEAN_TOLERANCE,
        "selection_on_tested_workloads": True,
        "independent_holdout_validation": False,
        "multiple_comparisons_adjusted": False,
        "training_eligible": False,
        "optimization_verified": False,
        "note": "Descriptive exploratory results. No benchmarked configuration "
                "is a verified optimization; Qwen has not been evaluated.",
    }
    _write_report(output, json.dumps(output_data, indent=2, allow_nan=False) + "\n")
    _write_report(markdown_path, _render_markdown(output_data))
    return {
        "report": str(output),
        "markdown_report": str(markdown_path),
        "status": output_data["status"],
        "recorded_sessions": summary["recorded_paired_sessions"],
        "excluded_noisy_candidates": len(summary["excluded_noisy_candidates"]),
        "training_eligible": False,
        "optimization_verified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "validate", "run", "report"):
        c = sub.add_parser(name)
        c.add_argument("--workspace", type=Path, default=Path("training/v31-baseline-seeds"))
        c.add_argument("--study-root", type=Path, default=Path("training/v32-warp-studies"))
        if name == "prepare":
            c.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
        if name == "run":
            c.add_argument("--acknowledge-gpu-container-risk", action="store_true")
            c.add_argument("--max-batch", type=int, default=24)
        if name == "report":
            c.add_argument("--output", type=Path,
                           default=Path("training/v32-warp-studies/report-v32.json"))
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare(args.workspace, args.study_root, args.runs_dir)
    elif args.command == "validate":
        result = validate(args.workspace, args.study_root)
    elif args.command == "run":
        result = execute(args.workspace, args.study_root,
                         acknowledged=args.acknowledge_gpu_container_risk,
                         max_batch=args.max_batch)
    else:
        result = report(args.workspace, args.study_root, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

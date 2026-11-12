"""One manually initiated paired GPU benchmark for two separately reviewed snapshots.

Requires review approval AND fresh acknowledgement for each run; never invoked
by Qwen generation or automatic iteration. Docker/GPU is not a security VM.
The recorded comparison is PROVISIONAL, not a verified model improvement.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile

from .approval import ApprovalError, verify, _load_json_file
from .container_runner import (
    IMAGE_ID, MAX_LOG_BYTES, TASK_ID, _image_id, _run_bounded,
    _verify_and_stage, _stage_worker, WORKER_SUPPORT_FILES, RunnerError,
)
from .task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION, paired_benchmark_profile
from .paired_stats import InvalidMeasurements, ROUNDS, summarise_rounds
from .records import append_jsonl, now_utc

PREFIX = "AUTOKERNEL_PAIR_JSON="
MAX_RECORD_BYTES = 70_000
BENCH_SIZES = (100_000, 1_000_000, 4_000_000, 16_000_000)


def _paired_command(parent_source, child_source, worker, image_id, name, parent_hash, child_hash,
                    task_id=TASK_ID, benchmark_profile="default"):
    if not IMAGE_ID.fullmatch(image_id):
        raise RunnerError("Unrecognized pinned Docker image ID")
    if not re.fullmatch(r"ak-pair-[0-9a-f]{16}", name):
        raise RunnerError("Invalid container name")
    for digest in (parent_hash, child_hash):
        if not re.fullmatch(r"[a-f0-9]{64}", digest):
            raise RunnerError("Invalid source digest")
    try:
        paired_benchmark_profile(task_id, benchmark_profile)
    except ValueError as exc:
        raise RunnerError(str(exc)) from exc
    mounts = []
    for filename in (*WORKER_SUPPORT_FILES, "_container_worker.py"):
        mounts.extend(["--mount", f"type=bind,src={worker.with_name(filename)},dst=/work/autokernel/{filename},readonly"])
    return [
        "docker", "run", "--rm", "--pull=never", "--name", name,
        "--gpus", "all", "--network", "none", "--read-only",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
        "--pids-limit", "256", "--memory", "10g", "--cpus", "4",
        "--shm-size", "512m", "--init",
        "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=2g,mode=1777",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "HOME=/tmp", "-e", "TMPDIR=/tmp",
        "-e", "TRITON_CACHE_DIR=/tmp/triton-cache",
        "-e", "TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-cache",
        "-e", f"AUTOKERNEL_PARENT_SHA256={parent_hash}",
        "-e", f"AUTOKERNEL_CHILD_SHA256={child_hash}",
        "-e", f"AUTOKERNEL_TASK_ID={task_id}",
        "-e", f"AUTOKERNEL_PAIRED_PROFILE={benchmark_profile}",
        *mounts,
        "--mount", f"type=bind,src={parent_source},dst=/work/parent.py,readonly",
        "--mount", f"type=bind,src={child_source},dst=/work/child.py,readonly",
        "--mount", f"type=bind,src={worker},dst=/work/paired_worker.py,readonly",
        "--workdir", "/tmp", "--entrypoint", "python", image_id,
        "-I", "-B", "/work/paired_worker.py",
    ]


def _parse_paired_result(output: str, parent_hash: str, child_hash: str,
                         task_id=TASK_ID, benchmark_profile="default"):
    found = [line[len(PREFIX):] for line in output.splitlines() if line.startswith(PREFIX)]
    if len(found) != 1 or len(found[0].encode("utf-8")) > MAX_RECORD_BYTES:
        raise RunnerError("Expected exactly one bounded paired worker result")
    try:
        result = json.loads(found[0])
        json.dumps(result, allow_nan=False)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise RunnerError("Malformed paired worker JSON") from exc
    if not isinstance(result, dict) or (
        result.get("task_id") != task_id or
        result.get("parent_sha256") != parent_hash or
        result.get("child_sha256") != child_hash
    ):
        raise RunnerError("Paired worker returned incorrect candidate identity")
    if result.get("status") not in ("evaluated", "correctness_failed", "worker_failed"):
        raise RunnerError("Invalid paired worker status")
    try:
        expected_shapes, profile_version = paired_benchmark_profile(task_id, benchmark_profile)
    except ValueError as exc:
        raise RunnerError(str(exc)) from exc
    # Historical v1 mocked/worker records may have no profile fields.
    recorded_name = result.get("benchmark_profile", "default")
    recorded_version = result.get("benchmark_profile_version",
                                  EVALUATION_VERSION if recorded_name == "default" else None)
    if recorded_name != benchmark_profile or type(recorded_version) is not int or (
            recorded_version != profile_version):
        raise RunnerError("Paired benchmark profile identity/version mismatch")
    correct = result.get("correctness")
    benches = result.get("benchmarks")
    if not isinstance(correct, dict) or not isinstance(benches, list):
        raise RunnerError("Missing correctness or benchmark evidence")
    if result["status"] == "evaluated":
        evaluation = EVALUATIONS.get(task_id)
        if evaluation is None:
            raise RunnerError("Unsupported paired task")
        legacy = task_id == TASK_ID and result.get("evaluation_version") is None
        if not legacy and (type(result.get("evaluation_version")) is not int or
                           result["evaluation_version"] != EVALUATION_VERSION):
            raise RunnerError("Unexpected paired evaluation version")
        minimum = len(evaluation.correctness_cases(BY_ID[task_id]))
        counts = correct.get("tests_passed")
        if (correct.get("passed") is not True or
            not isinstance(counts, dict) or
            any(type(counts.get(k)) is not int or counts[k] < minimum for k in ("parent", "child")) or
            len(benches) != len(expected_shapes)):
            raise RunnerError("Insufficient evidence for evaluated pair")
        for bench, shape in zip(benches, expected_shapes):
            if (not isinstance(bench, dict) or bench.get("input_size") != math.prod(shape) or
                    (not legacy and (bench.get("input_shape") != list(shape) or
                                     bench.get("dtype") != BY_ID[task_id].dtype))):
                raise RunnerError("Unexpected paired benchmark size")
            try:
                summarise_rounds(bench.get("paired_rounds"))
            except InvalidMeasurements as exc:
                raise RunnerError(f"Invalid paired benchmark data: {exc}") from exc
    elif result["status"] == "correctness_failed":
        if correct.get("passed") is not False or benches:
            raise RunnerError("Correctness failure must not have benchmark data")
        if correct.get("failed_candidate") not in ("parent", "child"):
            raise RunnerError("Missing failing candidate identity")
    else:
        if correct.get("passed") is not False or benches:
            raise RunnerError("Worker failure must not report correctness success")
    return result


def _verify_shared_parent_lineage(parent_details: dict, child_details: dict,
                                  task_id: str) -> None:
    """Allow direct comparison of siblings only with one verified reviewed ancestor.

    Both sources remain independently approved. Never silently reinterpret a
    mismatched direct parent-child lineage as permission to compare siblings.
    """
    if parent_details["run_dir"] == child_details["run_dir"]:
        raise RunnerError("Sibling comparison requires two distinct runs")
    left, right = [], []
    for details in (parent_details, child_details):
        path = details["run_dir"] / "lineage.json"
        lineage = _load_json_file(path)
        ancestor_run = lineage.get("parent_run_id")
        ancestor_hash = lineage.get("parent_sha256")
        if (lineage.get("record_type") != "optimization_lineage"
                or lineage.get("task_id") != task_id
                or not isinstance(ancestor_run, str)
                or not re.fullmatch(r"run-[a-zA-Z0-9_-]+", ancestor_run)
                or ancestor_run == details["run_dir"].name
                or not isinstance(ancestor_hash, str)
                or not re.fullmatch(r"[a-f0-9]{64}", ancestor_hash)):
            raise RunnerError("Invalid shared-parent sibling lineage")
        left.append((ancestor_run, ancestor_hash))
        right.append(details["run_dir"].parent)
    if left[0] != left[1] or right[0] != right[1]:
        raise RunnerError("Sibling sources do not share the same original parent identity")
    # The original parent itself must still have a matching non-revoked review.
    root = right[0] / left[0][0]
    approval = verify(root)
    if approval["task_id"] != task_id or approval["source_sha256"] != left[0][1]:
        raise RunnerError("Sibling origin source hash or task is inconsistent")


def execute_pair(parent_run: Path, child_run: Path, *, parent_sha256: str,
                 child_sha256: str, acknowledged: bool, timeout: float = 600,
                 compare_siblings: bool = False, benchmark_profile: str = "default",
                 paired_study_id=None, image_lookup=_image_id, runner=_run_bounded):
    """Run one reviewed pair; use injected hooks for non-Docker regression tests."""
    if not acknowledged:
        raise RunnerError("Separate --acknowledge-gpu-container-risk is required for this paired run")
    if not math.isfinite(timeout) or not 10 <= timeout <= 900:
        raise RunnerError("Timeout must be finite and between 10 and 900 seconds")
    # The pairs may match (negative-control repeat), but hashes always must match.
    with tempfile.TemporaryDirectory(prefix="autokernel-reviewed-pair-") as tmp:
        folder = Path(tmp)
        (folder / "parent").mkdir()
        (folder / "child").mkdir()
        parent_details, parent_path = _verify_and_stage(
            Path(parent_run), parent_sha256, folder / "parent")
        child_details, child_path = _verify_and_stage(
            Path(child_run), child_sha256, folder / "child")
        task_id = parent_details["request"]["task_id"]
        if task_id not in EVALUATIONS or child_details["request"]["task_id"] != task_id:
            raise RunnerError("Paired runs must be for the same supported task")
        try:
            paired_benchmark_profile(task_id, benchmark_profile)
        except ValueError as exc:
            raise RunnerError(str(exc)) from exc
        if parent_details["run_dir"] == child_details["run_dir"] and parent_sha256 != child_sha256:
            raise RunnerError("Same run directory must have identical hashes")
        if compare_siblings:
            if parent_sha256 == child_sha256:
                raise RunnerError("Sibling comparison requires different source hashes")
            _verify_shared_parent_lineage(parent_details, child_details, task_id)
        else:
            # Existing behavior: a recorded child must match the exact specified
            # parent. The sibling mode must be explicitly requested.
            lineage_path = child_details["run_dir"] / "lineage.json"
            if lineage_path.exists() or lineage_path.is_symlink():
                lineage = _load_json_file(lineage_path)
                if (lineage.get("record_type") != "optimization_lineage" or
                    lineage.get("parent_run_id") != parent_details["run_dir"].name or
                    lineage.get("parent_sha256") != parent_sha256 or
                    lineage.get("task_id") != task_id):
                    raise RunnerError("Child optimization lineage does not match the proposed parent")
        image_id = image_lookup()
        worker = Path(__file__).with_name("_paired_worker.py")
        if worker.is_symlink() or not worker.is_file():
            raise RunnerError("Missing regular trusted paired worker")
        _stage_worker(folder)
        shutil.copyfile(worker, folder / "_paired_worker.py")
        worker = folder / "_paired_worker.py"
        worker.chmod(0o444)
        name = f"ak-pair-{secrets.token_hex(8)}"
        # Best-effort revocation re-check close to the actual container launch.
        for details, digest in ((parent_details, parent_sha256), (child_details, child_sha256)):
            review = verify(details["run_dir"])
            if review["source_sha256"] != digest or any(
                    review[key] != details["request"][key] for key in ("task_id", "snapshot", "attempt")):
                raise RunnerError("Approval or source changed before paired execution")
        command = _paired_command(
            parent_path, child_path, worker, image_id, name, parent_sha256, child_sha256,
            task_id, benchmark_profile)
        started = now_utc()
        returncode, output, timed_out, output_exceeded = runner(command, name, timeout)

    child_dir = child_details["run_dir"]
    suffix = started.replace(":", "-").replace(".", "-")
    log_name = f"paired_worker_{suffix}.txt"
    (child_dir / log_name).write_text(output[:MAX_LOG_BYTES], encoding="utf-8")
    parsed = None
    failure = None
    if timed_out:
        failure = "timeout"
    elif output_exceeded:
        failure = "output_limit_exceeded"
    elif returncode not in (0, 1):
        failure = f"docker_or_worker_exit_{returncode}"
    else:
        try:
            parsed = _parse_paired_result(output, parent_sha256, child_sha256,
                                          task_id, benchmark_profile)
            if parsed["status"] == "worker_failed" and returncode != 1:
                raise RunnerError("Worker failure and exit code disagree")
            if parsed["status"] in ("evaluated", "correctness_failed") and returncode != 0:
                raise RunnerError("Evaluation status and exit code disagree")
        except RunnerError as exc:
            parsed = None
            failure = str(exc)
    if parsed is None:
        status = "execution_failed"
    else:
        status = parsed["status"]
    summaries = []
    if status == "evaluated":
        for bench in parsed["benchmarks"]:
            summaries.append({**{k: bench[k] for k in ("input_size", "input_shape", "dtype") if k in bench},
                              **summarise_rounds(bench["paired_rounds"])})
    # Preserve raw distributions, but DO NOT treat provisional classifications as rewards.
    mode = "shared_parent_siblings" if compare_siblings else "ordinary_reviewed_pair"
    feedback = [
        f"Task: {task_id}",
        f"Comparison mode: {mode}",
        f"Benchmark profile: {benchmark_profile}",
        f"Reference: {parent_details['run_dir'].name} ({parent_sha256})",
        f"Candidate: {child_details['run_dir'].name} ({child_sha256})",
        f"Paired evaluation status: {status}",
        "Both sources were separately reviewed and hash-gated; GPU Docker is not a security VM.",
    ]
    if status == "evaluated":
        feedback.append("Both passed correctness tests for the configured suite only.")
        for item in summaries:
            low, high = item["bootstrap_95pct_interval"]
            feedback.append(
                f"{item['input_size']} elements: paired parent/child {item['paired_speedup_parent_over_child']:.3f}x, "
                f"descriptive 95% bootstrap interval [{low:.3f}, {high:.3f}], {item['outcome']}")
        feedback.append("All outcomes provisional; independent repeat and inspection required. "
                        "Do not reward or train on this result automatically.")
    elif status == "correctness_failed":
        info = parsed["correctness"]
        feedback.append(f"Correctness failure in {info.get('failed_candidate')} on {info.get('failed_case')}: {info.get('error')}")
    else:
        feedback.append(f"Worker failure: {failure or (parsed.get('error') if parsed else 'unknown')}")
    feedback_name = f"paired_feedback_{suffix}.txt"
    (child_dir / feedback_name).write_text("\n".join(feedback) + "\n", encoding="utf-8")
    record = {
        "schema_version": 1,
        "record_type": "paired_container_candidate_evaluation",
        "comparison_mode": mode,
        "benchmark_profile": benchmark_profile,
        "benchmark_profile_version": (
            parsed.get("benchmark_profile_version") if parsed else None),
        "timestamp": started,
        "task_id": task_id,
        "evaluation_version": parsed.get("evaluation_version") if parsed else None,
        "parent_run_id": parent_details["run_dir"].name,
        "parent_sha256": parent_sha256,
        "parent_source_kind": parent_details["record"]["source_kind"],
        "child_run_id": child_dir.name,
        "child_sha256": child_sha256,
        "child_source_kind": child_details["record"]["source_kind"],
        "status": status,
        "image_id": image_id,
        "timeout_seconds": timeout,
        "process_returncode": returncode,
        "execution_isolation": "restricted_gpu_docker_not_security_vm",
        "correctness": parsed["correctness"] if parsed else {"passed": False},
        "benchmarks": parsed["benchmarks"] if parsed else [],
        "comparison": summaries,
        "worker_metadata": {k: parsed[k] for k in ("gpu", "compute_capability", "pytorch", "triton", "cuda_runtime") if parsed and k in parsed},
        "failure": failure or (parsed.get("error") if parsed else None),
        "log_file": log_name,
        "feedback_file": feedback_name,
        "training_eligible": False,
        "curation_status": "unreviewed_for_training",
        "optimization_verified": False,
        "independent_replication_required": True,
    }
    if paired_study_id is not None:
        record["paired_study_id"] = paired_study_id
    append_jsonl(child_dir / "experiment_records.jsonl", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_run", type=Path)
    parser.add_argument("child_run", type=Path)
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--child-sha256", required=True)
    parser.add_argument("--compare-siblings", action="store_true",
                        help="require the two approved inputs to share one reviewed original parent")
    parser.add_argument("--benchmark-profile", default="default",
                        help="default, reduction-train-v2, or reduction-validation-v2")
    parser.add_argument("--acknowledge-gpu-container-risk", action="store_true")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args(argv)
    try:
        record = execute_pair(
            args.parent_run, args.child_run,
            parent_sha256=args.parent_sha256, child_sha256=args.child_sha256,
            acknowledged=args.acknowledge_gpu_container_risk,
            timeout=args.timeout, compare_siblings=args.compare_siblings,
            benchmark_profile=args.benchmark_profile)
    except (RunnerError, ApprovalError, OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Refused or failed to launch: {exc}\n")
    print(f"Pair evaluation: {record['status']}")
    print((args.child_run / record["feedback_file"]).read_text())
    return 0 if record["status"] == "evaluated" else 1


if __name__ == "__main__":
    raise SystemExit(main())

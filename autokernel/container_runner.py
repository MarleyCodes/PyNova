"""Manual, hash-gated GPU Docker evaluation of reviewed candidate snapshots.

Never runs automatically from the model controller. Docker with --gpus is
useful containment but NOT a strong security boundary against hostile code.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sys
import subprocess
import tempfile
import threading
import time

from .approval import ApprovalError, inspect, verify
from .records import TASK_ID, append_jsonl, now_utc
from .task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION

IMAGE = "pytorch/pytorch:2.15.0-cuda13.2-cudnn9-runtime"
IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}\Z")
PREFIX = "AUTOKERNEL_RESULT_JSON="
MAX_LOG_BYTES = 1_000_000
MAX_RECORD_BYTES = 50_000
WORKER_SUPPORT_FILES = ("__init__.py", "task_catalog.py", "trusted_references.py")


class RunnerError(RuntimeError):
    pass


def _verify_and_stage(run_dir: Path, claimed_hash: str, stage_dir: Path):
    """Check review record; copy exactly approved bytes to temporary private staging."""
    review = verify(run_dir)
    details = inspect(run_dir)
    if review["source_sha256"] != claimed_hash or details["sha256"] != claimed_hash:
        raise RunnerError("--sha256 does not match the reviewed snapshot")
    if any(review[key] != details["request"][key] for key in ("task_id", "snapshot", "attempt")):
        raise RunnerError("Approved task or snapshot changed while staging")
    source_bytes = (details["run_dir"] / details["snapshot"]).read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != claimed_hash:
        raise RunnerError("Source changed while staging")
    staged = stage_dir / "candidate.py"
    staged.write_bytes(source_bytes)
    staged.chmod(0o444)
    # Revalidate original run state after staging, to catch ordinary concurrent edits.
    if verify(run_dir) != review:
        raise RunnerError("Approval changed while staging")
    return details, staged


def _image_id():
    try:
        p = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE],
            capture_output=True, text=True, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RunnerError(f"Cannot inspect Docker image {IMAGE}: {exc}") from exc
    image_id = p.stdout.strip()
    if not IMAGE_ID.fullmatch(image_id):
        raise RunnerError("Docker returned an invalid image ID")
    return image_id


def _command(staged: Path, worker: Path, image_id: str, name: str, digest: str,
             task_id: str = TASK_ID):
    """Construct a strict container command; no shell, host directory or socket mount."""
    if not IMAGE_ID.fullmatch(image_id):
        raise RunnerError("Invalid image ID")
    if not re.fullmatch(r"ak-eval-[a-f0-9]{16}", name):
        raise RunnerError("Invalid container name")
    if task_id not in EVALUATIONS:
        raise RunnerError(f"Unsupported GPU evaluation task: {task_id}")
    support_mounts = []
    for filename in WORKER_SUPPORT_FILES:
        support_mounts.extend([
            "--mount",
            f"type=bind,src={worker.with_name(filename)},dst=/work/autokernel/{filename},readonly",
        ])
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
        "-e", f"AUTOKERNEL_APPROVED_SHA256={digest}",
        "-e", f"AUTOKERNEL_TASK_ID={task_id}",
        "--mount", f"type=bind,src={staged},dst=/work/candidate.py,readonly",
        "--mount", f"type=bind,src={worker},dst=/work/worker.py,readonly",
        *support_mounts,
        "--workdir", "/tmp", "--entrypoint", "python",
        image_id, "-I", "-B", "/work/worker.py",
    ]


def _remove_container(name):
    try:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=12)
    except (OSError, subprocess.SubprocessError):
        pass


def _run_bounded(command, name, timeout):
    """Return (returncode, output, timed_out, output_exceeded). Force-remove on failure."""
    try:
        proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except OSError as exc:
        raise RunnerError(f"Could not start docker: {exc}") from exc
    output = bytearray()
    excessive = threading.Event()

    def reader():
        try:
            while True:
                chunk = proc.stdout.read(8192)
                if not chunk:
                    break
                available = MAX_LOG_BYTES - len(output)
                if available > 0:
                    output.extend(chunk[:available])
                if len(chunk) > available:
                    excessive.set()
        except (OSError, ValueError):
            pass

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    started = time.monotonic()
    timed_out = False
    output_exceeded = False
    try:
        while proc.poll() is None:
            if excessive.is_set():
                output_exceeded = True
                break
            if time.monotonic() - started > timeout:
                timed_out = True
                break
            time.sleep(0.1)
        if timed_out or output_exceeded:
            # Remove by exact random name; kill docker client if it stays alive.
            _remove_container(name)
            if proc.poll() is None:
                proc.kill()
        proc.wait(timeout=10)
        thread.join(timeout=3)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        # Best effort cleanup if docker daemon still has a container after exit.
        _remove_container(name)
    return proc.returncode, bytes(output).decode("utf-8", errors="replace"), timed_out, excessive.is_set()


def _parse_worker_result(output: str, digest: str, task_id: str = TASK_ID):
    records = [line[len(PREFIX):] for line in output.splitlines() if line.startswith(PREFIX)]
    if len(records) != 1 or len(records[0].encode("utf-8")) > MAX_RECORD_BYTES:
        raise RunnerError("Expected exactly one bounded worker result record")
    try:
        data = json.loads(records[0])
        # Reject non-finite values anywhere, including error and GPU metadata,
        # before they reach the strict JSON experiment-record writer.
        json.dumps(data, allow_nan=False)
    except (ValueError, RecursionError) as exc:
        raise RunnerError("Worker returned malformed JSON") from exc
    if not isinstance(data, dict) or data.get("source_sha256") != digest or data.get("task_id") != task_id:
        raise RunnerError("Worker result has incorrect candidate identity")
    if data.get("status") not in ("evaluated", "correctness_failed", "candidate_load_failed", "worker_failed"):
        raise RunnerError("Worker result has invalid status")
    if not isinstance(data.get("correctness"), dict) or not isinstance(data.get("benchmarks"), list):
        raise RunnerError("Worker result has invalid payload")
    if data["status"] == "evaluated":
        validate_evaluation_evidence(data, task_id)
    elif data["status"] == "correctness_failed" and (
            data["correctness"].get("passed") is not False or data["benchmarks"]):
        raise RunnerError("Incorrect kernel must not have benchmarks")
    elif data["status"] == "candidate_load_failed":
        correct = data["correctness"]
        if (correct.get("passed") is not False or data["benchmarks"]
                or correct.get("failed_case") != "candidate_import"
                or correct.get("failure_stage") != "candidate_import"
                or type(correct.get("tests_passed")) is not int
                or correct["tests_passed"] != 0
                or not isinstance(correct.get("error"), str)
                or not 0 < len(correct["error"]) <= 1200):
            raise RunnerError("Malformed candidate import failure evidence")
    elif data["status"] == "worker_failed" and (
            data["correctness"].get("passed") is not False or data["benchmarks"]):
        raise RunnerError("Worker failure must not report successful evaluation evidence")
    return data


def _positive(value):
    return type(value) in (int, float) and 0 < value <= sys.float_info.max


def validate_evaluation_evidence(data: dict, task_id: str, *, rel_tol: float = 1e-6):
    """Validate successful measurements against the registered task workloads."""
    task = BY_ID.get(task_id)
    evaluation = EVALUATIONS.get(task_id)
    if evaluation is None:
        raise RunnerError(f"Unsupported GPU evaluation task: {task_id}")

    # v0.5 polynomial records predate workload shape and version metadata.
    version = data.get("evaluation_version")
    legacy = task_id == TASK_ID and version is None
    if not legacy and (type(version) is not int or version != EVALUATION_VERSION):
        raise RunnerError("Unexpected GPU evaluation version")
    correct = data.get("correctness")
    benchmarks = data.get("benchmarks")
    if (not isinstance(correct, dict) or correct.get("passed") is not True or
            type(correct.get("tests_passed")) is not int or
            correct["tests_passed"] < len(evaluation.correctness_cases(task)) or
            not isinstance(benchmarks, list) or
            len(benchmarks) != len(evaluation.benchmark_shapes)):
        raise RunnerError("Worker claims evaluated but lacks full correctness and benchmark evidence")
    for bench, shape in zip(benchmarks, evaluation.benchmark_shapes):
        if (not isinstance(bench, dict) or bench.get("input_size") != math.prod(shape) or
                (not legacy and (bench.get("input_shape") != list(shape) or
                                 bench.get("dtype") != task.dtype))):
            raise RunnerError("Unexpected benchmark workload")
        raw = bench.get("raw_timings_us")
        med = bench.get("median_us")
        if not isinstance(raw, dict) or not isinstance(med, dict):
            raise RunnerError("Missing raw benchmark data")
        for name in ("compiled", "candidate"):
            samples = raw.get(name)
            if not isinstance(samples, list) or len(samples) != 5 or not all(map(_positive, samples)):
                raise RunnerError("Invalid raw benchmark sample")
            if not _positive(med.get(name)) or not math.isclose(
                    sorted(samples)[2], med[name], rel_tol=rel_tol, abs_tol=1e-8):
                raise RunnerError("Medians disagree with raw timings")
        ratio = med["compiled"] / med["candidate"]
        speedup = bench.get("speedup_vs_compiled")
        if not _positive(speedup) or not math.isclose(ratio, speedup, rel_tol=rel_tol):
            raise RunnerError("Speedup disagrees with timings")


def _stage_worker(stage_dir: Path):
    for filename in ("_container_worker.py", *WORKER_SUPPORT_FILES):
        source = Path(__file__).with_name(filename)
        if source.is_symlink() or not source.is_file():
            raise RunnerError(f"Missing regular trusted worker file: {filename}")
        staged = stage_dir / filename
        shutil.copyfile(source, staged)
        staged.chmod(0o444)
    return stage_dir / "_container_worker.py"


def execute_reviewed(run_directory: Path, *, sha256: str, timeout: float, acknowledged: bool,
                     image_lookup=_image_id, runner=_run_bounded):
    """One explicit operator-initiated run. Never called from __main__.run()."""
    if not acknowledged:
        raise RunnerError("Explicit --acknowledge-gpu-container-risk is required")
    if not 10 <= timeout <= 900:
        raise RunnerError("--timeout must be between 10 and 900 seconds")
    run_dir = Path(run_directory)
    with tempfile.TemporaryDirectory(prefix="autokernel-reviewed-") as temp:
        stage_dir = Path(temp)
        details, staged = _verify_and_stage(run_dir, sha256, stage_dir)
        task_id = details["request"].get("task_id")
        if not isinstance(task_id, str) or task_id not in EVALUATIONS:
            raise RunnerError(f"Unsupported GPU evaluation task: {task_id}")
        image_id = image_lookup()
        worker = _stage_worker(stage_dir)
        name = f"ak-eval-{secrets.token_hex(8)}"
        # Recheck revocation/approval immediately before submitting the container.
        review = verify(run_dir)
        if review["source_sha256"] != sha256 or any(
                review[key] != details["request"][key] for key in ("task_id", "snapshot", "attempt")):
            raise RunnerError("Review revoked or changed before execution")
        command = _command(staged, worker, image_id, name, sha256, task_id)
        started = now_utc()
        returncode, output, timed_out, output_exceeded = runner(command, name, timeout)

    # All host result files written outside container. No user/project write mount.
    run_dir = details["run_dir"]
    log_name = f"container_worker_{started.replace(':', '-').replace('.', '-')}.txt"
    (run_dir / log_name).write_text(output[:MAX_LOG_BYTES], encoding="utf-8")
    result = None
    failure = None
    if timed_out:
        failure = "timeout"
    elif output_exceeded:
        failure = "output_limit_exceeded"
    elif returncode not in {0, 1}:
        failure = f"docker_or_worker_exit_{returncode}"
    else:
        try:
            result = _parse_worker_result(output, sha256, task_id)
            if (result["status"] == "worker_failed") != (returncode == 1):
                raise RunnerError("Worker status and exit code disagree")
        except RunnerError as exc:
            result = None
            failure = str(exc)
    status = "execution_failed" if result is None else result["status"]
    feedback_lines = [f"Task: {task_id}", f"Candidate SHA-256: {sha256}", f"Evaluation status: {status}"]
    if status in {"correctness_failed", "candidate_load_failed"}:
        detail = result["correctness"]
        if detail.get("failure_stage"):
            feedback_lines.append(f"Failure stage: {detail['failure_stage']}")
        feedback_lines.append(f"First failing case: {detail.get('failed_case')}")
        feedback_lines.append(f"Error: {detail.get('error')}")
        feedback_lines.append("Repair correctness before attempting performance optimization.")
    elif status == "evaluated":
        feedback_lines.append("All configured correctness tests passed (not proof of universal correctness).")
        for b in result["benchmarks"]:
            workload = f"{b['input_size']} elements"
            if task_id != TASK_ID:
                workload = str(tuple(b["input_shape"]))
            feedback_lines.append(f"{workload}: {b['speedup_vs_compiled']:.3f}x vs torch.compile")
        feedback_lines.append("Optimize performance while preserving numerical correctness.")
    else:
        feedback_lines.append(f"Worker failure: {failure or result.get('error') if result else failure}")
    feedback_name = f"container_feedback_{started.replace(':', '-').replace('.', '-')}.txt"
    (run_dir / feedback_name).write_text("\n".join(feedback_lines) + "\n", encoding="utf-8")
    record = {
        "schema_version": 1,
        "record_type": "reviewed_container_candidate_evaluation",
        "timestamp": started,
        "run_id": run_dir.name,
        "task_id": task_id,
        "evaluation_version": result.get("evaluation_version") if result else None,
        "benchmark_method": result.get("benchmark_method") if result else None,
        "source_kind": details["record"]["source_kind"],
        "candidate_evaluated": status in {"evaluated", "correctness_failed"},
        "evaluation_attempted": True,
        "source_sha256": sha256,
        "image_id": image_id,
        "status": status,
        "process_returncode": returncode,
        "timeout_seconds": timeout,
        "log_file": log_name,
        "feedback_file": feedback_name,
        "execution_isolation": "restricted_gpu_docker_not_security_vm",
        "correctness": result.get("correctness") if result else {"passed": False},
        "benchmarks": result.get("benchmarks", []) if result else [],
        "worker_metadata": {k: result[k] for k in ("gpu", "pytorch", "triton", "cuda_runtime") if result and k in result},
        "failure": failure or (result.get("error") if result else None),
        "training_eligible": False,
        "curation_status": "unreviewed_for_training",
    }
    append_jsonl(run_dir / "experiment_records.jsonl", record)
    append_jsonl(run_dir / "container_execution_events.jsonl", {
        "timestamp": now_utc(), "task_id": task_id, "source_sha256": sha256, "status": status,
        "reviewed": True, "operator_execution_acknowledged": True,
    })
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--sha256", required=True, help="Full hash printed by approval inspect")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--acknowledge-gpu-container-risk", action="store_true",
                        help="Authorize exactly this manual run; Docker/GPU is NOT a security VM")
    args = parser.parse_args(argv)
    try:
        result = execute_reviewed(
            args.run_dir, sha256=args.sha256, timeout=args.timeout,
            acknowledged=args.acknowledge_gpu_container_risk,
        )
    except (RunnerError, ApprovalError, OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"Refused or failed to launch: {exc}\n")
    print(json.dumps({k: result[k] for k in ("status", "task_id", "source_sha256", "correctness", "benchmarks", "failure")}, indent=2))
    print(f"Full result: {args.run_dir}/experiment_records.jsonl")
    return 0 if result["status"] in {"evaluated", "correctness_failed", "candidate_load_failed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())

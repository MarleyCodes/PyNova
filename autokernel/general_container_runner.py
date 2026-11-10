"""v0.37: manually reviewed general GPU correctness, separate from timing.

This host controller NEVER imports or executes candidate Python. Exact hash,
profile, task and suite identity are rechecked before staging and GPU launch.
A single explicit launch acknowledgement is required. Docker is not a VM.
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
import subprocess
import tempfile

from .approval import ApprovalError, inspect, verify
from .container_runner import (
    RunnerError, IMAGE_ID, _image_id, _run_bounded, _verify_and_stage,
    MAX_LOG_BYTES,
)
from .general_validation import GENERAL_PROFILE
from .general_workloads import SUPPORTED, cases_for, suite_identity
from .records import append_jsonl, now_utc

PREFIX = "AUTOKERNEL_GENERAL_CORRECTNESS_JSON="
WORKER_VERSION = "general_gpu_correctness_v1"
MAX_RECEIPT_BYTES = 70000
SUPPORT_FILES = (
    "__init__.py", "task_catalog.py", "trusted_references.py",
    "general_workloads.py",
)


def _command(candidate_path, worker_path, image_id, name, candidate_sha,
             task_id, suite_sha):
    """Construct fixed, bounded, no-network GPU Docker invocation."""
    if not IMAGE_ID.fullmatch(image_id):
        raise RunnerError("Docker image not pinned to an image digest")
    if not re.fullmatch(r"ak-general-[0-9a-f]{16}", name):
        raise RunnerError("Invalid container name")
    if not re.fullmatch(r"[a-f0-9]{64}", candidate_sha):
        raise RunnerError("Invalid candidate SHA256")
    if not re.fullmatch(r"[a-f0-9]{64}", suite_sha):
        raise RunnerError("Invalid workload suite SHA256")
    if task_id not in SUPPORTED:
        raise RunnerError("Unsupported task")
    mounts = []
    for filename in SUPPORT_FILES:
        support_path = worker_path.with_name(filename)
        mounts += [
            "--mount", f"type=bind,src={support_path},"
                       f"dst=/work/autokernel/{filename},readonly",
        ]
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
        "-e", f"AUTOKERNEL_APPROVED_SHA256={candidate_sha}",
        "-e", f"AUTOKERNEL_SUITE_SHA256={suite_sha}",
        "-e", f"AUTOKERNEL_TASK_ID={task_id}",
        "--mount",
        f"type=bind,src={candidate_path},dst=/work/candidate.py,readonly",
        "--mount", f"type=bind,src={worker_path},dst=/work/worker.py,readonly",
        *mounts,
        "--workdir", "/tmp", "--entrypoint", "python",
        image_id, "-I", "-B", "/work/worker.py",
    ]


def _stage_general_worker(dest: Path):
    root = Path(__file__).parent
    worker_name = "_general_container_worker.py"
    for filename in (worker_name, *SUPPORT_FILES):
        source = root / filename
        if source.is_symlink() or not source.is_file():
            raise RunnerError(f"Missing regular trusted runner source: {filename}")
        target = dest / filename
        shutil.copyfile(source, target)
        target.chmod(0o444)
    return dest / worker_name


def parse_worker_receipt(output: str, candidate_sha: str, task_id: str,
                         suite_sha: str):
    """Reject fabricated/inconsistent result shape; no model code run here."""
    lines = [
        line[len(PREFIX):] for line in output.splitlines()
        if line.startswith(PREFIX)
    ]
    if len(lines) != 1 or len(lines[0].encode("utf8")) > MAX_RECEIPT_BYTES:
        raise RunnerError("Expected one bounded general GPU correctness receipt")
    try:
        result = json.loads(lines[0], parse_constant=lambda _:
                            (_ for _ in ()).throw(ValueError("Non-finite JSON")))
        json.dumps(result, allow_nan=False)
    except (ValueError, TypeError, RecursionError, UnicodeError) as exc:
        raise RunnerError("Malformed GPU correctness receipt") from exc
    if not isinstance(result, dict):
        raise RunnerError("GPU correctness receipt must be an object")
    manifest, expected_suite_sha = suite_identity(task_id)
    if expected_suite_sha != suite_sha:
        raise RunnerError("Workload suite changed during evaluation")
    if (result.get("version") != WORKER_VERSION
            or result.get("source_sha256") != candidate_sha
            or result.get("task_id") != task_id
            or result.get("suite_sha256") != suite_sha
            or result.get("benchmark_performed") is not False
            or result.get("performance") is not None):
        raise RunnerError("GPU receipt identity or mode inconsistent")
    status = result.get("status")
    if status not in (
        "correctness_passed", "correctness_failed",
        "candidate_load_failed", "worker_failed"
    ):
        raise RunnerError("Unrecognized GPU correctness status")
    correct = result.get("correctness")
    rows = result.get("cases")
    total = len(manifest["cases"])
    if (not isinstance(correct, dict) or not isinstance(rows, list)
            or correct.get("tests_total") != total
            or type(correct.get("tests_passed")) is not int
            or type(correct.get("tests_failed")) is not int):
        raise RunnerError("Missing or malformed correctness evidence")
    passed = correct["tests_passed"]
    failed = correct["tests_failed"]
    if (passed < 0 or failed < 0 or passed + failed != len(rows)
            or len(rows) > total):
        raise RunnerError("Case counts inconsistent")
    for i, row in enumerate(rows):
        expect = manifest["cases"][i]
        if not isinstance(row, dict) or any(
            row.get(field) != expect[field]
            for field in ("name", "kind", "shapes")
        ):
            raise RunnerError("Case order or identity differs from trusted suite")
        if row.get("passed") is True:
            if row.get("failure_stage") is not None or row.get("error") is not None:
                raise RunnerError("Passing case contains failure details")
        elif row.get("passed") is False:
            if (row.get("failure_stage") not in (
                    "candidate_execution", "output_validation")
                    or not isinstance(row.get("error"), str)
                    or not 0 < len(row["error"]) <= 750):
                raise RunnerError("Malformed failing case detail")
            if row["failure_stage"] == "candidate_execution" and i != len(rows)-1:
                raise RunnerError("Execution errors must stop the worker case loop")
        else:
            raise RunnerError("Nonboolean case outcome")
    if (sum(row["passed"] for row in rows) != passed
            or sum(not row["passed"] for row in rows) != failed):
        raise RunnerError("Case outcomes disagree with totals")
    if status == "correctness_passed":
        if (correct.get("passed") is not True
                or len(rows) != total or failed != 0):
            raise RunnerError("Incomplete or inconsistent perfect correctness")
    elif status == "correctness_failed":
        if (correct.get("passed") is not False
                or failed == 0 or not rows):
            raise RunnerError("Incorrect candidate without failing test evidence")
    elif status == "candidate_load_failed":
        f = result.get("failure")
        if (correct.get("passed") is not False
                or passed or failed or rows or not isinstance(f, dict)
                or f.get("stage") != "candidate_import"
                or not isinstance(f.get("error"), str)):
            raise RunnerError("Malformed candidate import failure receipt")
    else:
        if correct.get("passed") is not False:
            raise RunnerError("Worker failure cannot claim correctness")
    return result


def execute_reviewed_general(run_directory: Path, *, sha256: str,
                             timeout: float, acknowledged: bool,
                             image_lookup=_image_id, runner=_run_bounded):
    """Single operator-authorized GPU session; no automatic batch/reruns."""
    if acknowledged is not True:
        raise RunnerError("Explicit --acknowledge-gpu-container-risk required")
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 10 <= timeout <= 900:
        raise RunnerError("Timeout must be between 10 and 900 seconds")
    run_dir = Path(run_directory)
    with tempfile.TemporaryDirectory(prefix="ak-reviewed-general-") as temp:
        staged_dir = Path(temp)
        details, candidate = _verify_and_stage(run_dir, sha256, staged_dir)
        if details["validation_profile"] != GENERAL_PROFILE:
            raise RunnerError("General GPU runner requires explicitly reviewed general profile")
        task_id = details["request"]["task_id"]
        if task_id not in SUPPORTED:
            raise RunnerError("Unknown GPU correctness workload")
        suite, suite_sha = suite_identity(task_id)
        image_id = image_lookup()
        worker_path = _stage_general_worker(staged_dir)
        name = f"ak-general-{secrets.token_hex(8)}"
        fresh = verify(run_dir)
        if (fresh["source_sha256"] != sha256
                or fresh.get("validation_profile") != GENERAL_PROFILE
                or any(fresh[k] != details["request"][k]
                       for k in ("task_id", "snapshot", "attempt"))):
            raise RunnerError("Source approval revoked or changed before launch")
        command = _command(candidate, worker_path, image_id, name,
                           sha256, task_id, suite_sha)
        started = now_utc()
        rc, output, timed_out, output_exceeded = runner(command, name, timeout)
    # The worker is no longer running. Host owns append-only evidence.
    status = "infrastructure_failure"
    worker_result = None
    failure = None
    if timed_out:
        failure = "timeout_or_candidate_hang_undetermined"
    elif output_exceeded:
        failure = "docker_output_exceeded_limit"
    elif rc not in (0, 1):
        failure = f"docker_or_worker_exit_{rc}"
    else:
        try:
            worker_result = parse_worker_receipt(
                output, sha256, task_id, suite_sha)
            if ((worker_result["status"] == "worker_failed") != (rc == 1)):
                raise RunnerError("Worker status and exit code conflict")
            status = worker_result["status"]
        except RunnerError as exc:
            failure = str(exc)
    logname = "general_worker_" + started.replace(":", "-").replace(".", "-") + ".log"
    (details["run_dir"] / logname).write_text(
        output[:MAX_LOG_BYTES], encoding="utf8")
    receipt = {
        "record_type": "general_gpu_correctness_receipt",
        "version": WORKER_VERSION,
        "timestamp": started,
        "task_id": task_id,
        "task_split": suite["split"],
        "run_id": details["run_dir"].name,
        "source_sha256": sha256,
        "suite_sha256": suite_sha,
        "case_total": len(suite["cases"]),
        "image_id": image_id,
        "status": status,
        "correctness": (
            worker_result["correctness"] if worker_result else
            {"passed": False, "tests_total": len(suite["cases"]),
             "tests_passed": 0, "tests_failed": 0}),
        "cases": worker_result["cases"] if worker_result else [],
        "failure": (failure if worker_result is None else
                    worker_result.get("failure") or worker_result.get("error")),
        "log_file": logname,
        "benchmark_performed": False,
        "performance": None,
        "source_reviewed": True,
        "gpu_launch_acknowledged": True,
        "isolation": "restricted_docker_gpu_not_security_vm",
        "training_eligible": False,
    }
    append_jsonl(details["run_dir"] / "general_correctness_records.jsonl", receipt)
    append_jsonl(details["run_dir"] / "general_correctness_events.jsonl", {
        "time": now_utc(), "status": status,
        "task_id": task_id, "source_sha256": sha256,
    })
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--sha256", required=True,
                        help="SHA256 printed during personal source inspection")
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--acknowledge-gpu-container-risk",
                        action="store_true")
    a = parser.parse_args(argv)
    try:
        result = execute_reviewed_general(
            a.run_dir, sha256=a.sha256, timeout=a.timeout,
            acknowledged=a.acknowledge_gpu_container_risk)
    except (RunnerError, ApprovalError, ValueError, OSError,
            subprocess.SubprocessError) as exc:
        parser.exit(2, f"Refused: {exc}\n")
    correct = result["correctness"]
    print(f"Task: {result['task_id']} | status: {result['status']}")
    print(f"Correctness: {correct['tests_passed']}/{correct['tests_total']} cases passed")
    print("Performance: NOT MEASURED; no model rewards issued")
    print("Receipt: " + str(a.run_dir / "general_correctness_records.jsonl"))
    return 0 if result["status"] in (
        "correctness_passed", "correctness_failed", "candidate_load_failed") else 1


if __name__ == "__main__":
    raise SystemExit(main())

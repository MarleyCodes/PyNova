"""Timeout-controlled subprocess for the FIXED trusted fixture ONLY.

IMPORTANT: subprocess isolation is NOT a security sandbox. This module never
accepts a path to, imports, or executes a generated kernel. GPU/host are shared.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from .records import now_utc


class TrustedWorkerError(ValueError):
    pass


def evaluate_trusted_in_subprocess(run_directory: str | Path, timeout: float = 180) -> dict:
    if not math.isfinite(timeout) or not 0 < timeout <= 3600:
        raise TrustedWorkerError("timeout must be finite and between 0 and 3600 seconds")
    run_dir = Path(run_directory)
    if run_dir.is_symlink() or not run_dir.is_dir():
        raise TrustedWorkerError("run directory must exist and not be a symlink")
    run_dir = run_dir.resolve(strict=True)
    worker = Path(__file__).resolve().with_name("_trusted_worker.py")
    command = [sys.executable, "-I", str(worker), str(run_dir)]
    stdout = ""
    stderr = ""
    status = "failed"
    return_code = None
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, timeout=timeout,
            cwd=worker.parent.parent, check=False,
        )
        stdout = completed.stdout
        stderr = completed.stderr
        return_code = completed.returncode
        status = "completed" if return_code == 0 else "failed"
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        return_code = None
        stdout = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
    # These are subprocess diagnostics, not evidence of AI candidate evaluation.
    (run_dir / "trusted_worker_stdout.txt").write_text(stdout[-65536:], encoding="utf-8")
    (run_dir / "trusted_worker_stderr.txt").write_text(stderr[-65536:], encoding="utf-8")
    result = {
        "timestamp": now_utc(),
        "record_type": "trusted_fixture_subprocess",
        "status": status,
        "returncode": return_code,
        "timeout_seconds": timeout,
        "source_kind": "trusted_fixture",
        "model_candidate_evaluated": False,
        "execution_isolation": "subprocess_only_not_security_boundary",
        "run_id": run_dir.name,
    }
    (run_dir / "trusted_worker_status.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args(argv)
    try:
        result = evaluate_trusted_in_subprocess(args.run_dir, timeout=args.timeout)
    except (TrustedWorkerError, OSError) as exc:
        parser.exit(2, f"Worker refused: {exc}\n")
    print(f"Trusted fixture subprocess: {result['status']}")
    print("Qwen candidate executed: NO")
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

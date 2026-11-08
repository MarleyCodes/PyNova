"""Candidate-specific source review and tamper checks. NEVER executes candidate code.

An approval is an operator's attestation to manual code review, not sandbox
isolation, and never authorizes running generated code on the host.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

from .records import append_jsonl, now_utc
from .static import validate

MAX_SNAPSHOT_BYTES = 1_048_576
MAX_MANIFEST_BYTES = 65_536
MAX_CANDIDATE_LOG_BYTES = 8_388_608
SHA256_RE = re.compile(r"[a-f0-9]{64}\Z")
SNAPSHOT_RE = re.compile(r"attempt-[0-9]{3}\.py\Z")


class ApprovalError(ValueError):
    """An approval cannot be trusted or created."""


def _load_json_file(path: Path, *, max_bytes: int = MAX_MANIFEST_BYTES) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ApprovalError(f"Required regular file missing, or symlink rejected: {path.name}")
    with path.open("rb") as handle:
        data = handle.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ApprovalError(f"File too large: {path.name}")
    try:
        obj = json.loads(data)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ApprovalError(f"Invalid JSON in {path.name}") from exc
    if not isinstance(obj, dict):
        raise ApprovalError(f"Expected JSON object in {path.name}")
    return obj


def _run_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_symlink() or not path.is_dir():
        raise ApprovalError("Run directory must exist and must not be a symlink")
    return path.resolve(strict=True)


def inspect(run_directory: str | Path) -> dict:
    """Check manifest, registered candidate and exact on-disk bytes; no import."""
    run_dir = _run_path(run_directory)
    request = _load_json_file(run_dir / "evaluation_request.json")
    if request.get("record_type") != "evaluation_request":
        raise ApprovalError("Unexpected evaluation request type")
    snapshot = request.get("snapshot")
    expected = request.get("source_sha256")
    if not isinstance(snapshot, str) or not SNAPSHOT_RE.fullmatch(snapshot):
        raise ApprovalError("Invalid or unsafe snapshot name")
    if not isinstance(expected, str) or not SHA256_RE.fullmatch(expected):
        raise ApprovalError("Invalid snapshot SHA-256 in request")
    if request.get("status") != "blocked_no_isolated_runner" or request.get("candidate_executed") is not False:
        raise ApprovalError("Unexpected execution status in request")
    candidate_path = run_dir / snapshot
    if candidate_path.is_symlink() or not candidate_path.is_file():
        raise ApprovalError("Snapshot missing or symlink; refusing review")
    with candidate_path.open("rb") as handle:
        source_bytes = handle.read(MAX_SNAPSHOT_BYTES + 1)
    if len(source_bytes) > MAX_SNAPSHOT_BYTES:
        raise ApprovalError("Snapshot exceeds 1 MiB")
    actual = hashlib.sha256(source_bytes).hexdigest()
    if actual != expected:
        raise ApprovalError("Snapshot changed! Its SHA-256 differs from evaluation request")
    try:
        source = source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ApprovalError("Snapshot is not UTF-8") from exc
    issues = validate(source)
    if issues:
        raise ApprovalError("Snapshot no longer passes structural checks")

    candidates_path = run_dir / "candidates.jsonl"
    if candidates_path.is_symlink() or not candidates_path.is_file():
        raise ApprovalError("Candidate registry absent or a symlink")
    with candidates_path.open("rb") as handle:
        registry_bytes = handle.read(MAX_CANDIDATE_LOG_BYTES + 1)
    if len(registry_bytes) > MAX_CANDIDATE_LOG_BYTES:
        raise ApprovalError("Candidate registry exceeds size limit")
    matching = []
    try:
        for line in registry_bytes.decode("utf-8").splitlines():
            entry = json.loads(line)
            if (entry.get("snapshot") == snapshot
                    and entry.get("source_sha256") == expected
                    and entry.get("attempt") == request.get("attempt")
                    and entry.get("task_id") == request.get("task_id")
                    and entry.get("run_id") == run_dir.name
                    and entry.get("static_validation", {}).get("status") == "passed"):
                matching.append(entry)
    except (UnicodeError, json.JSONDecodeError, AttributeError, TypeError) as exc:
        raise ApprovalError("Malformed candidate registry") from exc
    if len(matching) != 1:
        raise ApprovalError("Expected one matching, statically validated candidate registration")
    return {
        "run_dir": run_dir,
        "request": request,
        "snapshot": snapshot,
        "sha256": actual,
        "source": source,
        "record": matching[0],
    }


def _approval_path(run_dir: Path) -> Path:
    return run_dir / "review_approval.json"


def approve(run_directory: str | Path, *, expected_sha256: str, reviewed: bool) -> dict:
    """Record affirmative manual review of exact bytes; still NOT permission to run."""
    if reviewed is not True:
        raise ApprovalError("Explicit --reviewed-source confirmation is required")
    details = inspect(run_directory)
    if expected_sha256 != details["sha256"]:
        raise ApprovalError("Typed --sha256 does not match the inspected candidate")
    run_dir = details["run_dir"]
    if (run_dir / "review_revoked.json").exists():
        raise ApprovalError("Review was revoked; create a new run for new approval")
    approval = {
        "schema_version": 1,
        "record_type": "candidate_review_approval",
        "approved_at": now_utc(),
        "run_id": run_dir.name,
        "task_id": details["request"]["task_id"],
        "attempt": details["request"]["attempt"],
        "snapshot": details["snapshot"],
        "source_sha256": details["sha256"],
        "operator_attestation": "I have personally reviewed the exact source snapshot",
        "review_status": "reviewed_exact_snapshot",
        "execution_status": "blocked_no_isolated_runner",
        "execution_authorized": False,
        "candidate_executed": False,
        "training_eligible": False,
    }
    path = _approval_path(run_dir)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(approval, handle, indent=2)
            handle.write("\n")
    except FileExistsError as exc:
        raise ApprovalError("Review approval already exists; will not overwrite it") from exc
    append_jsonl(run_dir / "approval_events.jsonl", {
        "event": "review_approved", "time": now_utc(),
        "source_sha256": details["sha256"],
        "execution_authorized": False,
    })
    return approval


def verify(run_directory: str | Path) -> dict:
    """Reject changed/revoked approvals. Does not execute or authorize code."""
    details = inspect(run_directory)
    path = _approval_path(details["run_dir"])
    approval = _load_json_file(path)
    if (details["run_dir"] / "review_revoked.json").exists():
        raise ApprovalError("Approval was revoked")
    for key, value in (
        ("record_type", "candidate_review_approval"),
        ("run_id", details["run_dir"].name),
        ("task_id", details["request"]["task_id"]),
        ("attempt", details["request"]["attempt"]),
        ("snapshot", details["snapshot"]),
        ("source_sha256", details["sha256"]),
        ("review_status", "reviewed_exact_snapshot"),
        ("execution_status", "blocked_no_isolated_runner"),
        ("execution_authorized", False),
        ("candidate_executed", False),
    ):
        if approval.get(key) != value:
            raise ApprovalError(f"Review approval inconsistent: {key}")
    return approval


def revoke(run_directory: str | Path) -> dict:
    """Permanently invalidate this run's approval; keep audit history."""
    approval = verify(run_directory)
    details = inspect(run_directory)
    revocation = {
        "record_type": "candidate_review_revocation",
        "revoked_at": now_utc(),
        "run_id": details["run_dir"].name,
        "source_sha256": approval["source_sha256"],
        "execution_authorized": False,
    }
    with (details["run_dir"] / "review_revoked.json").open("x", encoding="utf-8") as handle:
        json.dump(revocation, handle, indent=2)
        handle.write("\n")
    append_jsonl(details["run_dir"] / "approval_events.jsonl", {
        "event": "review_revoked", "time": now_utc(),
        "source_sha256": approval["source_sha256"],
    })
    return revocation


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("inspect", "approve", "verify", "revoke"):
        sub = commands.add_parser(action)
        sub.add_argument("run_dir", type=Path, help="exact autokernel_runs/run-* directory")
        if action == "approve":
            sub.add_argument("--sha256", required=True, help="copy the full hash after inspecting source")
            sub.add_argument("--reviewed-source", action="store_true", help="affirm you read this exact source")
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            data = inspect(args.run_dir)
            print(f"Run: {data['run_dir']}")
            print(f"Task: {data['request']['task_id']}")
            print(f"Snapshot: {data['snapshot']}")
            print(f"SHA-256: {data['sha256']}")
            print("=== SOURCE (read and review before approval) ===")
            for i, line in enumerate(data["source"].splitlines(), 1):
                print(f"{i:4d} | {line}")
            print("=== Generated-code execution remains BLOCKED ===")
        elif args.command == "approve":
            result = approve(args.run_dir, expected_sha256=args.sha256, reviewed=args.reviewed_source)
            print(f"Reviewed exact candidate hash: {result['source_sha256']}")
            print("Execution requires a separate, explicit GPU container launch.")
        elif args.command == "verify":
            result = verify(args.run_dir)
            print(f"Review valid for exact hash: {result['source_sha256']}")
            print("Execution remains BLOCKED.")
        else:
            result = revoke(args.run_dir)
            print(f"Review revoked for: {result['source_sha256']}")
    except (ApprovalError, OSError) as exc:
        parser.exit(2, f"Refused: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

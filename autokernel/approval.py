"""Exact-hash source checks and two distinct authorization provenance modes.

Manual review means an operator personally inspected the complete source.
Trusted-template verification instead proves exact equality to a narrow,
versioned, fully deterministic allowlisted renderer; it NEVER claims a human
review. Both modes still require separate explicit bounded GPU authorization.

Neither mode imports or executes a candidate, and GPU Docker is NOT a VM.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re

from .records import append_jsonl, now_utc
from .static import validate
from .general_validation import GENERAL_PROFILE, validate_general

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
    profile = request.get("validation_profile", "legacy_template_v1")
    if profile == "legacy_template_v1":
        issues = validate(source)
        if issues:
            raise ApprovalError("Snapshot no longer passes legacy structural checks")
    elif profile == GENERAL_PROFILE:
        # Only this separately opted-in manual-review mode uses a general
        # signature preflight; legacy template evidence remains unchanged.
        try:
            report = validate_general(source, request.get("task_id"))
        except (ValueError, TypeError) as exc:
            raise ApprovalError("Invalid general validator task") from exc
        if not report["review_eligible"]:
            raise ApprovalError("General structural gate rejected snapshot")
    else:
        raise ApprovalError("Unknown validation profile")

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
                    and entry.get("static_validation", {}).get("status") == "passed"
                    and ((profile == "legacy_template_v1"
                          and entry.get("validation_profile") in
                          (None, "legacy_template_v1"))
                         or (profile == GENERAL_PROFILE
                             and entry.get("validation_profile") == GENERAL_PROFILE
                             and entry.get("source_kind") == "model_generated"
                             and entry.get("static_validation", {}).get("profile")
                             == GENERAL_PROFILE))):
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
        "validation_profile": profile,
    }


def _approval_path(run_dir: Path) -> Path:
    return run_dir / "review_approval.json"


def _trusted_approval_path(run_dir: Path) -> Path:
    return run_dir / "trusted_template_verification.json"


def _canonical_template_proof(details: dict) -> dict:
    """Prove exact source derives solely from a pinned trusted training template.

    This path intentionally excludes arbitrary model-authored Python, holdout
    tasks, non-v31/v29 origins, free-form proposals, and changes in the
    canonical renderer since source creation.
    """
    from .correctness_templates import VERSION, check_parameters, render

    if details["validation_profile"] != "legacy_template_v1":
        raise ApprovalError("General model-authored code never qualifies as trusted template")
    if details["record"].get("source_kind") != "trusted_template_parameter_proposal":
        raise ApprovalError("Only fixed-template parameter candidates qualify")
    source_path = Path(__file__).with_name("correctness_templates.py")
    if source_path.is_symlink() or not source_path.is_file():
        raise ApprovalError("Trusted renderer missing or symlinked")
    renderer_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    meta = _load_json_file(details["run_dir"] / "constrained_provenance.json")
    if (meta.get("version") != "correctness_first_generation_v1"
            or meta.get("template_version") != VERSION
            or meta.get("renderer_sha256") != renderer_digest
            or meta.get("source_origin") != "trusted_constant_template_not_model_python"
            or meta.get("source_sha256") != details["sha256"]
            or meta.get("task_id") != details["request"]["task_id"]
            or meta.get("origin") not in (
                "v31_batch_baseline_seed", "v29_preregistered_parameter_grid")):
        raise ApprovalError("Template provenance/origin/renderer hash is not allowlisted")
    params = meta.get("proposal")
    if not isinstance(params, dict) or set(params) != {"block_size", "num_warps"}:
        raise ApprovalError("Invalid trusted parameter proposal")
    try:
        checked = check_parameters(details["request"]["task_id"],
                                   params["block_size"], params["num_warps"])
        expected = render(details["request"]["task_id"], **checked)
    except (ValueError, TypeError) as exc:
        raise ApprovalError("Cannot re-render the pinned trusted source") from exc
    if details["source"].encode("utf-8") != expected.encode("utf-8"):
        raise ApprovalError("Snapshot differs from canonical trusted template bytes")
    return {
        "template_version": VERSION, "renderer_sha256": renderer_digest,
        "template_parameters": checked, "trusted_origin": meta["origin"],
    }


def verify_trusted_template(run_directory: str | Path, *,
                            expected_sha256: str) -> dict:
    """Create a canonical-template verification record, NOT a human review.

    The caller must choose this operation explicitly and the snapshot must
    satisfy the restrictive proof above. Still DOES NOT allow GPU execution.
    """
    details = inspect(run_directory)
    if details["sha256"] != expected_sha256:
        raise ApprovalError("Expected full source SHA-256 differs")
    if (details["run_dir"] / "review_revoked.json").exists():
        raise ApprovalError("Review or canonical verification was revoked")
    if (details["run_dir"] / "review_approval.json").exists():
        raise ApprovalError("Already manually reviewed; cannot mix authorization types")
    proof = _canonical_template_proof(details)
    record = {
        "schema_version": 2,
        "record_type": "candidate_trusted_template_verification",
        "verified_at": now_utc(),
        "run_id": details["run_dir"].name,
        "task_id": details["request"]["task_id"],
        "attempt": details["request"]["attempt"],
        "snapshot": details["snapshot"],
        "source_sha256": details["sha256"],
        **proof,
        "verification_status": "canonical_template_verified",
        "human_source_reviewed": False,
        "operator_attestation": None,
        "execution_status": "blocked_no_isolated_runner",
        "execution_authorized": False,
        "candidate_executed": False,
        "training_eligible": False,
    }
    path = _trusted_approval_path(details["run_dir"])
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2)
            handle.write("\n")
    except FileExistsError as exc:
        raise ApprovalError("Trusted template already verified; will not overwrite") from exc
    append_jsonl(details["run_dir"] / "approval_events.jsonl", {
        "event": "canonical_template_verified_not_human_reviewed",
        "time": now_utc(), "source_sha256": details["sha256"],
        "human_source_reviewed": False, "execution_authorized": False,
    })
    return record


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
    if _trusted_approval_path(run_dir).exists():
        raise ApprovalError("Trusted verification already exists; cannot mix authorization types")
    approval = {
        "schema_version": 1,
        "record_type": "candidate_review_approval",
        "approved_at": now_utc(),
        "run_id": run_dir.name,
        "task_id": details["request"]["task_id"],
        "attempt": details["request"]["attempt"],
        "snapshot": details["snapshot"],
        "source_sha256": details["sha256"],
        "validation_profile": details["validation_profile"],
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
    """Verify manual review OR canonical fixed-template proof, never both."""
    details = inspect(run_directory)
    manual_path = _approval_path(details["run_dir"])
    trusted_path = _trusted_approval_path(details["run_dir"])
    if (details["run_dir"] / "review_revoked.json").exists():
        raise ApprovalError("Approval or template verification was revoked")
    manual_exists = manual_path.exists() or manual_path.is_symlink()
    trusted_exists = trusted_path.exists() or trusted_path.is_symlink()
    if manual_exists == trusted_exists:
        raise ApprovalError("Require exactly one authorization record: review_approval.json (manual review) or trusted_template_verification.json (canonical verification)")
    approval = _load_json_file(manual_path if manual_exists else trusted_path)
    checks = [
        ("run_id", details["run_dir"].name),
        ("task_id", details["request"]["task_id"]),
        ("attempt", details["request"]["attempt"]),
        ("snapshot", details["snapshot"]),
        ("source_sha256", details["sha256"]),
        ("execution_status", "blocked_no_isolated_runner"),
        ("execution_authorized", False),
        ("candidate_executed", False),
    ]
    if manual_exists:
        # Old review records predate the explicit profile field. Require its
        # immutable binding for any new generalized-model execution.
        if details["validation_profile"] == GENERAL_PROFILE:
            checks.append(("validation_profile", GENERAL_PROFILE))
        elif approval.get("validation_profile") not in (None, "legacy_template_v1"):
            raise ApprovalError("Legacy manual review has mismatched validation profile")
        checks.extend([
            ("record_type", "candidate_review_approval"),
            ("review_status", "reviewed_exact_snapshot"),
        ])
    else:
        # Recheck *every* byte and origin on each staging / prelaunch verify.
        proof = _canonical_template_proof(details)
        checks.extend([
            ("schema_version", 2),
            ("record_type", "candidate_trusted_template_verification"),
            ("verification_status", "canonical_template_verified"),
            ("human_source_reviewed", False),
            ("operator_attestation", None),
            ("training_eligible", False),
            *list(proof.items()),
        ])
    for key, value in checks:
        if approval.get(key) != value:
            raise ApprovalError(f"Approval/verification inconsistent: {key}")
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
    for action in ("inspect", "approve", "verify", "revoke", "verify-template"):
        sub = commands.add_parser(action)
        sub.add_argument("run_dir", type=Path, help="exact autokernel_runs/run-* directory")
        if action == "approve":
            sub.add_argument("--sha256", required=True, help="copy the full hash after inspecting source")
            sub.add_argument("--reviewed-source", action="store_true", help="affirm you read this exact source")
        if action == "verify-template":
            sub.add_argument("--sha256", required=True,
                             help="full hash of a pinned canonical trusted template")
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
            print(f"Verified exact source hash: {result['source_sha256']}")
            print("Execution remains BLOCKED.")
        elif args.command == "verify-template":
            result = verify_trusted_template(args.run_dir, expected_sha256=args.sha256)
            print(f"Canonical template verified: {result['source_sha256']}")
            print("Human source review NOT claimed; GPU execution remains BLOCKED.")
        else:
            result = revoke(args.run_dir)
            print(f"Review revoked for: {result['source_sha256']}")
    except (ApprovalError, OSError) as exc:
        parser.exit(2, f"Refused: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

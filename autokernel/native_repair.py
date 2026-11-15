"""Audited, inert Dr. Kernel repair context from one exact-source native run.

This module never imports generated code, compiles a kernel, invokes Docker,
approves a source, or awards training credit. It delegates provenance and
numerical-result verification to the existing read-only native_runner.audit.
"""
import argparse
import json
from pathlib import Path

from .native_contracts import digest, prompt, repair_feedback

VERSION = "pynova_native_audited_repair_v1"
PROMPTABLE_TASKS = frozenset(("polynomial", "stateful_affine"))


class RepairContextError(ValueError):
    """No admissible, audited parent is available for this repair step."""


def prepare_repair(parent_run: Path, expected_task: str) -> dict:
    """Construct model messages ONLY from a previously audited native run.

    No raw candidate outputs, source-supplied instructions, benchmark claims,
    or unverified JSON are promoted to trusted evaluation outcomes.
    """
    from . import native_runner

    run = Path(parent_run)
    if run.is_symlink() or not run.is_dir():
        raise RepairContextError("Parent must be an existing non-symlink run directory")
    if expected_task not in PROMPTABLE_TASKS:
        raise RepairContextError("No independently reviewed native prompt for this repair task")

    # Audit recalculates results against the *original* worker logs and rejects
    # changed code, contract, harness, source approval or fabricated results.
    try:
        result = native_runner.audit(run, require_success=False)
        approval = native_runner.verify(run)
        source_bytes = native_runner.regular(run / "candidate.py")
        evidence_bytes = native_runner.regular(run / "native_result.json", 4_194_304)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise RepairContextError("Parent verification failed: " + str(exc)) from exc

    if approval["task"] != expected_task or result["approval"] != approval:
        raise RepairContextError("Parent task or approval differs")
    if digest(source_bytes) != approval["source_sha256"]:
        raise RepairContextError("Parent source bytes differ from approved SHA-256")
    try:
        parent_source = source_bytes.decode("utf-8")
        feedback_text = evidence_bytes.decode("utf-8")
        parsed_feedback = json.loads(feedback_text)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise RepairContextError("Invalid audited feedback or parent source encoding") from exc
    if parsed_feedback != result:
        raise RepairContextError("Feedback bytes do not match audited receipt")

    status = result["status"]
    if status not in ("correctness_failed", "candidate_execution_failed", "correctness_passed"):
        raise RepairContextError("No candidate-attributable result to repair")
    # repair_feedback deliberately omits hidden input/output arrays and copies
    # only a bounded selection of trusted host-recorded status fields.
    messages = [
        {"role": "user", "content": prompt(expected_task)},
        {"role": "assistant", "content": parent_source},
        {"role": "user", "content": repair_feedback(feedback_text)},
    ]
    lineage = {
        "parent_run": str(run.resolve()),
        "parent_sha256": digest(source_bytes),
        "feedback_sha256": digest(evidence_bytes),
        "parent_task": expected_task,
        "parent_evaluation_status": status,
        "parent_approval_sha256": digest(json.dumps(
            approval, sort_keys=True, separators=(",", ":")).encode("utf-8")),
        "feedback_version": VERSION,
    }
    return {
        "status": status,
        "lineage": lineage,
        "messages": messages,
        "candidate_executed": False,
        "training_eligible": False,
        "approved_for_execution": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent_run", type=Path)
    parser.add_argument("--task", required=True)
    args = parser.parse_args(argv)
    try:
        context = prepare_repair(args.parent_run, args.task)
    except RepairContextError as exc:
        parser.exit(2, f"Cannot prepare audited repair: {exc}\n")
    # CLI never prints full candidate source or private worker measurements.
    print(json.dumps({
        "status": context["status"], "lineage": context["lineage"],
        "candidate_executed": False, "training_eligible": False,
        "next_command": (
            "python -m autokernel.drkernel generate "
            f"--task {args.task} --parent-run {args.parent_run} "
            "--output <fresh-output-directory>"
        ),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

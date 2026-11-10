"""Pure-standard-library experiment records; never imports or executes candidates."""

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .task_catalog import POLYNOMIAL_TASK


SCHEMA_VERSION = 1
TASK_ID = POLYNOMIAL_TASK


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, payload: dict) -> None:
    """Append one self-contained JSON record to an existing run directory."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, allow_nan=False) + "\n")


def candidate_record(
    *, run_dir: Path, attempt: int, snapshot: str, source: str,
    issues: list, model: str, seeded: bool, prompt_file: str | None,
    response_file: str | None, task_id: str = TASK_ID,
) -> dict:
    """Describe an attempted candidate without importing or executing its code."""
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    return {
        "schema_version": SCHEMA_VERSION,
        "record_type": "candidate",
        "timestamp": now_utc(),
        "run_id": run_dir.name,
        "task_id": task_id,
        "attempt": attempt,
        "source_kind": "seed" if seeded else "model_generated",
        "model": None if seeded else model,
        "snapshot": snapshot,
        "source_sha256": digest,
        "prompt_file": prompt_file,
        "response_file": response_file,
        "static_validation": {
            "status": "passed" if not issues else "failed",
            "issues": [asdict(issue) for issue in issues],
        },
        "execution": {"status": "not_run", "reason": "untrusted_candidate"},
        "correctness": {"status": "not_tested"},
        "performance": {"status": "not_measured"},
        "training_eligible": False,
    }


def register_candidate(run_dir: Path, entry: dict) -> None:
    append_jsonl(run_dir / "candidates.jsonl", entry)


def register_evaluation_request(run_dir: Path, entry: dict) -> dict:
    """Create an inert *request*, not an executable job or approval token."""
    request = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "evaluation_request",
        "created_at": now_utc(),
        "task_id": entry["task_id"],
        "attempt": entry["attempt"],
        "snapshot": entry["snapshot"],
        "source_sha256": entry["source_sha256"],
        "status": "blocked_no_isolated_runner",
        **({"validation_profile": entry["validation_profile"]}
           if "validation_profile" in entry else {}),
        "approval": "not_granted",
        "candidate_executed": False,
        "note": "Not an executable queue. A future isolated runner and explicit approval of this exact hash are required.",
    }
    path = run_dir / "evaluation_request.json"
    path.write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
    return request

"""Re-score an existing v0.35 comparison with generalized non-executing Triton preflight.

No model re-inference, no Python import of candidate modules, no GPU calls.
Optionally creates NEW inert, exact-hash review requests for manual approval;
never auto-approves or runs a candidate. Original v0.35 outputs are unchanged.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile

from autokernel.general_validation import (
    GENERAL_PROFILE, MAX_SOURCE_BYTES, validate_general)
from autokernel.records import (
    candidate_record, register_candidate, register_evaluation_request)
from autokernel.task_catalog import BY_ID
from autokernel.general_workloads import SUPPORTED as GENERAL_GPU_SUPPORTED

VERSION = "v36_general_revalidation_v1"


def _read_object(path: Path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or symlinked input: " + str(path))
    data = path.read_bytes()
    if len(data) > MAX_SOURCE_BYTES:
        raise ValueError("Oversize input: " + str(path))
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("Expected JSON object: " + str(path))
    return result


def _write(path, record):
    path.write_text(json.dumps(record, allow_nan=False, indent=2,
                               sort_keys=True) + "\n", encoding="utf8")


def _review_request(dest: Path, task_id: str, model: str, source: str,
                    preflight: dict):
    """Create inert run with matching records; never run or grant approval."""
    dest.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="run-", dir=dest))
    (folder / "attempt-001.py").write_text(source, encoding="utf8")
    entry = candidate_record(
        run_dir=folder, attempt=1, snapshot="attempt-001.py",
        source=source, issues=[], model=f"v36_replay_{model}",
        seeded=False, prompt_file=None, response_file=None, task_id=task_id)
    entry["source_kind"] = "model_generated"
    entry["validation_profile"] = GENERAL_PROFILE
    entry["static_validation"]["profile"] = GENERAL_PROFILE
    entry["general_preflight"] = preflight
    entry["training_eligible"] = False
    register_candidate(folder, entry)
    register_evaluation_request(folder, entry)
    # Approval logic re-verifies source AND the general profile on every call.
    from autokernel.approval import inspect
    details = inspect(folder)
    if details["sha256"] != hashlib.sha256(source.encode("utf8")).hexdigest():
        raise AssertionError("Registered source differs from reviewed bytes")
    return str(folder.resolve())


def audit(experiment: Path, dest: Path, *, prepare_review=False):
    """Use existing generated outputs; bind exact source hashes and task IDs."""
    if (experiment.is_symlink() or not experiment.is_dir()
            or dest.exists() or dest.is_symlink()
            or not dest.parent.is_dir()):
        raise ValueError("Invalid source directory or output must be new")
    manifest = _read_object(experiment / "manifest.json")
    if manifest.get("version") != "v35_base_adapter_generation_v1":
        raise ValueError("Expected v0.35 matched model comparison")
    declared_tasks = manifest.get("task_ids")
    if (not isinstance(declared_tasks, list) or not declared_tasks
            or len(set(declared_tasks)) != len(declared_tasks)
            or any(x not in BY_ID for x in declared_tasks)):
        raise ValueError("Invalid original benchmark task identifiers")
    dest.mkdir()
    output = []
    for task_id in declared_tasks:
        for model in ("base", "adapted"):
            folder = experiment / "outputs" / task_id / model
            record = _read_object(folder / "result.json")
            source_file = folder / "candidate.py"
            if source_file.is_symlink() or not source_file.is_file():
                raise ValueError("Missing original code: " + str(source_file))
            source_bytes = source_file.read_bytes()
            if not source_bytes or len(source_bytes) > MAX_SOURCE_BYTES:
                raise ValueError("Invalid original source length")
            original_hash = hashlib.sha256(source_bytes).hexdigest()
            if (record.get("task") != task_id or record.get("model") != model
                    or record.get("source_sha256") != original_hash):
                raise ValueError("Original generated source identity changed")
            try:
                source = source_bytes.decode("utf8")
            except UnicodeDecodeError as exc:
                raise ValueError("Original code not UTF-8") from exc
            preflight = validate_general(source, task_id)
            supports_gpu = task_id in GENERAL_GPU_SUPPORTED
            finished = record.get("finished_before_token_budget") is True
            # A canonical @jit declaration prevents accidentally scoring
            # pure PyTorch calls as Triton optimizations; manual review still
            # must verify that candidate actually launches it.
            gpu_reviewable = (preflight["review_eligible"]
                              and preflight["triton_evidence"]
                              and finished and supports_gpu)
            review_dir = (
                _review_request(dest / "review_requests", task_id, model,
                                source, preflight)
                if prepare_review and gpu_reviewable else None)
            output.append({
                "task": task_id, "model": model,
                "split": BY_ID[task_id].split,
                "sha256": original_hash,
                "original_legacy_gate_accepted":
                    record.get("static", {}).get("auto_kernel_static") is True,
                "finished_before_token_budget": finished,
                "gpu_runner_supported": supports_gpu,
                "general_preflight": preflight,
                "gpu_reviewable": gpu_reviewable,
                "review_request": review_dir,
                "gpu_correctness": "not_tested",
                "gpu_performance": "not_measured",
                "reward": None,
            })

    counts = {}
    for model in ("base", "adapted"):
        rows = [r for r in output if r["model"] == model]
        warnings = Counter(a["code"] for r in rows
                           for a in r["general_preflight"]["advisories"])
        counts[model] = {
            "generated": len(rows),
            "python_syntax": sum(r["general_preflight"]["python_syntax"]
                                 for r in rows),
            "candidate_signature": sum(
                r["general_preflight"]["candidate_signature"] for r in rows),
            "general_review_eligible": sum(
                r["general_preflight"]["review_eligible"] for r in rows),
            "gpu_reviewable": sum(r["gpu_reviewable"] for r in rows),
            "gpu_verified_correct": 0,
            "warning_codes": dict(sorted(warnings.items())),
        }
    summary = {
        "version": VERSION,
        "source_experiment": str(experiment.resolve()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest_sha256": hashlib.sha256(
            (experiment / "manifest.json").read_bytes()).hexdigest(),
        "source_experiment_preserved": True,
        "manual_review_only": True,
        "generated_code_executed": False,
        "gpu_correctness_verified": False,
        "performance_measured": False,
        "training_rewards_generated": False,
        "model_counts": counts,
        "outputs": output,
    }
    _write(dest / "audit.json", summary)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", type=Path, help="v0.35 .../experiment directory")
    p.add_argument("--output", type=Path)
    p.add_argument("--prepare-review", action="store_true",
                   help="create inert review requests ONLY, no approval or execution")
    args = p.parse_args(argv)
    output = args.output or (
        Path("training/v36-audits") /
        ("audit-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = audit(args.experiment, output, prepare_review=args.prepare_review)
    for name, count in summary["model_counts"].items():
        print(f"{name}: {count['generated']} generated, "
              f"{count['general_review_eligible']} general-review eligible, "
              f"{count['gpu_reviewable']} structurally eligible for GPU review")
        print("  advisories:",count["warning_codes"])
    print("Report:",output.resolve() / "audit.json")
    print("No candidate has been executed or approved.")


if __name__ == "__main__":
    main()

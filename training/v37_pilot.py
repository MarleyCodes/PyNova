"""v0.37 pilot coordinator: inert preparation, calibration tracking and summaries.

Prepares immutable review requests for the frozen v0.35 comparison and fixed
hand-authored good/bad fixtures. DOES NOT approve or launch source code.
Only separately invoked autokernel.general_container_runner starts GPU work.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from autokernel.approval import ApprovalError, inspect, verify
from autokernel.correctness_reward_preview import preview_reward
from autokernel.general_validation import validate_general
from autokernel.general_workloads import suite_identity
from autokernel.v37_fixture_sources import FIXTURES
from training.v36_revalidate import audit, _review_request

VERSION = "v37_calibrated_correctness_pilot_v1"
ROOT = Path("training/v37-pilots")


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True,
                               allow_nan=False) + "\n", encoding="utf8")


def _read(path):
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ValueError("Missing or symlinked pilot file: " + str(p))
    data = p.read_bytes()
    if len(data) > 2_000_000:
        raise ValueError("Pilot manifest too large")
    return json.loads(data)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def latest_pilot():
    options = [x.parent for x in ROOT.glob("*/pilot.json")
               if x.is_file() and not x.is_symlink()]
    if not options:
        raise ValueError("No v0.37 pilot exists; run prepare")
    return sorted(options)[-1]


def latest_v35():
    root = Path.home() / "projects" / "autokernel-v35" / "training/v35-runs"
    manifests = [p for p in root.glob("*/experiment/manifest.json")
                 if p.is_file() and not p.is_symlink()]
    if not manifests:
        raise ValueError("No v0.35 experiment at " + str(root))
    return max(manifests, key=lambda p:p.stat().st_mtime).parent


def prepare(pilot_dir: Path, v35_experiment: Path):
    if pilot_dir.exists() or pilot_dir.is_symlink():
        raise ValueError("Pilot output must not exist yet")
    if not pilot_dir.parent.is_dir():
        raise ValueError("Create pilot root first")
    pilot_dir.mkdir()
    comparison = audit(
        v35_experiment, pilot_dir / "comparison", prepare_review=True)
    entries = []
    for row in comparison["outputs"]:
        entries.append({
            "kind": "generated",
            "name": f"{row['model']}:{row['task']}",
            "model": row["model"],
            "task_id": row["task"],
            "task_split": row["split"],
            "source_sha256": row["sha256"],
            "review_dir": row["review_request"],
            "expected_status": None,
            "expected_failure_stage": None,
            "reason_if_unreviewable": (
                None if row["review_request"] is not None
                else "syntax/signature/JIT/completion not reviewable"),
        })

    fixtures_root = pilot_dir / "fixture_reviews"
    for fixture in FIXTURES:
        checked = validate_general(fixture.source, fixture.task_id)
        if not checked["review_eligible"] or not checked["triton_evidence"]:
            raise AssertionError(
                f"Trusted fixture does not satisfy entrypoint preflight: {fixture.name}")
        run_dir = _review_request(
            fixtures_root, fixture.task_id, "fixture_" + fixture.name,
            fixture.source, checked)
        entries.append({
            "kind": "fixture", "name": fixture.name, "model": None,
            "task_id": fixture.task_id,
            "task_split": "calibration",
            "source_sha256": _sha(fixture.source.encode("utf8")),
            "review_dir": run_dir,
            "expected_status": fixture.expected,
            "expected_failure_stage": fixture.expected_failure_stage,
            "reason_if_unreviewable": None,
        })
    # Calibrate trusted reference and failure detection BEFORE trying model code.
    # Manual operator approvals are never created here.
    entries.sort(key=lambda item: 0 if item["kind"] == "fixture" else 1)
    manifest = {
        "version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_v35": str(v35_experiment.resolve()),
        "v35_manifest_sha256": comparison["source_manifest_sha256"],
        "source_v35_unchanged": True,
        "candidate_code_executed": False,
        "gpu_execution_authorized": False,
        "training_rewards_issued": False,
        "entries": entries,
    }
    _write(pilot_dir / "pilot.json", manifest)
    return manifest


def _first_receipt(folder: Path, entry):
    journal = folder / "general_correctness_records.jsonl"
    if journal.is_symlink() or not journal.is_file():
        return None
    lines = journal.read_text(encoding="utf8").splitlines()
    if not lines:
        return None
    record = json.loads(lines[0])  # Pre-register first outcome; don't cherry pick.
    _, suite_sha = suite_identity(entry["task_id"])
    if (record.get("record_type") != "general_gpu_correctness_receipt"
            or record.get("version") != "general_gpu_correctness_v1"
            or record.get("task_id") != entry["task_id"]
            or record.get("source_sha256") != entry["source_sha256"]
            or record.get("suite_sha256") != suite_sha
            or record.get("case_total") !=
               len(suite_identity(entry["task_id"])[0]["cases"])
            or record.get("benchmark_performed") is not False
            or record.get("performance") is not None
            or record.get("source_reviewed") is not True
            or record.get("gpu_launch_acknowledged") is not True):
        raise ValueError("Incorrect/forged/incompatible GPU receipt identity")
    # Re-validate stored per-case evidence on every read. Source-hash and
    # suite checks alone must not turn a manually edited journal into success.
    from autokernel.general_container_runner import (
        PREFIX, parse_worker_receipt)
    from autokernel.container_runner import RunnerError
    if record["status"] in (
            "correctness_passed", "correctness_failed",
            "candidate_load_failed", "worker_failed"):
        evidence = {
            "version": record["version"],
            "task_id": record["task_id"],
            "source_sha256": record["source_sha256"],
            "suite_sha256": record["suite_sha256"],
            "status": record["status"],
            "correctness": record["correctness"],
            "cases": record["cases"],
            "benchmark_performed": record["benchmark_performed"],
            "performance": record["performance"],
        }
        if record["status"] == "candidate_load_failed":
            evidence["failure"] = record["failure"]
        parse_worker_receipt(
            PREFIX + json.dumps(evidence, allow_nan=False),
            entry["source_sha256"], entry["task_id"], suite_sha)
    elif record["status"] == "infrastructure_failure":
        if (record["correctness"].get("passed") is not False
                or record["cases"] or record["correctness"].get("tests_passed") != 0):
            raise ValueError("Infrastructure failure cannot claim correctness")
    else:
        raise ValueError("Unknown stored GPU result status")
    # Records remain local evidence, NOT attestation against malicious code.
    return record


def summarize(pilot_dir: Path):
    manifest = _read(pilot_dir / "pilot.json")
    if manifest.get("version") != VERSION:
        raise ValueError("Unknown pilot version")
    rows = []
    for entry in manifest["entries"]:
        run = entry["review_dir"]
        status = "not_reviewable" if run is None else "pending_manual_review"
        receipt = None
        if run is not None:
            folder = Path(run)
            if folder.is_symlink() or not folder.is_dir():
                raise ValueError("Missing review request for " + entry["name"])
            info = inspect(folder)
            if info["sha256"] != entry["source_sha256"]:
                raise ValueError("Original reviewed source hash changed")
            # Revocation invalidates further use of the underlying run.
            if (folder / "review_revoked.json").exists():
                status = "revoked"
            elif (folder / "review_approval.json").is_file():
                try:
                    approval = verify(folder)
                    if approval["source_sha256"] != entry["source_sha256"]:
                        raise ValueError("Approval hash differs from source")
                    status = "approved_not_evaluated"
                except ApprovalError:
                    status = "invalid_approval"
            if status == "approved_not_evaluated":
                receipt = _first_receipt(folder, entry)
                if receipt is not None:
                    status = receipt["status"]
        rows.append({
            **entry, "review_status": status,
            "gpu_receipt": receipt is not None,
            "correctness": (receipt.get("correctness") if receipt else None),
            "preview": preview_reward(receipt),
            "calibration_match": (
                bool(receipt and receipt["status"] == entry["expected_status"]
                     and (entry["expected_failure_stage"] is None or
                          any(c.get("failure_stage") == entry["expected_failure_stage"]
                              for c in receipt["cases"])))
                if entry["kind"] == "fixture" else None),
        })

    fixture_rows = [r for r in rows if r["kind"] == "fixture"]
    fixture_complete = all(r["calibration_match"] is True
                           for r in fixture_rows) and len(fixture_rows) == len(FIXTURES)
    comparison = {}
    for model in ("base", "adapted"):
        subset = [r for r in rows if r["kind"] == "generated"
                  and r["model"] == model]
        comparison[model] = {
            "total_tasks": len(subset),
            "reviewable_tasks": sum(r["review_dir"] is not None for r in subset),
            "gpu_tested_tasks": sum(r["gpu_receipt"] for r in subset),
            "functionally_correct_tasks": sum(
                r["review_status"] == "correctness_passed" for r in subset),
            "incorrect_or_unloadable": sum(
                r["review_status"] in ("correctness_failed", "candidate_load_failed")
                for r in subset),
            "unmeasured_tasks": sum(
                r["review_status"] not in (
                    "correctness_passed", "correctness_failed", "candidate_load_failed")
                for r in subset),
        }
    return {
        "version": "v37_pilot_report_v1",
        "pilot_dir": str(pilot_dir.resolve()),
        "fixtures_total": len(fixture_rows),
        "fixtures_gpu_tested": sum(r["gpu_receipt"] for r in fixture_rows),
        "fixtures_matching_expectations": sum(r["calibration_match"] is True
                                              for r in fixture_rows),
        "all_calibration_fixtures_match": fixture_complete,
        "models": comparison,
        "is_trained_model_superior": None,
        "speed_benchmark_performed": False,
        "training_rewards_issued": False,
        "caution": (
            "Unreviewable or untested code is unmeasured, not automatically "
            "functionally incorrect. Scores are diagnostic until calibration "
            "and independent held-out validation. No timing data."),
        "entries": rows,
    }


def _print_status(report):
    print("v0.37 pilot:", report["pilot_dir"])
    print(f"Fixture calibration: {report['fixtures_matching_expectations']}/"
          f"{report['fixtures_total']} expected outcomes verified")
    for name, data in report["models"].items():
        print(f"{name}: {data['gpu_tested_tasks']}/{data['total_tasks']} "
              f"GPU-tested, {data['functionally_correct_tasks']} correct, "
              f"{data['unmeasured_tasks']} unmeasured")
    print("Performance: NOT MEASURED | RL training rewards: DISABLED")


def _print_next(report):
    for row in report["entries"]:
        if row["review_dir"] is None:
            continue
        if row["review_status"] == "pending_manual_review":
            print("Next review:",row["name"])
            print("1. Inspect complete source:")
            print("   python -m autokernel.approval inspect",row["review_dir"])
            print("2. ONLY after personally reviewing exact source:")
            print("   python -m autokernel.approval approve",
                  row["review_dir"],"--sha256",row["source_sha256"],
                  "--reviewed-source")
            print("3. Then rerun: python -m training.v37_pilot next")
            return
        if row["review_status"] == "approved_not_evaluated":
            print("Next GPU correctness run:",row["name"])
            print("   python -m autokernel.general_container_runner",
                  row["review_dir"],"--sha256",row["source_sha256"],
                  "--acknowledge-gpu-container-risk")
            print("Run only after reviewing the exact source and risks.")
            return
    print("No pending review/evaluation tasks; check status and report.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "status", "next", "report"))
    p.add_argument("--source", type=Path,
                   help="explicit frozen v0.35 experiment folder")
    p.add_argument("--pilot", type=Path,
                   help="existing pilot folder, default newest")
    a = p.parse_args(argv)
    if a.action == "prepare":
        target = a.pilot or (
            ROOT / ("pilot-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
        target.parent.mkdir(parents=True, exist_ok=True)
        source = a.source or latest_v35()
        manifest = prepare(target, source)
        print("Prepared", len(manifest["entries"]),
              "inert, source-hash-bound source records.")
        print("Pilot:",target.resolve())
        print("No candidate code executed, reviewed or approved.")
        print("Next command: python -m training.v37_pilot next")
        return
    folder = a.pilot or latest_pilot()
    report = summarize(folder)
    _print_status(report)
    if a.action == "next":
        _print_next(report)
    if a.action == "report":
        output = folder / "report.json"
        _write(output, report)
        print("Detailed per-task report:", output.resolve())


if __name__ == "__main__":
    main()

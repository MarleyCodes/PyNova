"""v0.31: operator-controlled batch workflow for trusted-template experiments.

PREPARATION: generate inert, fixed-template baselines for training tasks, and
preregister v0.29 paired studies. REVIEW: display exact candidate source,
requiring a separate full-SHA manual attestation per candidate.
EXECUTION: only after an explicit bounded batch acknowledgement and an
exact-hash plan confirmation, run already-reviewed snapshots sequentially.

Never executes generated source on the host, never automatically approves,
never launches GPUs during seed/review/prepare/plan/report, never converts
observational results into rewards or changes v0.29 decision rules.
GPU Docker is restricted, NOT a security VM.
"""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import hashlib
import json
from pathlib import Path
import shlex
import sys

from .approval import (
    ApprovalError, approve, inspect, verify, verify_trusted_template,
    _canonical_template_proof,
)
from .container_runner import execute_reviewed
from .correctness_first import build_candidate
from .correctness_templates import SUPPORTED, check_parameters, render, VERSION as TEMPLATE_VERSION
from .dataset import _jsonl, RUN_RE
from .paired_runner import execute_pair
from .records import now_utc
from . import template_tuning as tuning

VERSION = "operator_batch_workflow_v1"
SEED_ORIGIN = "v31_batch_baseline_seed"
BASE_PARAMS = {"block_size": 256, "num_warps": 4}
MAX_BATCH_RUNS = 24
DEFAULT_TASKS = tuple(sorted(SUPPORTED - {"elementwise_abs_015"}))


def _checked_dir(path):
    p = Path(path)
    if p.is_symlink() or not p.is_dir():
        raise ValueError(f"Directory missing or symlinked: {p}")
    return p


def _write_manifest(out, content):
    payload = (json.dumps(content, indent=2, allow_nan=False) + "\n").encode("utf-8")
    (out / "manifest.json").write_bytes(payload)
    (out / "manifest.sha256").write_text(
        hashlib.sha256(payload).hexdigest() + "\n", encoding="ascii")


def _read_seed(workspace):
    out = _checked_dir(workspace)
    manifest = tuning._regular_json(out / "manifest.json")
    digest = out / "manifest.sha256"
    if digest.is_symlink() or not digest.is_file() or digest.stat().st_size > 100:
        raise ValueError("Missing or invalid workspace checksum")
    expected = digest.read_text(encoding="ascii").strip()
    if (len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)
            or hashlib.sha256((out / "manifest.json").read_bytes()).hexdigest() != expected):
        raise ValueError("Workspace manifest checksum differs")
    if (manifest.get("version") != VERSION
            or manifest.get("template_version") != TEMPLATE_VERSION
            or manifest.get("baseline_parameters") != BASE_PARAMS):
        raise ValueError("Unsupported workspace schema, baseline or template version")
    runs = manifest.get("baselines")
    if not isinstance(runs, list) or not runs or len(runs) > len(SUPPORTED):
        raise ValueError("Invalid baseline roster")
    seen = set()
    for item in runs:
        if not isinstance(item, dict):
            raise ValueError("Invalid baseline item")
        task = item.get("task_id")
        if task not in SUPPORTED or task in seen:
            raise ValueError("Repeated or disallowed task")
        seen.add(task)
        path = Path(item["run_dir"])
        if path.is_symlink() or not RUN_RE.fullmatch(path.name) or path.name != item["run_id"]:
            raise ValueError("Unsafe baseline run path")
        detail = inspect(path)
        digest = item.get("source_sha256")
        if (detail["sha256"] != digest
                or detail["request"]["task_id"] != task
                or detail["record"]["source_kind"] != "trusted_template_parameter_proposal"
                or detail["source"] != render(task, **BASE_PARAMS)):
            raise ValueError(f"Baseline source does not match pinned template: {task}")
        provenance = tuning._regular_json(path / "constrained_provenance.json")
        if (provenance.get("origin") != SEED_ORIGIN
                or provenance.get("source_sha256") != digest
                or provenance.get("proposal") != BASE_PARAMS
                or provenance.get("template_version") != TEMPLATE_VERSION):
            raise ValueError("Baseline provenance differs from workspace")
    return manifest


def seed(output, runs_dir, tasks=()):
    """Create hash-pinned, unapproved baseline snapshots. CPU-only."""
    output = Path(output)
    runs_dir = Path(runs_dir)
    if output.exists() or output.is_symlink() or not output.parent.is_dir() or output.parent.is_symlink():
        raise ValueError("Use a new workspace in an existing regular parent directory")
    if runs_dir.is_symlink() or (runs_dir.exists() and not runs_dir.is_dir()):
        raise ValueError("Unsafe run directory")
    wanted = tuple(tasks or DEFAULT_TASKS)
    if not wanted or len(set(wanted)) != len(wanted) or any(t not in SUPPORTED for t in wanted):
        raise ValueError("Provide distinct supported training tasks")
    output.mkdir()
    rows = []
    try:
        for task in wanted:
            params = check_parameters(task, **BASE_PARAMS)
            with redirect_stdout(StringIO()):
                record = build_candidate(
                    task_id=task, proposal_text=json.dumps(params),
                    runs_dir=runs_dir, origin=SEED_ORIGIN)
            expected = hashlib.sha256(render(task, **params).encode("utf-8")).hexdigest()
            if record["source_sha256"] != expected:
                raise ValueError("Baseline renderer hash differs")
            rows.append({
                "task_id": task, "run_id": Path(record["run_dir"]).name,
                "run_dir": str(Path(record["run_dir"]).resolve()),
                "source_sha256": expected, "config": params,
            })
        manifest = {
            "version": VERSION, "template_version": TEMPLATE_VERSION,
            "created_at": now_utc(), "baseline_parameters": BASE_PARAMS,
            "baselines": rows, "manual_source_review_required": True,
            "gpu_executed_by_seed": False, "training_eligible": False,
        }
        _write_manifest(output, manifest)
        return manifest
    except BaseException:
        (output / "INCOMPLETE.txt").write_text(
            "Workspace creation interrupted; preserve runs for audit, do not execute.\n")
        raise


def _candidate_evidence(item):
    """Return first reviewed single-source evaluation, or None; never retry failures."""
    rows = _jsonl(Path(item["run_dir"]) / "experiment_records.jsonl")
    relevant = [r for r in rows if
                r.get("record_type") == "reviewed_container_candidate_evaluation"]
    matching = [r for r in relevant
                if r.get("run_id") == item["run_id"]
                and r.get("source_sha256") == item["source_sha256"]
                and r.get("task_id") == item["task_id"]]
    if len(matching) != len(relevant):
        raise ValueError("Conflicting baseline evaluation evidence")
    if len(matching) > 1:
        raise ValueError("Multiple baseline GPU evaluations: manual inspection required")
    return matching[0] if matching else None


def _approve_status(path, sha):
    try:
        evidence = verify(path)
        if evidence["source_sha256"] != sha:
            raise ValueError("Approval source digest mismatch")
        return True
    except ApprovalError:
        return False


def _review_item(path, sha, *, interactive=False):
    details = inspect(path)
    if details["sha256"] != sha:
        raise ValueError("Review hash mismatch")
    print(f"\n===== {details['request']['task_id']} / {details['run_dir'].name} =====")
    print(f"SHA-256: {sha}")
    for number, line in enumerate(details["source"].splitlines(), 1):
        print(f"{number:4d} | {line}")
    print("===== END SOURCE — no GPU execution =====")
    cmd = (f"{shlex.quote(sys.executable)} -m autokernel.approval approve "
           f"{shlex.quote(str(path))} --sha256 {sha} --reviewed-source")
    print("Manual approval command (only after YOUR review):", cmd)
    if interactive:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise ValueError("Interactive review requires a terminal")
        typed = input("After reviewing every line, type the FULL SHA-256 to approve; Enter skips: ").strip()
        if not typed:
            print("Skipped.")
        elif typed != sha:
            raise ValueError("Typed digest differs; approval refused")
        else:
            approve(path, expected_sha256=sha, reviewed=True)
            print(f"Reviewed exact snapshot recorded: {sha}")


def _canonical_verify_queue(items):
    """Preflight EVERY candidate before creating ANY trusted verification records.

    No human code-review attestation is written. Only the canonical fixed
    renderer and restricted v29/v31 origins are permitted.
    """
    pending = []
    for path, digest in items:
        details = inspect(path)
        if details["sha256"] != digest:
            raise ValueError("Pinned candidate digest differs")
        if _approve_status(path, digest):
            continue
        if (details["run_dir"] / "review_approval.json").exists() or (
                details["run_dir"] / "trusted_template_verification.json").exists() or (
                details["run_dir"] / "review_revoked.json").exists():
            raise ValueError("Existing bad/revoked authorization requires operator attention")
        _canonical_template_proof(details)
        pending.append((path, digest))
    for path, digest in pending:
        verify_trusted_template(path, expected_sha256=digest)
    return len(pending)


def authorize_seeds(workspace):
    """User-delegated deterministic template verification; never GPU."""
    manifest = _read_seed(workspace)
    count = _canonical_verify_queue([
        (item["run_dir"], item["source_sha256"])
        for item in manifest["baselines"]
    ])
    return {
        "canonical_templates_verified": count,
        "human_source_review_claimed": False,
        "gpu_executed": False,
        "training_eligible": False,
    }


def review_seeds(workspace, *, interactive=False):
    manifest = _read_seed(workspace)
    count = 0
    for item in manifest["baselines"]:
        path = Path(item["run_dir"])
        if not _approve_status(path, item["source_sha256"]):
            _review_item(path, item["source_sha256"], interactive=interactive)
            count += 1
    print(f"Unreviewed baseline snapshots examined: {count}")
    return count


def _studies(root):
    root = _checked_dir(root)
    paths = sorted(x for x in root.iterdir() if x.is_dir() and not x.is_symlink())
    if not paths or any(x.is_symlink() for x in root.iterdir()):
        raise ValueError("Study root empty or contains symlinks")
    if len(paths) > len(SUPPORTED):
        raise ValueError("Too many studies")
    result = [(_checked_dir(path), *tuning._checked_manifest(path)) for path in paths]
    ids = [manifest["task_id"] for _, manifest, _, _ in result]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate task studies")
    return result


def prepare_studies(workspace, output_root, runs_dir, configs=()):
    """Reuse v0.29 preregistration unchanged; requires evaluated baselines."""
    manifest = _read_seed(workspace)
    root = Path(output_root)
    if root.exists() or root.is_symlink() or not root.parent.is_dir():
        raise ValueError("Study root must be new, with an existing parent directory")
    # Preflight the ENTIRE roster before creating output directories.
    for item in manifest["baselines"]:
        detail, _, params = tuning._baseline(item["run_dir"])
        if (detail["request"]["task_id"] != item["task_id"]
                or detail["sha256"] != item["source_sha256"] or params != BASE_PARAMS):
            raise ValueError("Baseline identity differs from seed manifest")
    root.mkdir()
    studies = []
    for item in manifest["baselines"]:
        out = root / item["task_id"]
        created = tuning.prepare(
            item["run_dir"], out, runs_dir=runs_dir, config_values=configs)
        studies.append({
            "task_id": item["task_id"], "directory": str(out),
            "candidates": len(created["candidates"])
        })
    return studies


def authorize_studies(root):
    """Verify all study snapshots against the exact canonical renderer."""
    queue = [
        (path, candidate["source_sha256"])
        for _, _, _, candidates in _studies(root)
        for candidate, path in candidates
    ]
    count = _canonical_verify_queue(queue)
    return {
        "canonical_templates_verified": count,
        "human_source_review_claimed": False,
        "gpu_executed": False,
        "training_eligible": False,
    }


def review_studies(root, *, interactive=False):
    count = 0
    for _, manifest, _, candidates in _studies(root):
        for item, path in candidates:
            if not _approve_status(path, item["source_sha256"]):
                _review_item(path, item["source_sha256"], interactive=interactive)
                count += 1
    print(f"Unreviewed study snapshots examined: {count}")
    return count


def _op(kind, directory, parent, child, parent_sha, child_sha, task):
    return {
        "kind": kind, "study": str(Path(directory).resolve()) if directory else None,
        "task_id": task,
        "parent_run": str(Path(parent).resolve()),
        "child_run": str(Path(child).resolve()),
        "parent_sha256": parent_sha, "child_sha256": child_sha,
    }


def _plan_hash(ops, *, manifests=()):
    # Pin both concrete commands AND the immutable study/workspace manifests.
    # Recompute this exact hash immediately before approving a bounded batch.
    canonical = json.dumps({
        "version": VERSION, "operations": ops,
        "manifest_digests": list(manifests),
    }, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _manifest_digest(path):
    return hashlib.sha256((Path(path) / "manifest.json").read_bytes()).hexdigest()


def bootstrap(output, runs_dir, tasks=()):
    """One CPU-only command: generate and verify fixed trusted baselines."""
    generated = seed(output, runs_dir, tasks)
    status = authorize_seeds(output)
    return {
        "created_baselines": len(generated["baselines"]),
        **status, "baseline_plan": baseline_plan(output),
    }


def baseline_plan(workspace):
    manifest = _read_seed(workspace)
    ops, blocked, completed = [], [], []
    for item in manifest["baselines"]:
        existing = _candidate_evidence(item)
        if existing:
            completed.append({"task_id": item["task_id"], "status": existing["status"]})
            if existing["status"] != "evaluated" or existing.get("correctness", {}).get("passed") is not True:
                blocked.append(f"Baseline {item['task_id']} evaluated unsuccessfully; no automatic retry")
            continue
        if not _approve_status(item["run_dir"], item["source_sha256"]):
            blocked.append(f"Unapproved baseline: {item['task_id']}")
        ops.append(_op("baseline", None, item["run_dir"], item["run_dir"],
                       item["source_sha256"], item["source_sha256"], item["task_id"]))
    return {
        "version": VERSION, "mode": "baseline", "operations": ops,
        "plan_sha256": _plan_hash(ops, manifests=[_manifest_digest(workspace)]),
        "blocked": blocked, "completed": completed, "planned_gpu_runs": len(ops),
        "gpu_executed_by_plan": False, "training_eligible": False,
    }


def study_plan(root):
    studies = _studies(root)
    operations, blocked, overviews, excluded = [], [], [], []
    for path, manifest, baseline, candidates in studies:
        base = baseline["run_dir"]
        ph = baseline["sha256"]
        controls = tuning._sessions(
            base, manifest=manifest, parent_hash=ph, child_hash=ph,
            child_run_id=base.name)
        control_status, _ = tuning._evaluate_control(controls, manifest)
        overviews.append({
            "task_id": manifest["task_id"], "control": control_status["status"],
            "control_sessions": len(controls),
            "candidate_session_counts": {}, "excluded_noisy_candidates": [],
        })
        # A single noisy/failed control must stop an unattended campaign
        # immediately. _evaluate_control checks the final noise status only
        # after MIN_CONTROL_SESSIONS, so check partial history explicitly.
        if controls:
            observed = [tuning._summarize_record(r, manifest) for r in controls]
            if any(x["status"] != "evaluated" for x in observed):
                blocked.append(f"Failed prior negative control for {manifest['task_id']}")
            elif any(not all(z["noise_gate"] for z in x["shapes"])
                     for x in observed):
                blocked.append(f"Noisy prior negative control for {manifest['task_id']}")
        if control_status["status"] not in ("control_passed", "awaiting_control_sessions"):
            blocked.append(f"Invalid control for {manifest['task_id']}: {control_status['status']}")
        for i in range(max(0, tuning.MIN_CONTROL_SESSIONS - len(controls))):
            operations.append(_op("control", path, base, base, ph, ph, manifest["task_id"]))
        for item, candidate in candidates:
            rows = tuning._sessions(
                candidate, manifest=manifest, parent_hash=ph,
                child_hash=item["source_sha256"], child_run_id=candidate.name)
            overviews[-1]["candidate_session_counts"][candidate.name] = len(rows)
            if rows:
                # Inspect the full history even after three sessions: a
                # correctness/runner failure must NEVER be masked by a
                # completed candidate, and any noisy shape excludes this
                # candidate from future unattended measurements.
                assessed = [tuning._summarize_record(r, manifest) for r in rows]
                if any(s["status"] != "evaluated" for s in assessed):
                    blocked.append(f"Failed prior candidate session: {candidate.name}")
                    continue
                if any(not all(x["noise_gate"] for x in s["shapes"])
                       for s in assessed):
                    entry = {
                        "task_id": manifest["task_id"],
                        "run_id": candidate.name,
                        "source_sha256": item["source_sha256"],
                        "recorded_sessions": len(rows),
                        "reason": "noise_gate_failed_no_automatic_retry",
                    }
                    excluded.append(entry)
                    overviews[-1]["excluded_noisy_candidates"].append(entry)
                    continue
            if len(rows) >= tuning.MIN_CANDIDATE_SESSIONS:
                continue
            if not _approve_status(candidate, item["source_sha256"]):
                blocked.append(f"Unapproved candidate: {candidate.name}")
            for _ in range(tuning.MIN_CANDIDATE_SESSIONS - len(rows)):
                operations.append(_op("candidate", path, base, candidate,
                                      ph, item["source_sha256"], manifest["task_id"]))
    # Controls for all tasks come first; do not run candidate with failing control.
    ops = [x for x in operations if x["kind"] == "control"]
    ops.extend(x for x in operations if x["kind"] == "candidate")
    return {
        "version": VERSION, "mode": "paired", "operations": ops,
        "plan_sha256": _plan_hash(ops, manifests=[
            _manifest_digest(path) for path, _, _, _ in studies
        ]), "blocked": blocked, "studies": overviews,
        "excluded_noisy_candidates": excluded, "planned_gpu_runs": len(ops),
        "noise_exclusions_are_not_completed_valid_measurements": True,
        "gpu_executed_by_plan": False, "training_eligible": False,
    }


def expand(workspace, output_root, runs_dir, configs=()):
    """One CPU-only command: preregister and verify canonical variants."""
    studies = prepare_studies(workspace, output_root, runs_dir, configs)
    status = authorize_studies(output_root)
    return {
        "prepared_studies": studies, **status,
        "study_plan": study_plan(output_root),
    }


def _ensure_authorization(plan, *, expected_hash, execute, ack, max_runs):
    if not execute or not ack:
        raise ValueError("Both --execute-reviewed-batch and --acknowledge-gpu-container-risk are mandatory")
    if not isinstance(expected_hash, str) or expected_hash != plan["plan_sha256"]:
        raise ValueError("Plan hash missing or differs; regenerate and inspect the plan")
    if type(max_runs) is not int or not 1 <= max_runs <= MAX_BATCH_RUNS:
        raise ValueError(f"max-runs must be between 1 and {MAX_BATCH_RUNS}")
    if plan["blocked"]:
        raise ValueError("Batch blocked: " + "; ".join(plan["blocked"]))


def run_baselines(workspace, *, expected_hash, execute=False, ack=False, max_runs=6):
    plan = baseline_plan(workspace)
    _ensure_authorization(plan, expected_hash=expected_hash, execute=execute, ack=ack,
                          max_runs=max_runs)
    results = []
    for op in plan["operations"][:max_runs]:
        # Re-check source review immediately before GPU exposure.
        if not _approve_status(op["child_run"], op["child_sha256"]):
            raise ValueError("Baseline source approval missing or revoked")
        print(f"GPU baseline {len(results)+1}/{min(max_runs,len(plan['operations']))}: "
              f"{op['task_id']}", flush=True)
        row = execute_reviewed(op["child_run"], sha256=op["child_sha256"],
                               timeout=300, acknowledged=True)
        results.append({"task_id": op["task_id"], "status": row["status"]})
        if row["status"] != "evaluated" or row.get("correctness", {}).get("passed") is not True:
            raise RuntimeError("Stopping batch after unsuccessful GPU baseline: "
                               + json.dumps(results[-1]))
    return {"executed": results, "remaining_at_plan_time": max(0, len(plan["operations"])-len(results)),
            "training_eligible": False}


def run_studies(root, *, expected_hash, execute=False, ack=False, max_runs=12,
                strict_controls=False):
    plan = study_plan(root)
    _ensure_authorization(plan, expected_hash=expected_hash, execute=execute, ack=ack,
                          max_runs=max_runs)
    results, skipped_noisy, excluded_in_batch = [], [], set()
    for op in plan["operations"][:max_runs]:
        # Operations were preregistered at batch start. If a candidate
        # fails the noise gate mid-batch, skip its remaining scheduled
        # repetitions while allowing unrelated candidates to continue.
        if (op["kind"] == "candidate"
                and op["child_run"] in excluded_in_batch):
            skipped_noisy.append({
                "task_id": op["task_id"],
                "child_run_id": Path(op["child_run"]).name,
                "reason": "same_candidate_failed_noise_gate_in_this_batch",
            })
            continue
        study = Path(op["study"])
        manifest, baseline, candidates = tuning._checked_manifest(study)
        controls = tuning._sessions(
            baseline["run_dir"], manifest=manifest,
            parent_hash=baseline["sha256"], child_hash=baseline["sha256"],
            child_run_id=baseline["run_dir"].name)
        control_status, _ = tuning._evaluate_control(controls, manifest)
        if op["kind"] == "candidate" and control_status["status"] != "control_passed":
            raise RuntimeError("Stopping: candidate's independent negative controls failed or incomplete")
        if op["kind"] == "control" and len(controls) >= tuning.MIN_CONTROL_SESSIONS:
            continue
        if not _approve_status(op["parent_run"], op["parent_sha256"]):
            raise ValueError("Parent approval missing or revoked")
        if not _approve_status(op["child_run"], op["child_sha256"]):
            raise ValueError("Candidate approval missing or revoked")
        print(f"GPU paired {len(results)+1}/{min(max_runs,len(plan['operations']))}: "
              f"{op['task_id']} / {op['kind']} / {Path(op['child_run']).name}",
              flush=True)
        study_id = manifest.get("paired_study_id")
        study_identity = {"paired_study_id": study_id} if study_id is not None else {}
        row = execute_pair(
            op["parent_run"], op["child_run"],
            parent_sha256=op["parent_sha256"], child_sha256=op["child_sha256"],
            acknowledged=True, timeout=600, benchmark_profile="default", **study_identity)
        result = {
            "task_id": op["task_id"], "kind": op["kind"],
            "child_run_id": Path(op["child_run"]).name, "status": row["status"],
        }
        results.append(result)
        if row["status"] != "evaluated":
            raise RuntimeError("Stopping batch after non-evaluated paired run: "
                               + json.dumps(result))
        summary = tuning._summarize_record(row, manifest)
        if not all(s["noise_gate"] for s in summary["shapes"]):
            result["noise_gate_passed"] = False
            if op["kind"] == "control":
                raise RuntimeError("Stopping campaign after a noisy SAME-SOURCE "
                                   "negative control. GPU timing reliability is not established.")
            # Candidate-only timing noise is not a correctness failure.
            # Keep its measured record, exclude it from scoring/training
            # and ALL subsequent unattended repetitions. Never retry.
            excluded_in_batch.add(op["child_run"])
            print(f"NOISE EXCLUSION: {op['task_id']} / "
                  f"{Path(op['child_run']).name}; keeping recorded evidence "
                  "but skipping this candidate's remaining sessions.", flush=True)
        else:
            result["noise_gate_passed"] = True
        if strict_controls and op["kind"] == "control":
            control, _ = tuning._evaluate_control([*controls, row], manifest)
            if control["status"] not in ("control_passed", "awaiting_control_sessions"):
                raise RuntimeError(f"Stopping after negative control for {op['task_id']}: "
                                   f"{control['status']}")
    return {
        "executed": results, "skipped_noisy_repetitions": skipped_noisy,
        "excluded_noisy_run_ids": sorted(Path(p).name for p in excluded_in_batch),
        "remaining_at_plan_time": max(
            0, len(plan["operations"]) - len(results) - len(skipped_noisy)),
        "training_eligible": False, "optimization_verified": False,
    }


def _interactive_batch_confirmation(plan, max_runs):
    """One explicit bounded user acknowledgement, with no copied SHA needed."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise ValueError("GPU batch confirmation requires an interactive terminal")
    if plan["blocked"]:
        raise ValueError("Batch blocked: " + "; ".join(plan["blocked"]))
    planned = min(max_runs, plan["planned_gpu_runs"])
    print(json.dumps({
        "mode": plan["mode"],
        "plan_sha256": plan["plan_sha256"],
        "planned_gpu_runs_in_this_batch": planned,
        "remaining": plan["planned_gpu_runs"],
        "operations": plan["operations"][:planned],
        "warning": "Reviewed canonical fixed templates execute in restricted GPU Docker, "
                   "which is NOT a security VM. No result is a verified optimization.",
    }, indent=2), flush=True)
    if planned == 0:
        return False
    typed = input(f"To authorize these {planned} GPU runs, type RUN {planned}: ").strip()
    if typed != f"RUN {planned}":
        raise ValueError("GPU batch acknowledgement not supplied; no execution")
    return True


def guided_baselines(workspace, *, max_runs=6):
    plan = baseline_plan(workspace)
    if not _interactive_batch_confirmation(plan, max_runs):
        return {"executed": [], "message": "No pending baseline GPU runs"}
    return run_baselines(workspace, expected_hash=plan["plan_sha256"],
                         execute=True, ack=True, max_runs=max_runs)


def guided_studies(root, *, max_runs=12):
    plan = study_plan(root)
    if not _interactive_batch_confirmation(plan, max_runs):
        return {"executed": [], "message": "No pending paired GPU runs"}
    return run_studies(root, expected_hash=plan["plan_sha256"],
                       execute=True, ack=True, max_runs=max_runs)


def report_studies(root):
    return {
        "version": VERSION,
        "studies": [
            {"task_id": manifest["task_id"], "study": str(path), "result": tuning.report(path)}
            for path, manifest, _, _ in _studies(root)
        ],
        "gpu_executed_by_report": False, "training_eligible": False,
        "optimization_verified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for mode in ("seed", "bootstrap"):
        seed_parser = sub.add_parser(
            mode, help="Generate inert baselines" + (
                " and verify exact trusted templates" if mode == "bootstrap" else ""))
        seed_parser.add_argument("--output", required=True, type=Path)
        seed_parser.add_argument("--runs-dir", default=Path("autokernel_runs"), type=Path)
        seed_parser.add_argument("--task", action="append", choices=sorted(SUPPORTED))
    for action in ("review-seeds", "authorize-seeds", "baseline-plan", "run-baselines", "run-baselines-guided", "prepare-studies", "expand"):
        p = sub.add_parser(action)
        p.add_argument("--workspace", required=True, type=Path)
        if action == "review-seeds":
            p.add_argument("--interactive", action="store_true")
        if action in ("prepare-studies", "expand"):
            p.add_argument("--output-root", required=True, type=Path)
            p.add_argument("--runs-dir", default=Path("autokernel_runs"), type=Path)
            p.add_argument("--config", action="append", default=[])
        if action == "run-baselines":
            _add_execute_args(p, default_runs=6)
        if action == "run-baselines-guided":
            p.add_argument("--max-runs", type=int, default=6)
    for action in ("review-studies", "authorize-studies", "study-plan", "run-studies", "run-studies-guided", "report-studies"):
        p = sub.add_parser(action)
        p.add_argument("--study-root", required=True, type=Path)
        if action == "review-studies":
            p.add_argument("--interactive", action="store_true")
        if action == "run-studies":
            _add_execute_args(p, default_runs=12)
        if action == "run-studies-guided":
            p.add_argument("--max-runs", type=int, default=12)
    a = parser.parse_args(argv)
    if a.command == "seed":
        out = seed(a.output, a.runs_dir, a.task)
    elif a.command == "bootstrap":
        out = bootstrap(a.output, a.runs_dir, a.task)
    elif a.command == "review-seeds":
        out = {"unreviewed": review_seeds(a.workspace, interactive=a.interactive)}
    elif a.command == "authorize-seeds":
        out = authorize_seeds(a.workspace)
    elif a.command == "baseline-plan":
        out = baseline_plan(a.workspace)
    elif a.command == "run-baselines":
        out = run_baselines(a.workspace, expected_hash=a.plan_sha256,
                            execute=a.execute_reviewed_batch, ack=a.acknowledge_gpu_container_risk,
                            max_runs=a.max_runs)
    elif a.command == "run-baselines-guided":
        out = guided_baselines(a.workspace, max_runs=a.max_runs)
    elif a.command == "prepare-studies":
        out = prepare_studies(a.workspace, a.output_root, a.runs_dir, a.config)
    elif a.command == "expand":
        out = expand(a.workspace, a.output_root, a.runs_dir, a.config)
    elif a.command == "review-studies":
        out = {"unreviewed": review_studies(a.study_root, interactive=a.interactive)}
    elif a.command == "authorize-studies":
        out = authorize_studies(a.study_root)
    elif a.command == "study-plan":
        out = study_plan(a.study_root)
    elif a.command == "run-studies":
        out = run_studies(a.study_root, expected_hash=a.plan_sha256,
                          execute=a.execute_reviewed_batch, ack=a.acknowledge_gpu_container_risk,
                          max_runs=a.max_runs)
    elif a.command == "run-studies-guided":
        out = guided_studies(a.study_root, max_runs=a.max_runs)
    else:
        out = report_studies(a.study_root)
    print(json.dumps(out, indent=2, allow_nan=False))


def _add_execute_args(parser, *, default_runs):
    parser.add_argument("--execute-reviewed-batch", action="store_true")
    parser.add_argument("--acknowledge-gpu-container-risk", action="store_true")
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--max-runs", type=int, default=default_runs)


if __name__ == "__main__":
    main()

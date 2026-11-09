"""Bridge static RL training snapshots to *manual* GPU correctness triage.

This tool NEVER imports, compiles, approves, or executes candidate Python.
It creates immutable review requests compatible with the existing hash-gated
approval workflow and, later, reads verified container correctness records.

Only samples from the original 50-task TRAIN rollout are eligible. Frozen RL
holdouts and both holdout-evaluation arms are never imported or trained upon.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import mkdtemp

from autokernel.approval import inspect, verify, ApprovalError
from autokernel.container_runner import validate_evaluation_evidence, RunnerError
from autokernel.dataset import _jsonl
from autokernel.records import (
    candidate_record, register_candidate, register_evaluation_request,
    now_utc,
)
from autokernel.task_catalog import RESERVED_RL_HOLDOUT
from training.multitask_rl_static import (
    POLICY, _load_rollout, _read_json, _scored_rows, _source_file, sha256,
)

VERSION = "rl_training_gpu_triage_v1"
MAX_LIMIT = 50


def _evidence(rollout_dir):
    """Verify scored static observations against the original rollout."""
    rollout_dir = Path(rollout_dir)
    rollout = _load_rollout(rollout_dir)
    scores = _read_json(rollout_dir / "scores.json")
    if (scores.get("policy") != POLICY
            or scores.get("rollout_sha256") != sha256(rollout_dir / "rollout.json")
            or scores.get("rows") != _scored_rows(rollout_dir, rollout)):
        raise ValueError("Original rollout or static score evidence changed")
    if set(rollout["task_ids"]) & RESERVED_RL_HOLDOUT:
        raise ValueError("Frozen holdout found in RL training evidence")
    return rollout, scores


def selection(rollout_dir, *, limit=8, explicit_tasks=()):
    """Select one valid completion per task, rotating across task families."""
    if type(limit) is not int or not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be between 1 and {MAX_LIMIT}")
    if len(explicit_tasks) != len(set(explicit_tasks)):
        raise ValueError("Duplicate requested task IDs")
    rollout, scores = _evidence(rollout_dir)
    train_tasks = set(rollout["task_ids"])
    if not all(isinstance(t, str) for t in explicit_tasks):
        raise ValueError("Task IDs must be strings")
    if any(t not in train_tasks or t in RESERVED_RL_HOLDOUT for t in explicit_tasks):
        raise ValueError("A requested task is not in the frozen training rollout")

    by_task = {}
    for i, (sample, scored) in enumerate(zip(rollout["samples"], scores["rows"])):
        if (sample["task_id"] in RESERVED_RL_HOLDOUT
                or not scored["reward"]["static_pass"]):
            continue
        tid = sample["task_id"]
        if explicit_tasks and tid not in explicit_tasks:
            continue
        # Choose the earliest passing sample to avoid selection on GPU outcomes.
        if tid not in by_task:
            by_task[tid] = (i, sample, scored)
    missing = sorted(set(explicit_tasks) - set(by_task))
    if missing:
        raise ValueError(f"Requested tasks have no static-pass sample: {missing}")
    families = {}
    for task_id, choice in by_task.items():
        families.setdefault(task_id.split("_", 1)[0], []).append(choice)
    for items in families.values():
        items.sort(key=lambda x: x[1]["task_id"])

    picked = []
    seen_hashes = set()
    # Deterministic round-robin across elementwise, fusion, reduction, tensor, etc.
    while any(families.values()) and len(picked) < limit:
        for family in sorted(families):
            choices = families[family]
            if not choices:
                continue
            entry = choices.pop(0)
            sha = entry[1]["source_sha256"]
            if sha not in seen_hashes:
                picked.append(entry)
                seen_hashes.add(sha)
            if len(picked) >= limit:
                break

    return {
        "version": VERSION, "rollout_sha256": sha256(Path(rollout_dir) / "rollout.json"),
        "scores_sha256": sha256(Path(rollout_dir) / "scores.json"),
        "model": rollout["checkpoint"]["model"],
        "task_split": "train", "frozen_holdouts_excluded": True,
        "available_static_passes": sum(
            bool(row["reward"]["static_pass"]) for row in scores["rows"]),
        "available_distinct_tasks_with_pass": len(by_task),
        "requested_limit": limit,
        "explicit_tasks": list(explicit_tasks),
        "samples": [{
            "task_id": sample["task_id"],
            "sample_index": sample["sample_index"],
            "rollout_index": i,
            "source_sha256": sample["source_sha256"],
            "family": sample["task_id"].split("_", 1)[0],
        } for i, sample, _ in picked],
        "generated_source_executed": False,
        "manual_review_required": True, "automatic_gpu_execution": False,
        "training_eligible": False,
    }


def _regular_root(root):
    root = Path(root)
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError(f"Run root is unsafe: {root}")
    return root


def export(rollout_dir, output, *, runs_dir, limit=8, explicit_tasks=()):
    """Write reviewable candidate runs; explicitly do NOT approve or GPU-run."""
    output = Path(output)
    runs_dir = _regular_root(runs_dir)
    if (output.is_symlink() or output.exists()
            or not output.parent.exists()
            or output.parent.is_symlink()):
        raise ValueError("Choose a new output manifest directory with an existing normal parent")
    data, _ = _evidence(rollout_dir)
    planned = selection(rollout_dir, limit=limit, explicit_tasks=explicit_tasks)
    # Refuse to create any run for an already-compromised selected snapshot.
    selected = []
    for item in planned["samples"]:
        sample = data["samples"][item["rollout_index"]]
        raw = _source_file(Path(rollout_dir), sample).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["source_sha256"] or len(raw) > 1_048_576:
            raise ValueError("Source hash mismatch or oversized snapshot")
        selected.append((item, sample, raw))
    runs_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=False, exist_ok=False)
    manifest = dict(planned, exported_at=now_utc(), runs_root=str(runs_dir.resolve()),
                    rollout_directory=str(Path(rollout_dir).resolve()), candidates=[])
    for item, sample, raw in selected:
        run_dir = Path(mkdtemp(prefix="run-", dir=runs_dir))
        snap = run_dir / "attempt-001.py"
        snap.write_bytes(raw)
        if sha256(snap) != item["source_sha256"]:
            raise ValueError("Newly exported source does not match original SHA-256")
        task_id = item["task_id"]
        prompt_name = "attempt-001.prompt.txt"
        (run_dir / prompt_name).write_text(
            data["prompts"][task_id]["prompt"], encoding="utf-8",
        )
        source = raw.decode("utf-8")
        entry = candidate_record(
            run_dir=run_dir, attempt=1, snapshot=snap.name, source=source,
            issues=[], model=data["checkpoint"]["model"], seeded=False,
            prompt_file=prompt_name, response_file=None, task_id=task_id,
        )
        register_candidate(run_dir, entry)
        request = register_evaluation_request(run_dir, entry)
        if request["source_sha256"] != item["source_sha256"]:
            raise ValueError("Export candidate registry identity differs")
        lineage = {
            "record_type": "static_rl_training_snapshot_export",
            "rollout_sha256": planned["rollout_sha256"],
            "scores_sha256": planned["scores_sha256"],
            **item,
            "generated_source_executed": False,
            "manual_review_required": True,
            "training_eligible": False,
        }
        (run_dir / "source_provenance.json").write_text(
            json.dumps(lineage, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        checked = inspect(run_dir)
        if checked["sha256"] != item["source_sha256"]:
            raise ValueError("Export failed existing review-gate validation")
        manifest["candidates"].append({
            **item, "run_id": run_dir.name, "run_dir": str(run_dir.resolve()),
            "review_status": "not_reviewed", "gpu_status": "not_run",
        })
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "exported_unapproved", "manifest": str(output / "manifest.json"),
        "candidates": manifest["candidates"],
        "next": "Review exact source with python -m autokernel.approval inspect <run_dir>. "
                "GPU execution is separate, manual and risk-acknowledged.",
    }, indent=2))
    return manifest


def _checked_manifest(manifest_dir, rollout_dir):
    """Validate original provenance and every exported exact source SHA."""
    manifest_dir = Path(manifest_dir)
    manifest = _read_json(manifest_dir / "manifest.json")
    expected = selection(
        rollout_dir, limit=manifest["requested_limit"],
        explicit_tasks=tuple(manifest.get("explicit_tasks", ())),
    )
    for key in ("version", "rollout_sha256", "scores_sha256",
                "model", "task_split", "explicit_tasks", "samples"):
        if manifest.get(key) != expected[key]:
            raise ValueError(f"Exported manifest has inconsistent {key}")
    root = Path(manifest["runs_root"])
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Run root missing or unsafe")
    if len(manifest.get("candidates", ())) != len(expected["samples"]):
        raise ValueError("Candidate count differs from frozen selection")
    checked = []
    for plan, candidate in zip(expected["samples"], manifest["candidates"]):
        if any(candidate.get(k) != plan[k] for k in plan):
            raise ValueError("Candidate identity differs from training selection")
        run_id = candidate.get("run_id")
        from autokernel.dataset import RUN_RE
        if not isinstance(run_id, str) or not RUN_RE.fullmatch(run_id):
            raise ValueError("Invalid run identity")
        path = root / run_id
        if path.resolve() != Path(candidate["run_dir"]).resolve():
            raise ValueError("Run path does not match manifest")
        details = inspect(path)
        if (details["sha256"] != plan["source_sha256"]
                or details["request"]["task_id"] != plan["task_id"]):
            raise ValueError("Exported review request does not match training snapshot")
        checked.append((candidate, path))
    return manifest, checked


def report(manifest_dir, *, rollout_dir):
    """Read-only status of manually reviewed GPU evaluations, without execution."""
    manifest, checked = _checked_manifest(manifest_dir, rollout_dir)
    from collections import Counter
    statuses = Counter()
    items = []
    for c, path in checked:
        try:
            review = verify(path)
        except ApprovalError:
            review = None
            if (path / "review_approval.json").exists():
                raise ValueError(f"Malformed/revoked source review: {path}")
        records = _jsonl(path / "experiment_records.jsonl")
        evaluations = [r for r in records
                       if r.get("record_type") == "reviewed_container_candidate_evaluation"]
        for r in evaluations:
            if (r.get("run_id") != c["run_id"]
                    or r.get("task_id") != c["task_id"]
                    or r.get("source_sha256") != c["source_sha256"]):
                raise ValueError("GPU evidence does not refer to the reviewed source")
        if evaluations and review is None:
            raise ValueError("GPU evidence exists without a valid exact-hash review")
        status = "awaiting_manual_review" if review is None else "reviewed_not_evaluated"
        gm = None
        if evaluations:
            # Show the latest attempt, including failures; never cherry-pick
            # a successful session and hide a newer failure.
            latest = evaluations[-1]
            status = latest["status"]
            if status == "evaluated":
                if (latest.get("record_type") != "reviewed_container_candidate_evaluation"
                        or latest.get("source_kind") != "model_generated"
                        or latest.get("candidate_evaluated") is not True
                        or latest.get("process_returncode") != 0
                        or latest.get("correctness", {}).get("passed") is not True):
                    raise ValueError("Claimed successful GPU measurement is inconsistent")
                validate_evaluation_evidence(latest, c["task_id"])
                ratios = [row["speedup_vs_compiled"] for row in latest["benchmarks"]]
                if not ratios or any(not math.isfinite(v) or v <= 0 for v in ratios):
                    raise ValueError("GPU benchmark ratios are invalid")
                gm = math.exp(sum(map(math.log, ratios)) / len(ratios))
            elif status not in (
                "correctness_failed", "candidate_load_failed",
                "worker_failed", "execution_failed",
            ):
                raise ValueError("Unknown GPU evaluation status")
        statuses[status] += 1
        items.append({
            "task_id": c["task_id"], "sample_index": c["sample_index"],
            "run_dir": str(path), "source_sha256": c["source_sha256"],
            "status": status, "evaluation_attempts": len(evaluations),
            "speedup_geomean_vs_torch_compile_provisional": (
                round(gm, 6) if gm is not None else None),
        })
    result = {
        "version": VERSION, "record_type": "rl_training_gpu_triage_status",
        "rollout_sha256": manifest["rollout_sha256"],
        "total_selected": len(checked),
        "status_counts": dict(sorted(statuses.items())),
        "candidates": items, "generated_source_executed_by_this_tool": False,
        "gpu_correctness_measured_only_for_manually_reviewed": True,
        "training_eligible": False, "performance_superiority_proven": False,
        "note": "Per-candidate CUDA Graph timings are provisional and require "
                "independent replication; no reward labels are automatically inferred.",
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    phases = p.add_subparsers(dest="phase", required=True)
    for name in ("plan", "export", "report"):
        sub = phases.add_parser(name)
        sub.add_argument("--rollout", type=Path, required=True)
        if name != "report":
            sub.add_argument("--limit", type=int, default=8)
            sub.add_argument("--task", action="append", default=[])
        if name == "export":
            sub.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
        if name != "plan":
            sub.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.phase == "plan":
        print(json.dumps(selection(args.rollout, limit=args.limit,
                                   explicit_tasks=tuple(args.task)), indent=2))
    elif args.phase == "export":
        export(args.rollout, args.output, runs_dir=args.runs_dir,
               limit=args.limit, explicit_tasks=tuple(args.task))
    else:
        report(args.output, rollout_dir=args.rollout)


if __name__ == "__main__":
    main()

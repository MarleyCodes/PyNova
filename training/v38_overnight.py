"""v0.38 10-hour bounded, resumable TRAIN-split structural REINFORCE.

Runs local quantized Qwen inference and LoRA gradient updates on GPU.
Generated Python source is NEVER imported, compiled, approved or executed.
General-validator rewards are structural ONLY, NOT GPU correctness rewards.
Do not interpret improved structural scores as improved optimized kernels.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

from autokernel.general_validation import GENERAL_PROFILE
from autokernel.task_catalog import CATALOG_VERSION, RESERVED_RL_HOLDOUT
from training.multitask_collect import eligible_ids
from training.multitask_rl_general import POLICY
from training.rl_pilot import resolve_checkpoint

VERSION = "v38_overnight_general_reinforce_v1"
ROOT = Path("training/v38-runs")
DEFAULT_HOURS = 10.0
MINUTES_RESERVED_PER_CHUNK = 25
STAGES = ("rollout", "score", "audit", "update")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing non-symlink file: {path}")
    return json.loads(path.read_text(encoding="utf8"))


def _save(path, value):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Refusing symlinked output")
    tmp = path.with_name(path.name + ".pending")
    if tmp.exists() or tmp.is_symlink():
        raise ValueError("Stale output transaction: " + str(tmp))
    with tmp.open("x", encoding="utf8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
    tmp.replace(path)


def experiment_plan(*, checkpoint_path, seed=20261111, passes=2,
                    chunk_size=5, samples=2, max_tokens=768, hours=DEFAULT_HOURS):
    if not 1 <= passes <= 4 or not 2 <= chunk_size <= 10:
        raise ValueError("Passes must be 1-4; chunk size 2-10")
    if samples not in (2, 3, 4):
        raise ValueError("At least 2, at most 4 rollouts per task")
    if not 128 <= max_tokens <= 1536:
        raise ValueError("Generation budget must be 128-1536 tokens")
    if not 0 <= seed < 2**32 or type(seed) is not int:
        raise ValueError("Seed must be uint32")
    if not 0.5 <= hours <= 24:
        raise ValueError("Wall-time budget must be 0.5-24 hours")
    checkpoint = resolve_checkpoint(checkpoint_path)
    tasks = tuple(eligible_ids())
    if len(tasks) != 50 or len(set(tasks)) != 50:
        raise ValueError("Training catalog must contain exactly 50 distinct tasks")
    from autokernel.task_catalog import BY_ID
    if any(t not in BY_ID or BY_ID[t].split != "train" for t in tasks):
        raise ValueError("Only known TRAIN tasks may be used for overnight RL")
    if any(task in RESERVED_RL_HOLDOUT for task in tasks):
        raise ValueError("Reserved holdout contamination")
    shuffled = list(tasks)
    random.Random(seed).shuffle(shuffled)
    batches = []
    for epoch in range(passes):
        # Same fixed task list in second pass, but independent fresh
        # stochastic trajectories from the newly updated policy.
        for start in range(0, len(shuffled), chunk_size):
            subset = shuffled[start:start + chunk_size]
            batches.append({
                "batch_id": f"pass-{epoch+1:02d}-batch-{start//chunk_size+1:02d}",
                "epoch": epoch + 1,
                "tasks": subset,
                "sample_seed": (seed + 31*epoch + 137*start) % (2**32),
                "samples": samples,
                "max_new_tokens": max_tokens,
            })
    return {
        "version": VERSION,
        "algorithm": "sequential_on_policy_reinforce_within_task_centered_advantages",
        "objective": "general_triton_structure_only_not_gpu_correctness",
        "validator_profile": GENERAL_PROFILE,
        "reward_policy": POLICY,
        "candidate_gpu_execution": "strictly_disabled",
        "generated_python_import": "strictly_disabled",
        "performance_reward": None,
        "gpu_correctness_reward": None,
        "evaluation_holdouts": "excluded_from_training",
        "training_eligible": False,
        "task_catalog_version": CATALOG_VERSION,
        "task_ids": shuffled,
        "task_count": len(shuffled),
        "passes": passes,
        "chunk_size": chunk_size,
        "samples_per_task": samples,
        "max_new_tokens": max_tokens,
        "seed": seed,
        "hours": hours,
        "checkpoint": checkpoint,
        "checkpoint_config_sha256": _sha(checkpoint_path),
        "batches": batches,
    }


def _adapter_path(run_dir, batch, report):
    folder = run_dir / batch["batch_id"]
    if report["status"] == "updated":
        return folder / "updated_adapter"
    if report["status"] == "skipped":
        return folder / "initial_adapter"
    raise ValueError("Unrecognized update outcome")


def _verified_batch(run_dir, batch, previous_adapter):
    folder = run_dir / batch["batch_id"]
    if not folder.is_dir() or folder.is_symlink():
        return None
    if not (folder / "update_report.json").is_file():
        return None
    report = _read(folder / "update_report.json")
    if report.get("status") not in ("updated", "skipped"):
        raise ValueError("Invalid checkpoint outcome")
    # Re-read all source hashes / reward decisions; never trust mutable
    # external code or silently advance from a stale previous adapter.
    from training.multitask_rl_general import _load_rollout, _scored_rows, weight_plan
    rollout = _load_rollout(folder)
    if (rollout["policy"] != POLICY
            or rollout["task_ids"] != batch["tasks"]
            or rollout["samples_per_task"] != batch["samples"]):
        raise ValueError("Batch tasks or policy changed during resume")
    if previous_adapter is None:
        if (rollout.get("input_adapter_path") is not None
                or rollout.get("input_adapter_sha256") is not None):
            raise ValueError("First batch unexpectedly used a prior adapter")
    else:
        if (rollout.get("input_adapter_path") !=
                str(previous_adapter.resolve())
                or rollout.get("input_adapter_sha256") !=
                _sha(previous_adapter / "adapter_model.safetensors")):
            raise ValueError("Batch adapter lineage differs from preceding batch")
    scores = _read(folder / "scores.json")
    if (scores.get("rollout_sha256") != _sha(folder / "rollout.json")
            or scores.get("rows") != _scored_rows(folder, rollout)
            or scores.get("weight_plan") != weight_plan(
                rollout["task_ids"], scores["rows"])):
        raise ValueError("Score evidence changed during resume")
    if report["status"] == "updated":
        if (report.get("rollout_sha256") != _sha(folder / "rollout.json")
                or report.get("scores_sha256") != _sha(folder / "scores.json")
                or report.get("policy") != POLICY):
            raise ValueError("Updated adapter does not match recorded training evidence")
    adapter = _adapter_path(run_dir, batch, report)
    if not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("Missing completed LoRA adapter")
    return adapter, report, rollout, scores


def _run_stage(run_dir, batch, stage, *, checkpoint_path, adapter, remaining):
    folder = run_dir / batch["batch_id"]
    cmd = [
        sys.executable, "-u", "-m", "training.multitask_rl_general",
        stage, "--output", str(folder), "--checkpoint",
        str(checkpoint_path),
    ]
    if stage == "rollout":
        cmd += [
            "--limit", str(len(batch["tasks"])),
            "--per-task", str(batch["samples"]),
            "--seed", str(batch["sample_seed"]),
            "--max-new-tokens", str(batch["max_new_tokens"]),
        ]
        for task in batch["tasks"]:
            cmd += ["--task", task]
        if adapter is not None:
            cmd += ["--adapter", str(adapter)]
    if remaining <= 0:
        raise TimeoutError("Experiment wall-time exhausted")
    logs = run_dir / "overnight.log"
    started = time.monotonic()
    print(f"[{batch['batch_id']}] {stage} | remaining={remaining/3600:.2f}h",
          flush=True)
    with logs.open("a", encoding="utf8") as log:
        log.write(
            f"\n{datetime.now(timezone.utc).isoformat()} "
            f"{batch['batch_id']} {stage} {' '.join(cmd)}\n")
        log.flush()
        # All sources are data; this subprocess runs ONLY model generation
        # and LoRA loss on the user's local GPU, not candidate code.
        process = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED":"1"},
            start_new_session=(os.name == "posix"))
        try:
            code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
            raise TimeoutError(
                f"Budget expired during {batch['batch_id']}:{stage}; "
                "completed earlier batches remain intact")
        if code:
            raise RuntimeError(
                f"{stage} failed in {batch['batch_id']}, exit={code}; "
                f"inspect {logs}, repair and then resume")
    print(f"[{batch['batch_id']}] {stage} completed in "
          f"{(time.monotonic()-started)/60:.1f}m", flush=True)


def report(run_dir):
    manifest = _read(run_dir / "manifest.json")
    if manifest.get("version") != VERSION:
        raise ValueError("Unknown experiment manifest")
    done, skipped, updates, rollouts = 0, 0, 0, 0
    scores = []
    prev = None
    for batch in manifest["batches"]:
        outcome = _verified_batch(run_dir, batch, prev)
        if outcome is None:
            break
        adapter, training_report, rollout, raw_scores = outcome
        done += 1
        updates += training_report["status"] == "updated"
        skipped += training_report["status"] == "skipped"
        rollouts += len(rollout["samples"])
        scores.extend(raw_scores["rows"])
        prev = adapter
    return {
        "version": VERSION,
        "status": ("completed" if done == len(manifest["batches"])
                   else "partial"),
        "batches_completed": done,
        "batches_total": len(manifest["batches"]),
        "optimizer_updates": updates,
        "skipped_updates": skipped,
        "trajectories_completed": rollouts,
        "structurally_review_ready": sum(
            x["reward"]["static_pass"] for x in scores),
        "structurally_review_ready_rate": (
            sum(x["reward"]["static_pass"] for x in scores) /
            len(scores) if scores else None),
        "final_adapter": str(prev) if prev else None,
        "model": manifest["checkpoint"]["model"],
        "rewards": "AST/signature/known-API-issues only",
        "gpu_correctness_verified": False,
        "speed_improvement_verified": False,
        "generated_python_executed": False,
        "quality_improvement_demonstrated": False,
        "holdout_comparison_performed": False,
        "note": (
            "An increase in training structural-pass rate across on-policy "
            "batches is confounded by task mix and stochastic sampling. "
            "Held-out before/after generation and manually gated GPU "
            "correctness are needed for an improvement claim."),
    }


def run(run_dir, *, checkpoint_path, hours=10, resume=False,
        seed=20261111, passes=2, chunk_size=5, samples=2, max_tokens=768):
    plan = experiment_plan(
        checkpoint_path=checkpoint_path, seed=seed, passes=passes,
        chunk_size=chunk_size, samples=samples, max_tokens=max_tokens,
        hours=hours)
    if resume:
        if not run_dir.is_dir() or run_dir.is_symlink():
            raise ValueError("--resume requires an existing regular run directory")
        previous = _read(run_dir / "manifest.json")
        if previous != plan:
            raise ValueError("Resume settings or pinned checkpoint changed")
    else:
        if run_dir.exists() or run_dir.is_symlink():
            raise ValueError("Run directory exists; use --resume or a new path")
        run_dir.mkdir(parents=True, exist_ok=False)
        _save(run_dir / "manifest.json", plan)
    previous_adapter = None
    started = time.monotonic()
    deadline = started + hours*3600
    for batch in plan["batches"]:
        completed = _verified_batch(run_dir, batch, previous_adapter)
        if completed is not None:
            previous_adapter = completed[0]
            print("Verified completed:", batch["batch_id"], flush=True)
            continue
        remaining = deadline - time.monotonic()
        if remaining < 60 * MINUTES_RESERVED_PER_CHUNK:
            print("Wall-time reserve reached; stopping before starting "
                  + batch["batch_id"], flush=True)
            break
        folder = run_dir / batch["batch_id"]
        stages = (
            ("rollout", folder / "rollout.json"),
            ("score", folder / "scores.json"),
            ("audit", None),
            ("update", folder / "update_report.json"),
        )
        for stage, exists_path in stages:
            if exists_path is not None and exists_path.exists():
                # Previously completed stage. The next stage verifies its
                # hashes; never rerun it using changed policy weights.
                continue
            if stage == "rollout" and folder.exists():
                raise ValueError(
                    f"Partial rollout directory {folder} without a complete "
                    "rollout.json; do not silently delete original samples")
            _run_stage(run_dir, batch, stage,
                       checkpoint_path=checkpoint_path,
                       adapter=previous_adapter,
                       remaining=max(0, deadline-time.monotonic()))
        completed = _verified_batch(run_dir, batch, previous_adapter)
        if completed is None:
            raise AssertionError("Missing completed batch after update")
        previous_adapter = completed[0]
        _save(run_dir / "latest_report.json", report(run_dir))
    summary = report(run_dir)
    _save(run_dir / "latest_report.json", summary)
    # The completed 50-task TRAIN experiment can be compared to the same
    # unchanged base model on frozen VALIDATION and TEST tasks. This is
    # GENERATION ONLY. Actual correctness still needs manual v0.37 approval.
    # Never launch an evaluation if a full training pass did not complete.
    remaining = deadline - time.monotonic()
    heldout = run_dir / "heldout-comparison"
    if summary["status"] == "completed" and not heldout.exists() and remaining > 20*60:
        cmd = [
            sys.executable, "-u", "-m", "training.v38_compare",
            "generate", "--run-dir", str(run_dir),
            "--output", str(heldout), "--checkpoint",
            str(checkpoint_path), "--max-new-tokens", "1024",
        ]
        print("Running matched held-out base/adapter GENERATION ONLY "
              f"(remaining {remaining/60:.1f} min)", flush=True)
        with (run_dir / "overnight.log").open("a",encoding="utf8") as log:
            proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED":"1"},
                start_new_session=(os.name == "posix"))
            try:
                code = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait()
                code = -1
            if code:
                print("Held-out comparison incomplete; inspect overnight.log. "
                      "No automatic GPU correctness execution.", flush=True)
            else:
                print("Matched before/after held-out generation completed: "
                      +str(heldout/"summary.json"),flush=True)
    elif summary["status"] == "completed":
        print("Training completed; run held-out comparison separately "
              "when sufficient GPU time remains.",flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("Run logs:", run_dir / "overnight.log")
    print("No candidate code was ever executed; no GPU correctness rewards.")
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","status"))
    parser.add_argument("--run-dir",type=Path)
    parser.add_argument("--checkpoint",type=Path,
                        default=Path("training/base_checkpoint.json"))
    parser.add_argument("--hours",type=float,default=10.0)
    parser.add_argument("--passes",type=int,default=2)
    parser.add_argument("--chunk-size",type=int,default=5)
    parser.add_argument("--samples",type=int,default=2)
    parser.add_argument("--max-new-tokens",type=int,default=768)
    parser.add_argument("--seed",type=int,default=20261111)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args(argv)
    if args.action=="plan":
        desc=experiment_plan(checkpoint_path=args.checkpoint,
                             seed=args.seed,passes=args.passes,
                             chunk_size=args.chunk_size,samples=args.samples,
                             max_tokens=args.max_new_tokens,hours=args.hours)
        print(json.dumps({
            "model":desc["checkpoint"]["model"],
            "tasks":desc["task_count"],
            "passes":desc["passes"],
            "batches":len(desc["batches"]),
            "rollouts_planned":sum(len(x["tasks"])*x["samples"]
                                   for x in desc["batches"]),
            "GPU_action":"quantized Qwen policy generation and LoRA gradients",
            "candidate_code_execution":"NEVER",
            "reward":"general validator structural feedback, NOT correctness",
            "walltime_budget_hours":desc["hours"],
            "heldout_tasks_used_for_training":False,
        },indent=2))
        return
    target = args.run_dir
    if target is None and args.action=="run" and not args.resume:
        ROOT.mkdir(parents=True,exist_ok=True)
        target=ROOT / ("overnight-"+
                       datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if target is None:
        parser.error("status/resume require --run-dir")
    if args.action=="status":
        print(json.dumps(report(target),indent=2))
    else:
        run(target,checkpoint_path=args.checkpoint,hours=args.hours,
            resume=args.resume,seed=args.seed,passes=args.passes,
            chunk_size=args.chunk_size,samples=args.samples,
            max_tokens=args.max_new_tokens)


if __name__=="__main__":
    main()

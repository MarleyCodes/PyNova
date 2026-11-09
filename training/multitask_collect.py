"""Training-only multi-task candidate collection. Never runs generated code.

Dry-run by default. --generate calls local Ollama and writes UNAPPROVED snapshots
through the existing static-only controller. Every GPU launch remains a separate
operator action requiring exact-hash manual review and risk acknowledgement.
"""
import argparse
import hashlib
import io
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

from autokernel.__main__ import run
from autokernel.approval import inspect
from autokernel.task_catalog import (
    BY_ID, CATALOG_VERSION, EVALUATIONS, RESERVED_RL_HOLDOUT,
)


def eligible_ids():
    """Stable training allowlist; frozen holdouts never become training targets."""
    return tuple(sorted(
        task.task_id for task in BY_ID.values()
        if task.split == "train" and task.runner_supported
        and task.task_id in EVALUATIONS
        and task.task_id not in RESERVED_RL_HOLDOUT
        and len(task.input_cases[0]) == 1
    ))


def select_tasks(*, explicit=(), limit=5, seed=42):
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be a 32-bit nonnegative integer")
    allowed = eligible_ids()
    if not 1 <= limit <= len(allowed):
        raise ValueError("Limit exceeds eligible training task count")
    if explicit:
        if len(explicit) != len(set(explicit)):
            raise ValueError("Repeated task ID")
        if any(x not in allowed for x in explicit):
            raise ValueError("Task not eligible for multi-task training or reserved holdout")
        if len(explicit) > limit:
            raise ValueError("Explicit task list exceeds limit")
        return tuple(explicit)
    chosen = list(allowed)
    random.Random(seed).shuffle(chosen)
    return tuple(chosen[:limit])


def collect(*, output, runs_dir, tasks, per_task=2, max_attempts=3,
            timeout=300., model="qwen2.5-coder:7b-instruct",
            generate=False, extract_single_code_block=True):
    if not 1 <= per_task <= 10 or not 1 <= max_attempts <= 10:
        raise ValueError("per_task/max_attempts must be between 1 and 10")
    if not 0 < timeout <= 3600:
        raise ValueError("Timeout must be between 0 and 3600 seconds")
    if len(tasks) != len(set(tasks)) or any(t not in eligible_ids() for t in tasks):
        raise ValueError("Contains duplicate or held-out/non-eligible task")
    plan = {"catalog_version": CATALOG_VERSION, "task_ids": list(tasks),
            "proposals_per_task": per_task, "max_static_attempts": max_attempts,
            "model": model, "gpu_execution": "not_run",
            "source_review": "not_granted"}
    if not generate:
        return {"mode": "dry_run", **plan,
                "estimated_generations_max": len(tasks) * per_task * max_attempts}

    output = Path(output)
    if output.is_symlink() or output.exists():
        raise ValueError("Collection output already exists; never overwrite provenance")
    output.mkdir(parents=True)
    manifest = output / "generated.jsonl"
    successes = 0
    with manifest.open("x", encoding="utf-8") as handle:
        for task in tasks:
            for index in range(per_task):
                args = SimpleNamespace(task=task, runs_dir=Path(runs_dir), model=model,
                    timeout=timeout, seed=None, max_attempts=max_attempts,
                    extract_single_code_block=extract_single_code_block,
                    benchmark_trusted_fixture=False)
                printed = io.StringIO()
                # Existing runner writes its own tamper-evident source registry
                # and generates an inert blocked evaluation request on success.
                with __import__("contextlib").redirect_stdout(printed):
                    status = run(args)
                first = printed.getvalue().splitlines()[0]
                if not first.startswith("Run directory: "):
                    raise ValueError("Controller did not report run directory")
                run_dir = Path(first.removeprefix("Run directory: "))
                row = {"record_type": "multitask_generation_v1", "catalog_version": CATALOG_VERSION,
                       "task_id": task, "proposal_index": index + 1,
                       "run_dir": str(run_dir), "static_status": "passed" if status == 0 else "failed",
                       "human_approved": False, "gpu_executed": False}
                if status == 0:
                    details = inspect(run_dir)
                    if details["request"]["task_id"] != task:
                        raise ValueError("Controller mixed task identities")
                    row["source_sha256"] = details["sha256"]
                    successes += 1
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                handle.flush()
                print(task, index + 1, row["static_status"], run_dir.name, flush=True)
    result = {**plan, "mode": "generated_unapproved", "successful_static": successes,
              "total_proposals": len(tasks) * per_task,
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", action="append", default=[],
                   help="Explicit eligible training task (repeatable); otherwise seeded sample")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--per-task", type=int, default=2)
    p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path, default=Path("training/multitask-collection-v1"))
    p.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--model", default="qwen2.5-coder:7b-instruct")
    p.add_argument("--generate", action="store_true",
                   help="Opt in to contacting local Ollama; no GPU execution or approval")
    a = p.parse_args(argv)
    try:
        tasks = select_tasks(explicit=a.task, limit=a.limit, seed=a.seed)
        result = collect(output=a.output, runs_dir=a.runs_dir, tasks=tasks,
                         per_task=a.per_task, max_attempts=a.max_attempts,
                         timeout=a.timeout, model=a.model, generate=a.generate)
    except (ValueError, OSError) as exc:
        p.exit(2, f"Collection refused: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

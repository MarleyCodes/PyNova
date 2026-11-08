"""Freeze a new, small RL-only holdout before additional model training.

Only preselected existing catalog tasks with trusted GPU references are
included. No model import, GPU execution, or candidate approval occurs.
Use the frozen JSON with training.compare_adapter and never use its task
outputs/rewards to tune the RL policy or select training checkpoints.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from autokernel.ollama import task_prompt
from autokernel.task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION, SUM_TASK

HELDOUT = (
    "elementwise_clamp_004",
    "reduction_max_003",
    "reduction_variance_004",
)


def freeze(path: Path):
    if path.is_symlink() or path.exists():
        raise ValueError("Held-out evaluation manifest already exists; never overwrite it")
    if any(task == SUM_TASK or task not in BY_ID or task not in EVALUATIONS
           for task in HELDOUT):
        raise ValueError("Holdout overlaps RL training task or lacks trusted evaluation")
    tasks = []
    for task_id in HELDOUT:
        task = BY_ID[task_id]
        prompt = task_prompt(task_id)
        tasks.append({
            "task_id": task_id, "split": "reserved_rl_holdout",
            "catalog_split": task.split, "prompt": prompt,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "evaluation": json.loads(json.dumps(asdict(EVALUATIONS[task_id]))),
        })
    result = {
        "suite_version": 1, "purpose": "rl_heldout_v1",
        "training_task_id": SUM_TASK,
        "evaluation_version": EVALUATION_VERSION,
        "generation": {"do_sample": False, "max_new_tokens": 1536, "seed": 42},
        "attempts_per_task": 1, "repairs_allowed": False,
        "source_extraction": "single_python_fence_v1",
        "tasks": tasks,
        "note": "Frozen specifically for the RL pilot, not an untouched universal benchmark. "
                "Catalog tasks existed previously; do not use holdout feedback for training.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"Frozen RL holdout: {path}\nSHA-256: {digest}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("training/rl_holdout_v1.json"))
    a = p.parse_args()
    freeze(a.output)


if __name__ == "__main__":
    main()

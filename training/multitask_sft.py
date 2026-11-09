"""Build a balanced, provenance-checked multi-task SFT set from curated records.

No model training, generated-code imports, or GPU execution. This reads the
existing manually curated SFT export, verifies every exact source approval and
successful host-recorded Docker evaluation, excludes reserved holdouts, and
writes a NEW immutable dataset with deterministic per-task caps.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re

from autokernel.approval import inspect, verify
from autokernel.dataset import scan, DatasetError, canonical_sft_prompt
from autokernel.task_catalog import BY_ID, CATALOG_VERSION, RESERVED_RL_HOLDOUT

SHA = re.compile(r"[0-9a-f]{64}\Z")


def prepare(*, curated: Path, runs_dir: Path, output: Path,
            max_per_task: int = 5, min_tasks: int = 1, seed: int = 42):
    if not 1 <= max_per_task <= 20 or not 1 <= min_tasks <= 50:
        raise ValueError("Invalid per-task cap or minimum task count")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be a 32-bit nonnegative integer")
    curated, output = Path(curated), Path(output)
    if (curated.is_symlink() or not curated.is_file()
            or curated.stat().st_size > 64 * 1024 * 1024):
        raise ValueError("Curated JSONL must be a bounded regular file")
    if output.is_symlink() or output.exists() or output.with_suffix(".summary.json").exists():
        raise ValueError("Output already exists; do not overwrite a training dataset")
    raw = curated.read_bytes()
    try:
        entries = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    except (UnicodeError, ValueError) as exc:
        raise ValueError("Malformed curated dataset JSONL") from exc
    if not entries or len(entries) > 10000:
        raise ValueError("Need between 1 and 10000 curated examples")

    # Only records supporting selected sources must verify. Unrelated old
    # failures in the runs directory must not make a valid curated set unusable.
    inventoried, _, _warnings = scan(runs_dir)
    evidence = {(r["run_id"], r["source_sha256"], r["task_id"]): r
                for r in inventoried if r["configured_suite_passed"]}
    groups = {}
    unique = set()
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("metadata"), dict):
            raise ValueError("Malformed SFT example")
        meta = entry["metadata"]
        task_id = meta.get("task_id")
        task = BY_ID.get(task_id)
        if (task is None or task.split != "train"
                or task.task_id in RESERVED_RL_HOLDOUT
                or not task.runner_supported
                or len(task.input_cases[0]) != 1):
            raise ValueError(f"Non-eligible or frozen held-out task: {task_id}")
        run_id, sha = meta.get("run_id"), meta.get("source_sha256")
        if not isinstance(sha, str) or not SHA.fullmatch(sha):
            raise ValueError("Missing/invalid source hash")
        if (meta.get("suite_passed") is not True or
                not isinstance(meta.get("human_curation_reason"), str)
                or len(meta["human_curation_reason"].strip()) < 20):
            raise ValueError("Missing human curation and successful evaluation")
        messages = entry.get("messages")
        if (not isinstance(messages, list) or len(messages) != 2
                or any(not isinstance(m, dict) for m in messages)
                or [m.get("role") for m in messages] != ["user", "assistant"]
                or not all(isinstance(m.get("content"), str) for m in messages)):
            raise ValueError("Expected one user prompt and one assistant source")
        if (meta.get("prompt_provenance") != "catalog_derived_not_original_generation_prompt"
                or messages[0]["content"] != canonical_sft_prompt(task)):
            raise ValueError("SFT prompt differs from trusted catalog template")
        source = messages[1]["content"]
        if hashlib.sha256(source.encode("utf-8")).hexdigest() != sha:
            raise ValueError("Curated text differs from source hash")
        if (run_id, sha, task_id) not in evidence:
            raise ValueError("Source has no matching, successful recorded GPU evaluation")
        run = Path(runs_dir) / run_id
        details = inspect(run)
        review = verify(run)
        if (details["sha256"] != sha or details["source"] != source
                or details["request"]["task_id"] != task_id
                or review["source_sha256"] != sha):
            raise ValueError("Reviewed source, task or snapshot changed")
        key = (task_id, sha)
        if key in unique:
            continue
        unique.add(key)
        groups.setdefault(task_id, []).append(entry)

    if len(groups) < min_tasks:
        raise ValueError(f"Only {len(groups)} distinct tasks; require {min_tasks}")
    rng = random.Random(seed)
    for examples in groups.values():
        rng.shuffle(examples)
    tasks = sorted(groups)
    rng.shuffle(tasks)
    selected = []
    for i in range(min(max_per_task, max(len(g) for g in groups.values()))):
        for task_id in tasks:
            if i < len(groups[task_id]) and i < max_per_task:
                selected.append(groups[task_id][i])
    # No silent duplicates, no fabricated labels, and no promotion of provisional timings.
    if not selected:
        raise ValueError("No verifiable SFT examples")
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded = "".join(json.dumps(x, ensure_ascii=False, allow_nan=False) + "\n"
                      for x in selected).encode("utf-8")
    with output.open("xb") as f:
        f.write(encoded)
    report = {
        "schema_version": 1, "status": "curated_sft_ready",
        "catalog_version": CATALOG_VERSION,
        "curated_input_sha256": hashlib.sha256(raw).hexdigest(),
        "dataset_sha256": hashlib.sha256(encoded).hexdigest(),
        "examples": len(selected), "distinct_tasks": len(tasks),
        "per_task_counts": {x: min(len(groups[x]), max_per_task) for x in sorted(groups)},
        "seed": seed, "max_per_task": max_per_task,
        "verified_approval_and_gpu_records": True,
        "contains_heldout": False, "performance_superiority_proven": False,
        "note": "Training examples are independently curated, reviewed and tested, "
                "not claims of performance superiority or generalization.",
    }
    with output.with_suffix(".summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--curated", type=Path, required=True,
                   help="SFT export from autokernel.dataset.build with explicit curation")
    p.add_argument("--runs-dir", type=Path, default=Path("autokernel_runs"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-per-task", type=int, default=5)
    p.add_argument("--min-tasks", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(argv)
    try:
        result = prepare(curated=a.curated, runs_dir=a.runs_dir, output=a.output,
                         max_per_task=a.max_per_task, min_tasks=a.min_tasks,
                         seed=a.seed)
    except (ValueError, OSError, DatasetError) as exc:
        p.exit(2, f"Cannot prepare multi-task SFT: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

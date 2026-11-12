"""v0.34: stream, filter and group-split supervised GPU kernel training data.

No downloaded Python/CUDA code is imported, compiled or executed. These are
source-reported examples, NEVER verified local GPU training rewards.

Optional requirements: datasets, huggingface_hub, pyarrow
Usage: python -m autokernel.data_curation --output training/datasets/v34-01
"""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

VERSION = "autokernel_curated_sft_v1"
SOURCES = {
    "drkernel": {
        "repo": "hkust-nlp/drkernel-coldstart-8k",
        "splits": ("train",),
        "license": "MIT; upstream ByteDance-Seed query credit required",
        "language": "triton_python",
    },
    "sakana_cuda": {
        "repo": "SakanaAI/AI-CUDA-Engineer-Archive",
        "splits": ("level_1", "level_2", "level_3"),
        "license": "CC-BY-4.0; preserve attribution",
        "language": "cuda_cpp",
    },
}

def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def task_key(source):
    """Whitespace-insensitive hash of trusted *task text*, not a semantic proof."""
    source = source.strip().replace("\r\n", "\n")
    try:
        source = ast.dump(ast.parse(source), include_attributes=False)
    except (SyntaxError, ValueError):
        source = " ".join(source.split())
    return sha(source)

def split_for_group(key, seed=20261110):
    x = int(sha(f"{seed}:{key}")[:16], 16) / 2**64
    return "train" if x < .90 else ("validation" if x < .95 else "test")

def positive(number):
    if isinstance(number, bool) or not isinstance(number, (float, int)):
        return None
    return float(number) if math.isfinite(number) and number > 0 else None

def long_text(text, minimum=24):
    return isinstance(text, str) and minimum <= len(text.strip()) <= 1_000_000

def drkernel_record(row, index):
    code, messages = row.get("original_python_code"), row.get("messages")
    if not long_text(code) or not isinstance(messages, (list, tuple)):
        return None, "bad_reference"
    if len(messages) < 2 or len(messages) > 20 or len(messages) % 2:
        return None, "bad_turn_count"
    normalized = []
    for i, message in enumerate(messages):
        role = "user" if i % 2 == 0 else "assistant"
        if (not isinstance(message, dict) or message.get("role") != role
                or not long_text(message.get("content"), 8)):
            return None, "bad_message"
        normalized.append({"role": role, "content": message["content"]})
    if not any("triton" in m["content"].lower() for m in normalized[1::2]):
        return None, "no_triton_solution"
    uuid = row.get("uuid")
    return {
        "id": f"drkernel:{uuid if type(uuid) is int else index}",
        "source": "drkernel", "output_language": "triton_python",
        "task_group_id": task_key(code),
        "answer_sha256": sha(normalized[-1]["content"]),
        "messages": normalized,
        "metadata": {
            "reported_final_speedup": positive(row.get("final_speedup")),
            "evidence": "teacher_generated_trajectory_not_independently_verified",
            "local_correctness_verified": False,
            "performance_reward_eligible": False,
        },
    }, "accepted"

def sakana_record(row, index, min_speedup=1.05):
    if row.get("Correct") is not True:
        return None, "source_correctness_false"
    code = row.get("CUDA_Code")
    reference = row.get("PyTorch_Code_Functional") or row.get("PyTorch_Code_Module")
    if not long_text(code) or not long_text(reference):
        return None, "bad_code"
    runtime, compiled = positive(row.get("CUDA_Runtime")), positive(row.get("PyTorch_Compile_Runtime"))
    if runtime is None or compiled is None:
        return None, "bad_runtime"
    speedup = compiled / runtime
    recorded = positive(row.get("CUDA_Speedup_Compile"))
    if recorded is not None and not math.isclose(speedup, recorded, rel_tol=.02):
        return None, "inconsistent_runtime_ratio"
    if speedup < min_speedup:
        return None, "not_fast_enough"
    return {
        "id": f"sakana_cuda:{row.get('Level_ID')}:{row.get('Task_ID')}:{index}",
        "source": "sakana_cuda", "output_language": "cuda_cpp",
        "task_group_id": task_key(reference), "answer_sha256": sha(code),
        "messages": [
            {"role": "user", "content": (
                "Write a correct, high-performance CUDA C++ kernel for this "
                "PyTorch operation, preserving its numerical contract.\n\n" + reference)},
            {"role": "assistant", "content": code},
        ],
        "metadata": {
            "reported_speedup_vs_torch_compile": speedup,
            "reported_correctness": True,
            "evidence": "source_reported_external_gpu_benchmark",
            "local_correctness_verified": False,
            "performance_reward_eligible": False,
        },
    }, "accepted"

def select_examples(items, max_sakana_per_task=3):
    """Remove exact task+answer duplicates and cap repeated CUDA attempts."""
    if type(max_sakana_per_task) is not int or not 1 <= max_sakana_per_task <= 16:
        raise ValueError("Invalid max_sakana_per_task")
    seen, kept, grouped = set(), [], defaultdict(list)
    for item in items:
        identity = (item["task_group_id"], item["answer_sha256"])
        if identity in seen:
            continue
        seen.add(identity)
        if item["source"] == "sakana_cuda":
            grouped[item["task_group_id"]].append(item)
        else:
            kept.append(item)
    for key in sorted(grouped):
        rows = grouped[key]
        rows.sort(key=lambda row: (
            -row["metadata"]["reported_speedup_vs_torch_compile"], row["id"]))
        kept.extend(rows[:max_sakana_per_task])
    return sorted(kept, key=lambda row: (row["source"], row["task_group_id"], row["id"]))

def curate_rows(iterables, destination, *, revisions=None,
                seed=20261110, min_speedup=1.05,
                max_sakana_per_task=3, limit_per_source=0):
    """Pure, CPU-only curation; accepts mock iterables for regression tests."""
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise ValueError("Refusing to overwrite an existing dataset")
    if not destination.parent.is_dir() or destination.parent.is_symlink():
        raise ValueError("Dataset parent must be a real existing directory")
    if not (.95 <= min_speedup <= 100) or type(seed) is not int:
        raise ValueError("Invalid curation parameters")
    if type(limit_per_source) is not int or limit_per_source < 0:
        raise ValueError("Invalid source limit")
    candidates, counts = [], Counter()
    for source, rows in iterables.items():
        if source not in SOURCES:
            raise ValueError(f"Unknown source: {source}")
        for index, row in enumerate(rows):
            if limit_per_source and index >= limit_per_source:
                counts[f"{source}:limited"] += 1
                break
            counts[f"{source}:raw"] += 1
            if not isinstance(row, dict):
                counts[f"{source}:invalid_row"] += 1
                continue
            item, status = (
                drkernel_record(row, index) if source == "drkernel"
                else sakana_record(row, index, min_speedup))
            counts[f"{source}:{status}"] += 1
            if item is not None:
                candidates.append(item)
    selected = select_examples(candidates, max_sakana_per_task)
    partitions = {s: [] for s in ("train", "validation", "test")}
    group_sets = {s: set() for s in partitions}
    for item in selected:
        split = split_for_group(item["task_group_id"], seed)
        partitions[split].append(item)
        group_sets[split].add(item["task_group_id"])
    if any(group_sets[a] & group_sets[b] for a in partitions for b in partitions if a != b):
        raise AssertionError("Cross-split task group leakage")
    destination.mkdir(exist_ok=False)
    result = {}
    for split, rows in partitions.items():
        path = destination / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        result[split] = {
            "examples": len(rows), "task_groups": len(group_sets[split]),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
    manifest = {
        "version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "sources": list(iterables),
        "source_revisions": revisions or {},
        "source_license_claims": {s: SOURCES[s]["license"] for s in iterables},
        "min_source_reported_sakana_speedup": min_speedup,
        "max_sakana_variants_per_task": max_sakana_per_task,
        "source_raw_limit": limit_per_source,
        "accepted_before_dedup": len(candidates),
        "retained_after_dedup_and_cap": len(selected),
        "source_counts": dict(sorted(counts.items())),
        "splits": result,
        "performance_reward_eligible": False,
        "training_ready_without_additional_review": False,
        "warning": (
            "These are candidate supervised examples, not verified RTX 5080 "
            "performance rewards. Exact normalized task hashing does not remove "
            "semantic duplicates. Audit licenses, provenance, source-reported "
            "correctness and independent benchmark contamination before SFT."),
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8")
    return manifest

def fetch_source(source):
    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Install dependencies: python -m pip install datasets pyarrow huggingface_hub"
        ) from exc
    spec = SOURCES[source]
    revision = HfApi().dataset_info(spec["repo"]).sha
    if not isinstance(revision, str) or len(revision) != 40:
        raise RuntimeError("Could not pin immutable Hugging Face source revision")
    def rows():
        for split in spec["splits"]:
            # Both approved dataset IDs contain public Parquet files. Never
            # execute any downloaded candidate code or training example.
            ds = load_dataset(spec["repo"], split=split, revision=revision, streaming=True)
            yield from ds
    return revision, rows()

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("training/datasets/v34-01"))
    p.add_argument("--sources", nargs="+", default=["drkernel", "sakana_cuda"],
                   choices=tuple(SOURCES))
    p.add_argument("--min-sakana-speedup", type=float, default=1.05)
    p.add_argument("--max-sakana-per-task", type=int, default=3)
    p.add_argument("--limit-per-source", type=int, default=0,
                   help="CPU smoke-test limit only; zero means entire public source")
    p.add_argument("--list-sources", action="store_true")
    a = p.parse_args(argv)
    if a.list_sources:
        print(json.dumps(SOURCES, indent=2))
        return
    if len(set(a.sources)) != len(a.sources):
        p.error("Duplicate source")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    streams, revisions = {}, {}
    for src in a.sources:
        revision, stream = fetch_source(src)
        streams[src] = stream
        revisions[src] = {
            "repo": SOURCES[src]["repo"],
            "revision": revision, "license": SOURCES[src]["license"],
        }
        print(f"Source pinned: {src} @ {revision[:12]}", flush=True)
    result = curate_rows(
        streams, a.output, revisions=revisions,
        min_speedup=a.min_sakana_speedup,
        max_sakana_per_task=a.max_sakana_per_task,
        limit_per_source=a.limit_per_source)
    print(f"Curated dataset: {a.output}")
    for split, info in result["splits"].items():
        print(f"  {split}: {info['examples']} examples, {info['task_groups']} task groups")
    print("Manifest: " + str(a.output / "manifest.json"))
    print("Training rewards: NONE; corpus audit is still required.")

if __name__ == "__main__":
    main()

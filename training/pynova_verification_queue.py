"""Deterministic, non-executing review queue for the imported Dr. Kernel corpus.

Historical correctness/speedup are *untrusted ranking hints*, not training labels.
Staging copies an exact-code snapshot; only native_runner approve/evaluate may run it.
"""
import argparse
import ast
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import re

from training.pynova_reference_taxonomy import classify_reference

FAMILIES = ("elementwise", "reduction", "softmax", "layout_indexing", "matrix",
            "normalization", "pooling", "convolution", "attention", "scan",
            "embedding", "unclassified")
SUPPORTED_CONTRACTS = {"drkernel:7665": "drkernel_7665_nanmask",
                     "drkernel:5520": "drkernel_5520_topk_softplus"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")
FIELD = re.compile(r'''(?<![A-Za-z_])["']?(correctness|speedup)["']?\s*[:=]\s*["']?([^"',;\s}]+)''', re.I)


def read_rows(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or symlinked JSONL file: " + str(path))
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            if len(line) > 4_194_304:
                raise ValueError(f"Excessively large record {path}:{line_no}")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Non-object JSONL row {path}:{line_no}")
            yield row


def feedback_metrics(value):
    """Only explicit boolean and numeric speedup fields count as historical evidence."""
    if isinstance(value, dict):
        if "correctness" in value and "speedup" in value:
            return value["correctness"], value["speedup"]
        for nested in value.values():
            correct, speed = feedback_metrics(nested)
            if correct is not None and speed is not None:
                return correct, speed
    if isinstance(value, list):
        for nested in value:
            correct, speed = feedback_metrics(nested)
            if correct is not None and speed is not None:
                return correct, speed
    if isinstance(value, str):
        try:
            data = json.loads(value)
        except (ValueError, TypeError):
            data = None
        if isinstance(data, (dict, list)):
            return feedback_metrics(data)
        fields = dict((key.lower(), raw) for key, raw in FIELD.findall(value))
        if "correctness" in fields and "speedup" in fields:
            return fields["correctness"].lower() == "true" if fields["correctness"].lower() in ("true", "false") else None, fields["speedup"]
    return None, None


def family_for(task):
    for key in ("training_family", "primary_family", "operation_family", "family"):
        value = task.get(key)
        if isinstance(value, str) and value in FAMILIES:
            return value
    value = task.get("taxonomy")
    if isinstance(value, dict):
        result = family_for(value)
        if result != "unclassified":
            return result
    # Imported tasks.jsonl has no family metadata; inspect trusted *reference
    # text* as inert AST, never executing the upstream reference.
    source = task.get("python_reference_text")
    if isinstance(source, str):
        return classify_reference(source)["primary"]
    return "unclassified"


def code_valid(code):
    if not isinstance(code, str) or not code.strip():
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return any(isinstance(node, ast.ClassDef) and node.name == "ModelNew"
               and any(isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef)) and c.name == "forward"
                       for c in node.body) for node in tree.body)


def select(tasks_file, candidates_file, limit=10, seed=20261109,
           min_speedup=1.10, max_speedup=10.0, taxonomy_file=None):
    if not 1 <= limit <= 10000 or not 1.0 <= min_speedup <= max_speedup <= 1000:
        raise ValueError("Invalid selection bounds")
    tasks = {}
    for row in read_rows(tasks_file):
        for key in ("canonical_parent_id", "task_group_id", "id", "task_id"):
            if isinstance(row.get(key), str):
                tasks[row[key]] = row
    taxonomy = {}
    if taxonomy_file:
        for row in read_rows(taxonomy_file):
            identity = row.get("canonical_parent_id") or row.get("task_group_id") or row.get("parent_task_id")
            if isinstance(identity, str):
                taxonomy[identity] = row
    shortlist = {}
    counts = defaultdict(int)
    for row in read_rows(candidates_file):
        counts["scanned"] += 1
        if row.get("split") != "train":
            continue
        counts["train"] += 1
        correct, ratio = feedback_metrics(row.get("feedback_after"))
        try:
            ratio = float(ratio)
        except (ValueError, TypeError):
            continue
        import math
        if correct is not True or not math.isfinite(ratio) or not min_speedup <= ratio <= max_speedup:
            continue
        counts["historical_positive_in_range"] += 1
        parent = row.get("parent_task_id")
        candidate_id = row.get("candidate_id")
        code = row.get("extracted_code")
        claimed = row.get("code_sha256")
        if (not isinstance(parent, str) or not isinstance(candidate_id, str)
                or not isinstance(claimed, str) or not HEX64.fullmatch(claimed)
                or not code_valid(code)
                or hashlib.sha256(code.encode()).hexdigest() != claimed):
            counts["invalid_identity_code_or_hash"] += 1
            continue
        if row.get("training_eligible") is True:
            # This queue is for pending, not already-promoted evidence.
            continue
        task = tasks.get(parent) or tasks.get(row.get("task_group_id")) or {}
        if task.get("split", "train") != "train":
            continue
        group = row.get("task_group_id") or task.get("canonical_parent_id") or parent
        metadata = taxonomy.get(parent) or taxonomy.get(group) or task
        family = family_for(metadata)
        item = dict(candidate_id=candidate_id, parent_task_id=parent,
                    task_group_id=group, family=family,
                    family_source=("metadata" if any(isinstance(metadata.get(k), str)
                        and metadata[k] in FAMILIES for k in
                        ("training_family", "primary_family", "operation_family", "family"))
                        else "reference_ast" if isinstance(metadata.get("python_reference_text"), str)
                        else "unclassified"),
                    source_sha256=claimed, historical_speedup=ratio,
                    round=row.get("round"), historical_correctness=True,
                    approved=False, correctness_verified=False,
                    performance_improvement_verified=False,
                    training_eligible=False, executable=False,
                    trusted_contract=SUPPORTED_CONTRACTS.get(parent))
        # One candidate per parent; prefer stronger historical ratios, deterministically.
        old = shortlist.get(parent)
        if old is None or (ratio, candidate_id) > (old["historical_speedup"], old["candidate_id"]):
            shortlist[parent] = item
    by_family = defaultdict(list)
    for item in shortlist.values():
        by_family[item["family"]].append(item)
    rng = random.Random(seed)
    for items in by_family.values():
        rng.shuffle(items)
        items.sort(key=lambda x: x["historical_speedup"], reverse=True)
    order = [f for f in FAMILIES if by_family[f]] + sorted(set(by_family) - set(FAMILIES))
    chosen = []
    # Round-robin across operation families; no single task can fill the queue.
    while len(chosen) < limit and any(by_family.values()):
        progressed = False
        for family in order:
            if by_family[family] and len(chosen) < limit:
                chosen.append(by_family[family].pop(0))
                progressed = True
        if not progressed:
            break
    counts["unique_parents_eligible"] = len(shortlist)
    counts["selected"] = len(chosen)
    counts["families_selected"] = len(set(row["family"] for row in chosen))
    return chosen, dict(counts)


def write_queue(queue, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        for rank, item in enumerate(queue, 1):
            f.write(json.dumps(dict(rank=rank, **item), sort_keys=True, allow_nan=False) + "\n")


def stage(queue_file, candidates_file, candidate_id, output):
    queue = next((r for r in read_rows(queue_file) if r.get("candidate_id") == candidate_id), None)
    if queue is None:
        raise ValueError("Candidate must first be selected into the review queue")
    # Task-group IDs in the pinned import are SHA identifiers, not drkernel:N IDs.
    # The trusted contract must be bound to the human-readable *parent* identity.
    parent = queue.get("parent_task_id")
    trusted = SUPPORTED_CONTRACTS.get(parent)
    if trusted is None or queue.get("trusted_contract") != trusted:
        raise ValueError("No independent trusted reference contract for this task yet; staging blocked")
    candidate = next((r for r in read_rows(candidates_file) if r.get("candidate_id") == candidate_id), None)
    if candidate is None:
        raise ValueError("Candidate not found in pinned import")
    code = candidate.get("extracted_code")
    sha = candidate.get("code_sha256")
    if (not code_valid(code) or sha != queue["source_sha256"] or
            hashlib.sha256(code.encode()).hexdigest() != sha or
            candidate.get("parent_task_id") != queue["parent_task_id"] or
            candidate.get("task_group_id") != queue["task_group_id"]):
        raise ValueError("Candidate identity or exact source changed")
    output = Path(output)
    if output.exists():
        raise ValueError("Run directory already exists; do not overwrite evidence")
    output.mkdir(parents=True)
    (output / "candidate.py").write_text(code, encoding="utf-8")
    (output / "provenance.json").write_text(
        json.dumps(queue, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dict(run=str(output), task=queue["trusted_contract"], source_sha256=sha,
                approved=False, evaluated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="cmd", required=True)
    s = subs.add_parser("select", help="Read local JSONL; never execute source")
    s.add_argument("--tasks", type=Path, required=True)
    s.add_argument("--candidates", type=Path, required=True)
    s.add_argument("--taxonomy", type=Path)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--seed", type=int, default=20261109)
    s.add_argument("--min-speedup", type=float, default=1.10)
    s.add_argument("--max-speedup", type=float, default=10.0)
    t = subs.add_parser("stage", help="Copy exact source only when a trusted contract exists")
    t.add_argument("--queue", type=Path, required=True)
    t.add_argument("--candidates", type=Path, required=True)
    t.add_argument("--candidate-id", required=True)
    t.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cmd == "select":
        queue, stats = select(args.tasks, args.candidates, args.limit, args.seed,
                              args.min_speedup, args.max_speedup, args.taxonomy)
        write_queue(queue, args.output)
        print(json.dumps(dict(queue=str(args.output), **stats), indent=2))
    else:
        print(json.dumps(stage(args.queue, args.candidates, args.candidate_id, args.output), indent=2))


if __name__ == "__main__":
    main()

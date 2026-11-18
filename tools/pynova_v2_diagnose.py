#!/usr/bin/env python3
"""Read-only diagnostic for PY//NOVA pinned v1 corpus. Never imports candidate code."""
import collections
import gzip
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timezone

root = Path.home() / "pynova-corpus-v1"
out = (Path.home() / "pynova-corpus-v2-diagnostics" /
       datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
assert (root / "processed/manifest.json").is_file(), "Completed v1 manifest missing"
assert (root / "index.sqlite").is_file(), "v1 index missing"
out.mkdir(parents=True, exist_ok=False)

def stream(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def hashtext(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def json_dump_x(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")

manifest = json.loads((root / "processed/manifest.json").read_text())
conn = sqlite3.connect(f"file:{root / 'index.sqlite'}?mode=ro", uri=True)
blocked = {r[0] for r in conn.execute("SELECT DISTINCT parent_id FROM blocked")}
ready = {r[0] for r in conn.execute("SELECT parent_id FROM parents WHERE contract_ready=1")}

cold_stats = collections.Counter()
parse_statuses = collections.Counter()
cold_examples = {}
cold_path = root / "processed/sources/coldstart/candidates.jsonl.gz"
for i, record in enumerate(stream(cold_path), 1):
    p = record.get("parent_id")
    outcome = record.get("execution_outcome") or {}
    status = record.get("feedback_parse_status") or "absent"
    parse_statuses[status] += 1
    cold_stats["candidates_total"] += 1
    cold_stats["static_ready"] += bool((record.get("static_checks") or {}).get("complete_static"))
    cold_stats["explicit_compiled_correct"] += (
        outcome.get("compile") is True and outcome.get("correctness") is True
    )
    cold_stats["reported_incorrect"] += outcome.get("correctness") is False
    cold_stats["unknown_correctness"] += outcome.get("correctness") is None
    cold_stats["upstream_positive_marked"] += record.get("training_eligible_positive") is True
    cold_stats["reported_positive_blocked"] += (
        record.get("training_eligible_positive") is True and p in blocked
    )
    cold_stats["reported_positive_not_ready"] += (
        record.get("training_eligible_positive") is True and p not in ready
    )
    if status not in cold_examples and len(cold_examples) < 12:
        raw = record.get("feedback_raw_text")
        cold_examples[status] = {
            "candidate_id": record.get("candidate_id"),
            "parent_id": p,
            "round_index": record.get("round_index"),
            "outcome": outcome,
            "feedback_excerpt": raw[:900] if isinstance(raw, str) else None,
            "static_checks": record.get("static_checks"),
        }
    if i % 25000 == 0:
        print(f"Coldstart inspected: {i:,}", flush=True)

# Recompute capped SFT potential without modifying v1 or executing generated code.
caps = (1, 3, 5, 10, 20)
cap_selected = {cap: collections.Counter() for cap in caps}
cap_counts = {cap: collections.Counter() for cap in caps}
cap_seen_code = {cap: set() for cap in caps}
sft_counts = collections.Counter()
per_parent_distinct = collections.Counter()
source_mode_parents = collections.defaultdict(set)
ref_variants = collections.defaultdict(set)
for source in ("coldstart", "makora"):
    path = root / "processed/sources" / source / "eligible_sft.jsonl.gz"
    for i, rec in enumerate(stream(path), 1):
        parent = rec["parent_id"]
        mode = rec["sft_mode"]
        fingerprint = (parent, rec["source_sha256"])
        sft_counts[f"{source}:all_upstream_positives"] += 1
        if parent in blocked:
            sft_counts[f"{source}:blocked_parent"] += 1
            continue
        if parent not in ready:
            sft_counts[f"{source}:reference_contract_not_ready"] += 1
            continue
        sft_counts[f"{source}:unblocked_and_ready"] += 1
        # One group can contain distinct helper-level reference variants.
        ref = rec.get("reference_python_text")
        if isinstance(ref, str):
            ref_variants[parent].add(hashtext(ref))
        source_mode_parents[(source, mode)].add(parent)
        per_parent_distinct[parent] += 1
        for cap in caps:
            cell = (parent, mode)
            if cap_counts[cap][cell] >= cap:
                continue
            if fingerprint in cap_seen_code[cap]:
                continue
            # This is uncapped by global/source budgets; it diagnoses the parent limit.
            cap_seen_code[cap].add(fingerprint)
            cap_counts[cap][cell] += 1
            cap_selected[cap][f"{source}:{mode}"] += 1
        if i % 50000 == 0:
            print(f"{source} positives inspected: {i:,}", flush=True)

ref_collision = {
    p: len(h) for p, h in ref_variants.items() if len(h) > 1
}
report = {
    "purpose": "read_only_v2_yield_diagnostics; no claims of independent correctness",
    "original_v1_selected_sft": manifest.get("output_counts", {}),
    "unique_index_parents": conn.execute("SELECT COUNT(*) FROM parents").fetchone()[0],
    "blocked_parents": len(blocked),
    "structural_contract_ready_parents": len(ready),
    "coldstart_candidates": dict(cold_stats),
    "coldstart_feedback_parse_status": dict(parse_statuses),
    "eligible_source_rows": dict(sft_counts),
    "unblocked_ready_distinct_parents": len(per_parent_distinct),
    "source_mode_distinct_parents": {
        f"{s}:{mode}": len(parents)
        for (s, mode), parents in sorted(source_mode_parents.items())
    },
    "potential_distinct_source_pairs_by_per_parent_mode_cap": {
        str(cap): {"total": sum(selected.values()), "by_source_mode": dict(selected)}
        for cap, selected in cap_selected.items()
    },
    "parents_with_distinct_full_reference_text_variants": len(ref_collision),
    "examples_reference_variant_counts": sorted(
        ref_collision.items(), key=lambda kv: -kv[1]
    )[:20],
    "cautions": [
        "Increased caps do not create new independent tasks",
        "Potential pairs remain upstream-only and require stratified semantic QA",
        "Model-class AST parent IDs can merge distinct input-helper semantics",
        "Exclude all source training ancestries from claims of unseen evaluation",
        "No source code from candidate rows was imported or executed",
    ],
}
report_path = out / "yield_and_feedback_v1.json"
examples_path = out / "coldstart_feedback_samples_v1.json"
json_dump_x(report_path, report)
json_dump_x(examples_path, cold_examples)
print("\n=== PY//NOVA DATASET V2 DIAGNOSTICS ===")
print("Coldstart positive attempts:", cold_stats["upstream_positive_marked"])
print("Coldstart parse statuses:", dict(parse_statuses))
print("Ready distinct SFT parents:", len(per_parent_distinct))
for cap in caps:
    print(f"Potential pairs at cap {cap}: {sum(cap_selected[cap].values()):,}")
print("Parents with full-reference variants:", len(ref_collision))
print("Report:", report_path)
print("Feedback samples:", examples_path)
conn.close()

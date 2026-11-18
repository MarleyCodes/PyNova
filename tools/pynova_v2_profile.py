#!/usr/bin/env python3
"""Profile coldstart feedback and full-reference ancestry; never execute code."""
import ast
import collections
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re

ROOT = Path.home() / "pynova-corpus-v1"
OUT = Path.home() / "pynova-corpus-v2-diagnostics" / ("source-profile-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))

def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def rows(p):
    if not p.is_file():
        raise FileNotFoundError(p)
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)

def bucket(s):
    if not isinstance(s, str) or not s.strip(): return "empty"
    if re.search(r"server\s*feedback\s*:", s, flags=re.I): return "server_feedback_marked"
    if re.search(r"\b(?:correctness|compiled|passed|failed|speedup|error|traceback)\b", s, flags=re.I): return "feedback_status_text"
    if "{" in s and "}" in s: return "other_json_like"
    return "other_text"

def save(name, item):
    with (OUT / name).open("x", encoding="utf-8") as fh:
        json.dump(item, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")

def signatures(s):
    try: tree = ast.parse(s)
    except (ValueError, SyntaxError, TypeError): return (None, None)
    helpers = [n for n in tree.body if isinstance(n, (ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in {"get_inputs","get_init_inputs"}]
    helper_ast = "\n".join(ast.dump(n, include_attributes=False) for n in sorted(helpers, key=lambda n:n.name))
    return (sha(helper_ast), sha(ast.dump(tree, include_attributes=False)))

def run():
    assert (ROOT / "processed/manifest.json").is_file()
    OUT.mkdir(parents=True, exist_ok=False)
    base = ROOT / "processed/sources"
    count = collections.Counter()
    examples = collections.defaultdict(list)
    template_counts = collections.Counter()
    for rec in rows(base / "coldstart/feedback.jsonl.gz"):
        raw = rec.get("raw_text")
        kind = bucket(raw)
        count["feedback_" + kind] += 1
        if isinstance(raw, str):
            normalized = re.sub(r"\b\d+(?:\.\d+)?\b", "<NUMBER>", " ".join(raw.split()))[:160]
            template_counts[(kind,normalized)] += 1
        if len(examples[kind]) < 5:
            examples[kind].append({
                "candidate_id": rec.get("candidate_id"), "feedback_id": rec.get("feedback_id"),
                "parse_status": rec.get("parse_status"),
                "excerpt": raw[:2200] if isinstance(raw,str) else None
            })
    for rec in rows(base / "coldstart/candidates.jsonl.gz"):
        count["coldstart_candidates"] += 1
        count["static_ready"] += bool((rec.get("static_checks") or {}).get("complete_static"))
        count["missing_following_feedback"] += rec.get("feedback_id") is None
        o = rec.get("execution_outcome") or {}
        count["explicit_compiled_correct"] += o.get("compile") is True and o.get("correctness") is True

    groups = {}
    ast_cache = {}
    candidate_rows = collections.Counter()
    for source in ("coldstart","makora"):
        for rec in rows(base / source / "eligible_sft.jsonl.gz"):
            parent = rec["parent_id"]
            ref = rec.get("reference_python_text") or ""
            h = sha(ref)
            if h not in ast_cache: ast_cache[h] = signatures(ref)
            entry = groups.setdefault(parent, {"raw":set(),"helpers":set(),"full_ast":set(),"sources":collections.Counter()})
            entry["raw"].add(h)
            x,y = ast_cache[h]
            if x: entry["helpers"].add(x)
            if y: entry["full_ast"].add(y)
            entry["sources"][source] += 1
            candidate_rows[source] += 1

    collisions = [
        {"parent_id":p, "raw_reference_variants":len(e["raw"]),
         "helper_ast_variants":len(e["helpers"]),
         "full_ast_variants":len(e["full_ast"]),
         "sources":dict(e["sources"])}
        for p,e in groups.items() if len(e["raw"]) > 1
    ]
    collisions.sort(key=lambda e:(-e["helper_ast_variants"],-e["full_ast_variants"],e["parent_id"]))
    summary = {
        "status":"read_only_profile_not_success_label",
        "coldstart":dict(count),
        "upstream_eligible_candidate_rows":dict(candidate_rows),
        "upstream_eligible_parent_groups":len(groups),
        "groups_with_multiple_raw_references":len(collisions),
        "groups_with_multiple_helper_asts":sum(len(g["helpers"])>1 for g in groups.values()),
        "groups_with_multiple_full_asts":sum(len(g["full_ast"])>1 for g in groups.values()),
        "top_feedback_templates":[{"category":x[0], "template":x[1], "count":n} for x,n in template_counts.most_common(30)],
        "caveat":"Helper AST variants may be shape variants rather than independent tasks. No new correctness labels assigned."
    }
    save("feedback_and_ancestry_summary.json",summary)
    save("coldstart_feedback_examples.json",dict(examples))
    save("reference_ancestry_collisions.json",collisions[:100])
    print("=== PY//NOVA V2 PROFILE ===")
    for k,v in count.items(): print(k,v)
    print("Upstream eligible candidate rows:",dict(candidate_rows))
    print("Parent groups:",len(groups))
    print("Groups with different raw references:",len(collisions))
    print("Groups with differing input helper ASTs:",summary["groups_with_multiple_helper_asts"])
    print("Output:",OUT)
    print("Inspect coldstart_feedback_examples.json before changing success parsing.")

if __name__ == "__main__":
    run()

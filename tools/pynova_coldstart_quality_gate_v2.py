#!/usr/bin/env python3
"""PY//NOVA read-only SFT quality gate: coldstart v2 + Makora v1.

Never imports/executes upstream Python. Checks provenance, feedback linkage,
protected ancestry, AST structural flags, source diversity and review strata.
Does not fabricate reviewer ratings or certify numerical correctness.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys
import warnings

WEIGHTS = {"extraction": 0.10, "interface": 0.20,
           "semantic_fidelity": 0.45, "backend_feasibility": 0.20,
           "optimization_idea": 0.05}

def digest(b):
    return hashlib.sha256(b).hexdigest()

def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()

def read_records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try:
                    yield json.loads(line)
                except (ValueError, TypeError) as e:
                    raise ValueError("Invalid JSONL row "+str(n)+" in "+str(path)) from e

def write_json(path, value):
    with path.open("x",encoding="utf-8") as f:
        json.dump(value,f,sort_keys=True,indent=2,ensure_ascii=False)
        f.write("\n")

def write_jsonl(path, rows):
    with path.open("x",encoding="utf-8") as f:
        for item in rows:
            f.write(json.dumps(item,ensure_ascii=False,sort_keys=True)+"\n")

def inspect_source(code):
    flags = []
    if not isinstance(code,str) or not code.strip():
        return ["empty_source"]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",SyntaxWarning)
            tree = ast.parse(code)
    except (SyntaxError,ValueError):
        return ["syntax_error"]
    models = [node for node in tree.body
              if isinstance(node,ast.ClassDef) and node.name == "ModelNew"]
    if len(models) != 1:
        flags.append("modelnew_class_count_" + str(len(models)))
    elif not any(isinstance(n, (ast.FunctionDef,ast.AsyncFunctionDef))
                 and n.name == "forward" for n in models[0].body):
        flags.append("modelnew_no_forward")
    if not any(
        isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef))
        and any(isinstance(d,ast.Attribute) and d.attr == "jit"
                for d in node.decorator_list)
        for node in tree.body):
        flags.append("no_module_level_triton_jit")
    sensitive = {"eval","exec","__import__"}
    if any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
           and n.func.id in sensitive for n in ast.walk(tree)):
        flags.append("dynamic_evaluation_call")
    return flags

def self_test():
    x = "import torch\nimport triton\n@triton.jit\ndef k(): pass\nclass ModelNew(torch.nn.Module):\n def forward(self,x): return x\n"
    assert inspect_source(x) == []
    assert "syntax_error" in inspect_source("def broken(:")
    assert "modelnew_class_count_0" in inspect_source("def f(): pass")
    assert digest("a".encode()) == hashlib.sha256(b"a").hexdigest()
    print("Quality gate self-test: 4 cases passed")

def main(args):
    v1 = args.v1.expanduser().resolve()
    v2 = args.v2.expanduser().resolve()
    for path in [v1/"index.sqlite",v1/"processed/manifest.json",
                 v2/"manifest.json"]:
        assert path.is_file(), "Missing corpus file: "+str(path)
    original = json.loads((v1/"processed/manifest.json").read_text())
    recovery = json.loads((v2/"manifest.json").read_text())
    assert recovery["version"] == "pynova_coldstart_feedback_recovery_v2"
    assert recovery["v1_manifest_sha256"] == file_sha(v1/"processed/manifest.json")
    for label,meta in recovery["source_files"].items():
        path = v2 / meta["path"]
        assert path.is_file(), "Missing recovered artifact: " + str(path)
        assert file_sha(path) == meta["sha256"], "Evidence SHA mismatch: " + label
    conn = sqlite3.connect("file:"+str(v1/"index.sqlite")+"?mode=ro",uri=True)
    blocked = {row[0] for row in conn.execute("SELECT DISTINCT parent_id FROM blocked")}
    ready = {row[0] for row in conn.execute("SELECT parent_id FROM parents WHERE contract_ready=1")}
    conn.close()

    out = (args.output.expanduser().resolve() if args.output else
           Path.home()/"pynova-corpus-v2-audits"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    if out.exists():
        raise FileExistsError("Refusing existing audit: "+str(out))
    out.mkdir(parents=True)

    stats = Counter()
    critical = Counter()
    static_flags = Counter()
    parent_by_mode = defaultdict(set)
    parent_by_source = defaultdict(set)
    all_codes = set()
    candidates = {}
    feedbacks = {}
    review_pool = defaultdict(list)
    review_seen = Counter()
    rng = random.Random(20261118)

    def note_review(key, item):
        review_seen[key] += 1
        pool = review_pool[key]
        if len(pool) < args.sample_per_stratum:
            pool.append(item)
        else:
            j = rng.randrange(review_seen[key])
            if j < args.sample_per_stratum:
                pool[j] = item

    for record in read_records(v2/"processed/sources/coldstart/recovered_candidates.jsonl.gz"):
        cid = record.get("candidate_id")
        if not isinstance(cid,str) or not cid or cid in candidates:
            critical["duplicate_or_missing_candidate_id"] += 1
            continue
        candidates[cid] = {
            "parent_id":record.get("parent_id"),
            "trajectory_id":record.get("trajectory_id"),
            "round_index":record.get("round_index"),
            "source_sha256":record.get("source_sha256"),
            "source_python_text":record.get("source_python_text"),
            "feedback_id":record.get("feedback_id"),
            "preceding_candidate_id":record.get("preceding_candidate_id"),
            "preceding_feedback_id":record.get("preceding_feedback_id"),
            "execution_outcome":record.get("execution_outcome") or {},
            "outcome":record.get("upstream_outcome"),
            "static_checks":record.get("static_checks") or {},
        }
        stats["coldstart_candidate_records"] += 1
        if record.get("reviewer_subscores") is not None:
            critical["unexpected_upstream_reviewer_score"] += 1
        if record.get("local_gpu_correctness_verified") is not False:
            critical["false_local_gpu_claim"] += 1
        mode = "direct" if record.get("round_index") == 0 else "repair"
        outcome = record.get("upstream_outcome") or "unknown"
        note_review(("coldstart_candidate",mode,outcome),{
            "source":"coldstart","mode":mode,"outcome":outcome,
            "parent_id":record.get("parent_id"),"candidate_id":cid,
            "source_sha256":record.get("source_sha256"),
            "feedback_id":record.get("feedback_id"),
            "review_status":"unreviewed","reviewer_subscores":None,
            "rubric_weights":WEIGHTS
        })

    for fb in read_records(v2/"processed/sources/coldstart/recovered_feedback.jsonl.gz"):
        fid = fb.get("feedback_id")
        if not isinstance(fid,str) or not fid or fid in feedbacks:
            critical["duplicate_or_missing_feedback_id"] += 1
            continue
        feedbacks[fid] = {
            "candidate_id":fb.get("candidate_id"),
            "parent_id":fb.get("parent_id"),
            "trajectory_id":fb.get("trajectory_id"),
            "execution_outcome":fb.get("execution_outcome") or {},
            "parse_status":fb.get("parse_status"),
        }
        stats["coldstart_feedback_records"] += 1

    for cid,c in candidates.items():
        fid = c["feedback_id"]
        if fid is not None and (fid not in feedbacks
                or feedbacks[fid]["candidate_id"] != cid
                or feedbacks[fid]["parent_id"] != c["parent_id"]):
            critical["broken_candidate_feedback_link"] += 1
        if c["round_index"] != 0:
            prev = candidates.get(c["preceding_candidate_id"])
            if (prev is None or prev["trajectory_id"] != c["trajectory_id"]
                    or prev["round_index"] != c["round_index"]-1
                    or prev["feedback_id"] != c["preceding_feedback_id"]):
                critical["broken_predecessor_chain"] += 1

    for mode in ("direct","repair"):
        path = v2/"processed/train"/("sft_"+mode+"_coldstart.jsonl")
        for row in read_records(path):
            stats["sft_"+mode] += 1
            cid = row.get("candidate_id")
            parent = row.get("parent_id")
            source_hash = row.get("source_sha256")
            c = candidates.get(cid)
            if not c:
                critical["sft_missing_candidate"] += 1
                continue
            if (c["parent_id"] != parent or c["source_sha256"] != source_hash
                    or c["trajectory_id"] != row.get("trajectory_id")):
                critical["sft_candidate_identity_mismatch"] += 1
            outcome = c["execution_outcome"]
            if not (outcome.get("upstream_explicit_success") is True
                    and outcome.get("compile") is True
                    and outcome.get("numerical_correctness") is True
                    and c["outcome"] == "explicit_compiled_correct"
                    and c["static_checks"].get("complete_static") is True):
                critical["sft_without_explicit_success_and_static"] += 1
            if c["feedback_id"] != row.get("evidence_feedback_id") or not c["feedback_id"]:
                critical["sft_evidence_feedback_mismatch"] += 1
            if parent in blocked or parent not in ready:
                critical["sft_leaked_or_nonready_parent"] += 1
            if (row.get("local_gpu_correctness_verified") is not False
                    or row.get("evidence_level") != "upstream_explicit_compiled_correct_not_local_revalidation"):
                critical["sft_wrong_evidence_tier"] += 1
            messages = row.get("messages")
            if not isinstance(messages,list) or len(messages)<2:
                critical["sft_malformed_context"] += 1
                continue
            target = messages[-1]
            code = c["source_python_text"]
            if (target.get("role") != "assistant" or target.get("content") != code
                    or not isinstance(code,str)
                    or digest(code.encode("utf-8")) != source_hash):
                critical["sft_target_source_mismatch"] += 1
                continue
            if not any(m.get("role")=="user" for m in messages[:-1]):
                critical["sft_no_user_prompt"] += 1
            if mode=="direct" and c["round_index"]!=0:
                critical["direct_mode_wrong_round"] += 1
            if mode=="repair":
                prev = c["preceding_candidate_id"]
                if (c["round_index"]==0 or prev is None
                        or row.get("preceding_candidate_id")!=prev
                        or row.get("preceding_feedback_id")!=c["preceding_feedback_id"]):
                    critical["repair_mode_broken_predecessor"] += 1
            fingerprint = (parent,source_hash)
            if fingerprint in all_codes:
                critical["duplicate_sft_parent_source"] += 1
            all_codes.add(fingerprint)
            parent_by_mode[mode].add(parent)
            parent_by_source["coldstart"].add(parent)
            flags = inspect_source(code)
            for flag in flags:
                static_flags[flag] += 1
            note_review(("sft",mode,"flagged" if flags else "unflagged"),{
                "source":"coldstart","mode":mode,"outcome":"upstream_explicit_success",
                "parent_id":parent,"candidate_id":cid,
                "source_sha256":source_hash,
                "evidence_feedback_id":row.get("evidence_feedback_id"),
                "static_flags":flags,"review_status":"unreviewed",
                "reviewer_subscores":None,"rubric_weights":WEIGHTS
            })
    makora_rows = 0
    makora_overlap = set()
    makora_path = v1/"processed/train/sft_direct.jsonl"
    if makora_path.exists():
        for row in read_records(makora_path):
            makora_rows += 1
            parent = row.get("parent_id")
            if not parent:
                critical["makora_missing_parent_id"] += 1
                continue
            parent_by_source["makora"].add(parent)
            if parent in blocked:
                critical["makora_leaked_heldout_parent"] += 1
            if parent in parent_by_source["coldstart"]:
                makora_overlap.add(parent)

    total_sft = stats["sft_direct"]+stats["sft_repair"]
    expected = recovery["counts"]
    if stats["coldstart_candidate_records"] != expected.get("all_candidates"):
        critical["candidate_count_drift"] += 1
    if stats["coldstart_feedback_records"] != expected.get("feedback_recovered_explicit_metrics"):
        critical["feedback_count_drift"] += 1
    for mode in ("direct","repair"):
        if stats["sft_"+mode] != expected.get("sft_selected_"+mode):
            critical["sft_"+mode+"_count_drift"] += 1
    if len(parent_by_source["coldstart"]) != recovery.get("selected_distinct_parents"):
        critical["sft_parent_count_drift"] += 1
    if total_sft != expected.get("upstream_explicit_success_static"):
        critical["sft_selected_vs_static_pass_count_drift"] += 1

    review_rows = []
    for key in sorted(review_pool):
        review_rows.extend(sorted(review_pool[key], key=lambda x:(str(x.get("parent_id")),str(x.get("candidate_id")))))
    report = {
        "version":"pynova_coldstart_makora_quality_gate_v2",
        "status":"structural_integrity_passed_pending_manual_qa" if not critical else "critical_inconsistencies",
        "source":"upstream_model_exposed_coldstart_plus_makora_v1",
        "started_at_utc":datetime.now(timezone.utc).isoformat(),
        "v1_manifest_sha256":file_sha(v1/"processed/manifest.json"),
        "recovery_manifest_sha256":file_sha(v2/"manifest.json"),
        "counts":dict(stats),
        "selected_coldstart_sft_total":total_sft,
        "coldstart_distinct_parents":len(parent_by_source["coldstart"]),
        "coldstart_direct_distinct_parents":len(parent_by_mode["direct"]),
        "coldstart_repair_distinct_parents":len(parent_by_mode["repair"]),
        "makora_v1_direct_rows":makora_rows,
        "makora_v1_distinct_parents":len(parent_by_source["makora"]),
        "makora_coldstart_shared_parent_count":len(makora_overlap),
        "candidate_source_static_flags":dict(static_flags),
        "critical_issues":dict(critical),
        "unscored_review_queue_size":len(review_rows),
        "reviewer_rubric":WEIGHTS,
        "evaluation_gate":"holdout exclusions checked against immutable v1 blocked index",
        "training_eligible_without_manual_qa":False,
        "execution_performed":False,
        "notes":[
            "Positive SFT means explicit upstream compiled/correct plus static compatibility, not local numerical revalidation",
            "DrKernel-8B has seen upstream coldstart; no unseen-generalization claim",
            "Do not concatenate repair and direct records into a single-turn SFT dataset",
            "Reviewer queue is unscored; no synthetic reviewer opinions were created",
            "Makora v1 latency-based success is an upstream proxy; verify independently before claiming correctness",
            "Code-source AST checks do not establish runtime or numerical correctness",
        ],
    }
    write_json(out/"quality_report.json",report)
    write_jsonl(out/"stratified_review_queue.jsonl",review_rows)
    (out/"REVIEW_INSTRUCTIONS.md").write_text(
        "# PY//NOVA coldstart v2 reviewer gate\n\n"
        "Review these existing candidates as paired source plus exact feedback. "
        "Do not interpret an upstream success status as local verification.\n\n"
        "Score independently on extraction (10%), interface (20%), semantic fidelity "
        "(45%), backend feasibility (20%), optimization idea (5%). Record reviewer "
        "identity, rubric version, textual evidence, risk triage, and uncertainty. "
        "Failure/infrastructure assessment stays separate from reviewer reward.\n\n"
        "The review queue is a deterministic stratified sample, not a rated dataset. "
        "Do not modify source evidence files or frozen holdouts.\n",encoding="utf-8")
    write_json(out/"receipt.json",{
        "quality_report_sha256":file_sha(out/"quality_report.json"),
        "review_queue_sha256":file_sha(out/"stratified_review_queue.jsonl"),
        "instructions_sha256":file_sha(out/"REVIEW_INSTRUCTIONS.md"),
    })
    print("=== PY//NOVA V2 QUALITY GATE ===")
    print("Status:",report["status"])
    print("Coldstart direct/repair:",stats["sft_direct"],stats["sft_repair"])
    print("Coldstart distinct parents:",len(parent_by_source["coldstart"]))
    print("Makora direct rows:",makora_rows)
    print("Shared parent IDs between sources:",len(makora_overlap))
    print("AST flags requiring review:",dict(static_flags))
    print("Critical issues:",dict(critical))
    print("Unscored review queue:",len(review_rows))
    print("Report:",out/"quality_report.json")
    print("No candidate execution, model training or dataset promotion.")
    return 0 if not critical else 2

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1",type=Path,default=Path.home()/"pynova-corpus-v1")
    parser.add_argument("--v2",type=Path,default=Path.home()/"pynova-corpus-v2/coldstart-recovery-001")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--sample-per-stratum",type=int,default=30)
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not 1<=args.sample_per_stratum<=100:
            parser.error("--sample-per-stratum must be 1..100")
        sys.exit(main(args))

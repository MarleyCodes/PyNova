#!/usr/bin/env python3
"""Materialize an audited, source-separated PY//NOVA v2 release candidate.

Inputs are immutable pinned v1/v2 local corpora and a completed structural
quality gate. No untrusted candidate code is imported, executed, or edited.
This is a pre-QA release candidate, NOT an approved model-training dataset.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
import shutil
import sqlite3

SCHEMA = "pynova_modelnew_sft_release_candidate_v2"
RUBRIC = {"extraction":0.10,"interface":0.20,"semantic_fidelity":0.45,
          "backend_feasibility":0.20,"optimization_idea":0.05}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def emit(f, item):
    f.write(json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False)+"\n")

def read_jsonl(path):
    with path.open("r",encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: yield json.loads(line)
                except (ValueError,TypeError) as e:
                    raise ValueError(f"Malformed JSONL: {path}:{n}") from e

def write_json(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")

def validate_sft(row,source,mode,blocked,ready):
    assert row.get("source")==source
    assert row.get("sft_mode")==mode
    assert row.get("upstream_success") is True
    assert row.get("local_gpu_correctness_verified") is False
    parent=row["parent_id"]
    assert parent not in blocked and parent in ready, f"Blocked/not-ready SFT parent: {parent}"
    messages=row.get("messages")
    assert isinstance(messages,list) and len(messages)>=2
    assert messages[-1].get("role")=="assistant"
    assert any(m.get("role")=="user" for m in messages[:-1])
    assert all(isinstance(m,dict) and isinstance(m.get("content"),str)
               and m.get("role") in ("user","assistant","system","developer")
               for m in messages)
    source_text=messages[-1]["content"]
    assert len(source_text)>100
    assert digest(source_text.encode("utf-8"))==row["source_sha256"]
    if mode=="repair":
        assert source=="coldstart"
        assert row.get("preceding_candidate_id")
        assert row.get("preceding_feedback_id")
        assert len(messages)>2
    if source=="coldstart":
        assert row.get("evidence_level")=="upstream_explicit_compiled_correct_not_local_revalidation"
        assert row.get("evidence_feedback_id")
        assert row.get("source_exposure")=="drkernel_8b_training"
    if source=="makora":
        assert row.get("evidence_level")=="upstream_measured_latency_correctness_implicit"
    return source_text

def normalize(row,source,mode):
    return {
        "schema_version":SCHEMA,
        "messages":row["messages"],
        "metadata":{
            "source":source,
            "sft_mode":mode,
            "parent_id":row["parent_id"],
            "origin_id":row.get("origin_id"),
            "candidate_id":row["candidate_id"],
            "trajectory_id":row.get("trajectory_id"),
            "preceding_candidate_id":row.get("preceding_candidate_id"),
            "preceding_feedback_id":row.get("preceding_feedback_id"),
            "evidence_feedback_id":row.get("evidence_feedback_id"),
            "source_sha256":row["source_sha256"],
            "evidence_level":row["evidence_level"],
            "source_exposure":row.get("source_exposure"),
            "local_gpu_correctness_verified":False,
            "review_status":"unreviewed",
            "training_quality_gate":"manual_semantic_review_pending",
            "rubric_version":"pynova_review_5axis_v1",
            "reviewer_subscores":None,
            "performance_claim":False,
            "prewritten_triton_answer_in_rl_task":False,
        }
    }

def self_test():
    code='import torch\nimport triton\n@triton.jit\ndef k(): pass\nclass ModelNew(torch.nn.Module):\n def forward(self,x): return x\n'
    row={"source":"coldstart","sft_mode":"direct","parent_id":"p",
         "upstream_success":True,"local_gpu_correctness_verified":False,
         "messages":[{"role":"user","content":"reference"},{"role":"assistant","content":code}],
         "source_sha256":digest(code.encode()),"candidate_id":"c",
         "evidence_feedback_id":"f","evidence_level":"upstream_explicit_compiled_correct_not_local_revalidation",
         "source_exposure":"drkernel_8b_training"}
    assert validate_sft(row,"coldstart","direct",set(),{"p"})==code
    assert normalize(row,"coldstart","direct")["messages"]==row["messages"]
    try:
        validate_sft(row,"coldstart","direct",{"p"},{"p"})
    except AssertionError: pass
    else: raise AssertionError("Blocked ancestry not rejected")
    print("Release-candidate self-test: 3 cases passed")

def main(args):
    v1=args.v1.expanduser().resolve()
    v2=args.v2.expanduser().resolve()
    qa=args.qa.expanduser().resolve()
    out=args.output.expanduser().resolve()
    for p in (v1/"processed/manifest.json",v1/"index.sqlite",
              v2/"manifest.json",qa/"quality_report.json",
              qa/"stratified_review_queue.jsonl"):
        assert p.is_file(), f"Missing input: {p}"
    if out.exists():
        raise FileExistsError("Refusing to overwrite release candidate: "+str(out))
    first=load(v1/"processed/manifest.json")
    second=load(v2/"manifest.json")
    report=load(qa/"quality_report.json")
    assert second["version"]=="pynova_coldstart_feedback_recovery_v2"
    assert second["v1_manifest_sha256"]==sha_file(v1/"processed/manifest.json")
    assert report["status"]=="structural_integrity_passed_pending_manual_qa"
    assert report["critical_issues"]=={}
    assert report["recovery_manifest_sha256"]==sha_file(v2/"manifest.json")
    assert report["v1_manifest_sha256"]==sha_file(v1/"processed/manifest.json")
    assert sum(report["counts"][f"sft_{m}"] for m in ("direct","repair"))==8704
    assert len(RUBRIC)==5 and abs(sum(RUBRIC.values())-1)<1e-9

    con=sqlite3.connect("file:"+str(v1/"index.sqlite")+"?mode=ro",uri=True)
    blocked={x[0] for x in con.execute("SELECT DISTINCT parent_id FROM blocked")}
    ready={x[0] for x in con.execute("SELECT parent_id FROM parents WHERE contract_ready=1")}
    con.close()

    out.mkdir(parents=True)
    for sub in ("sft","rl","qa","sources"):
        (out/sub).mkdir()
    counts=Counter()
    by_source=defaultdict(set)
    seen=set()
    positive_ids=set()
    produced={}

    source_files=[
        ("coldstart","direct",v2/"processed/train/sft_direct_coldstart.jsonl"),
        ("coldstart","repair",v2/"processed/train/sft_repair_coldstart.jsonl"),
        ("makora","direct",v1/"processed/train/sft_direct.jsonl")
    ]
    for source,mode,input_path in source_files:
        assert input_path.is_file()
        name=f"sft/{source}_{mode}.jsonl"
        path=out/name
        with path.open("x",encoding="utf-8") as f:
            for row in read_jsonl(input_path):
                code=validate_sft(row,source,mode,blocked,ready)
                fp=(row["parent_id"],row["source_sha256"])
                assert fp not in seen, f"Duplicate positive parent/source: {fp}"
                seen.add(fp)
                assert row["candidate_id"] not in positive_ids
                positive_ids.add(row["candidate_id"])
                by_source[source].add(row["parent_id"])
                emit(f,normalize(row,source,mode))
                counts[name]+=1
        produced[name]={"sha256":sha_file(path),"rows":counts[name],
                        "source_sha256":sha_file(input_path)}
        print("Exported:",name,"rows",counts[name],flush=True)

    assert counts["sft/coldstart_direct.jsonl"]==second["counts"]["sft_selected_direct"]
    assert counts["sft/coldstart_repair.jsonl"]==second["counts"]["sft_selected_repair"]
    assert counts["sft/makora_direct.jsonl"]==report["makora_v1_direct_rows"]
    assert len(by_source["coldstart"])==second["selected_distinct_parents"]
    assert by_source["coldstart"].isdisjoint(by_source["makora"])
    assert len(by_source["makora"])==report["makora_v1_distinct_parents"]

    print("Verifying RL task pool and exclusions...",flush=True)
    src_tasks=v1/"processed/train/rl_tasks.jsonl"
    src_excl=v1/"processed/train/evaluation_exclusions.jsonl"
    rl_parents=set()
    with (out/"rl/tasks.jsonl").open("x",encoding="utf-8") as f:
        for task in read_jsonl(src_tasks):
            parent=task["parent_id"]
            assert parent not in blocked and parent in ready
            assert parent not in rl_parents
            rl_parents.add(parent)
            assert task.get("structural_contract_ready") is True
            assert task.get("locally_executed_reference") is False
            emit(f,task)
            counts["rl/tasks.jsonl"]+=1
    produced["rl/tasks.jsonl"]={"sha256":sha_file(out/"rl/tasks.jsonl"),
                                "rows":counts["rl/tasks.jsonl"],"source_sha256":sha_file(src_tasks)}
    assert counts["rl/tasks.jsonl"]==first["output_counts"]["rl_distinct_parents"]
    assert all(p in rl_parents for source in by_source for p in by_source[source])

    excluded=set()
    with (out/"rl/evaluation_exclusions.jsonl").open("x",encoding="utf-8") as f:
        for row in read_jsonl(src_excl):
            assert row["exclude_from_unseen_final_evaluation"] is True
            excluded.add(row["parent_id"])
            emit(f,row)
            counts["rl/evaluation_exclusions.jsonl"]+=1
    produced["rl/evaluation_exclusions.jsonl"]={
        "sha256":sha_file(out/"rl/evaluation_exclusions.jsonl"),
        "rows":counts["rl/evaluation_exclusions.jsonl"],
        "source_sha256":sha_file(src_excl)}
    assert all(p in excluded for source in by_source for p in by_source[source])
    assert all(p in excluded for p in rl_parents)

    queue_path=qa/"stratified_review_queue.jsonl"
    sampled=list(read_jsonl(queue_path))
    with (out/"qa/review_queue.jsonl").open("x",encoding="utf-8") as f:
        for r in sampled:
            assert r.get("review_status")=="unreviewed"
            assert r.get("reviewer_subscores") is None
            emit(f,r)
            counts["qa/review_queue.jsonl"]+=1
    produced["qa/review_queue.jsonl"]={
        "sha256":sha_file(out/"qa/review_queue.jsonl"),
        "rows":counts["qa/review_queue.jsonl"],
        "source_sha256":sha_file(queue_path)}
    assert counts["qa/review_queue.jsonl"]==report["unscored_review_queue_size"]

    # Create a separate, additional Makora audit stratum. This does not
    # create scores, approve anything, or modify the original QA queue.
    rng=random.Random(20261118)
    makora_sample=[]
    n=0
    for row in read_jsonl(v1/"processed/train/sft_direct.jsonl"):
        n+=1
        item={"source":"makora","mode":"direct","candidate_id":row["candidate_id"],
              "parent_id":row["parent_id"],"source_sha256":row["source_sha256"],
              "evidence_level":row["evidence_level"],
              "reference_python_text":row["reference_python_text"],
              "candidate_source_text":row["messages"][-1]["content"],
              "review_status":"unreviewed","reviewer_subscores":None,
              "rubric_weights":RUBRIC}
        if len(makora_sample)<args.makora_sample:
            makora_sample.append(item)
        else:
            index=rng.randrange(n)
            if index<args.makora_sample: makora_sample[index]=item
    write_jsonl=out/"qa/makora_review_packets.jsonl"
    with write_jsonl.open("x",encoding="utf-8") as f:
        for row in makora_sample: emit(f,row)
    produced["qa/makora_review_packets.jsonl"]={
        "sha256":sha_file(write_jsonl),"rows":len(makora_sample)}

    manifest={
        "version":SCHEMA,
        "status":"release_candidate_pending_manual_semantic_qa_and_license_review",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "source_manifest_sha256":{
            "v1":sha_file(v1/"processed/manifest.json"),
            "v2_coldstart":sha_file(v2/"manifest.json"),
            "quality_gate":sha_file(qa/"quality_report.json")},
        "rows":{"sft_direct":counts["sft/coldstart_direct.jsonl"]+counts["sft/makora_direct.jsonl"],
                "sft_repair":counts["sft/coldstart_repair.jsonl"],
                "sft_total":sum(counts[k] for k in
                      ("sft/coldstart_direct.jsonl","sft/coldstart_repair.jsonl","sft/makora_direct.jsonl")),
                "rl_tasks":counts["rl/tasks.jsonl"],
                "evaluation_exclusions":counts["rl/evaluation_exclusions.jsonl"],
                "review_queue_coldstart":counts["qa/review_queue.jsonl"],
                "review_queue_makora":len(makora_sample)},
        "distinct_sft_parent_groups":{
            "coldstart":len(by_source["coldstart"]),
            "makora":len(by_source["makora"]),
            "combined":len(by_source["coldstart"]|by_source["makora"])},
        "zero_cross_source_parent_id_overlap":True,
        "semantic_or_upstream_pretraining_overlap_excluded":False,
        "canonical_metadata_schema":SCHEMA,
        "rubric_weights":RUBRIC,
        "source_exports":produced,
        "training_approved":False,
        "requires":{"stratified_semantic_qa":True,
                    "reviewer_scoring_actual_not_fabricated":True,
                    "copyright_license_review":True,
                    "PyNova_trainer_schema_acceptance":True,
                    "separate_direct_and_repair_training_inputs":True},
        "notes":[
            "DrKernel-8B training may include coldstart and RL task data; these are not new unseen tasks",
            "Coldstart positive means explicit upstream compile and numerical pass, not local GPU revalidation",
            "Makora positive means measured upstream latency; not independent numerical correctness proof",
            "Evaluation exclusion keys are exact parent IDs; semantic overlaps across differently written Model classes remain possible",
            "No arbitrary benchmark speed comparison, generated-code execution, or model weight update",
            "Review queue is unscored; do not infer review ratings from execution labels",
        ]
    }
    write_json(out/"manifest.json",manifest)
    (out/"HANDOFF.md").write_text(
        "# PY//NOVA v2 release candidate\n\n"
        "NOT YET APPROVED FOR TRAINING: stratified semantic QA, provenance/license review, "
        "and PyNova trainer schema acceptance are pending.\n\n"
        "SFT: sft/coldstart_direct.jsonl, sft/coldstart_repair.jsonl, "
        "sft/makora_direct.jsonl. Keep repair-context messages intact.\n\n"
        "RL: rl/tasks.jsonl (reference + input helpers, no generated solution), "
        "rl/evaluation_exclusions.jsonl (not a final evaluation set).\n\n"
        "QA: qa/review_queue.jsonl and qa/makora_review_packets.jsonl. "
        "Review scores are intentionally absent. Rubric: extraction 10%, interface "
        "20%, semantic fidelity 45%, backend feasibility 20%, optimization idea 5%.\n\n"
        "Source-specific labels and exact hashes are in manifest.json. "
        "Fresh rollout/review/execution/repair events continue via v1 events append-only schema.\n",
        encoding="utf-8")
    print("=== V2 RELEASE CANDIDATE CREATED ===")
    print("SFT direct:",manifest["rows"]["sft_direct"])
    print("SFT repair:",manifest["rows"]["sft_repair"])
    print("SFT total:",manifest["rows"]["sft_total"])
    print("SFT parent groups:",manifest["distinct_sft_parent_groups"]["combined"])
    print("RL tasks:",manifest["rows"]["rl_tasks"])
    print("QA review records:",manifest["rows"]["review_queue_coldstart"]+len(makora_sample))
    print("Status:",manifest["status"])
    print("Manifest:",out/"manifest.json")
    print("No candidate code executed, no prior dataset changed.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1",type=Path,default=Path.home()/"pynova-corpus-v1")
    p.add_argument("--v2",type=Path,default=Path.home()/"pynova-corpus-v2/coldstart-recovery-001")
    p.add_argument("--qa",type=Path,required=False)
    p.add_argument("--output",type=Path,default=Path.home()/"pynova-corpus-v2/release-candidate-001")
    p.add_argument("--makora-sample",type=int,default=40)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test: self_test()
    else:
        if args.qa is None: p.error("--qa must point to a completed quality-gate directory")
        if not 1<=args.makora_sample<=100: p.error("--makora-sample must be 1..100")
        main(args)

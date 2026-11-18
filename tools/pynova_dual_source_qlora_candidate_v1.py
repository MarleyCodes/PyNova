#!/usr/bin/env python3
"""PY//NOVA source-aware TWO-COHORT QLoRA SFT candidate export, NO training.

Makora-only A and mixed v2 B are immutable inputs. Exclude B Makora
whose canonical reference is in A TRAIN (avoids double-weighting) or A
DEV/FINAL (prevents exact heldout leakage). Preserve original B
multi-turn repair messages. Write a new not-approved candidate export.
This is NOT final deduplication, licensing, QA, or QLoRA execution.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

B_PATHS = ("sft/makora_direct.jsonl", "sft/coldstart_direct.jsonl",
           "sft/coldstart_repair.jsonl")
A_PATHS = ("sft_train.jsonl",
           "makora_train_dev_reference_tasks.jsonl",
           "makora_train_final_reference_tasks.jsonl")

def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20), b""):
            h.update(b)
    return h.hexdigest()

def verify_file(path: Path, expected: str, n: int | None = None):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing or symlink input: "+str(path))
    actual = sha_file(path)
    if actual != expected:
        raise ValueError(f"Input SHA changed: {path} actual={actual} expected={expected}")
    if n is not None:
        count = sum(1 for _ in jsonl(path))
        if count != n:
            raise ValueError(f"Input row count changed: {path} actual={count} expected={n}")

def jsonl(path: Path):
    with path.open("r",encoding="utf-8") as f:
        for line_no,line in enumerate(f,1):
            if line.strip():
                row=json.loads(line)
                if not isinstance(row,dict):
                    raise ValueError(f"Non-object JSON at {path}:{line_no}")
                yield row

def canonical_reference(source: str):
    tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
           and n.name in {"Model","get_inputs","get_init_inputs"}]
    if len(nodes)!=3 or set(n.name for n in nodes) != {
        "Model","get_inputs","get_init_inputs"
    }:
        raise ValueError("Missing or nonunique Model/get_inputs/get_init_inputs")
    canon="|".join(ast.dump(n,annotate_fields=True,include_attributes=False)
                   for n in nodes)
    return digest(canon.encode("utf-8"))

def code_ast_id(source: str):
    return digest(ast.dump(ast.parse(source),include_attributes=False).encode("utf-8"))

def write(f, value):
    f.write(json.dumps(value,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")

def parse_inputs(a: Path, b: Path):
    ma_path=a/"manifest.json"
    mb_path=b/"manifest.json"
    ma=json.loads(ma_path.read_text(encoding="utf-8"))
    mb=json.loads(mb_path.read_text(encoding="utf-8"))
    if ma.get("schema_version")!="pynova_makora_training_release_v1" \
            or ma.get("upstream_dataset")!="makora-ai/triton-gpu-latency":
        raise ValueError("Unexpected Makora release")
    if mb.get("version")!="pynova_modelnew_sft_release_candidate_v2" \
            or mb.get("training_approved") is not False:
        raise ValueError("Unexpected v2 candidate status")
    if ma.get("accepted_train_pairs",0)<1 or mb.get("rows",{}).get("sft_total",0)<1:
        raise ValueError("Empty corpus")
    for name in A_PATHS:
        info=ma["files"][name]
        verify_file(a/name,info["sha256"],info["rows"])
    for name in (*B_PATHS,"rl/tasks.jsonl"):
        info=mb["source_exports"][name]
        verify_file(b/name,info["sha256"],info["rows"])
    if sum(mb["source_exports"][name]["rows"] for name in B_PATHS) != mb["rows"]["sft_total"]:
        raise ValueError("v2 SFT total mismatch")
    return ma,mb,ma_path,mb_path


def get_required_b_parents(b: Path, manifest: dict):
    """Read only the original SFT row identities, never optimize unrelated RL tasks."""
    needed=set()
    for name in B_PATHS:
        n=0
        for row in jsonl(b/name):
            metadata=row.get("metadata")
            if not isinstance(metadata,dict):
                raise ValueError("Missing B SFT metadata in "+name)
            parent=metadata.get("parent_id")
            if not isinstance(parent,str) or not parent:
                raise ValueError("B SFT row missing parent in "+name)
            needed.add(parent)
            n+=1
        if n != manifest["source_exports"][name]["rows"]:
            raise ValueError("B SFT row-count mismatch in "+name)
    expected=manifest["distinct_sft_parent_groups"]["combined"]
    if len(needed)!=expected:
        raise ValueError(f"B SFT parents {len(needed)} != manifest {expected}")
    return needed


def reference_map_for_required_parents(task_rows, required):
    """Reject missing/duplicate required references; skip unrelated RL tasks inertly."""
    found={}
    for row in task_rows:
        parent=row.get("parent_id")
        if parent not in required:
            continue
        if parent in found:
            raise ValueError("Duplicate required B reference parent: "+parent)
        source=row.get("reference_python_text") or row.get("python_reference_text")
        if not isinstance(source,str):
            raise ValueError("Missing source for required B reference parent: "+parent)
        try:
            found[parent]=canonical_reference(source)
        except (SyntaxError,ValueError,RecursionError) as e:
            raise ValueError("Invalid required B reference parent: "+parent) from e
    missing=required-set(found)
    if missing:
        raise ValueError(
            f"Required B SFT parents not found in RL catalog ({len(missing)}): "+
            ", ".join(sorted(missing)[:10])
        )
    return found


def selftest():
    code="import torch\nclass Model: pass\ndef get_inputs(): return []\ndef get_init_inputs(): return []"
    a=canonical_reference(code)
    b=canonical_reference(code.replace("class Model: pass","class Model:\n    pass"))
    assert a==b
    assert len(code_ast_id("a = 1"))==64
    assert code_ast_id("x=2") == code_ast_id("x = 2")
    try:canonical_reference("class Model: pass")
    except ValueError:pass
    else:raise AssertionError("Missing helper not caught")
    toy=[
        {"parent_id":"unrelated","reference_python_text":"class Model: pass"},
        {"parent_id":"needed","reference_python_text":code},
    ]
    assert reference_map_for_required_parents(toy,{"needed"}) == {"needed":a}
    try: reference_map_for_required_parents(toy,{"missing"})
    except ValueError: pass
    else: raise AssertionError("Absent required parent not caught")
    try: reference_map_for_required_parents(toy+toy[-1:],{"needed"})
    except ValueError: pass
    else: raise AssertionError("Duplicate required parent not caught")
    print("Combined QLoRA candidate export self-test: 7 checks passed")

def main(args):
    a=args.makora.expanduser().resolve()
    b=args.v2.expanduser().resolve()
    out=args.output.expanduser().resolve()
    if out.exists():
        raise FileExistsError("Refuse to overwrite: "+str(out))
    if not out.parent.is_dir():
        raise FileNotFoundError("Create output parent first: "+str(out.parent))
    ma,mb,ma_path,mb_path=parse_inputs(a,b)
    a_train=list(jsonl(a/"sft_train.jsonl"))
    dev=set()
    final=set()
    for split,target in (("dev",dev),("final",final)):
        name=f"makora_train_{split}_reference_tasks.jsonl"
        for row in jsonl(a/name):
            target.add(row["parent_task_id"].split(":",1)[-1])
    if dev & final:
        raise ValueError("A dev/final reference overlap")
    # No A train ancestry may be included in reserved partitions.
    a_train_parents=set()
    for row in a_train:
        ref=row["reference_python_text"]
        if digest(ref.encode())!=row["reference_sha256"]:
            raise ValueError("A reference source mismatch")
        key=canonical_reference(ref)
        if row["parent_task_id"]!="makora:"+key:
            raise ValueError("A canonical parent mismatch")
        if key in dev or key in final:
            raise ValueError("A train and heldout overlap")
        if digest(row["target_source"].encode())!=row["target_sha256"]:
            raise ValueError("A target source mismatch")
        if row.get("split")!="train" or row.get("local_gpu_verified") is not False \
                or row.get("evidence_status")!="upstream_latency_unverified":
            raise ValueError("Unexpected A evidence or partition")
        a_train_parents.add(key)
    # Index ONLY parents actually represented in B SFT. The RL task pool has
    # 74,696 entries, many not present in these 9,115 SFT examples; some of
    # those unrelated tasks have no source helpers and must not block export.
    required_b_parents=get_required_b_parents(b,mb)
    b_tasks=reference_map_for_required_parents(
        jsonl(b/"rl/tasks.jsonl"), required_b_parents
    )
    print("Required B SFT reference parents checked:", len(b_tasks), flush=True)
    source_counts=Counter()
    dispositions=Counter()
    blocked_by_source=Counter()
    used_direct=set()
    cross_candidate_asts=set()
    output_rows=Counter()
    a_same_parent=Counter()
    duplicate_targets=0

    out.mkdir(parents=True)
    files={
        "makora_only":"sft/makora_only.jsonl",
        "combined_direct":"sft/combined_direct.jsonl",
        "combined_repair":"sft/combined_repair.jsonl",
        "exclusions":"qa/exclusions.jsonl",
    }
    (out/"sft").mkdir()
    (out/"qa").mkdir()
    handles={k:(out/p).open("x",encoding="utf-8") for k,p in files.items()}
    try:
        def emit(name,row):
            write(handles[name],row)
            output_rows[name]+=1
        def excluded(source,parent,source_sha,why):
            blocked_by_source[source]+=1
            dispositions[why]+=1
            emit("exclusions",{
                "source":source, "parent_id":parent,
                "target_sha256":source_sha,"reason":why})
        # A is prioritized for already-represented Makora parents. Do not
        # count extra B Makora solutions on A parents again.
        for i,r in enumerate(a_train):
            parent_key=r["parent_task_id"].split(":",1)[-1]
            src=r["target_source"]
            ast_id=code_ast_id(src)
            dedup_key=(parent_key,ast_id)
            if dedup_key in used_direct:
                excluded("makora_A",r["parent_task_id"],r["target_sha256"],
                         "duplicate_canonical_candidate_within_A")
                continue
            used_direct.add(dedup_key)
            prompt=r.get("prompt")
            if not isinstance(prompt,str) or len(prompt)<20:
                raise ValueError("A row lacks full original SFT prompt")
            example={
                "messages":[{"role":"user","content":prompt},
                            {"role":"assistant","content":src}],
                "metadata":{
                    "source_collection":"makora_only_v1",
                    "source_dataset":"makora-ai/triton-gpu-latency",
                    "source_revision":ma["source_revision"],
                    "original_parent_id":r["parent_task_id"],
                    "canonical_reference_ast_sha256":parent_key,
                    "target_sha256":r["target_sha256"],
                    "candidate_ast_sha256":ast_id,
                    "sft_mode":"direct",
                    "evidence_level":"upstream_latency_unverified",
                    "local_gpu_correctness_verified":False,
                    "training_approved":False,
                    "original_row_number":i+1,
                    "original_release_manifest_sha256":sha_file(ma_path),
                }
            }
            emit("makora_only",example)
            emit("combined_direct",example)
            a_same_parent[parent_key]+=1
        # B contains both direct completions and historical feedback-conditioned
        # multi-turn repairs. Keep all messages exactly as originally exported.
        for name in B_PATHS:
            short=name.split("/")[-1].replace(".jsonl","")
            for i,r in enumerate(jsonl(b/name),1):
                meta=r["metadata"]
                origin=meta["parent_id"]
                if origin not in b_tasks:
                    raise ValueError("B original parent missing from RL tasks: "+origin)
                parent_key=b_tasks[origin]
                source=r["messages"][-1]["content"]
                if digest(source.encode())!=meta["source_sha256"]:
                    raise ValueError("B source hash mismatch")
                ast_key=code_ast_id(source)
                is_makora=short=="makora_direct"
                is_repair=short=="coldstart_repair"
                source_counts[short]+=1
                if parent_key in dev:
                    excluded(short,origin,meta["source_sha256"],"overlap_A_dev_parent")
                    continue
                if parent_key in final:
                    excluded(short,origin,meta["source_sha256"],"overlap_A_final_parent")
                    continue
                if is_makora and parent_key in a_train_parents:
                    # Deliberately protect against source-dependent oversampling:
                    # no duplicate parent across two Makora imports.
                    excluded(short,origin,meta["source_sha256"],"overlap_A_train_parent")
                    continue
                if not is_repair:
                    direct_key=(parent_key,ast_key)
                    if direct_key in used_direct:
                        excluded(short,origin,meta["source_sha256"],"duplicate_direct_candidate_AST")
                        continue
                    used_direct.add(direct_key)
                else:
                    if len(r["messages"])<=2:
                        raise ValueError("B repair context missing")
                record={
                    "messages":r["messages"],
                    "metadata":{
                        **meta,
                        "source_collection":"mixed_v2",
                        "original_parent_id":origin,
                        "canonical_reference_ast_sha256":parent_key,
                        "candidate_ast_sha256":ast_key,
                        "target_sha256":meta["source_sha256"],
                        "training_approved":False,
                        "original_row_number":i,
                        "original_release_manifest_sha256":sha_file(mb_path),
                    },
                }
                if is_makora:
                    emit("makora_only",record)
                emit("combined_repair" if is_repair else "combined_direct",record)
                dispositions["accepted_"+short]+=1
    finally:
        for f in handles.values():f.close()
    input_manifest={
        "Makora_A_manifest_sha256":sha_file(ma_path),
        "Mixed_v2_B_manifest_sha256":sha_file(mb_path),
        "Makora_A_sft_train_sha256":ma["files"]["sft_train.jsonl"]["sha256"],
        "Mixed_v2_B_exports":{k:mb["source_exports"][k]["sha256"] for k in B_PATHS},
        "Mixed_v2_B_tasks_sha256":mb["source_exports"]["rl/tasks.jsonl"]["sha256"],
    }
    outputs={k:{"path":p,"rows":output_rows[k],"sha256":sha_file(out/p)}
             for k,p in files.items()}
    manifest={
        "schema_version":"pynova_dual_source_qlora_candidate_v1",
        "status":"candidate_export_not_training_approved",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "training_approved":False,
        "candidate_code_executed":False,
        "model_training_started":False,
        "original_release_files_modified":False,
        "read_only_sources":input_manifest,
        "source_count_A":len(a_train),
        "source_count_B":sum(source_counts.values()),
        "source_B_modes":dict(sorted(source_counts.items())),
        "A_train_unique_reference_groups":len(a_train_parents),
        "A_reserved_dev_reference_groups":len(dev),
        "A_reserved_final_reference_groups":len(final),
        "dispositions":dict(sorted(dispositions.items())),
        "blocked_by_source":dict(sorted(blocked_by_source.items())),
        "output_files":outputs,
        "makora_control_candidate_rows":output_rows["makora_only"],
        "combined_candidate_rows":
            output_rows["combined_direct"]+output_rows["combined_repair"],
        "controls":{
            "same_Makora_examples_in_control_and_combined":True,
            "B_repair_full_multiturn_context_preserved":True,
            "no_exact_A_dev_final_reference_in_any_training_export":True,
            "A_vs_B_makora_overlapping_train_parent_kept_from_A_only":True,
            "parent_balanced_sampling_not_yet_implemented":True,
        },
        "outstanding_gates":[
            "Makora frozen independent GPU audit not complete",
            "Mixed v2 semantic QA and license review pending",
            "Missing A overlap audits: "+str(ma.get("overlap_audits_missing",[])),
            "A DEV/FINAL near-duplicate reference check not established without their full sources",
            "Original upstream Makora TEST overlap not independently checked against B",
            "Code correctness not locally verified for all pairs",
            "Token sequence lengths and RTX 5080 memory not measured for combined release",
            "No approved common train/dev/final evaluation bundle",
        ],
        "note":"The two A and B source releases remain unchanged. This candidate export is NOT approval to train."
    }
    with (out/"manifest.json").open("x",encoding="utf-8") as f:
        json.dump(manifest,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print("=== PY//NOVA DUAL SOURCE QLORA CANDIDATE EXPORT ===")
    print("A Makora rows:",len(a_train))
    print("B source rows:",sum(source_counts.values()))
    print("Exclusions by reason:",dict(dispositions))
    print("Makora control rows:",manifest["makora_control_candidate_rows"])
    print("Combined candidate rows:",manifest["combined_candidate_rows"])
    print("Total exclusions:",output_rows["exclusions"])
    print("Output:",out)
    print("TRAINING APPROVED: False. NO CODE EXECUTED.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--makora",type=Path,default=Path.home()/"pynova-corpus-v1/releases/makora-only-v1")
    p.add_argument("--v2",type=Path,default=Path.home()/"pynova-corpus-v2/release-candidate-001")
    p.add_argument("--output",type=Path,default=Path.home()/"pynova-corpus-v2/combined-qlora-candidate-001")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:selftest()
    else:main(args)

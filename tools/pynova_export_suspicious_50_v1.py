#!/usr/bin/env python3
"""Export a reproducible ZIP of 50 suspect SFT targets for human review.

Read-only input, no imports/exec of generated source. Stratified by source:
17 Makora, 17 coldstart direct, 16 coldstart repair, prioritizing ALL
eight no-direct-grid-launch examples. The remaining slots come from the
3012 possible-dynamic-arange warnings. Keep original task source and
complete chat/repair feedback for per-example semantic review.

Usage:
 python pynova_export_suspicious_50_v1.py --output ~/pynova-training-runs/reports/pynova-suspicious-50.zip
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import random
import zipfile

GROUP_QUOTAS={"makora":17,"coldstart_direct":17,"coldstart_repair":16}
SOURCE_NAMES=("sft/combined_direct.jsonl","sft/combined_repair.jsonl")
FLAG_COUNTS={"possible_dynamic_tl_arange_bound":3012,"no_direct_grid_launch_detected":8}
SEED=20261119

def sha(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def rows(path):
    with path.open("r",encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            if line.strip():
                item=json.loads(line)
                if not isinstance(item,dict):
                    raise ValueError(f"Nonobject record in {path}:{i}")
                yield i,item

def canonical_reference(text):
    tree=ast.parse(text)
    core=[node for node in tree.body
          if isinstance(node,(ast.ClassDef,ast.FunctionDef)) and
          node.name in ("Model","get_inputs","get_init_inputs")]
    if len(core)!=3 or {node.name for node in core}!={"Model","get_inputs","get_init_inputs"}:
        raise ValueError("Original task has missing or ambiguous Model helpers")
    return sha("|".join(ast.dump(n,annotate_fields=True,include_attributes=False)
                        for n in core).encode())

def lint_risks(text):
    # IDENTICAL CONDITIONS to tools/pynova_full_sft_diagnostic_audit_v1.py
    tree=ast.parse(text)
    jit_funcs=set()
    for fn in ast.walk(tree):
        if not isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
        if any(isinstance(d,ast.Attribute) and d.attr=="jit" for d in fn.decorator_list):
            jit_funcs.add(fn.name)
    if not jit_funcs:return ["missing_jit_after_primary_QA"]
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
    launch=any(isinstance(n.func,ast.Subscript) and
               isinstance(n.func.value,ast.Name) and
               n.func.value.id in jit_funcs for n in calls)
    risks=[]
    if not launch:risks.append("no_direct_grid_launch_detected")
    named={n.id for n in ast.walk(tree) if isinstance(n,ast.Name)}
    if "tl" not in named and "triton" not in named:
        risks.append("no_direct_tl_or_triton_name")
    if not any(isinstance(n.func,ast.Attribute) and n.func.attr in ("load","store")
               for n in calls):
        risks.append("no_load_or_store_call")
    for c in calls:
        if isinstance(c.func,ast.Attribute) and c.func.attr=="arange" and len(c.args)>=2:
            upper=c.args[1]
            if isinstance(upper,ast.Name) and upper.id not in {"BLOCK","BLOCK_SIZE","BLOCK_N",
                                                               "BLOCK_M","BLOCK_K"}:
                risks.append("possible_dynamic_tl_arange_bound")
                break
    return risks

def risk_locations(text):
    tree=ast.parse(text)
    hits=[]
    for c in ast.walk(tree):
        if not isinstance(c,ast.Call) or not isinstance(c.func,ast.Attribute) or \
                c.func.attr!="arange" or len(c.args)<2:
            continue
        upper=c.args[1]
        if not isinstance(upper,ast.Name) or upper.id in {
            "BLOCK","BLOCK_SIZE","BLOCK_N","BLOCK_M","BLOCK_K"
        }:continue
        func=next((
            fn for fn in ast.walk(tree)
            if isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef))
            and getattr(fn,"lineno",-1)<=c.lineno<=getattr(fn,"end_lineno",-1)
        ),None)
        params={}
        if func:
            for arg in list(func.args.posonlyargs)+list(func.args.args)+list(func.args.kwonlyargs):
                if arg.annotation is not None:
                    params[arg.arg]=ast.unparse(arg.annotation)
        hits.append({"line":c.lineno,"upper_bound":upper.id,
                     "enclosing_function":func.name if func else None,
                     "function_arg_annotations":params,
                     "upper_bound_is_constexpr_argument":params.get(upper.id) in
                     ("tl.constexpr","triton.language.constexpr","constexpr")})
    return hits[:32]

def read_source_inventory(root,qa,makora,v2):
    manifest=json.loads((root/"manifest.json").read_text())
    audit=json.loads((qa/"qa_manifest.json").read_text())
    original_a=json.loads((makora/"manifest.json").read_text())
    original_b=json.loads((v2/"manifest.json").read_text())
    if manifest.get("schema_version")!="pynova_dual_source_qlora_candidate_v1" \
       or audit.get("source_manifest_sha256")!=sha_file(root/"manifest.json") \
       or audit.get("accepted_rows")!=10783:
        raise ValueError("Combined dataset / QA source mismatch")
    if original_a.get("schema_version")!="pynova_makora_training_release_v1" or \
       original_b.get("version")!="pynova_modelnew_sft_release_candidate_v2":
        raise ValueError("Original sources have unexpected release manifest")
    for filename in SOURCE_NAMES:
        spec=manifest["output_files"][Path(filename).stem]
        if spec["sha256"]!=sha_file(root/filename):
            raise ValueError("Combined input file changed: "+filename)
    for fn in ("accepted_examples.jsonl","quarantined_examples.jsonl"):
        if audit["files"][fn]["sha256"]!=sha_file(qa/fn):
            raise ValueError("QA audit source hash changed")
    accepted={}
    for _,row in rows(qa/"accepted_examples.jsonl"):
        uid=row["source_row_id"]
        if uid in accepted:raise ValueError("Duplicate source row")
        accepted[uid]=row
    if len(accepted)!=10783:raise ValueError("Expected accepted inventory missing")
    return manifest,audit,original_a,original_b,accepted

def select(candidates):
    by_group=defaultdict(list)
    selected={}
    mandatory=[]
    for x in candidates:
        by_group[x["group"]].append(x)
        if "no_direct_grid_launch_detected" in x["flags"]:
            mandatory.append(x)
            selected[x["uid"]]=x
    if len(mandatory)!=8:
        raise ValueError(f"Expected 8 no-grid examples; got {len(mandatory)}")
    for group,quota in GROUP_QUOTAS.items():
        group_candidates=[x for x in by_group[group] if x["uid"] not in selected
                          and "possible_dynamic_tl_arange_bound" in x["flags"]]
        # Reproducible hash ordering; prefer previously unseen parent references
        group_candidates.sort(key=lambda x:sha(f"{SEED}:{x['uid']}".encode()))
        missing=quota-sum(x["group"]==group for x in selected.values())
        if missing<0:raise ValueError("Mandatory checks exceed group quota")
        chosen=[]
        parents={x["parent"] for x in selected.values()}
        for x in group_candidates:
            if x["parent"] not in parents:
                chosen.append(x)
                parents.add(x["parent"])
                if len(chosen)==missing:break
        if len(chosen)<missing:
            for x in group_candidates:
                if x["uid"] not in {z["uid"] for z in chosen}:
                    chosen.append(x)
                    if len(chosen)==missing:break
        if len(chosen)!=missing:
            raise ValueError(f"Insufficient suspect examples in {group}")
        for x in chosen:selected[x["uid"]]=x
    out=sorted(selected.values(),key=lambda x:(
        list(GROUP_QUOTAS).index(x["group"]),
        "no_direct_grid_launch_detected" not in x["flags"],
        x["uid"]))
    if len(out)!=50 or len({x["uid"] for x in out})!=50:
        raise ValueError("Selection does not contain 50 distinct scripts")
    if Counter(x["group"] for x in out)!=GROUP_QUOTAS:
        raise ValueError("Selection quotas drifted")
    return out

def resolve_originals(selected,makora,v2,original_a,original_b):
    # Makora parent sources: verified source text attached to original examples.
    required_a={x["parent"] for x in selected if x["origin"].startswith("makora:")}
    sources={}
    if required_a:
        name="sft_train.jsonl"
        if sha_file(makora/name)!=original_a["files"][name]["sha256"]:
            raise ValueError("Makora original source changed")
        for _,r in rows(makora/name):
            p=r["parent_task_id"]
            if p.split(":",1)[-1] in required_a:
                src=r["reference_python_text"]
                if sha(src.encode())!=r["reference_sha256"]:
                    raise ValueError("Makora original source digest mismatch")
                sources[p]=src
    required_b={x["origin"] for x in selected if not x["origin"].startswith("makora:")}
    if required_b:
        path=v2/"rl/tasks.jsonl"
        if sha_file(path)!=original_b["source_exports"]["rl/tasks.jsonl"]["sha256"]:
            raise ValueError("DrKernel RL original source changed")
        for _,row in rows(path):
            parent=row.get("parent_id")
            if parent in required_b:
                if parent in sources:raise ValueError("Duplicate B task parent")
                source=row.get("reference_python_text") or row.get("python_reference_text")
                if not isinstance(source,str):raise ValueError("Missing DrKernel task source")
                sources[parent]=source
    if {x["origin"] for x in selected}-set(sources):
        raise ValueError("Selected task original references could not all be resolved")
    for x in selected:
        if canonical_reference(sources[x["origin"]])!=x["parent"]:
            raise ValueError("Original reference does not match canonical task ancestry")
    return sources

def run(args):
    root=args.data.expanduser().resolve()
    qa=args.qa.expanduser().resolve()
    makora=args.makora.expanduser().resolve()
    v2=args.v2.expanduser().resolve()
    dest=args.output.expanduser()
    if dest.exists() or not dest.parent.is_dir() or dest.suffix.lower()!=".zip":
        raise ValueError("Choose a new .zip output path with existing parent")
    manifest,audit,original_a,original_b,accepted=read_source_inventory(
        root,qa,makora,v2)
    flagged=[]
    risk_counts=Counter()
    group_flags=Counter()
    found=0
    for filename in SOURCE_NAMES:
        seen=0
        for idx,row in rows(root/filename):
            seen+=1
            uid=f"{filename}:{idx}"
            if uid not in accepted:continue
            info=accepted[uid]
            meta=row["metadata"]
            code=row["messages"][-1]["content"]
            if sha(code.encode())!=info["target_sha256"]:
                raise ValueError("Target source mismatches audited accepted row")
            flags=lint_risks(code)
            risk_counts.update(flags)
            for flag in flags:
                group_flags[(info["source_group"],flag)]+=1
            if flags:
                flagged.append({
                    "uid":uid,"group":info["source_group"],
                    "parent":info["parent_ast_sha256"],
                    "origin":meta["original_parent_id"],
                    "target_sha256":info["target_sha256"],
                    "flags":flags,
                    "code":code,"messages":row["messages"],
                    "source_mode":meta.get("sft_mode"),
                    "triton_arange_observations":risk_locations(code),
                    "source_file":filename,"source_row":idx,
                })
            found+=1
        if seen!=manifest["output_files"][Path(filename).stem]["rows"]:
            raise ValueError("Source dataset row count changed")
    if found!=audit["accepted_rows"] or any(risk_counts[k]!=n for k,n in FLAG_COUNTS.items()):
        raise ValueError(
            f"QA mismatch. accepted={found}, warning_census={dict(risk_counts)}; "
            "refuse selection until verified."
        )
    selected=select(flagged)
    original_sources=resolve_originals(selected,makora,v2,original_a,original_b)
    archive_manifest={
        "schema_version":"pynova_suspicious50_human_review_v1",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "selection_seed":SEED,"selection_method":
            "all 8 no_direct_grid_launch; remaining slots stratified by source with unique parent preference",
        "source_group_quota":GROUP_QUOTAS,
        "accepted_training_examples":audit["accepted_rows"],
        "total_warning_occurrences":dict(risk_counts),
        "source_qa_manifest_sha256":sha_file(qa/"qa_manifest.json"),
        "source_combined_manifest_sha256":sha_file(root/"manifest.json"),
        "source_makora_manifest_sha256":sha_file(makora/"manifest.json"),
        "source_v2_manifest_sha256":sha_file(v2/"manifest.json"),
        "generated_source_executed":False,
        "warning_flags_not_correctness_proof":True,
        "samples":[],
    }
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED,
                         compresslevel=7) as z:
        for i,rec in enumerate(selected,1):
            slug=f"{i:03d}_{rec['group']}"
            code=rec["code"]
            ref=original_sources[rec["origin"]]
            code_path=f"samples/{slug}_candidate.py"
            ref_path=f"samples/{slug}_reference.py"
            chat_path=f"samples/{slug}_conversation.json"
            z.writestr(code_path,code.encode())
            z.writestr(ref_path,ref.encode())
            z.writestr(chat_path,json.dumps(rec["messages"],indent=2,
                                            ensure_ascii=False).encode())
            item={
                "sample_id":i,
                "group":rec["group"],"source_mode":rec["source_mode"],
                "source_row_id":rec["uid"],
                "parent_ast_sha256":rec["parent"],
                "original_parent_id":rec["origin"],
                "warning_flags":rec["flags"],
                "candidate_path":code_path,
                "reference_path":ref_path,
                "conversation_path":chat_path,
                "candidate_sha256":sha(code.encode()),
                "original_reference_sha256":sha(ref.encode()),
                "conversation_sha256":sha(json.dumps(rec["messages"],indent=2,
                                               ensure_ascii=False).encode()),
                "suspect_arange_calls":rec["triton_arange_observations"],
            }
            archive_manifest["samples"].append(item)
        z.writestr("README.txt",(
            "PY//NOVA 50 SCRIPT STATIC REVIEW PACK\n"
            "Each sample includes candidate.py, original PyTorch reference.py, "
            "and complete conversation.json with the historical repair feedback.\n"
            "Flags are heuristic. Candidate scripts are untrusted; DO NOT RUN THEM.\n"
            "Review syntax, Triton constexpr requirements, grid launches, code "
            "semantics relative to reference, and possible runtime errors.\n"
            "No scripts were deleted or automatically rejected.\n"
        ))
        z.writestr("manifest.json",json.dumps(
            archive_manifest,indent=2,sort_keys=True,ensure_ascii=False).encode())
    with zipfile.ZipFile(dest,"r") as z:
        if z.testzip() is not None:
            raise ValueError("ZIP CRC validation failed")
        if len(z.namelist())!=152: # 50*3 + manifest + README
            raise ValueError("Wrong ZIP member count")
    print("=== PY//NOVA 50-SCRIPT HUMAN REVIEW ZIP ===")
    print("Output:",dest)
    print("ZIP SHA256:",sha_file(dest))
    print("Examples:",len(selected))
    print("Source breakdown:",dict(Counter(x["group"] for x in selected)))
    print("Flag breakdown:",dict(Counter(k for x in selected for k in x["flags"])))
    print("Untrusted candidate code executed: NO")
    print("Upload this ZIP to the ChatGPT conversation for sample-by-sample review.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,
                        default=Path.home()/"pynova-corpus-v2/combined-qlora-candidate-001")
    parser.add_argument("--qa",type=Path,
                        default=Path.home()/"pynova-corpus-v2/full-qlora-quality-pack-001")
    parser.add_argument("--makora",type=Path,
                        default=Path.home()/"pynova-corpus-v1/releases/makora-only-v1")
    parser.add_argument("--v2",type=Path,
                        default=Path.home()/"pynova-corpus-v2/release-candidate-001")
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())

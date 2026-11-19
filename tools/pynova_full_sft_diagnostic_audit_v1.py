#!/usr/bin/env python3
"""Read-only SFT quality diagnostic after primary static QC.

No source execution and no automatic deletions. Prints target reuse across
unrelated parent tasks, repeated-parent dominance, missing JIT launch patterns,
questionable Triton/JIT idioms, and multi-turn repair consistency.

The output is a risk census, NOT correctness evidence or a license audit.
"""
from __future__ import annotations
import argparse, ast, hashlib, json
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone

def each(path):
    with path.open(encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            if line.strip():
                row=json.loads(line)
                if not isinstance(row,dict):raise ValueError("Nonobject JSONL")
                yield i,row

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def code_risks(source):
    tree=ast.parse(source)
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

def run(args):
    src=args.source.expanduser().resolve()
    qa=args.qa.expanduser().resolve()
    sm=json.loads((src/"manifest.json").read_text())
    qm=json.loads((qa/"qa_manifest.json").read_text())
    if qm.get("source_manifest_sha256")!=sha(src/"manifest.json"):
        raise ValueError("QA pack doesn't match source manifest")
    if sm.get("schema_version")!="pynova_dual_source_qlora_candidate_v1":
        raise ValueError("Wrong source")
    accepted={}
    for _,row in each(qa/"accepted_examples.jsonl"):
        accepted[row["source_row_id"]]=row
    if len(accepted)!=qm["accepted_rows"]:
        raise ValueError("Accepted rows count drift")
    stats=Counter()
    risks=Counter()
    by_group=defaultdict(Counter)
    parents=Counter()
    group_parents=defaultdict(Counter)
    target_groups=defaultdict(set)
    target_count=Counter()
    repeat_examples=[]
    modes=Counter()
    feedback_lengths=Counter()
    for name in ("sft/combined_direct.jsonl","sft/combined_repair.jsonl"):
        for idx,row in each(src/name):
            uid=f"{name}:{idx}"
            if uid not in accepted:continue
            meta=row["metadata"]
            group=accepted[uid]["source_group"]
            parent=accepted[uid]["parent_ast_sha256"]
            assert parent==meta["canonical_reference_ast_sha256"]
            target=row["messages"][-1]["content"]
            digest=hashlib.sha256(target.encode()).hexdigest()
            if digest!=accepted[uid]["target_sha256"]:
                raise ValueError("QA target hash changed")
            stats["rows"]+=1
            by_group[group]["rows"]+=1
            parents[parent]+=1
            group_parents[group][parent]+=1
            target_groups[digest].add(parent)
            target_count[digest]+=1
            for risk in code_risks(target):
                risks[risk]+=1
                by_group[group][risk]+=1
            if group=="coldstart_repair":
                messages=row["messages"]
                modes["repair_messages_count_"+str(len(messages))]+=1
                if len(messages)<4:feedback_lengths["repair_less_than_4_messages"]+=1
                if not any(msg["role"]=="assistant" for msg in messages[:-1]):
                    feedback_lengths["repair_no_prior_assistant"]+=1
                if not any(msg["role"]=="user" for msg in messages[1:-1]):
                    feedback_lengths["repair_no_intermediate_feedback_user"]+=1
                earlier={msg["content"] for msg in messages[:-1] if msg["role"]=="assistant"}
                if target in earlier:
                    feedback_lengths["repair_final_exactly_repeats_prior_assistant"]+=1
    target_shared=sum(len(p)>1 for p in target_groups.values())
    rows_shared=sum(target_count[h] for h,p in target_groups.items() if len(p)>1)
    unique_by_group={g:len(ids) for g,ids in group_parents.items()}
    report={
        "schema_version":"pynova_full_sft_diagnostic_audit_v1",
        "read_only":True,"generated_source_executed":False,
        "local_correctness_verified":False,
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "accepted_rows_examined":stats["rows"],
        "source_group_counts":{g:dict(d) for g,d in by_group.items()},
        "risk_census":dict(risks),
        "risk_flags_are_not_auto_rejections":True,
        "distinct_parent_references":len(parents),
        "distinct_parents_by_source":unique_by_group,
        "parent_with_most_accepted_examples":parents.most_common(15),
        "distinct_target_texts":len(target_groups),
        "target_hashes_shared_across_distinct_parents":target_shared,
        "accepted_rows_with_cross_parent_reused_target":rows_shared,
        "repair_conversation_shape_counts":dict(feedback_lengths),
        "repair_turn_count_distribution":dict(modes),
        "quality_caveat":"No generated Python executed. Static heuristics are not proof of compilation, numerical correctness, or speed.",
    }
    if stats["rows"]!=qm["accepted_rows"]:
        raise ValueError("Not all accepted examples examined")
    if args.output:
        p=args.output.expanduser()
        if p.exists() or not p.parent.is_dir():
            raise ValueError("Diagnostic output must be a new file")
        with p.open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2,sort_keys=True)
            f.write("\n")
    print("=== PY//NOVA SECOND QC DIAGNOSTIC (READ-ONLY) ===",flush=True)
    for k in ("accepted_rows_examined","source_group_counts",
              "risk_census","distinct_parent_references",
              "distinct_parents_by_source",
              "target_hashes_shared_across_distinct_parents",
              "accepted_rows_with_cross_parent_reused_target",
              "repair_conversation_shape_counts"):
        print(k+":",json.dumps(report[k],indent=2),flush=True)
    if args.output:print("Saved:",args.output)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,
                   default=Path.home()/"pynova-corpus-v2/combined-qlora-candidate-001")
    p.add_argument("--qa",type=Path,
                   default=Path.home()/"pynova-corpus-v2/full-qlora-quality-pack-001")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    run(a)

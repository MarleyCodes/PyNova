"""Train released DrKernel-8B on an audited Makora-only SFT release.

Upstream non-null latency is NOT a locally GPU-verified correctness label.
A source-bound, frozen Dataset-audit batch is required before any model run.
This module does not execute or import optimized programs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime,timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import time

from training.drkernel_poc_contract import tokenize_target, check_target
from training.drkernel_poc_train import (
    snapshot_path, tokenizer_for, load_trainable,
)
from training.drkernel_policy_rl import MIN_PARENTS, gpu_preflight
from training.makora_release import digest, file_hash
from training.v47_generation_ab import MODEL, REVISION

VERSION="pynova_makora_sft_qlora_v1"
AUDIT="pynova_makora_dataset_audited_batch_v1"


def verified_release(root: Path):
    if root.is_symlink():
        raise ValueError("Release must be a real directory")
    info=json.loads((root/"manifest.json").read_bytes())
    if (info.get("schema_version")!="pynova_makora_training_release_v1"
            or info.get("upstream_dataset")!="makora-ai/triton-gpu-latency"):
        raise ValueError("Not a pinned Makora-only Dataset release")
    dataset=root/"sft_train.jsonl"
    if file_hash(dataset)!=info["files"]["sft_train.jsonl"]["sha256"]:
        raise ValueError("SFT training file changed after freezing")
    rows=[]
    with dataset.open(encoding="utf8") as f:
        for line in f:
            if line.strip():
                item=json.loads(line)
                if (item.get("split")!="train"
                        or item.get("evidence_status")!="upstream_latency_unverified"
                        or item.get("local_gpu_verified") is not False
                        or digest(item["target_source"].encode())!=item["target_sha256"]
                        or digest(item["reference_python_text"].encode())!=
                        item["reference_sha256"]):
                    raise ValueError("Invalid source identity/upstream outcome")
                check_target(item["target_source"])
                rows.append(item)
    if len(rows)!=info["accepted_train_pairs"]:
        raise ValueError("Manifest candidate count changed")
    grouped=Counter(x["parent_task_id"] for x in rows)
    if grouped and max(grouped.values())>10:
        raise ValueError("Exceeded ten solution cap per reference parent")
    return info,rows,grouped


def read_audit(root: Path, report_file: Path, required: bool):
    report=json.loads(report_file.read_bytes()) if report_file else None
    if report is None:
        if required:
            raise ValueError("Dataset local execution audit not yet delivered")
        return None,set()
    manifest_digest=file_hash(root/"manifest.json")
    queue_digest=file_hash(root/"audit_selection.jsonl")
    if (report.get("schema_version")!=AUDIT
            or report.get("release_manifest_sha256")!=manifest_digest
            or report.get("audit_selection_sha256")!=queue_digest
            or report.get("batch_status")!="complete"):
        raise ValueError("Quality-audit identity/completion mismatch")
    selected=[]
    with (root/"audit_selection.jsonl").open() as f:
        for line in f:
            if line.strip():
                selected.append(json.loads(line)["target_sha256"])
    results=report.get("results")
    if not isinstance(results,list) or set(x.get("target_sha256") for x in results)!=set(selected):
        raise ValueError("Quality audit does not cover exact pre-frozen selection")
    if len(results)!=len(selected):
        raise ValueError("Duplicate/missing audit result")
    rejected=set()
    allowed={"correctness_passed","numerical_mismatch","compile_failure",
             "runtime_failure","static_safety_rejection","infrastructure_failure"}
    for row in results:
        if row.get("status") not in allowed:
            raise ValueError("Unknown audit status")
        if row["status"]=="correctness_passed":
            if row.get("actual_triton_execution_verified") is not True:
                raise ValueError("Cannot count reference-only run as Triton success")
        if row["status"] in {"numerical_mismatch","compile_failure",
                              "runtime_failure","static_safety_rejection"}:
            rejected.add(row["target_sha256"])
    # Source-bound Dataset feedback is accepted as a separately attributed
    # quality-audit attestation; Training does NOT replay worker logs here.
    return report,rejected


def audit(args):
    info,rows,grouped=verified_release(args.release)
    report,rejected=read_audit(args.release,args.audit_report,False)
    out={"status":"makora_only_sft_preflight",
         "accepted_upstream_candidates":len(rows),
         "unique_train_parent_groups":len(grouped),
         "locally_disproven_source_sha_count":len(rejected),
         "trained_corpus_eligible_after_local_disproof":
         sum(x["target_sha256"] not in rejected for x in rows),
         "quality_audit_present":report is not None,
         "dataset_audit_is_training_replayed":False,
         "upstream_latency_is_independent_verification":False,
         "training_gate":len(grouped)>=MIN_PARENTS,
         "model_updated":False}
    print(json.dumps(out,indent=2))
    return out


def train(args):
    import torch
    info,rows,groups=verified_release(args.release)
    report,rejected=read_audit(args.release,args.audit_report,True)
    if not args.acknowledge_upstream_only_targets:
        raise ValueError(
            "Source labels remain upstream-latency-only for unreviewed rows; "
            "explicit --acknowledge-upstream-only-targets required.")
    rows=[x for x in rows if x["target_sha256"] not in rejected]
    eligible={x["parent_task_id"] for x in rows}
    if len(eligible)<MIN_PARENTS:
        raise ValueError(f"Only {len(eligible)} eligible parents; minimum {MIN_PARENTS}")
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise ValueError("SFT output must be a fresh directory")
    root,_=snapshot_path()
    tokenizer=tokenizer_for(root)
    # Use real released DrKernel chat template; no target truncation, no
    # hidden torch.compile reference substitution and no heldout examples.
    enc=[tokenize_target(tokenizer,x,args.max_tokens) for x in rows]
    random.Random(args.seed).shuffle(enc)
    pre=gpu_preflight(torch)
    torch.manual_seed(args.seed)
    model=load_trainable(root)
    params=[p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("LoRA model has no trainable weights")
    opt=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    torch.cuda.reset_peak_memory_stats(0)
    model.train()
    args.output.mkdir()
    start=time.monotonic()
    step=0
    losses=[]
    for epoch in range(args.epochs):
        for pos in range(0,len(enc),args.accum):
            batch=enc[pos:pos+args.accum]
            opt.zero_grad(set_to_none=True)
            for item in batch:
                ids=torch.tensor([item["input_ids"]],device="cuda",dtype=torch.long)
                labels=torch.tensor([item["labels"]],device="cuda",dtype=torch.long)
                loss=model(input_ids=ids,labels=labels).loss
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite SFT loss")
                (loss/len(batch)).backward()
                losses.append(float(loss.detach()))
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            step+=1
            if step%20==0:
                print(json.dumps({"steps":step,"loss":losses[-1],
                                  "wall_seconds":time.monotonic()-start}),
                      flush=True)
    adapter=args.output/"adapter"
    model.save_pretrained(adapter,safe_serialization=True)
    summary={
        "schema_version":VERSION,"status":"completed",
        "base_model":MODEL,"base_revision":REVISION,
        "source": "makora-ai/triton-gpu-latency",
        "upstream_revision":info["source_revision"],
        "release_manifest_sha256":file_hash(args.release/"manifest.json"),
        "audit_report_sha256":file_hash(args.audit_report),
        "dataset_quality_audit_not_replayed_by_training":True,
        "upstream_latency_only_targets_present":True,
        "local_gpu_execution_of_training_targets":False,
        "trained_parent_groups":len(eligible),
        "training_pair_count":len(rows),"optimizer_steps":step,
        "max_tokens":args.max_tokens,"no_target_truncation":True,
        "epochs":args.epochs,"accum":args.accum,"learning_rate":args.lr,
        "peak_gpu_allocated_gib":torch.cuda.max_memory_allocated(0)/2**30,
        "training_wall_seconds":time.monotonic()-start,
        "loss_first":losses[0],"loss_last":losses[-1],
        "adapter_sha256":file_hash(adapter/"adapter_model.safetensors"),
        "correctness_improvement_proven":False,
        "completed_utc":datetime.now(timezone.utc).isoformat(),
    }
    with (args.output/"report.json").open("x") as f:
        json.dump(summary,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
    print(json.dumps({"status":"completed","pairs":len(rows),
                      "parent_groups":len(eligible),
                      "adapter_sha256":summary["adapter_sha256"]},indent=2))
    del model,opt
    gc.collect()
    torch.cuda.empty_cache()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("audit","train"))
    p.add_argument("--release",type=Path,required=True)
    p.add_argument("--audit-report",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--max-tokens",type=int,default=8192)
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--accum",type=int,default=2)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=20261118)
    p.add_argument("--acknowledge-upstream-only-targets",action="store_true")
    args=p.parse_args(argv)
    if not 512<=args.max_tokens<=8192 or not 1<=args.epochs<=3 or not 1<=args.accum<=8 or not 1e-6<=args.lr<=3e-4:
        p.error("Invalid model training limits")
    if args.action=="audit":
        audit(args)
    else:
        if args.output is None or args.audit_report is None:
            p.error("GPU training requires --output and completed --audit-report")
        train(args)


if __name__=="__main__":
    main()

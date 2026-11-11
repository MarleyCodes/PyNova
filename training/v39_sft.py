"""v0.39 optional supervised QLoRA warm-up on ALL eligible DR.Kernel TRAIN rows.

Trusted dataset manifests are hash-checked, external source is inert text,
and saved/held-out assistant-only NLL is never reported as GPU correctness.
Sakana CUDA C++ targets are excluded from Triton Python SFT.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import time

from training.v34_sft_train import normalize, tokenized
from training.v39_corpus import _iterate, verify
from training.rl_pilot import load_model, resolve_checkpoint

VERSION="v39_corpus_qlora_sft_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path=Path(path)
    if path.is_symlink():
        raise ValueError("No symlinked report")
    pending=path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, sort_keys=True,
                                  allow_nan=False)+"\n",encoding="utf8")
    pending.replace(path)


def choose_rows(dataset, split, min_gain):
    chosen=[]
    states=Counter()
    for row in _iterate(Path(dataset)/(split+".jsonl")):
        if row["source"]!="drkernel":
            states["excluded_cuda_cpp"]+=1
            continue
        item,reason=normalize(row,min_gain=min_gain)
        states[reason]+=1
        if item is not None:
            chosen.append(item)
    return chosen,dict(states)


def preflight(dataset, *, min_gain=1.0):
    manifest=verify(dataset)
    if not (.5<=min_gain<=10):
        raise ValueError("Invalid source-reported speedup filter")
    data={}
    for split in ("train","validation","test"):
        rows,counts=choose_rows(dataset,split,min_gain)
        data[split]={
            "eligible":len(rows),
            "group_count":len({x["group"] for x in rows}),
            "filters":counts,
        }
    if data["train"]["eligible"]<30 or data["validation"]["eligible"]<4:
        raise ValueError("Insufficient DR.Kernel SFT train/validation examples")
    return {
        "dataset_version":manifest["version"],
        "source_manifest_sha256":sha(Path(dataset)/"manifest.json"),
        "source_reference_code_local_verified":False,
        "correctness_reward_available":False,
        "sft_source":"drkernel_triton_python_only",
        "splits":data,
        "note":"Only source-reported speedups and parseable code; independent GPU correctness is unknown.",
    }


def _tokenize(tokenizer, rows, limit, *, split):
    result=[]
    rejects=Counter()
    for i,item in enumerate(rows):
        row=tokenized(tokenizer,item,limit)
        if row is None:
            rejects["overlength_or_short"]+=1
        else:
            result.append(row)
        if (i+1)%1000==0:
            print(split,"tokenized",i+1,"of",len(rows),flush=True)
    return result,dict(rejects)


def _validation(model, rows):
    import torch
    if not rows:
        raise ValueError("Missing held-out validation examples")
    previous=model.training
    model.eval()
    total,tokens=0.,0
    with torch.inference_mode():
        for row in rows:
            ids=torch.tensor([row["ids"]],device="cuda")
            labels=torch.tensor([row["labels"]],device="cuda")
            loss=model(input_ids=ids,labels=labels).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite validation NLL")
            total+=float(loss)*row["target_tokens"]
            tokens+=row["target_tokens"]
    if previous:
        model.train()
    return total/tokens


def train(dataset,output,*,checkpoint_path,minutes=420,steps=2000,
          accumulation=4,max_tokens=2048,eval_samples=24,
          min_gain=1.0,seed=20261111,lr=6e-5,
          acknowledge_unverified=False):
    if not acknowledge_unverified:
        raise ValueError("External code/data is NOT RTX-verified. "
                         "Pass --acknowledge-unverified-data to explicitly "
                         "permit supervised training on source-reported labels.")
    if (not 5<=minutes<=24*60 or not 1<=steps<=10000 or
            not 1<=accumulation<=16 or not 256<=max_tokens<=4096
            or not 4<=eval_samples<=256 or not 1e-6<=lr<=5e-4):
        raise ValueError("Invalid SFT resource bounds")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("SFT output must be new; existing runs are immutable")
    start = time.monotonic()
    audit=preflight(dataset,min_gain=min_gain)
    checkpoint=resolve_checkpoint(checkpoint_path)
    import torch
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    raw_train,_=choose_rows(dataset,"train",min_gain)
    raw_val,_=choose_rows(dataset,"validation",min_gain)
    tokenizer=AutoTokenizer.from_pretrained(
        checkpoint["snapshot"],local_files_only=True,trust_remote_code=False)
    examples,train_skipped=_tokenize(tokenizer,raw_train,max_tokens,split="train")
    eval_items,eval_skipped=_tokenize(tokenizer,raw_val,max_tokens,split="validation")
    if len(examples)<30 or len(eval_items)<4:
        raise ValueError(f"Too few token-compatible rows: {len(examples)} "
                         f"train/{len(eval_items)} val; consider a larger "
                         "max-token budget within GPU memory constraints.")
    random.Random(seed).shuffle(examples)
    random.Random(seed+1).shuffle(eval_items)
    eval_items=eval_items[:eval_samples]
    steps_to_cover=math.ceil(len(examples)/accumulation)
    actual_target=min(steps,steps_to_cover)
    output.mkdir(exist_ok=False)
    out={
        "version":VERSION,"status":"running",
        "objective":"assistant_only_supervised_QLoRA_not_GPU_correctness",
        "dataset_dir":str(Path(dataset).resolve()),
        "dataset_manifest_sha256":audit["source_manifest_sha256"],
        "train_data_sha256":sha(Path(dataset)/"train.jsonl"),
        "validation_data_sha256":sha(Path(dataset)/"validation.jsonl"),
        "checkpoint":checkpoint,
        "train_eligible_before_tokenization":len(raw_train),
        "train_token_compatible":len(examples),
        "validation_token_compatible":len(eval_items),
        "train_skipped":train_skipped,
        "validation_skipped":eval_skipped,
        "max_tokens":max_tokens,"planned_optimizer_steps":actual_target,
        "steps_for_full_pass":steps_to_cover,
        "accumulation":accumulation,"budget_minutes":minutes,
        "learning_rate":lr,"seed":seed,
        "data_external_correctness_verified":False,
        "data_external_speedups_verified":False,
        "generated_code_executed":False,
        "started_utc":datetime.now(timezone.utc).isoformat(),
    }
    save(output/"report.json",out)
    tokenizer,model,loaded=load_model(checkpoint_path=checkpoint_path)
    if loaded!=checkpoint:
        raise ValueError("Pinned checkpoint changed")
    model.config.use_cache=False
    model.eval()
    out["initial_validation_nll"]=_validation(model,eval_items)
    print("Initial validation NLL",out["initial_validation_nll"],flush=True)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=0.01)
    loss_records=[]
    seen_groups=set()
    observed_ids=set()
    completed=0
    for step in range(actual_target):
        if step>0 and time.monotonic()-start>=minutes*60:
            print("SFT wall-time budget reached after",completed,
                  "optimizer steps; preserving last adapter",flush=True)
            break
        optimizer.zero_grad(set_to_none=True)
        model.train()
        for a in range(accumulation):
            index=step*accumulation+a
            if index>=len(examples):
                break
            sample=examples[index]
            ids=torch.tensor([sample["ids"]],device="cuda")
            labels=torch.tensor([sample["labels"]],device="cuda")
            loss=model(input_ids=ids,labels=labels).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite SFT objective")
            (loss/accumulation).backward()
            loss_records.append(float(loss.detach()))
            observed_ids.add(index)
            seen_groups.add(sample["group"])
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        completed=step+1
        if completed==1 or completed%25==0 or completed==actual_target:
            print(f"SFT step {completed}/{actual_target}; "
                  f"loss={sum(loss_records[-accumulation:])/min(accumulation,len(loss_records)):.4f} "
                  f"observed={len(observed_ids)}/{len(examples)}",flush=True)
        # Intermediate immutable checkpoints preserve a long run from a
        # machine interruption, but optimizer state is not resumed as though
        # it were an identical uninterrupted trajectory.
        if completed%100==0 and completed!=actual_target:
            folder=output/"checkpoints"/f"step-{completed:05d}"
            folder.parent.mkdir(exist_ok=True)
            model.save_pretrained(folder,safe_serialization=True)
            save(folder/"status.json",{
                "steps_completed":completed,
                "adapter_sha256":sha(folder/"adapter_model.safetensors"),
                "resume_note":"Warm start only; Adam optimizer state not persisted",
                "data_source_unverified":True,
            })
    if not completed:
        raise ValueError("No training optimizer step finished")
    model.eval()
    out["final_validation_nll"]=_validation(model,eval_items)
    out["validation_nll_change"]=out["initial_validation_nll"]-out["final_validation_nll"]
    model.save_pretrained(output/"adapter",safe_serialization=True)
    out.update({
        "status":"complete" if completed==actual_target else "partial_time_budget",
        "completed_optimizer_steps":completed,
        "training_examples_observed":len(observed_ids),
        "training_groups_observed":len(seen_groups),
        "training_example_coverage":len(observed_ids)/len(examples),
        "source_train_set_fully_seen":len(observed_ids)==len(examples),
        "adapter_sha256":sha(output/"adapter"/"adapter_model.safetensors"),
        "loss_first_mean":sum(loss_records[:min(10,len(loss_records))])/
                          min(10,len(loss_records)),
        "loss_last_mean":sum(loss_records[-min(10,len(loss_records)):])/
                         min(10,len(loss_records)),
        "elapsed_minutes":round((time.monotonic()-start)/60,2),
        "peak_GPU_allocated_GiB":round(torch.cuda.max_memory_allocated()/2**30,2),
        "updated_utc":datetime.now(timezone.utc).isoformat(),
        "scientific_limit":"Validation teacher-forced loss is NOT verified code correctness/speed.",
    })
    save(output/"report.json",out)
    print(json.dumps({
        "status":out["status"],
        "optimizer_steps":completed,
        "dataset_rows_seen":len(observed_ids),
        "train_rows_eligible":len(examples),
        "validation_nll_base":out["initial_validation_nll"],
        "validation_nll_adapted":out["final_validation_nll"],
        "adapter":str(output/"adapter")
    },indent=2),flush=True)
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("audit","train"))
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--checkpoint",type=Path,default=Path("training/base_checkpoint.json"))
    p.add_argument("--minutes",type=float,default=420)
    p.add_argument("--steps",type=int,default=2000)
    p.add_argument("--accum",type=int,default=4)
    p.add_argument("--max-tokens",type=int,default=2048)
    p.add_argument("--eval-samples",type=int,default=24)
    p.add_argument("--min-gain",type=float,default=1.0)
    p.add_argument("--seed",type=int,default=20261111)
    p.add_argument("--lr",type=float,default=6e-5)
    p.add_argument("--acknowledge-unverified-data",action="store_true")
    a=p.parse_args(argv)
    if a.command=="audit":
        print(json.dumps(preflight(a.dataset,min_gain=a.min_gain),indent=2))
    else:
        if a.output is None:p.error("--output required")
        train(a.dataset,a.output,checkpoint_path=a.checkpoint,
              minutes=a.minutes,steps=a.steps,accumulation=a.accum,
              max_tokens=a.max_tokens,eval_samples=a.eval_samples,
              min_gain=a.min_gain,seed=a.seed,lr=a.lr,
              acknowledge_unverified=a.acknowledge_unverified_data)


if __name__=="__main__":
    main()

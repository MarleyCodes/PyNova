#!/usr/bin/env python3
"""Full-corpus experimental PY//NOVA QLoRA over audited token windows.

Pinned DrKernel-8B base NF4, PEFT rank 8, bfloat16, one window per GPU
microstep. Exhaustive one-pass training over the accepted source rows'
ASSISTANT TARGET TOKENS only (each token labeled once); original long context
outside 1536-token contiguous windows is not preserved. No candidate Python
executed. CLI is explicitly experimental due to upstream correctness unknown.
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
import traceback

MODEL="hkust-nlp/drkernel-8b"
REVISION="990fe42cd4970686b50d9e84f25043270618ed7f"
VERSION="pynova_full_sft_window_qlora_v2"
PACK_VERSION="pynova_full_sft_qa_windowpack_v1"

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()

def write_once(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")

def emit(path,row):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
        f.flush()

def inspect_pack(folder):
    path=folder/"qa_manifest.json"
    p=json.loads(path.read_text(encoding="utf-8"))
    if p.get("schema_version")!=PACK_VERSION or \
            p.get("status")!="experimentally_prepared_not_training_approved" or \
            p.get("training_approved") is not False or \
            p.get("complete_target_token_coverage") is not True or \
            p.get("makora_dev_final_parent_overlap")!=0:
        raise ValueError("Invalid/unverified QA window pack manifest")
    for name,spec in p["files"].items():
        file=folder/name
        if file.is_symlink() or not file.is_file() or \
                sha_file(file)!=spec["sha256"]:
            raise ValueError("QA pack changed: "+name)
    if p["files"]["tokenized_train_windows.jsonl"]["rows"]!=p["total_packed_windows"]:
        raise ValueError("Inconsistent total packed window count")
    if p["accepted_rows"]+p["quarantined_rows"]!=p["source_raw_rows"]:
        raise ValueError("QA rows don't add up")
    if p["total_packed_windows"]<p["accepted_rows"]:
        raise ValueError("Some accepted rows lack train windows")
    if p["assistant_target_tokens_by_group"]!=p["assistant_label_tokens_saved_by_group"]:
        raise ValueError("Assistant target token coverage mismatch")
    return p,sha_file(path)

def offsets(path,expected):
    result=[]
    with path.open("rb") as f:
        while True:
            at=f.tell()
            line=f.readline()
            if not line:break
            result.append(at)
    if len(result)!=expected:
        raise ValueError("Pack length changed during open")
    return result

def model_root():
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig,AutoTokenizer
    root=Path(snapshot_download(MODEL,revision=REVISION,local_files_only=True))
    if root.name!=REVISION:
        raise ValueError("Pinned model revision mismatch")
    config=AutoConfig.from_pretrained(root,local_files_only=True,
                                      trust_remote_code=False)
    if config.model_type!="qwen3":
        raise ValueError("Unexpected model architecture")
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True,
                                       trust_remote_code=False)
    if not tok.chat_template:
        raise ValueError("Missing chat template")
    return root,tok

def trainable_model(root):
    import torch
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    from peft import get_peft_model,prepare_model_for_kbit_training,LoraConfig
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(
        root,local_files_only=True,trust_remote_code=False,
        quantization_config=quant,device_map={"":0},dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(
        model,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},
    )
    model=get_peft_model(model,LoraConfig(
        r=8,lora_alpha=16,lora_dropout=.05,
        target_modules="all-linear",task_type="CAUSAL_LM",bias="none",
    ))
    return model

def save_adapter(model,tok,dest,step):
    folder=dest/f"checkpoint-step-{step:06d}"
    if folder.exists():
        raise FileExistsError("Checkpoint exists: "+str(folder))
    model.save_pretrained(folder,safe_serialization=True)
    tok.save_pretrained(folder)
    f=folder/"adapter_model.safetensors"
    h=sha_file(f)
    print(json.dumps({"event":"adapter_checkpoint_saved",
                      "step":step,"path":str(folder),"sha256":h}),flush=True)
    return folder,h

def balanced_weights(counts, exponent):
    """Temper unequal window counts without discarding any labeled examples.

    With exponent=.5, inverse-square-root window weighting retains every
    source and reduces repair-window dominance. Normalize mean weight to 1.
    """
    if not 0 <= exponent <= 1:
        raise ValueError("Unrecognized source-weight exponent")
    if set(counts) != {"makora", "coldstart_direct", "coldstart_repair"} or (
        not all(type(n) is int and n > 0 for n in counts.values())
    ):
        raise ValueError("Missing packed source group")
    mean=sum(counts.values())/len(counts)
    raw={name:(mean/n)**exponent for name,n in counts.items()}
    normalization=sum(raw[g]*n for g,n in counts.items())/sum(counts.values())
    return {g:raw[g]/normalization for g in counts}


def lr_factor(step, total_steps, warmup_steps, floor=.10):
    """Pure warmup+cosine multiplier at zero-indexed optimizer step."""
    if not 0 <= step < total_steps or not 0 < warmup_steps < total_steps:
        raise ValueError("LR schedule out of range")
    if step < warmup_steps:
        return (step+1)/warmup_steps
    progress=(step-warmup_steps)/max(1,total_steps-warmup_steps-1)
    return floor+(1-floor)*.5*(1+math.cos(math.pi*progress))


def run(args):
    import torch
    pack=args.pack.expanduser().resolve()
    out=args.output.expanduser().resolve()
    if out.exists() or out.is_symlink() or not out.parent.is_dir():
        raise FileExistsError("Run output must be a new directory")
    info,manifest_sha=inspect_pack(pack)
    if args.acknowledge_unverified_training is not True:
        raise ValueError("Explicit upstream-quality acknowledgment required")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(12,0) \
       or "RTX 5080" not in torch.cuda.get_device_name(0):
        raise ValueError("Requires local RTX 5080 CUDA")
    free,total=torch.cuda.mem_get_info()
    if free<args.free_vram_gib*2**30:
        raise ValueError(f"Need {args.free_vram_gib} GiB free VRAM; only {free/2**30:.2f}")
    if info["max_window_tokens"]>args.context_cap:
        raise ValueError("Packed windows exceed training context cap")
    src=pack/"tokenized_train_windows.jsonl"
    expected=info["total_packed_windows"]
    order=list(range(expected))
    random.Random(args.seed).shuffle(order)
    plan_steps=math.ceil(len(order)/args.accum)
    if plan_steps < 100:
        raise ValueError("Not enough training steps for bounded warmup")
    warmup_steps=max(10,min(plan_steps-1,round(plan_steps*args.warmup_fraction)))
    source_weights=balanced_weights(info["packed_windows_by_group"],args.balance_exponent)
    effective_shares={
        group:round(
            info["packed_windows_by_group"][group]*source_weights[group]/expected,4
        ) for group in source_weights
    }
    out.mkdir()
    plan={
        "schema_version":VERSION,
        "status":"initialized_experimental",
        "started_utc":utc(),
        "training_pack_sha256":manifest_sha,
        "training_windows_sha256":info["files"][src.name]["sha256"],
        "training_approved":False,
        "upstream_correctness_unverified":True,
        "train_source_examples_accepted":info["accepted_rows"],
        "train_source_examples_quarantined":info["quarantined_rows"],
        "total_assistant_target_tokens":sum(info["assistant_target_tokens_by_group"].values()),
        "all_target_tokens_saved_in_windows":True,
        "full_prompt_context_not_preserved":True,
        "max_context_tokens":info["max_window_tokens"],
        "training_windows":expected,
        "planned_optimizer_steps":plan_steps,
        "gradient_accumulation":args.accum,
        "peak_learning_rate":args.lr,
        "learning_rate_schedule":"warmup_cosine_floor_0.1",
        "warmup_fraction":args.warmup_fraction,
        "warmup_steps":warmup_steps,
        "balance_exponent":args.balance_exponent,
        "source_loss_weights":source_weights,
        "effective_group_loss_contribution_share":effective_shares,
        "balance_applied_per_window_not_per_parent":True,
        "max_hours":args.hours,
        "seed":args.seed,
        "checkpoint_steps":args.checkpoint_steps,
        "checkpoint_model":MODEL,
        "checkpoint_revision":REVISION,
        "generated_candidate_code_executed":False,
        "numerical_correctness_untested":True,
        "GPU_free_start_gib":round(free/2**30,3),
        "GPU_capacity_gib":round(total/2**30,3),
    }
    write_once(out/"initial_plan.json",plan)
    print(json.dumps({"event":"training_planned",
                      "total_windows":expected,
                      "optimizer_steps":plan_steps,
                      "source_rows":info["accepted_rows"],
                      "time_budget_hours":args.hours}),flush=True)
    # Seed BEFORE constructing LoRA layers, not merely before the first step.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    root,tok=model_root()
    model=trainable_model(root)
    params=[p for p in model.parameters() if p.requires_grad]
    if not params:raise ValueError("No trainable LoRA parameters")
    optim=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01)
    model.train()
    torch.cuda.reset_peak_memory_stats(0)
    offsets_list=offsets(src,expected)
    started=time.monotonic()
    done=0
    seen_window=0
    seen_source=set()
    group_counts=Counter()
    labeled_tokens=Counter()
    step_losses=[]
    recent=[]
    last_checkpoint=None
    status="in_progress"
    failure=None
    with src.open("rb") as f:
        for batch_start in range(0,expected,args.accum):
            if done>0 and time.monotonic()-started>args.hours*3600:
                status="time_budget_stopped_before_full_epoch"
                break
            batch=order[batch_start:batch_start+args.accum]
            lr=args.lr*lr_factor(done,plan_steps,warmup_steps)
            for param_group in optim.param_groups:
                param_group["lr"]=lr
            optim.zero_grad(set_to_none=True)
            pieces=[]
            try:
                for index in batch:
                    f.seek(offsets_list[index])
                    row=json.loads(f.readline())
                    seq=row["input_ids"]
                    prefix=row["prefix_length"]
                    if not 0<prefix<len(seq)<=info["max_window_tokens"] \
                       or row["assistant_tokens"]!=len(seq)-prefix:
                        raise ValueError("Packed assistant label window changed")
                    ids=torch.tensor([seq],dtype=torch.long,device="cuda")
                    labels=ids.clone()
                    labels[:,:prefix]=-100
                    loss=model(input_ids=ids,labels=labels).loss
                    if not bool(torch.isfinite(loss)):
                        raise ValueError("Nonfinite QLoRA loss")
                    weight=source_weights[row["source_group"]]
                    (loss * weight / len(batch)).backward()
                    pieces.append((float(loss.detach()),row))
                    del loss,ids,labels
                torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                optim.step()
            except torch.cuda.OutOfMemoryError as exc:
                failure="GPU_out_of_memory: "+str(exc)[:600]
                status="out_of_memory_partial_saved" if done>0 else "out_of_memory_no_step"
                optim.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                break
            except (ValueError,RuntimeError) as exc:
                failure=type(exc).__name__+": "+str(exc)[:600]
                status="error_partial_saved" if done>0 else "error_no_step"
                optim.zero_grad(set_to_none=True)
                break
            done+=1
            seen_window+=len(pieces)
            avg=sum(x for x,_ in pieces)/len(pieces)
            step_losses.append(avg)
            recent.append(avg)
            if len(recent)>100:recent.pop(0)
            for loss_val,row in pieces:
                seen_source.add(row["source_row_id"])
                group_counts[row["source_group"]]+=1
                labeled_tokens[row["source_group"]]+=row["assistant_tokens"]
            if done==1 or done%args.log_every==0 or seen_window==expected:
                event={
                    "step":done,"steps_total":plan_steps,
                    "training_windows_seen":seen_window,
                    "distinct_source_rows_seen":len(seen_source),
                    "mean_step_loss_unweighted":round(avg,6),
                    "mean_last_100_steps_unweighted":round(sum(recent)/len(recent),6),
                    "current_learning_rate":lr,
                    "assistant_label_tokens_seen":sum(labeled_tokens.values()),
                    "elapsed_hours":round((time.monotonic()-started)/3600,3),
                    "peak_reserved_gib":round(torch.cuda.max_memory_reserved(0)/2**30,3),
                    "utc":utc(),
                }
                emit(out/"progress.jsonl",event)
                print(json.dumps(event),flush=True)
            if done==1 or done%args.checkpoint_steps==0:
                last_checkpoint=save_adapter(model,tok,out,done)
    if status=="in_progress":
        status="completed_all_audited_assistant_windows" if seen_window==expected \
               else "incomplete_unknown"
    if done and (last_checkpoint is None or
                 last_checkpoint[0].name != f"checkpoint-step-{done:06d}"):
        last_checkpoint=save_adapter(model,tok,out,done)
    result={
        "schema_version":VERSION,"status":status,
        "finished_utc":utc(),
        "training_approved":False,
        "error":failure,
        "steps_completed":done,"steps_planned":plan_steps,
        "training_windows_seen":seen_window,
        "training_windows_total":expected,
        "source_rows_seen":len(seen_source),
        "source_rows_total":info["accepted_rows"],
        "assistant_tokens_seen_by_group":dict(labeled_tokens),
        "assistant_tokens_total_by_group":info["assistant_target_tokens_by_group"],
        "groups_training_windows_seen":dict(group_counts),
        "source_loss_weights":source_weights,
        "effective_group_loss_contribution_share":effective_shares,
        "schedule_warmup_steps":warmup_steps,
        "training_loss_first":step_losses[0] if done else None,
        "training_loss_last":step_losses[-1] if done else None,
        "mean_loss_first_100":round(sum(step_losses[:100])/min(len(step_losses),100),6)
                  if done else None,
        "mean_loss_last_100":round(sum(step_losses[-100:])/min(len(step_losses),100),6)
                  if done else None,
        "elapsed_hours":round((time.monotonic()-started)/3600,3),
        "peak_gpu_reserved_gib":round(torch.cuda.max_memory_reserved(0)/2**30,3),
        "adapter_path":str(last_checkpoint[0]) if last_checkpoint else None,
        "adapter_sha256":last_checkpoint[1] if last_checkpoint else None,
        "did_not_evaluate_generation":True,
        "model_improvement_unproven":True,
        "generated_candidate_code_executed":False,
    }
    write_once(out/"result.json",result)
    print("=== PY//NOVA FULL CORPUS EXPERIMENTAL QLORA REPORT ===",flush=True)
    print(json.dumps(result,indent=2),flush=True)

def self_test():
    assert math.ceil(100/2)==50
    assert PACK_VERSION=="pynova_full_sft_qa_windowpack_v1"
    assert len(REVISION)==40
    w=balanced_weights({"makora":6685,"coldstart_direct":3357,
                        "coldstart_repair":14228},.5)
    assert w["coldstart_direct"]>w["makora"]>w["coldstart_repair"]
    assert abs(sum(w[g]*n for g,n in {
        "makora":6685,"coldstart_direct":3357,
        "coldstart_repair":14228}.items())/24270-1)<1e-9
    assert balanced_weights({"makora":1,"coldstart_direct":2,
                             "coldstart_repair":3},0)=={
       "makora":1.0,"coldstart_direct":1.0,"coldstart_repair":1.0}
    assert lr_factor(0,100,10)==.1
    assert abs(lr_factor(9,100,10)-1)<1e-12
    assert abs(lr_factor(99,100,10)-.1)<1e-12
    print("Full-corpus QLoRA v2 self-test: 9 checks passed")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--pack",type=Path,
                    default=Path.home()/"pynova-corpus-v2/full-qlora-quality-pack-001")
    ap.add_argument("--output",type=Path)
    ap.add_argument("--experimental-run",action="store_true")
    ap.add_argument("--acknowledge-unverified-training",action="store_true")
    ap.add_argument("--accum",type=int,default=2)
    ap.add_argument("--lr",type=float,default=5e-5)
    ap.add_argument("--warmup-fraction",type=float,default=0.02)
    ap.add_argument("--balance-exponent",type=float,default=0.5)
    ap.add_argument("--hours",type=float,default=12.)
    ap.add_argument("--seed",type=int,default=20261120)
    ap.add_argument("--context-cap",type=int,default=1536)
    ap.add_argument("--checkpoint-steps",type=int,default=250)
    ap.add_argument("--log-every",type=int,default=25)
    ap.add_argument("--free-vram-gib",type=int,default=11)
    args=ap.parse_args()
    if args.self_test:self_test()
    else:
        if not args.experimental_run or not args.acknowledge_unverified_training:
            ap.error("Requires --experimental-run --acknowledge-unverified-training")
        if args.output is None or args.accum not in (1,2,4,8) \
           or not 1e-6<=args.lr<=3e-4 or not .005<=args.warmup_fraction<=.1 \
           or not 0<=args.balance_exponent<=1 or not .1<=args.hours<=24 \
           or not 512<=args.context_cap<=4096 \
           or not 10<=args.checkpoint_steps<=2000 \
           or not 1<=args.log_every<=500 or not 4<=args.free_vram_gib<=15:
            ap.error("Invalid training configuration")
        run(args)

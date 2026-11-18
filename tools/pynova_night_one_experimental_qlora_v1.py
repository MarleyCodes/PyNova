#!/usr/bin/env python3
"""PY//NOVA night-one experimental QLoRA on combined candidate corpus.

Full-source, hash-bound, no hidden truncation, balanced three-stream sampling,
assistant-only LAST turn labels; all other turns retained as context.
Local pinned DrKernel-8B NF4/PEFT r8. Candidate source is never imported or run.
Requires explicit acknowledgment: source releases are not training-approved.
This is a bounded exploratory adapter, not an approved production SFT.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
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
GROUPS=("makora","coldstart_direct","coldstart_repair")
FILES=("sft/combined_direct.jsonl","sft/combined_repair.jsonl")
SCRIPT_VERSION="pynova_night_one_experimental_qlora_v1"

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha_file(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def read_jsonl(path):
    with path.open("r",encoding="utf-8") as f:
        for i,line in enumerate(f,1):
            if line.strip():
                row=json.loads(line)
                if not isinstance(row,dict):raise ValueError(f"Malformed row {path}:{i}")
                yield row

def write_json(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")

def append_jsonl(path,data):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(data,sort_keys=True,allow_nan=False)+"\n")
        f.flush()

def source_group(row, filename):
    meta=row["metadata"]
    if filename.endswith("combined_repair.jsonl"):
        if meta.get("sft_mode")!="repair":
            raise ValueError("Incorrect repair label")
        return "coldstart_repair"
    if meta.get("sft_mode")!="direct":
        raise ValueError("Incorrect direct label")
    if meta.get("source_collection")=="makora_only_v1" or meta.get("source")=="makora":
        return "makora"
    if meta.get("source")=="coldstart":
        return "coldstart_direct"
    raise ValueError("Unknown direct training provenance")

def source_audit(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Dataset is missing/symlinked")
    mpath=root/"manifest.json"
    m=json.loads(mpath.read_text(encoding="utf-8"))
    if m.get("schema_version")!="pynova_dual_source_qlora_candidate_v1":
        raise ValueError("Unexpected candidate dataset")
    if m.get("training_approved") is not False \
        or m.get("original_release_files_modified") is not False:
        raise ValueError("Dataset not in expected experimental state")
    if m.get("controls",{}).get(
        "no_exact_A_dev_final_reference_in_any_training_export") is not True:
        raise ValueError("Holdout protection not declared")
    n=0
    for name in FILES:
        spec=m["output_files"][name.split("/")[-1].replace(".jsonl","")]
        if spec["path"] != name:raise ValueError("Dataset path differs")
        path=root/name
        if path.is_symlink() or sha_file(path)!=spec["sha256"]:
            raise ValueError("Dataset hash mismatch: "+name)
        n+=spec["rows"]
    if n != m["combined_candidate_rows"]:
        raise ValueError("Dataset row total mismatch")
    return m,sha_file(mpath)

def pinned_tokenizer():
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoTokenizer
    path=Path(snapshot_download(MODEL,revision=REVISION,local_files_only=True))
    if path.name != REVISION:
        raise ValueError("DrKernel revision drift")
    config=AutoConfig.from_pretrained(path,local_files_only=True,trust_remote_code=False)
    if config.model_type!="qwen3":
        raise ValueError("Wrong model architecture: "+str(config.model_type))
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,
                                      trust_remote_code=False)
    if not tok.chat_template:
        raise ValueError("Missing pinned chat template")
    return path,tok,hashlib.sha256(str(tok.chat_template).encode()).hexdigest()

def tokenize(tok,row):
    messages=row.get("messages")
    if not isinstance(messages,list) or len(messages)<2:
        raise ValueError("SFT messages missing")
    if any(not isinstance(msg,dict) or msg.get("role") not in
           ("system","developer","user","assistant") or not isinstance(msg.get("content"),str)
           for msg in messages):
        raise ValueError("Malformed SFT message roles/content")
    if messages[-1]["role"]!="assistant" or messages[-2]["role"]!="user":
        raise ValueError("Last message must be response to a user turn")
    prefix=tok.apply_chat_template(messages[:-1],tokenize=True,add_generation_prompt=True)
    full=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=False)
    if not isinstance(prefix,list) or not isinstance(full,list) \
            or full[:len(prefix)]!=prefix:
        raise ValueError("Qwen3 chat template assistant-prefix mismatch")
    n=len(full)-len(prefix)
    if n<16:
        raise ValueError("Insufficient supervised assistant tokens")
    return full,len(prefix),n

def percentile(values,q):
    s=sorted(values)
    return s[min(len(s)-1,int((len(s)-1)*q))] if s else None

def choose_diverse(items,n,rng):
    by=defaultdict(list)
    for item in items:
        by[item["parent"]].append(item)
    for a in by.values():rng.shuffle(a)
    ids=list(by)
    output=[]
    while len(output)<n:
        rng.shuffle(ids)
        next_ids=[]
        for parent in ids:
            if by[parent]:
                output.append(by[parent].pop())
                if len(output)==n:break
                if by[parent]:next_ids.append(parent)
        if len(output)==n:break
        ids=next_ids
        if not ids:break
    if len(output)!=n:raise ValueError("Unable to select required quota")
    return output

def prepare(args):
    root=args.dataset.expanduser().resolve()
    manifest,manifest_sha=source_audit(root)
    model_root,tok,template_sha=pinned_tokenizer()
    rand=random.Random(args.seed)
    available={g:[] for g in GROUPS}
    stats={g:[] for g in GROUPS}
    excluded=Counter()
    scanned=Counter()
    parentsets={g:set() for g in GROUPS}
    for name in FILES:
        path=root/name
        for idx,row in enumerate(read_jsonl(path),1):
            g=source_group(row,name)
            scanned[g]+=1
            meta=row["metadata"]
            parent=meta.get("canonical_reference_ast_sha256")
            source=row["messages"][-1]["content"]
            if not isinstance(parent,str) or len(parent)!=64 \
                    or hashlib.sha256(source.encode()).hexdigest()!=meta["target_sha256"]:
                raise ValueError(f"Corrupt source/parent identity at {name}:{idx}")
            ids,prefix,assistant=tokenize(tok,row)
            stats[g].append(len(ids))
            parentsets[g].add(parent)
            if len(ids)>args.max_seq:
                excluded[g]+=1
                continue
            available[g].append({
                "ids":ids,"prefix":prefix,"assistant":assistant,
                "parent":parent,"group":g,
                "source_sha256":meta["target_sha256"],
                "source_file":name,"row_index":idx,
                "message_turns":len(row["messages"])
            })
            if idx%1000==0:
                print(json.dumps({"tokenized_file":name,"rows_seen":idx,
                      "group":g,"eligible_so_far":len(available[g])}),flush=True)
    if sum(scanned.values()) != manifest["combined_candidate_rows"]:
        raise ValueError("Scanned row count mismatch")
    # Prefer 2:1:1 (Makora / coldstart direct / full repair). If complete
    # repairs are too long for the conservative 16-GiB context, fall back
    # explicitly to 1:1 Makora/direct; NEVER truncate a repair history.
    if args.accum%2:
        raise ValueError("Accumulation must be even")
    use_repair = len(available["coldstart_repair"]) >= 20
    if use_repair:
        max_steps=min(
            args.steps,
            (len(available["makora"])*2)//args.accum,
            (len(available["coldstart_direct"])*4)//args.accum,
            (len(available["coldstart_repair"])*4)//args.accum,
        )
        selected_n=(max_steps*args.accum)//4*4
        quotas={"makora":selected_n//2,
                "coldstart_direct":selected_n//4,
                "coldstart_repair":selected_n//4}
        mix="2_makora_1_coldstart_direct_1_coldstart_repair"
    else:
        max_steps=min(
            args.steps,
            (len(available["makora"])*2)//args.accum,
            (len(available["coldstart_direct"])*2)//args.accum,
        )
        selected_n=(max_steps*args.accum)//2*2
        quotas={"makora":selected_n//2,
                "coldstart_direct":selected_n//2,
                "coldstart_repair":0}
        mix="1_makora_1_coldstart_direct_repair_deferred_for_length"
    max_steps=selected_n//args.accum
    if max_steps<10:
        raise ValueError(
            f"Insufficient complete examples under {args.max_seq} tokens: "+
            str({g:len(available[g]) for g in GROUPS})
        )
    selected=[]
    for group in GROUPS:
        selected.extend(choose_diverse(available[group],quotas[group],rand))
    rand.shuffle(selected)
    # Make the training order auditable and avoid random duplication.
    out=args.output.expanduser().resolve()
    if out.exists() or not out.parent.is_dir():
        raise FileExistsError("Training output must be a new directory with existing parent")
    out.mkdir()
    pack=out/"selected_complete_tokens.jsonl"
    with pack.open("x",encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
    prepared={
        "schema_version":SCRIPT_VERSION,
        "status":"prepared_not_trained",
        "created_utc":utc(),
        "source_manifest_sha256":manifest_sha,
        "source_manifest_status":manifest["status"],
        "source_training_approved":False,
        "experimental_unverified_targets_acknowledged":True,
        "checkpoint_model":MODEL,"checkpoint_revision":REVISION,
        "chat_template_sha256":template_sha,
        "selected_tokens_sha256":sha_file(pack),
        "requested_max_seq_tokens":args.max_seq,
        "overlength_examples_explicitly_excluded":dict(excluded),
        "eligible_complete_examples":{g:len(available[g]) for g in GROUPS},
        "all_scanned_examples":dict(scanned),
        "all_scanned_unique_parent_groups":{g:len(parentsets[g]) for g in GROUPS},
        "tokens_percentiles_by_group":{
            g:{"p50":percentile(stats[g],.50),"p90":percentile(stats[g],.90),
               "p99":percentile(stats[g],.99),"max":max(stats[g])}
            for g in GROUPS
        },
        "source_mix_policy":mix,
        "selected_example_counts":quotas,
        "selected_examples":len(selected),
        "selected_unique_parent_count":len({x["parent"] for x in selected}),
        "selected_full_token_range":{"min":min(len(x["ids"]) for x in selected),
                                    "max":max(len(x["ids"]) for x in selected)},
        "multi_turn_repair_examples":sum(x["message_turns"]>2 for x in selected
                                          if x["group"]=="coldstart_repair"),
        "planned_optimizer_steps":max_steps,
        "gradient_accumulation":args.accum,
        "learning_rate":args.lr,
        "maximum_training_hours":args.hours,
        "sample_seed":args.seed,
        "no_silent_truncation":True,
        "training_approved":False,
        "candidate_code_executed":False,
        "external_validation_completed":False,
        "reason":"User-approved bounded exploratory QLoRA on unverified candidate SFT",
    }
    write_json(out/"preparation.json",prepared)
    print("=== PREPARED NIGHT-ONE QLORA ===",flush=True)
    print(json.dumps({k:prepared[k] for k in
          ("selected_examples","selected_example_counts",
           "eligible_complete_examples","overlength_examples_explicitly_excluded",
           "selected_full_token_range","planned_optimizer_steps")},indent=2),flush=True)
    return model_root,prepared

def load_trainable(root):
    import torch
    from transformers import AutoModelForCausalLM,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    quant=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model=AutoModelForCausalLM.from_pretrained(
        root,local_files_only=True,trust_remote_code=False,
        quantization_config=quant,device_map={"":0},
        dtype=torch.bfloat16,attn_implementation="sdpa",
    )
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(
        model,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},
    )
    model=get_peft_model(model,LoraConfig(
        r=8,lora_alpha=16,lora_dropout=.05,
        target_modules="all-linear",task_type="CAUSAL_LM",bias="none"
    ))
    return model

def save_adapter(model,tok,output,step):
    dest=output/f"checkpoint-step-{step:05d}"
    if dest.exists():raise FileExistsError(dest)
    model.save_pretrained(dest,safe_serialization=True)
    tok.save_pretrained(dest)
    digest=sha_file(dest/"adapter_model.safetensors")
    print(json.dumps({"checkpoint_step":step,"adapter_path":str(dest),
                      "adapter_sha256":digest}),flush=True)
    return str(dest),digest

def train(args,root,prepared):
    import torch
    out=args.output.expanduser().resolve()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)!=(12,0):
        raise ValueError("Requires RTX 5080 CUDA compute capability 12.0")
    if "RTX 5080" not in torch.cuda.get_device_name(0):
        raise ValueError("Wrong GPU")
    free,total=torch.cuda.mem_get_info()
    if free < args.min_free_gib*2**30:
        raise ValueError(
            f"Free VRAM {free/2**30:.2f} GiB below required {args.min_free_gib} GiB; "
            "close games and other GPU workloads."
        )
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model=load_trainable(root)
    _,tok,_=pinned_tokenizer()
    pack=out/"selected_complete_tokens.jsonl"
    if sha_file(pack)!=prepared["selected_tokens_sha256"]:
        raise ValueError("Packed token identities changed")
    examples=list(read_jsonl(pack))
    if len(examples)!=prepared["selected_examples"]:
        raise ValueError("Packed token row count changed")
    trainable=[p for p in model.parameters() if p.requires_grad]
    if not trainable:raise ValueError("Missing LoRA parameters")
    optim=torch.optim.AdamW(trainable,lr=args.lr,weight_decay=.01)
    torch.cuda.reset_peak_memory_stats(0)
    started=time.monotonic()
    done=0
    best_checkpoint=None
    losses=[]
    status="in_progress"
    initial={ "schema_version":SCRIPT_VERSION,
              "started_utc":utc(),"status":status,
              "gpu":torch.cuda.get_device_name(0),
              "vram_total_gib":round(total/2**30,3),
              "vram_free_start_gib":round(free/2**30,3),
              "trainable_parameters":sum(p.numel() for p in trainable),
              "training_not_validation":True}
    write_json(out/"training_start.json",initial)
    for start_at in range(0,len(examples),args.accum):
        if done>0 and time.monotonic()-started>=args.hours*3600:
            status="time_budget"
            break
        chunk=examples[start_at:start_at+args.accum]
        if not chunk:break
        model.train()
        optim.zero_grad(set_to_none=True)
        step_losses=[]
        step_tokens=0
        for entry in chunk:
            ids=torch.tensor([entry["ids"]],dtype=torch.long,device="cuda")
            labels=ids.clone()
            labels[:,:entry["prefix"]]=-100
            loss=model(input_ids=ids,labels=labels).loss
            if not bool(torch.isfinite(loss)):
                raise ValueError("Nonfinite assistant-only SFT loss")
            (loss/len(chunk)).backward()
            step_losses.append(float(loss.detach().cpu()))
            step_tokens+=len(entry["ids"])
            del ids,labels,loss
        torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True)
        optim.step()
        done+=1
        mean=sum(step_losses)/len(step_losses)
        losses.append(mean)
        if done==1 or done%10==0 or done==prepared["planned_optimizer_steps"]:
            event={"step":done,"mean_training_loss":mean,
                   "examples_seen":start_at+len(chunk),
                   "training_tokens_this_step":step_tokens,
                   "elapsed_minutes":round((time.monotonic()-started)/60,2),
                   "peak_gpu_reserved_gib":round(torch.cuda.max_memory_reserved()/2**30,2),
                   "utc":utc()}
            append_jsonl(out/"progress.jsonl",event)
            print(json.dumps(event),flush=True)
        if done==1 or done%args.checkpoint_every==0:
            best_checkpoint=save_adapter(model,tok,out,done)
        if done>=prepared["planned_optimizer_steps"]:
            status="planned_steps_completed"
            break
    if done==0:
        raise RuntimeError("No optimizer step completed")
    if best_checkpoint is None or best_checkpoint[0]!=str(out/f"checkpoint-step-{done:05d}"):
        best_checkpoint=save_adapter(model,tok,out,done)
    if status=="in_progress":
        status="training_stopped_before_plan"
    result={
        "schema_version":SCRIPT_VERSION,
        "status":status,
        "finished_utc":utc(),
        "steps_completed":done,
        "planned_steps":prepared["planned_optimizer_steps"],
        "examples_processed":min(len(examples),done*args.accum),
        "training_loss_first":losses[0],
        "training_loss_last":losses[-1],
        "mean_loss_first_10":sum(losses[:10])/min(10,len(losses)),
        "mean_loss_last_10":sum(losses[-10:])/min(10,len(losses)),
        "adapter_path":best_checkpoint[0],
        "adapter_sha256":best_checkpoint[1],
        "peak_gpu_reserved_gib":round(torch.cuda.max_memory_reserved()/2**30,3),
        "elapsed_hours":round((time.monotonic()-started)/3600,3),
        "original_train_approved":False,
        "supervised_loss_not_proof_of_kernel_correctness":True,
        "external_evaluation_required":True,
        "generated_candidate_code_executed":False,
        "gpu_candidate_numerical_correctness_tested":False,
    }
    write_json(out/"result.json",result)
    print("=== PY//NOVA EXPERIMENTAL QLORA COMPLETED ===",flush=True)
    print(json.dumps(result,indent=2),flush=True)

def self_test():
    from types import SimpleNamespace
    a=SimpleNamespace(metadata=None)
    row={
        "messages":[{"role":"user","content":"hello"},
                    {"role":"assistant","content":"code"}],
        "metadata":{"sft_mode":"direct","source":"coldstart"}
    }
    assert source_group(row,"sft/combined_direct.jsonl")=="coldstart_direct"
    row["metadata"]={"sft_mode":"repair","source":"coldstart"}
    assert source_group(row,"sft/combined_repair.jsonl")=="coldstart_repair"
    row["metadata"]={"sft_mode":"direct","source_collection":"makora_only_v1"}
    assert source_group(row,"sft/combined_direct.jsonl")=="makora"
    items=[{"parent":"a","v":i} for i in range(4)]+[{"parent":"b","v":i} for i in range(4)]
    selected=choose_diverse(items,4,random.Random(5))
    assert len(selected)==4 and len({x["parent"] for x in selected})==2
    assert percentile([1,2,3],.5)==2
    print("Experimental QLoRA self-test: 5 checks passed")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",type=Path,
                    default=Path.home()/"pynova-corpus-v2/combined-qlora-candidate-001")
    ap.add_argument("--output",type=Path,required=False)
    ap.add_argument("--self-test",action="store_true")
    ap.add_argument("--experimental-run",action="store_true")
    ap.add_argument("--acknowledge-unverified-data",action="store_true")
    ap.add_argument("--max-seq",type=int,default=1536)
    ap.add_argument("--steps",type=int,default=400)
    ap.add_argument("--accum",type=int,default=2)
    ap.add_argument("--lr",type=float,default=6e-5)
    ap.add_argument("--hours",type=float,default=7)
    ap.add_argument("--seed",type=int,default=20261119)
    ap.add_argument("--checkpoint-every",type=int,default=50)
    ap.add_argument("--min-free-gib",type=float,default=11.0)
    args=ap.parse_args()
    if args.self_test:self_test()
    else:
        if not args.experimental_run or not args.acknowledge_unverified_data:
            ap.error("--experimental-run --acknowledge-unverified-data required: inputs are NOT training approved")
        if args.output is None or not 512<=args.max_seq<=4096 \
          or not 10<=args.steps<=2000 or args.accum not in (2,4,8) \
          or not 1e-6<=args.lr<=3e-4 or not .1<=args.hours<=24 \
          or not 10<=args.checkpoint_every<=500 or not 4<=args.min_free_gib<=15:
            ap.error("Invalid run configuration")
        output=args.output.expanduser().resolve()
        if output.exists():raise FileExistsError("Refuse existing run directory: "+str(output))
        try:
            root,prep=prepare(args)
            train(args,root,prep)
        except BaseException as e:
            # Preserve original traceback and any checkpoints. Never claim completion.
            if output.is_dir():
                try:
                    write_json(output/"error.json",{
                        "schema_version":SCRIPT_VERSION,
                        "status":"error_or_interrupted",
                        "utc":utc(),
                        "type":type(e).__name__,
                        "message":str(e),
                        "traceback":traceback.format_exc()[-12000:],
                        "training_approved":False,
                    })
                except Exception:
                    pass
            raise

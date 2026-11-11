"""v0.39: bounded on-policy QLoRA REINFORCE on fresh full-corpus prompts.

Generated Python/CUDA/Triton source is never imported, compiled, executed,
approved or run on a GPU. The GPU is used only by Qwen for inference and
LoRA optimization. Rewards are static proxy penalties, NOT correctness.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time

from autokernel.ollama import extract_source
from training.rl_pilot import load_model, nll, resolve_checkpoint
from training.rl_v2_policy import syntax_fingerprint, v2_weight_plan
from training.v39_corpus import _iterate, _text, verify
from training.v39_reward import assess, VERSION as REWARD_VERSION

VERSION="v39_drkernel_on_policy_static_proxy_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path,value):
    path=Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError("Refusing to overwrite immutable evidence "+str(path))
    path.write_text(json.dumps(value,indent=2,sort_keys=True,
                               allow_nan=False)+"\n",encoding="utf8")


def candidates(dataset, *, seed=20261111):
    verify(dataset)
    chosen={}
    for row in _iterate(Path(dataset)/"train.jsonl"):
        if row["source"]!="drkernel":
            continue
        group=row["task_group_id"]
        prompt=row["messages"][0]["content"]
        if not isinstance(prompt,str) or not 30<=len(prompt)<=30000:
            continue
        item={
            "id":row["id"],"group":group,"user_task":prompt,
            "source":"drkernel","original_response_is_inert":True,
        }
        key = _text(prompt)
        if key not in chosen or item["id"] < chosen[key]["id"]:
            chosen[key] = item
    selected=list(chosen.values())
    random.Random(seed).shuffle(selected)
    if len({item["group"] for item in selected}) < 20:
        raise ValueError("Need at least 20 eligible distinct training groups")
    return selected


def _prompt(item):
    return (
        "Write a correct and efficient Triton Python implementation for "
        "this PyTorch programming problem. Output complete Python source "
        "only. Define a module-level @triton.jit kernel and a normal "
        "candidate(...) Python wrapper that actually launches that kernel. "
        "Use PyTorch for allocation, not for the mathematical computation. "
        "Do not use invented Triton APIs. Handle edge cases, shapes, "
        "strides, and masks appropriately. "
        "No Markdown or discussion.\n\n"
        +item["user_task"]
    )


def _plan(samples):
    all_groups={}
    weight_plan={}
    informative=0
    for i,row in enumerate(samples):
        all_groups.setdefault(row.get("example_id", row["group"]), []).append((i, row))
    for group,entries in all_groups.items():
        rows=[{
            "syntax_fingerprint":syntax_fingerprint(
                entry["source"]),
            "reward":{"value":entry["feedback"]["static_proxy_reward"]}
        } for i,entry in entries]
        plan=v2_weight_plan(rows)
        if plan["status"]!="ready":
            continue
        informative+=1
        for index,weight in plan["weights"].items():
            weight_plan[entries[index][0]]=weight
    if informative:
        weight_plan={idx:w/informative for idx,w in weight_plan.items()}
    return weight_plan,informative


def _checkpoint(model, output, batch_no, results):
    folder=output/"adapters"/f"batch-{batch_no:05d}"
    folder.parent.mkdir(exist_ok=True)
    if folder.exists() or folder.is_symlink():
        raise ValueError("Refusing to overwrite completed adapter checkpoint")
    model.save_pretrained(folder,safe_serialization=True)
    record={
        "version":VERSION,
        "batch":batch_no,
        "adapter_sha256":sha(folder/"adapter_model.safetensors"),
        "sample_count":len(results),
        "static_clean_count":sum(x["feedback"]["structurally_clean"]
                                 for x in results),
        "gpu_correctness_verified":False,
        "generated_code_executed":False,
    }
    dump(folder/"record.json",record)
    return folder


def train(dataset, output, *, adapter, checkpoint_path, minutes=180,
          max_tasks=20000,batch_tasks=5,samples_per_task=2,
          max_new_tokens=768,seed=20261111,lr=1e-6):
    if not (5<=minutes<=24*60 and 2<=batch_tasks<=10
            and 2<=samples_per_task<=4 and 1<=max_tasks<=20000
            and 128<=max_new_tokens<=1536 and 1e-7<=lr<=2e-5):
        raise ValueError("Invalid RL experiment bounds")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Output must be new")
    if adapter is None:
        raise ValueError("RL must explicitly pin a previously saved adapter; "
                         "run full-corpus supervised warm-up first")
    adapter=Path(adapter)
    if adapter.is_symlink() or not (adapter/"adapter_model.safetensors").is_file():
        raise ValueError("Missing pinned SFT or earlier adapter safetensors")
    available=candidates(dataset,seed=seed)
    selected=available[:max_tasks]
    start = time.monotonic()
    checkpoint=resolve_checkpoint(checkpoint_path)
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA is required for policy training")
    output.mkdir(exist_ok=False)
    data={
        "version":VERSION,"policy":REWARD_VERSION,
        "status":"running",
        "dataset_manifest_sha256":sha(Path(dataset)/"manifest.json"),
        "checkpoint":checkpoint,
        "initial_adapter":str(adapter.resolve()),
        "initial_adapter_sha256":sha(adapter/"adapter_model.safetensors"),
        "train_problem_groups_available":len({item["group"] for item in available}),
        "unique_groups_selected":len({item["group"] for item in selected}),
        "training_prompts_available":len(available),
        "training_prompts_selected":len(selected),
        "max_new_tokens":max_new_tokens,
        "samples_per_task":samples_per_task,
        "batch_tasks":batch_tasks,
        "walltime_budget_minutes":minutes,
        "seed":seed,"learning_rate":lr,
        "reward_source":"AST_only_STATIC_PROXY",
        "gpu_correctness_reward":None,
        "gpu_performance_reward":None,
        "candidate_source_execution":False,
        "validation_or_test_prompts_used":False,
        "started_utc":datetime.now(timezone.utc).isoformat(),
    }
    dump(output/"manifest.json",data)
    tokenizer,model,loaded=load_model(adapter,checkpoint_path=checkpoint_path)
    if loaded!=checkpoint:
        raise ValueError("Pinned Qwen checkpoint changed")
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
    torch.manual_seed(seed)
    total=0
    updates=0
    total_clean=0
    tested_groups=set()
    prompts_visited = 0
    last_checkpoint=None
    batches=0
    for begin in range(0,len(selected),batch_tasks):
        if batches and time.monotonic()-start >= minutes*60:
            print("RL wall-clock budget reached, stopping after completed batch",flush=True)
            break
        batch=selected[begin:begin+batch_tasks]
        rows=[]
        model.eval()
        model.config.use_cache=True
        for item in batch:
            if (batches or rows) and time.monotonic() - start >= minutes * 60:
                break
            text=_prompt(item)
            prefix=tokenizer.apply_chat_template(
                [{"role":"user","content":text}],
                tokenize=True,add_generation_prompt=True)
            for sample_idx in range(samples_per_task):
                input_ids=torch.tensor([prefix],device="cuda")
                with torch.no_grad():
                    generated=model.generate(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        do_sample=True,temperature=1.0,top_p=1.0,top_k=0,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=tokenizer.eos_token_id)
                tokens=generated[0].tolist()
                raw=tokenizer.decode(tokens[len(prefix):],
                                     skip_special_tokens=True)
                source=extract_source(raw,allow_surrounding_prose=True)
                feedback=assess(source)
                model.config.use_cache=False
                with torch.no_grad():
                    old_nll=float(nll(model,tokens,len(prefix)))
                model.config.use_cache=True
                rows.append({
                    "group":item["group"],
                    "example_id":item["id"],
                    "sample_index":sample_idx+1,
                    "prompt_sha256":hashlib.sha256(text.encode("utf8")).hexdigest(),
                    "tokens":tokens,
                    "prefix_length":len(prefix),
                    "old_nll":old_nll,
                    "source":source,
                    "source_sha256":hashlib.sha256(source.encode("utf8")).hexdigest(),
                    "feedback":feedback,
                    "finished_before_budget":tokens[-1]==tokenizer.eos_token_id,
                })
        if not rows:
            break
        completed_prompts = len(rows) // samples_per_task
        prompts_visited += completed_prompts
        # Persist exact on-policy samples BEFORE updating model; never rerun
        # them as if sampled under an updated policy.
        sample_path=output/f"batch-{batches+1:05d}-samples.json"
        dump(sample_path,{"version":VERSION,
                          "batch":batches+1,
                          "samples":rows,
                          "sample_source_executed":False})
        weights,informative=_plan(rows)
        model.config.use_cache=False
        if weights:
            # The adapter has zero dropout. Keep the sampling forward mode
            # for the differentiated log probabilities as well.
            optimizer.zero_grad(set_to_none=True)
            for idx,weight in weights.items():
                item=rows[idx]
                tokens=item["tokens"]
                prefix_len=item["prefix_length"]
                # One model update for an entire freshly sampled batch:
                # the generated trajectories are on-policy at this point.
                log_loss=nll(model,tokens,prefix_len)
                loss=weight*log_loss
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite REINFORCE objective")
                loss.backward()
            torch.nn.utils.clip_grad_norm_(
                params,1.,error_if_nonfinite=True)
            optimizer.step()
            updates+=1
        model.eval()
        batches+=1
        total+=len(rows)
        total_clean+=sum(item["feedback"]["structurally_clean"]
                         for item in rows)
        tested_groups.update(item["group"] for item in rows)
        last_checkpoint=_checkpoint(model,output,batches,rows)
        event={
            "batch":batches,
            "reward_informative_groups":informative,
            "adapter_updated":bool(weights),
            "trajectories":len(rows),
            "structural_clean":sum(item["feedback"]["structurally_clean"]
                                   for item in rows),
            "adapter":str(last_checkpoint),
            "adapter_sha256":sha(last_checkpoint/"adapter_model.safetensors"),
            "input_source_hashes":[item["source_sha256"] for item in rows],
            "data_correctness_verified":False,
            "output_gpu_executed":False,
        }
        dump(output/f"batch-{batches:05d}-report.json",event)
        print(f"RL batch {batches} tasks={completed_prompts} "
              f"scored={len(rows)} clean={event['structural_clean']} "
              f"update={bool(weights)} elapsed_min="
              f"{(time.monotonic()-start)/60:.1f}",flush=True)
    if last_checkpoint is None:
        raise ValueError("No completed RL batch")
    result={
        **data,
        "status":("completed_selected_problems" if prompts_visited == len(selected)
                  else "partial_walltime_budget"),
        "batches_completed":batches,
        "optimizer_updates":updates,
        "training_groups_visited":len(tested_groups),
        "training_groups_total":data["unique_groups_selected"],
        "training_prompts_visited":prompts_visited,
        "model_generated_trajectories":total,
        "structurally_clean":total_clean,
        "structurally_clean_rate":total_clean/total,
        "final_adapter":str(last_checkpoint),
        "final_adapter_sha256":sha(last_checkpoint/"adapter_model.safetensors"),
        "elapsed_minutes":round((time.monotonic()-start)/60,2),
        "updated_utc":datetime.now(timezone.utc).isoformat(),
        "quality_improvement_proven":False,
        "gpu_correctness_verified":False,
        "performance_verified":False,
        "scientific_limit":"Only AST proxy rewards. No benchmark correctness/performance conclusion.",
    }
    dump(output/"final_report.json",result)
    print(json.dumps({
        "status":result["status"],"batches":batches,"updates":updates,
        "unique_training_groups":len(tested_groups),
        "training_prompts_visited":prompts_visited,
        "static_proxy_trajectories":total,
        "static_clean":total_clean,
        "final_adapter":str(last_checkpoint),
        "GPU_correctness_verified":False,
    },indent=2),flush=True)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run"))
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--adapter",type=Path)
    p.add_argument("--checkpoint",type=Path,
                   default=Path("training/base_checkpoint.json"))
    p.add_argument("--minutes",type=float,default=180)
    p.add_argument("--max-tasks",type=int,default=20000,
                   help="Maximum distinct training prompts to select")
    p.add_argument("--batch-tasks",type=int,default=5)
    p.add_argument("--samples-per-task",type=int,default=2)
    p.add_argument("--max-new-tokens",type=int,default=768)
    p.add_argument("--seed",type=int,default=20261111)
    p.add_argument("--lr",type=float,default=1e-6)
    a=p.parse_args(argv)
    if a.action=="plan":
        prepared=candidates(a.dataset,seed=a.seed)
        print(json.dumps({
            "train_unique_groups":len({item["group"] for item in prepared}),
            "training_prompts_available":len(prepared),
            "training_prompts_selected":min(a.max_tasks,len(prepared)),
            "planned_rollouts":min(a.max_tasks,len(prepared))*a.samples_per_task,
            "gpu_correctness_reward_available":False,
            "generated_source_execution":False,
            "duration_cap_minutes":a.minutes,
        },indent=2))
    else:
        if a.output is None or a.adapter is None:
            p.error("--output and --adapter required to run")
        train(a.dataset,a.output,adapter=a.adapter,
              checkpoint_path=a.checkpoint,minutes=a.minutes,
              max_tasks=a.max_tasks,batch_tasks=a.batch_tasks,
              samples_per_task=a.samples_per_task,
              max_new_tokens=a.max_new_tokens,seed=a.seed,lr=a.lr)


if __name__=="__main__":
    main()

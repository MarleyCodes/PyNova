"""v0.39 matched base vs SFT vs RL generation on newly held-out corpus groups.

All model-generated Python remains inert text. Compare static proxy metrics
only. Do not infer mathematical correctness or GPU speed from AST inspection.
"""
import argparse
import gc
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

from autokernel.ollama import extract_source
from training.rl_pilot import load_model, resolve_checkpoint
from training.v39_corpus import _iterate, verify
from training.v39_reward import assess
from training.v39_rl import _prompt

VERSION="v39_frozen_three_arm_corpus_preflight_v1"
ARMS=("base","sft","rl")
DEFAULT_MAX_NEW_TOKENS = 1024


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _save(path, value):
    path=Path(path)
    if path.exists() or path.is_symlink():
        raise ValueError("Refusing to overwrite evaluation")
    path.write_text(json.dumps(value,indent=2,sort_keys=True,
                               allow_nan=False)+"\n",encoding="utf8")


def _heldouts(dataset,seed=20261111,per_split=12):
    verify(dataset)
    if not 1<=per_split<=64:
        raise ValueError("Held-out tasks per split must be 1-64")
    selected=[]
    training={r["task_group_id"] for r in _iterate(Path(dataset)/"train.jsonl")}
    for split in ("validation","test"):
        chosen={}
        for row in _iterate(Path(dataset)/(split+".jsonl")):
            if row["source"]!="drkernel":
                continue
            group=row["task_group_id"]
            if group in training:
                raise ValueError("Held-out task contamination")
            prompt=row["messages"][0]["content"]
            if isinstance(prompt,str) and 30<=len(prompt)<=30000:
                if group not in chosen or row["id"]<chosen[group]["id"]:
                    chosen[group]={
                        "group":group,"id":row["id"],
                        "user_task":prompt,
                        "split":split,
                    }
        choices=list(chosen.values())
        random.Random(seed+(0 if split=="validation" else 1000)).shuffle(choices)
        if len(choices)<per_split:
            raise ValueError(f"Insufficient DR.Kernel heldouts in {split}: "
                             f"{len(choices)} of {per_split}")
        selected+=choices[:per_split]
    return selected


def _summary(output, trials):
    all_rows=[]
    for path in sorted((output/"records").glob("*.json")):
        all_rows.append(json.loads(path.read_text(encoding="utf8")))
    result={}
    for arm in ARMS:
        rows=[r for r in all_rows if r["arm"]==arm]
        result[arm]={
            "outputs":len(rows),
            "structural_clean":sum(r["static_assessment"]["structurally_clean"]
                                   for r in rows),
            "syntax_valid":sum(r["static_assessment"]["python_syntax"]
                               for r in rows),
            "jit_declared":sum(r["static_assessment"]["triton_jit_declared"]
                               for r in rows),
            "verified_gpu_correct":None,
            "performance":None,
        }
    return {
        "version":VERSION,
        "tasks_expected_per_arm":trials,
        "status":("complete" if all(arm["outputs"] == trials for arm in result.values())
                  else "partial"),
        "models":result,
        "task_alignment":"same held-out prompts, greedy decoding, pinned base",
        "GPU_candidate_execution":False,
        "quality_improvement_demonstrated":False,
        "limitations":"Untrusted task references and no GPU correctness checks; static-only."}


def generate(dataset, output, *, sft_adapter, rl_adapter, checkpoint_path,
             seed=20261111,per_split=12,max_new_tokens=DEFAULT_MAX_NEW_TOKENS):
    if not 128<=max_new_tokens<=2048:
        raise ValueError("Generation token cap must be 128-2048")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Output must be a new directory")
    tasks=_heldouts(dataset,seed=seed,per_split=per_split)
    checkpoint=resolve_checkpoint(checkpoint_path)
    adapters={"base":None,"sft":Path(sft_adapter),"rl":Path(rl_adapter)}
    for arm,adapter in adapters.items():
        if adapter is not None and (
                adapter.is_symlink() or
                not (adapter/"adapter_model.safetensors").is_file()):
            raise ValueError("Invalid adapter: "+arm)
    output.mkdir(exist_ok=False)
    (output/"records").mkdir()
    _save(output/"manifest.json",{
        "version":VERSION,
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "dataset_sha256":_sha(Path(dataset)/"manifest.json"),
        "checkpoint":checkpoint,"seed":seed,"max_new_tokens":max_new_tokens,
        "tasks":[{"group":i["group"],"split":i["split"],"id":i["id"]}
                 for i in tasks],
        "adapters":{k:(
            {"path":str(v.resolve()),
             "sha256":_sha(v/"adapter_model.safetensors")}
            if v is not None else None) for k,v in adapters.items()},
        "generated_code_executed":False,
        "verified_gpu_correctness":False,
    })
    import torch
    for arm,adapter in adapters.items():
        tokenizer,model,loaded=load_model(
            adapter,checkpoint_path=checkpoint_path)
        if loaded!=checkpoint:
            raise ValueError("Frozen model checkpoint mismatch")
        model.eval()
        model.config.use_cache=True
        for index,task in enumerate(tasks):
            prompt=_prompt(task)
            tokens=tokenizer.apply_chat_template(
                [{"role":"user","content":prompt}],
                tokenize=True,add_generation_prompt=True,
                return_tensors="pt").to("cuda")
            with torch.inference_mode():
                ids=model.generate(
                    input_ids=tokens,
                    attention_mask=torch.ones_like(tokens),
                    do_sample=False,num_beams=1,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id)
            response=tokenizer.decode(
                ids[0,tokens.shape[-1]:].tolist(),
                skip_special_tokens=True)
            source=extract_source(response,allow_surrounding_prose=True)
            record={
                "version":VERSION,"arm":arm,
                "split":task["split"],"task_group_id":task["group"],
                "example_id":task["id"],
                "prompt_sha256":hashlib.sha256(prompt.encode("utf8")).hexdigest(),
                "source_sha256":hashlib.sha256(source.encode("utf8")).hexdigest(),
                "source":source,
                "static_assessment":assess(source),
                "GPU_correctness":"not_tested",
                "GPU_performance":"not_measured",
                "generated_code_executed":False,
            }
            _save(output/"records"/f"{arm}-{index:03d}.json",record)
            print(f"{arm} heldout {index+1}/{len(tasks)} "
                  f"clean={record['static_assessment']['structurally_clean']}",
                  flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    summary=_summary(output,len(tasks))
    _save(output/"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("plan","generate","report"))
    p.add_argument("--dataset",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--sft-adapter",type=Path)
    p.add_argument("--rl-adapter",type=Path)
    p.add_argument("--checkpoint",type=Path,default=Path("training/base_checkpoint.json"))
    p.add_argument("--seed",type=int,default=20261111)
    p.add_argument("--per-split",type=int,default=12)
    p.add_argument("--max-new-tokens",type=int,default=DEFAULT_MAX_NEW_TOKENS)
    a=p.parse_args(argv)
    if a.command=="report":
        if not a.output:p.error("--output required")
        manifest=json.loads((a.output/"manifest.json").read_text())
        print(json.dumps(_summary(a.output,len(manifest["tasks"])),indent=2))
        return
    if not a.dataset:
        p.error("--dataset required")
    if a.command=="plan":
        tasks=_heldouts(a.dataset,seed=a.seed,per_split=a.per_split)
        print(json.dumps({
            "heldout_tasks":len(tasks),"splits":{
                s:sum(t["split"]==s for t in tasks)
                for s in ("validation","test")},
            "arms":ARMS,"generated_kernels_executed":False,
            "validity":"Only source-level structural feedback"
        },indent=2))
        return
    if a.output is None or a.sft_adapter is None or a.rl_adapter is None:
        p.error("generate requires --output, --sft-adapter and --rl-adapter")
    generate(a.dataset,a.output,sft_adapter=a.sft_adapter,
             rl_adapter=a.rl_adapter,checkpoint_path=a.checkpoint,
             seed=a.seed,per_split=a.per_split,max_new_tokens=a.max_new_tokens)


if __name__=="__main__":
    main()

"""Matched frozen held-out before/after generation for overnight v0.38.

No generated code is imported, compiled, approved or run on CPU/GPU.
This is an AST/structural comparison, NOT a correctness measurement.
The output deliberately follows the frozen v0.35 replay format so v0.36/v0.37
can later prepare HUMAN-reviewed GPU correctness requests for BOTH arms.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from autokernel.general_validation import validate_general
from autokernel.task_catalog import BY_ID, RESERVED_RL_HOLDOUT
from training.v35_compare import (
    PRIMARY_TASKS, prompt_for, extract_source, review_static)
from training.rl_pilot import resolve_checkpoint
from training.v38_overnight import report

VERSION="v38_matched_heldout_generation_v1"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, value):
    path=Path(path)
    with path.open("x", encoding="utf8") as handle:
        json.dump(value,handle,indent=2,sort_keys=True,allow_nan=False)
        handle.write("\n")


def _checks(run_dir, checkpoint_path):
    progress=report(run_dir)
    if progress["status"]!="completed":
        raise ValueError("Only fully completed RL experiments can be compared")
    from training.v38_overnight import _read
    manifest=_read(run_dir/"manifest.json")
    checkpoint=resolve_checkpoint(checkpoint_path)
    if checkpoint != manifest["checkpoint"]:
        raise ValueError("Pinned base checkpoint differs from training")
    adapter=Path(progress["final_adapter"])
    if (adapter.is_symlink()
            or not (adapter/"adapter_model.safetensors").is_file()
            or not (adapter/"adapter_config.json").is_file()):
        raise ValueError("Missing completed final adapter")
    if any(BY_ID[t].split == "train" for t in PRIMARY_TASKS):
        raise AssertionError("Evaluation tasks contaminated by train split")
    if len(PRIMARY_TASKS)!=len(set(PRIMARY_TASKS)):
        raise AssertionError("Duplicate held-out task")
    return progress,manifest,checkpoint,adapter


def _record(output, task_id, model, raw, generated_tokens,
            finished):
    source, parse_status=extract_source(raw)
    folder=output/"outputs"/task_id/model
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"response.txt").write_text(raw,encoding="utf8")
    (folder/"candidate.py").write_text(source,encoding="utf8")
    prior=review_static(source, task_id)
    general=validate_general(source,task_id)
    row={
        "task":task_id,"model":model,
        "split":BY_ID[task_id].split,
        "generated_tokens":generated_tokens,
        "finished_before_token_budget":bool(finished),
        "code_extraction":parse_status,
        "static":prior,
        "general_preflight":general,
        "source_sha256":_sha(source.encode("utf8")),
        "gpu_correctness":"not_tested",
        "gpu_performance":"not_measured",
        "training_eligible":False,
    }
    _write(folder/"result.json",row)
    return row


def _summary(output):
    rows=[]
    for path in sorted((output/"outputs").glob("*/*/result.json")):
        rows.append(json.loads(path.read_text(encoding="utf8")))
    models={}
    for model in ("base","adapted"):
        subset=[r for r in rows if r["model"]==model]
        models[model]={
            "generated":len(subset),
            "review_eligible":sum(r["general_preflight"]["review_eligible"]
                                  for r in subset),
            "structurally_gpu_reviewable":sum(
                r["general_preflight"]["review_eligible"]
                and r["general_preflight"]["triton_evidence"]
                and r["finished_before_token_budget"]
                for r in subset),
            "verified_gpu_correct":0,
        }
    return {
        "version":VERSION, "models":models,
        "comparability":"same pinned checkpoint, prompt and greedy decoding",
        "gpu_correctness_verified":False,
        "speed_improvement_verified":False,
        "source_code_executed":False,
        "trained_model_improvement_demonstrated":False,
        "note":"Static general validator results only. Compare actual GPU "
               "correctness after separate source review and manual execution.",
    }


def generate(run_dir, output, *,checkpoint_path,max_new_tokens=1536,seed=20261111):
    if not 128<=max_new_tokens<=2048:
        raise ValueError("Generation tokens must be 128-2048")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Held-out output must be a new directory")
    progress,train_manifest,checkpoint,adapter=_checks(run_dir,checkpoint_path)
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device required")
    torch.manual_seed(seed)
    tokenizer=AutoTokenizer.from_pretrained(
        checkpoint["snapshot"],local_files_only=True,trust_remote_code=False)
    config=BitsAndBytesConfig(
        load_in_4bit=True,bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    base=AutoModelForCausalLM.from_pretrained(
        checkpoint["snapshot"],local_files_only=True,trust_remote_code=False,
        quantization_config=config,device_map={"":0},
        dtype=torch.bfloat16,attn_implementation="sdpa")
    base.eval()
    output.mkdir()
    manifest={
        "version":"v35_base_adapter_generation_v1",
        "source_v38":VERSION,
        "task_ids":list(PRIMARY_TASKS),
        "generated_utc":datetime.now(timezone.utc).isoformat(),
        "base_checkpoint":checkpoint,
        "training_manifest_sha256":_sha(
            (run_dir/"manifest.json").read_bytes()),
        "adapter_sha256":_sha((adapter/"adapter_model.safetensors").read_bytes()),
        "generation_seed":seed,
        "max_new_tokens":max_new_tokens,
        "source_code_executed":False,
        "gpu_correctness_verified":False,
        "reason":"matched held-out generation for manual GPU evaluation",
    }
    _write(output/"manifest.json",manifest)
    for name in ("base","adapted"):
        model=base if name=="base" else PeftModel.from_pretrained(
            base,str(adapter),is_trainable=False)
        model.eval()
        for task_id in PRIMARY_TASKS:
            prompt=prompt_for(BY_ID[task_id])
            folder=output/"prompts"
            folder.mkdir(exist_ok=True)
            if name=="base":
                (folder/(task_id+".txt")).write_text(prompt+"\n",encoding="utf8")
            input_ids=tokenizer.apply_chat_template(
                [{"role":"user","content":prompt}],tokenize=True,
                add_generation_prompt=True,return_tensors="pt").to("cuda")
            with torch.inference_mode():
                ids=model.generate(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    do_sample=False,num_beams=1,max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id)
            tokens=ids[0,input_ids.shape[-1]:].tolist()
            terminated=bool(tokens) and tokens[-1]==tokenizer.eos_token_id
            raw=tokenizer.decode(tokens,skip_special_tokens=True)
            result=_record(output,task_id,name,raw,len(tokens),terminated)
            summary=_summary(output)
            path=output/"summary.json"
            path.write_text(json.dumps(summary,indent=2,sort_keys=True,
                                       allow_nan=False)+"\n",encoding="utf8")
            print(f"{name} {task_id}: general_review="
                  f"{result['general_preflight']['review_eligible']} "
                  f"JIT={result['general_preflight']['triton_evidence']}",
                  flush=True)
        if name=="base":
            # Prevent previous model from being accidentally compared after
            # adapter loading changes its parent model in-place.
            pass
    print("Held-out result:",output/"summary.json")
    print("No correctness verified; prepare manual review with:")
    print("python -m training.v36_revalidate",output,"--prepare-review")


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("generate","report"))
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--checkpoint",type=Path,
                   default=Path("training/base_checkpoint.json"))
    p.add_argument("--max-new-tokens",type=int,default=1536)
    p.add_argument("--seed",type=int,default=20261111)
    a=p.parse_args(argv)
    out=a.output or a.run_dir/"heldout-comparison"
    if a.command=="generate":
        generate(a.run_dir,out,checkpoint_path=a.checkpoint,
                 max_new_tokens=a.max_new_tokens,seed=a.seed)
    else:
        print(json.dumps(_summary(out),indent=2))


if __name__=="__main__":
    main()

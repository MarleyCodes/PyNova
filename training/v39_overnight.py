"""v0.39 full downloaded-corpus overnight driver.

CPU audit -> leak-aware re-split -> Qwen DR.Kernel SFT -> fresh on-policy
static-proxy RL -> frozen held-out three-arm structural comparison.
Uses local CUDA ONLY for Qwen weights/gradients. Never executes external code.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from training.rl_pilot import resolve_checkpoint
from training.v39_compare import ARMS, DEFAULT_MAX_NEW_TOKENS, _heldouts
from training.v39_corpus import _cli_progress, discover, prepare, verify
from training.v39_rl import candidates

VERSION="v39_full_corpus_overnight_v1"
ROOT=Path("training/v39-runs")
HOLDOUT_TOKENS_PER_SECOND = 12


def _read(path):
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing report: "+str(path))
    return json.loads(path.read_text(encoding="utf8"))


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save(path,record):
    path=Path(path)
    with path.open("x",encoding="utf8") as handle:
        json.dump(record,handle,indent=2,sort_keys=True,allow_nan=False)
        handle.write("\n")


def status(run_dir):
    run_dir=Path(run_dir)
    manifest=_read(run_dir/"manifest.json")
    if manifest.get("version")!=VERSION:
        raise ValueError("Unrecognized full-corpus run")
    result={
        "version":VERSION,
        "run_dir":str(run_dir),
        "dataset_audited":(run_dir/"corpus/manifest.json").is_file(),
        "sft_status":"not_started",
        "rl_status":"not_started",
        "heldout_comparison":"not_started",
        "verified_GPU_correctness":False,
        "verified_GPU_performance":False,
        "all_generated_code_executed":False,
        "generated_code_executed":False,
    }
    if (run_dir/"corpus/manifest.json").is_file():
        data=verify(run_dir/"corpus")
        result["downloaded_records"]=data["verified_source_record_count"]
        result["source_counts"]=data["quality_counts"]
        result["split_counts"]={
            x:data["splits"][x]["examples"]
            for x in ("train","validation","test")}
        result["drkernel_eligible_training"]=data["splits"]["train"]["drkernel_sft_eligible"]
    if (run_dir/"sft/report.json").is_file():
        report=_read(run_dir/"sft/report.json")
        result["sft_status"]=report["status"]
        result["sft_examples_seen"]=report.get("training_examples_observed")
        result["sft_steps"]=report.get("completed_optimizer_steps")
        result["sft_base_validation_nll"]=report.get("initial_validation_nll")
        result["sft_final_validation_nll"]=report.get("final_validation_nll")
    if (run_dir/"rl/final_report.json").is_file():
        report=_read(run_dir/"rl/final_report.json")
        result["rl_status"]=report["status"]
        result["rl_training_groups"]=report["training_groups_visited"]
        result["rl_training_prompts_visited"]=report.get("training_prompts_visited")
        result["rl_training_prompts_available"]=report.get("training_prompts_available")
        result["rl_trajectories"]=report["model_generated_trajectories"]
        result["rl_updates"]=report["optimizer_updates"]
    if (run_dir/"heldout/summary.json").is_file():
        result["heldout_comparison"]=_read(run_dir/"heldout/summary.json")
    result["note"]="Structural and SFT-loss evidence only; no verified GPU correctness."
    return result


def _phase(run_dir, label, command, deadline):
    remaining=deadline-time.monotonic()
    if remaining<60:
        raise TimeoutError("Global overnight wall-time budget exhausted")
    log=run_dir/"night.log"
    print(f"[{label}] starting | global remaining={remaining/60:.1f}min",
          flush=True)
    with log.open("a",encoding="utf8") as handle:
        handle.write("\n"+datetime.now(timezone.utc).isoformat()+
                     f" | {label} | "+ " ".join(command)+"\n")
        handle.flush()
        process=subprocess.Popen(
            command,stdout=handle,stderr=subprocess.STDOUT,
            env={**os.environ,"PYTHONUNBUFFERED":"1"},
            start_new_session=(os.name=="posix"))
        try:
            code=process.wait(timeout=remaining)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            if os.name=="posix":
                os.killpg(process.pid,signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=12)
            except subprocess.TimeoutExpired:
                if os.name=="posix":
                    os.killpg(process.pid,signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise TimeoutError(f"{label} hit global time budget; "
                               "inspect night.log and completed checkpoint") from exc
        if code:
            raise RuntimeError(f"{label} failed with exit={code}. "
                               f"Inspect {log} for the actual error.")
    print(f"[{label}] finished | elapsed log: {log}",flush=True)


def _check_runtime(checkpoint):
    resolve_checkpoint(checkpoint)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    import bitsandbytes

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for QLoRA warm-up and REINFORCE")


def run(*,hours=10,seed=20261111,checkpoint="training/base_checkpoint.json",
        source=None,output=None,acknowledge_unverified=False,
        sft_fraction=.65,sft_max_steps=2000,sft_max_tokens=2048,
        rl_max_tasks=20000,heldout_per_split=12):
    if not acknowledge_unverified:
        raise ValueError("Explicit --acknowledge-unverified-data required: "
                         "upstream reference correctness and license claims "
                         "have NOT been independently audited.")
    if (not 1<=hours<=24 or not .3<=sft_fraction<=.85
            or not 10<=sft_max_steps<=10000
            or not 512<=sft_max_tokens<=4096
            or not 1<=rl_max_tasks<=20000 or not 1<=heldout_per_split<=64):
        raise ValueError("Invalid GPU training resource budget")
    source=Path(source) if source else discover()
    original=_read(source/"manifest.json")
    if original.get("source_raw_limit") != 0:
        raise ValueError("Only full, unlimited v0.34 downloads are accepted")
    if set(original.get("sources",[])) != {"drkernel","sakana_cuda"}:
        raise ValueError("Expected complete two-source downloaded corpus")
    _check_runtime(checkpoint)
    run_dir=Path(output) if output else ROOT/(
        "full-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if run_dir.exists() or run_dir.is_symlink():
        raise ValueError("Full-corpus experiment output already exists")
    run_dir.parent.mkdir(parents=True,exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    begun=time.monotonic()
    deadline=begun+hours*3600
    manifest={
        "version":VERSION,"source_path":str(source.resolve()),
        "source_manifest_sha256":_sha(source/"manifest.json"),
        "pinned_checkpoint_path":str(Path(checkpoint).resolve()),
        "hours":hours,"seed":seed,"SFT_budget_fraction":sft_fraction,
        "SFT_max_optimizer_steps":sft_max_steps,
        "SFT_max_tokens":sft_max_tokens,
        "RL_max_training_prompts":rl_max_tasks,
        "heldout_per_split":heldout_per_split,
        "GPU_generated_code_execution":"PROHIBITED",
        "data_gpu_correctness_verification":"NOT_AVAILABLE",
        "external_code_license_validation":"OPERATOR_ACKNOWLEDGED_UNVERIFIED",
        "started_utc":datetime.now(timezone.utc).isoformat(),
    }
    _save(run_dir/"manifest.json",manifest)
    # This audit is CPU only. A failed audit prevents GPU training.
    prepared=prepare(source,run_dir/"corpus",seed=seed,progress=_cli_progress)
    available = candidates(run_dir / "corpus", seed=seed)
    _heldouts(run_dir / "corpus", seed=seed, per_split=heldout_per_split)
    if (prepared["splits"]["train"]["drkernel_sft_eligible"]<30
            or prepared["splits"]["validation"]["drkernel_sft_eligible"]<4):
        raise ValueError("Not enough verified-manifest DR.Kernel SFT examples")
    print("AUDIT:",json.dumps({
        "downloaded_records":prepared["verified_source_record_count"],
        "distinct_reference_groups":prepared["unique_original_reference_task_groups"],
        "reclustered_groups":prepared["conservative_connected_task_groups"],
        "train":prepared["splits"]["train"],
        "validation":prepared["splits"]["validation"],
        "test":prepared["splits"]["test"],
        "quality":prepared["quality_counts"],
        "RL_training_prompts_available":len(available),
    },indent=2),flush=True)
    # Budget splits are deliberate. If SFT finishes early, RL consumes
    # remaining time; reserve a small matched held-out evaluation window.
    # Allow for all three model loads and full-length generations. Short
    # runs still reserve enough of the budget to attempt the training stages.
    holdout_tokens = 2 * heldout_per_split * len(ARMS) * DEFAULT_MAX_NEW_TOKENS
    holdout_reserve = min(hours * 60 * .45,
                          5 + holdout_tokens / (60 * HOLDOUT_TOKENS_PER_SECOND))
    # Leave room for SFT finalization and the last RL prompt/checkpoint.
    sft_minutes = min(hours * 60 * sft_fraction,
                      (deadline - time.monotonic()) / 60 - holdout_reserve - 20)
    if sft_minutes < 5:
        raise TimeoutError("Insufficient time after audit for all training phases")
    sft_command=[
        sys.executable,"-u","-m","training.v39_sft","train",
        "--dataset",str(run_dir/"corpus"),
        "--output",str(run_dir/"sft"),
        "--checkpoint",str(checkpoint),
        "--minutes",str(sft_minutes),
        "--steps",str(sft_max_steps),
        "--max-tokens",str(sft_max_tokens),
        "--seed",str(seed),
        "--acknowledge-unverified-data"]
    _phase(run_dir,"SFT",sft_command,deadline)
    sft=_read(run_dir/"sft/report.json")
    if (sft["status"] not in ("complete","partial_time_budget")
            or _sha(run_dir/"sft/adapter/adapter_model.safetensors")!=sft["adapter_sha256"]):
        raise ValueError("SFT adapter missing or integrity invalid")
    remaining=(deadline-time.monotonic())/60
    rl_minutes = remaining - holdout_reserve - 5
    if rl_minutes < 5:
        raise TimeoutError(f"Insufficient time for RL and held-out comparison; "
                           f"SFT adapter preserved in {run_dir}")
    rl_command=[
        sys.executable,"-u","-m","training.v39_rl","run",
        "--dataset",str(run_dir/"corpus"),
        "--output",str(run_dir/"rl"),
        "--adapter",str(run_dir/"sft/adapter"),
        "--checkpoint",str(checkpoint),
        "--minutes",str(rl_minutes),
        "--max-tasks",str(rl_max_tasks),
        "--seed",str(seed)]
    _phase(run_dir,"ON_POLICY_RL_STATIC_PROXY",rl_command,deadline)
    rl=_read(run_dir/"rl/final_report.json")
    final_weights = Path(rl["final_adapter"]) / "adapter_model.safetensors"
    if (rl["gpu_correctness_reward"] is not None
            or not final_weights.is_file()
            or _sha(final_weights) != rl["final_adapter_sha256"]):
        raise ValueError("RL adapter integrity check failed or report declares GPU correctness")
    eval_command=[
        sys.executable,"-u","-m","training.v39_compare","generate",
        "--dataset",str(run_dir/"corpus"),
        "--output",str(run_dir/"heldout"),
        "--sft-adapter",str(run_dir/"sft/adapter"),
        "--rl-adapter",rl["final_adapter"],
        "--checkpoint",str(checkpoint),
        "--per-split",str(heldout_per_split),
        "--seed",str(seed)]
    _phase(run_dir,"MATCHED_HELDOUT_STATIC_ONLY",eval_command,deadline)
    print(json.dumps(status(run_dir),indent=2),flush=True)
    print("Log:",run_dir/"night.log",flush=True)
    return run_dir


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","status"))
    p.add_argument("--hours",type=float,default=10)
    p.add_argument("--run-dir",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--checkpoint",type=Path,
                   default=Path("training/base_checkpoint.json"))
    p.add_argument("--seed",type=int,default=20261111)
    p.add_argument("--sft-fraction",type=float,default=.65)
    p.add_argument("--sft-steps",type=int,default=2000)
    p.add_argument("--sft-max-tokens",type=int,default=2048)
    p.add_argument("--rl-max-tasks",type=int,default=20000)
    p.add_argument("--heldout-per-split",type=int,default=12)
    p.add_argument("--acknowledge-unverified-data",action="store_true")
    a=p.parse_args(argv)
    if a.action=="status":
        if a.run_dir is None:p.error("--run-dir required for status")
        print(json.dumps(status(a.run_dir),indent=2))
    else:
        run(hours=a.hours,seed=a.seed,source=a.source,output=a.run_dir,
            checkpoint=a.checkpoint,sft_fraction=a.sft_fraction,
            sft_max_steps=a.sft_steps,sft_max_tokens=a.sft_max_tokens,
            rl_max_tasks=a.rl_max_tasks,
            heldout_per_split=a.heldout_per_split,
            acknowledge_unverified=a.acknowledge_unverified_data)


if __name__=="__main__":
    main()

"""Bounded on-policy REINFORCE pilot: rollout -> reviewed GPU evaluation -> reward -> one update.

Candidate source is never imported here. Evaluations run only through the
existing approval-gated GPU runner. This is not an unattended execution loop.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from autokernel.approval import inspect, verify
from autokernel.ollama import extract_source
from autokernel.records import candidate_record, register_candidate, register_evaluation_request
from autokernel.static import validate
from autokernel.task_catalog import SUM_TASK, BY_ID
from autokernel.rl_reward import reward, VERSION

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def load_model(adapter=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
    torch.manual_seed(42)
    checkpoint = json.loads((ROOT / "training/base_checkpoint.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(checkpoint["snapshot"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0}, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16,
            lora_dropout=0., target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM", bias="none"))
    return tokenizer, model, checkpoint


def nll(model, tokens, prompt_length):
    import torch
    ids = torch.tensor([tokens], device="cuda")
    labels = ids.clone()
    labels[:, :prompt_length] = -100
    return model(input_ids=ids, labels=labels).loss * (len(tokens) - prompt_length)


def rollout(output, parent, samples, adapter=None):
    import torch
    if not 1 <= samples <= 4:
        raise ValueError("Pilot supports 1-4 samples")
    d = inspect(parent)
    verify(parent)
    if d["request"]["task_id"] != SUM_TASK or BY_ID[SUM_TASK].split != "train":
        raise ValueError("Training reduction reference required")
    output.mkdir(parents=True, exist_ok=False)
    tokenizer, model, checkpoint = load_model(adapter)
    model.save_pretrained(output / "initial_adapter", safe_serialization=True)
    model.eval()
    model.config.use_cache = True
    prompt = ("Optimize this float32 CUDA row-sum kernel. Return complete Python source only. "
              "Preserve candidate(x), empty rows, masks and arbitrary tensor strides. "
              "Use only torch, triton and triton.language imports. Make one modest "
              "optimization to the implementation below; do not call external code. "
              "Evaluation uses the reduction-train-v2 training workloads.\n\n" + d["source"])
    prefix = tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                                          tokenize=True, add_generation_prompt=True)
    data = {"algorithm":"single_step_on_policy_reinforce", "task_id":SUM_TASK,
            "reward_version":VERSION, "checkpoint":checkpoint,
            "reference_run":str(d["run_dir"]), "reference_sha256":d["sha256"],
            "prompt":prompt, "prompt_ids":prefix, "sampling":{"temperature":1.0,
            "top_p":1.0, "top_k":0, "max_new_tokens":1024, "seed":42}, "samples":[]}
    for i in range(samples):
        ids = torch.tensor([prefix],device="cuda")
        with torch.no_grad():
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                temperature=1., top_p=1., top_k=0, max_new_tokens=1024,
                pad_token_id=tokenizer.eos_token_id)
        tokens = generated[0].tolist()
        response = tokenizer.decode(tokens[len(prefix):], skip_special_tokens=True)
        source = extract_source(response, allow_surrounding_prose=True)
        issues = validate(source)
        folder = Path(tempfile.mkdtemp(prefix="run-", dir=ROOT/"autokernel_runs"))
        (folder/"attempt-001.py").write_text(source)
        (folder/"attempt-001.response.txt").write_text(response)
        (folder/"attempt-001.prompt.txt").write_text(prompt)
        entry = candidate_record(run_dir=folder, attempt=1, snapshot="attempt-001.py",
            source=source, issues=issues, model=checkpoint["model"], seeded=False,
            prompt_file="attempt-001.prompt.txt", response_file="attempt-001.response.txt",
            task_id=SUM_TASK)
        register_candidate(folder, entry)
        if not issues:
            register_evaluation_request(folder, entry)
        write(folder/"lineage.json", {"record_type":"optimization_lineage",
            "task_id":SUM_TASK, "parent_run_id":d["run_dir"].name,
            "parent_sha256":d["sha256"], "optimization_method":"on_policy_rl_rollout"})
        model.config.use_cache = False
        with torch.no_grad():
            old_nll = float(nll(model, tokens, len(prefix)))
        model.config.use_cache = True
        data["samples"].append({"run_dir":str(folder), "source_sha256":entry["source_sha256"],
            "tokens":tokens, "old_nll":old_nll, "static_failed":bool(issues),
            "issues":[x.code for x in issues], "truncated":tokens[-1]!=tokenizer.eos_token_id})
        print("Sample",i,folder.name,"static",not issues,"tokens",len(tokens)-len(prefix),flush=True)
    data["initial_adapter_sha256"] = digest(output/"initial_adapter/adapter_model.safetensors")
    write(output/"rollout.json",data)


def _record_fingerprint(row):
    """Hash the entire trusted host record, not just timestamp or success flag."""
    return hashlib.sha256(json.dumps(
        row, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")).hexdigest()


def _recorded_sessions(data, sample):
    """Read only evaluations belonging to this exact rollout action."""
    folder = Path(sample["run_dir"])
    path = folder / "experiment_records.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [row for row in rows if
            row.get("record_type") == "paired_container_candidate_evaluation"
            and row.get("child_run_id") == folder.name
            and row.get("child_sha256") == sample["source_sha256"]
            and row.get("parent_run_id") == Path(data["reference_run"]).name
            and row.get("parent_sha256") == data["reference_sha256"]
            and row.get("benchmark_profile") == "reduction-train-v2"]


def _receipt(output, data):
    """Validate recorded run identities and bind evidence to this rollout."""
    path = output / "evaluation.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Evaluation receipt missing; GPU evaluation phase required")
    receipt = json.loads(path.read_text())
    if receipt.get("rollout_sha256") != digest(output / "rollout.json"):
        raise ValueError("Evaluation receipt belongs to a different rollout")
    items = receipt.get("samples")
    if not isinstance(items, list) or len(items) != len(data["samples"]):
        raise ValueError("Evaluation receipt sample coverage mismatch")
    for item, sample in zip(items, data["samples"]):
        if (item.get("run_dir") != sample["run_dir"]
                or item.get("source_sha256") != sample["source_sha256"]):
            raise ValueError("Evaluation receipt source identity mismatch")
        sessions = item.get("sessions")
        if not isinstance(sessions, list) or len(sessions) > 2:
            raise ValueError("Invalid evaluation receipt sessions")
        records = _recorded_sessions(data, sample)
        # Exact session identity, including status. No unrelated/extra records
        # may silently contribute to the RL objective.
        expected = [(row.get("timestamp"), row.get("status"),
                     row.get("record_sha256")) for row in sessions]
        actual = [(row.get("timestamp"), row.get("status"),
                   _record_fingerprint(row)) for row in records]
        if sample["static_failed"]:
            if expected or actual:
                raise ValueError("Statically rejected source must not have GPU sessions")
        elif expected != actual:
            raise ValueError("Evaluation receipt does not match actual paired records")
    return receipt


def _save_receipt(path, receipt):
    """Replace only an existing regular receipt, or create it exclusively."""
    if path.is_symlink():
        raise ValueError("Evaluation receipt symlink refused")
    pending = path.with_suffix(".pending")
    if pending.exists() or pending.is_symlink():
        raise ValueError("Stale evaluation receipt pending file")
    try:
        write(pending, receipt)
        pending.replace(path)
    finally:
        if pending.exists():
            pending.unlink()


def evaluate(output, acknowledged):
    """One manually authorized GPU session per valid candidate and invocation.

    Repeat in a separate operator invocation. Two back-to-back launches do
    not establish independent replication of clock/thermal conditions.
    """
    from autokernel.paired_runner import execute_pair
    if not acknowledged:
        raise ValueError("GPU-container-risk acknowledgement is required")
    data = json.loads((output / "rollout.json").read_text())
    path = output / "evaluation.json"
    if path.exists() or path.is_symlink():
        receipt = _receipt(output, data)
    else:
        receipt = {"rollout_sha256": digest(output / "rollout.json"),
                   "samples": [{"run_dir": sample["run_dir"],
                                "source_sha256": sample["source_sha256"],
                                "sessions": []} for sample in data["samples"]]}
    # Preflight all sources and the original approved reference.
    if verify(data["reference_run"])["source_sha256"] != data["reference_sha256"]:
        raise ValueError("Reference approval identity changed")
    for sample in data["samples"]:
        folder = Path(sample["run_dir"])
        if digest(folder / "attempt-001.py") != sample["source_sha256"]:
            raise ValueError("Source changed")
        if bool(validate((folder / "attempt-001.py").read_text())) != sample["static_failed"]:
            raise ValueError("Static validation changed")
        if not sample["static_failed"]:
            if verify(folder)["source_sha256"] != sample["source_sha256"]:
                raise ValueError("Exact source approval required")
    if all(sample["static_failed"] or len(item["sessions"]) == 2
           for sample, item in zip(data["samples"], receipt["samples"])):
        if not path.exists() and all(sample["static_failed"] for sample in data["samples"]):
            _save_receipt(path, receipt)
            print(json.dumps(receipt, indent=2))
            return
        raise ValueError("All evaluated or rejected; no GPU sessions remaining")
    # No automatic second session; the operator invokes this phase again later.
    # Persist each completed session before continuing, including failures.
    for sample, item in zip(data["samples"], receipt["samples"]):
        if sample["static_failed"] or len(item["sessions"]) >= 2:
            continue
        result = execute_pair(Path(data["reference_run"]), Path(sample["run_dir"]),
            parent_sha256=data["reference_sha256"], child_sha256=sample["source_sha256"],
            acknowledged=True, timeout=900, benchmark_profile="reduction-train-v2")
        item["sessions"].append({"timestamp": result["timestamp"],
                                 "status": result["status"],
                                 "record_sha256": _record_fingerprint(result)})
        _save_receipt(path, receipt)
    if not path.exists():
        _save_receipt(path, receipt)
    print(json.dumps(receipt, indent=2))


def score(output):
    data = json.loads((output / "rollout.json").read_text())
    receipt = _receipt(output, data)
    if any(not sample["static_failed"] and len(item["sessions"]) != 2
           for sample, item in zip(data["samples"], receipt["samples"])):
        raise ValueError("Complete two separately initiated GPU sessions before scoring")
    result = {"reward_version": VERSION, "rollout_sha256": digest(output / "rollout.json"),
              "evaluation_sha256": digest(output / "evaluation.json"),
              "experimental_only": True, "samples": []}
    for sample in data["samples"]:
        folder = Path(sample["run_dir"])
        source = (folder / "attempt-001.py").read_text()
        if digest(folder / "attempt-001.py") != sample["source_sha256"]:
            raise ValueError("Changed rollout source")
        failed = bool(validate(source))
        if failed != sample["static_failed"]:
            raise ValueError("Static status changed")
        sessions = []
        if not failed:
            verify(folder)
            sessions = _recorded_sessions(data, sample)
        value = reward(sessions, parent_hash=data["reference_sha256"],
                       child_hash=sample["source_sha256"], static_failed=failed)
        result["samples"].append({
            "run_dir": str(folder), "reward": value,
            "evidence_sha256": digest(folder / "experiment_records.jsonl")
                if (folder / "experiment_records.jsonl").exists() else None})
    write(output / "rewards.json", result)
    print(json.dumps(result, indent=2))

def update(output):
    import torch
    from peft import get_peft_model_state_dict, PeftModel
    data = json.loads((output/"rollout.json").read_text())
    rewards = json.loads((output/"rewards.json").read_text())
    if rewards["rollout_sha256"] != digest(output/"rollout.json") or data["reward_version"] != VERSION:
        raise ValueError("Rollout identity changed")
    receipt = _receipt(output, data)
    if rewards.get("evaluation_sha256") != digest(output / "evaluation.json"):
        raise ValueError("Evaluation evidence changed after scoring")
    if digest(output/"initial_adapter/adapter_model.safetensors") != data["initial_adapter_sha256"]:
        raise ValueError("Policy changed")
    if (output/"updated_adapter").exists() or (output/"update_report.json").exists():
        raise ValueError("This batch already has an update; collect fresh on-policy samples")
    if len(rewards["samples"]) != len(data["samples"]):
        raise ValueError("Reward coverage mismatch")
    if data["task_id"] != SUM_TASK or BY_ID[SUM_TASK].split != "train":
        raise ValueError("Only training-task rollouts are allowed")
    for sample, item in zip(data["samples"], rewards["samples"]):
        folder = Path(sample["run_dir"])
        if item["run_dir"] != sample["run_dir"] or digest(folder/"attempt-001.py") != sample["source_sha256"]:
            raise ValueError("Reward action identity changed")
        failed = bool(validate((folder/"attempt-001.py").read_text()))
        sessions = []
        if not failed:
            verify(folder)
            sessions = _recorded_sessions(data, sample)
        recomputed = reward(sessions, parent_hash=data["reference_sha256"],
                            child_hash=sample["source_sha256"], static_failed=failed)
        if recomputed != item["reward"]:
            raise ValueError("Reward differs from current evidence")
    if any(not sample["static_failed"] and len(item["sessions"]) != 2
           for sample, item in zip(data["samples"], receipt["samples"])):
        raise ValueError("Incomplete GPU evaluation receipt")
    selected = [(s,r) for s,r in zip(data["samples"], rewards["samples"])
                if r["reward"]["value"] is not None]
    if not selected:
        write(output/"update_report.json",{"status":"skipped","reason":"all rewards abstained"})
        return
    tokenizer, model, checkpoint = load_model(output/"initial_adapter")
    if checkpoint != data["checkpoint"]:
        raise ValueError("Base checkpoint changed")
    model.config.use_cache = False
    before = {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-6, weight_decay=0.)
    optimizer.zero_grad(set_to_none=True)
    losses=[]
    for sample, item in selected:
        if item["run_dir"] != sample["run_dir"]:
            raise ValueError("Reward assigned to wrong action")
        folder=Path(sample["run_dir"])
        if digest(folder/"attempt-001.py") != sample["source_sha256"]:
            raise ValueError("Source changed after reward")
        if item["evidence_sha256"] is not None and digest(folder/"experiment_records.jsonl") != item["evidence_sha256"]:
            raise ValueError("Evidence changed after reward")
        tokens=sample["tokens"]; prefix=data["prompt_ids"]
        if tokens[:len(prefix)] != prefix or len(tokens)<=len(prefix):
            raise ValueError("Invalid token trajectory")
        decoded=tokenizer.decode(tokens[len(prefix):],skip_special_tokens=True)
        if extract_source(decoded,allow_surrounding_prose=True) != (folder/"attempt-001.py").read_text():
            raise ValueError("Action/source mismatch")
        model.eval()
        with torch.no_grad():
            current=float(nll(model,tokens,len(prefix)))
        if abs(current-sample["old_nll"]) > .5:
            raise ValueError("Behavior/current policy mismatch")
        value=item["reward"]["value"]
        if type(value) not in (int,float) or not -1 <= value <= 1:
            raise ValueError("Invalid reward")
        model.train()
        loss=value*nll(model,tokens,len(prefix))/len(selected)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite objective")
        loss.backward()
        losses.append(float(loss.detach()))
    norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    optimizer.step()
    after={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
    changed=sum(not torch.equal(before[k],v) for k,v in after.items())
    if not changed:
        raise ValueError("No adapter weight changes")
    model.save_pretrained(output/"updated_adapter",safe_serialization=True)
    base=model.unload()
    restored=PeftModel.from_pretrained(base,output/"updated_adapter")
    actual=get_peft_model_state_dict(restored)
    assert all(torch.equal(v,actual[k].detach().cpu()) for k,v in after.items())
    write(output/"update_report.json",{"status":"updated","algorithm":"single_step_REINFORCE",
        "baseline":0,"sequence_log_probability":"sum over sampled completion tokens",
        "steps":1,"learning_rate":1e-6,"gradient_clip":1.,"gradient_norm":float(norm),
        "losses":losses,"used_samples":len(selected),"changed_adapter_tensors":changed,
        "reload_weights_exact":True,"quality_improvement_demonstrated":False,
        "reward_sha256":digest(output/"rewards.json"),
        "limitations":"One bounded update, no KL regularizer or multi-iteration scheduler. Not GRPO/PPO; no deployment."})
    print("Updated adapter; exact saved-weight reload verified.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["rollout","evaluate","score","update"])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--parent",type=Path,default=ROOT/"autokernel_runs/run-6fmzpl30")
    p.add_argument("--samples",type=int,default=2)
    p.add_argument("--adapter",type=Path,help="Optional prior adapter for a fresh on-policy batch")
    p.add_argument("--acknowledge-gpu-container-risk",action="store_true")
    a=p.parse_args()
    if a.phase=="rollout": rollout(a.output,a.parent,a.samples,a.adapter)
    elif a.phase=="evaluate": evaluate(a.output,a.acknowledge_gpu_container_risk)
    elif a.phase=="score": score(a.output)
    else: update(a.output)


if __name__=="__main__":
    main()

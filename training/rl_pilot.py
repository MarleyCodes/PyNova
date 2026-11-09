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
from autokernel.rl_reward import reward, VERSION, LEGACY_VERSION, VERSION_V2
from training.rl_v2_policy import syntax_fingerprint, v2_weight_plan

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def resolve_checkpoint(checkpoint_path=None):
    """Read an explicitly pinned local Hugging Face snapshot configuration.

    The checkpoint is deliberately NOT downloaded when sampling or updating:
    doing so could silently change the policy used for on-policy RL.
    """
    import re
    path = (Path(checkpoint_path) if checkpoint_path is not None
            else ROOT / "training/base_checkpoint.json")
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Checkpoint config missing or symlinked: {path}")
    checkpoint = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint config must be a JSON object")
    if not isinstance(checkpoint.get("model"), str) or not checkpoint["model"].strip():
        raise ValueError("Checkpoint model ID missing")
    revision = checkpoint.get("revision")
    snapshot = checkpoint.get("snapshot")
    if (not isinstance(revision, str)
            or re.fullmatch(r"[0-9a-f]{40}", revision) is None
            or not isinstance(snapshot, str) or not snapshot):
        raise ValueError("Checkpoint must specify a full 40-character immutable revision and snapshot")
    # Do not trust a mutable 'main' ref or a stale/mismatched snapshot.
    if Path(snapshot).name != revision:
        raise ValueError("Checkpoint snapshot directory does not match pinned revision")
    if not Path(snapshot).is_dir():
        raise ValueError(f"Hugging Face snapshot is not present locally: {snapshot}")
    return checkpoint


def load_model(adapter=None, checkpoint_path=None):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
    torch.manual_seed(42)
    checkpoint = resolve_checkpoint(checkpoint_path)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint["snapshot"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
        device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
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


def rollout_prompt(source, mode):
    """Return a versioned, training-only prompt without held-out information."""
    if mode == "open_v1":
        return ("Optimize this float32 CUDA row-sum kernel. Return complete Python source only. "
                "Preserve candidate(x), empty rows, masks and arbitrary tensor strides. "
                "Use only torch, triton and triton.language imports. Make one modest "
                "optimization to the implementation below; do not call external code. "
                "Evaluation uses the reduction-train-v2 training workloads.\n\n" + source)
    if mode == "warp_launch_only_v1":
        if source.count("num_warps=4") != 1:
            raise ValueError("Warp-only prompt requires exactly one num_warps=4 launch")
        return (
            "You are given a manually reviewed, GPU-correct Triton row-sum "
            "implementation. Generate a minimal valid optimization candidate. "
            "Return the COMPLETE Python source, with no prose or Markdown. "
            "Make EXACTLY ONE change to the code below: in candidate(x), change "
            "the existing Triton kernel launch option num_warps=4 to either "
            "num_warps=1 or num_warps=2. Choose one. Do NOT change anything "
            "else: preserve imports, function definitions, kernel bodies, "
            "masks, strides, empty-input handling, output allocation and "
            "the complete candidate(x) wrapper. Do not add extra arithmetic, "
            "loops, slicing, atomics, context managers or new functions. "
            "Do not produce code that is identical to the input; changing "
            "the launch option is required. We will test correctness and "
            "performance on training workloads only.\n\n" + source
        )
    raise ValueError("Unknown RL rollout prompt mode")


def rollout(output, parent, samples, adapter=None, seed=42,
            prompt_mode="open_v1", reward_policy="v1"):
    import torch
    if not 1 <= samples <= 4:
        raise ValueError("Pilot supports 1-4 samples")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Sampling seed must be an integer in [0, 2**32)")
    if reward_policy not in ("v1", "v2"):
        raise ValueError("Unsupported prospective reward policy")
    reward_version = VERSION if reward_policy == "v1" else VERSION_V2
    d = inspect(parent)
    verify(parent)
    if d["request"]["task_id"] != SUM_TASK or BY_ID[SUM_TASK].split != "train":
        raise ValueError("Training reduction reference required")
    output.mkdir(parents=True, exist_ok=False)
    tokenizer, model, checkpoint = load_model(adapter)
    model.save_pretrained(output / "initial_adapter", safe_serialization=True)
    model.eval()
    model.config.use_cache = True
    prompt = rollout_prompt(d["source"], prompt_mode)
    # load_model seeds initialization at 42 for reproducible fresh LoRA.
    # Sampling is independently seeded after model/adapter initialization,
    # avoiding identical random streams on successive training iterations.
    torch.manual_seed(seed)
    prefix = tokenizer.apply_chat_template([{"role":"user","content":prompt}],
                                          tokenize=True, add_generation_prompt=True)
    data = {"algorithm":"single_step_on_policy_reinforce", "task_id":SUM_TASK,
            "reward_version":reward_version, "checkpoint":checkpoint,
            "reference_run":str(d["run_dir"]), "reference_sha256":d["sha256"],
            "prompt":prompt, "prompt_ids":prefix,
            "prompt_mode":prompt_mode,
            "sampling":{"temperature":1.0, "top_p":1.0, "top_k":0,
                        "max_new_tokens":1024, "seed":seed}, "samples":[]}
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


def _review_rejection(output, data, sample):
    """Return exact-source manual rejection, or None. Never execute the source."""
    folder = Path(sample["run_dir"])
    path = folder / "rl_review_rejection.json"
    if not path.exists() and not path.is_symlink():
        return None
    if path.is_symlink() or not path.is_file():
        raise ValueError("Review rejection must be a regular non-symlink file")
    record = json.loads(path.read_text())
    if (sample["static_failed"] or
            record.get("record_type") != "rl_manual_source_review_rejection" or
            record.get("schema_version") != 1 or
            record.get("rollout_sha256") != digest(output / "rollout.json") or
            record.get("run_dir") != sample["run_dir"] or
            record.get("source_sha256") != sample["source_sha256"] or
            record.get("task_id") != data["task_id"] or
            record.get("reviewed_source") is not True or
            not isinstance(record.get("reason"), str) or
            not 30 <= len(record["reason"].strip()) <= 2000):
        raise ValueError("Invalid source-review rejection attestation or identity")
    if digest(folder / "attempt-001.py") != sample["source_sha256"]:
        raise ValueError("Rejected source changed after review")
    if (folder / "review_approval.json").exists() or (folder / "review_revoked.json").exists():
        raise ValueError("Rejected sample also has an approval or revocation record")
    evidence_path = folder / "experiment_records.jsonl"
    if (evidence_path.exists() or evidence_path.is_symlink() or
            _recorded_sessions(data, sample)):
        raise ValueError("Cannot reject a source with existing GPU evaluation records")
    return record


def reject(output, run_dir, sha256, reason, reviewed_source):
    """Record an explicit human review rejection for one rollout source."""
    if reviewed_source is not True:
        raise ValueError("Explicit --reviewed-source attestation required")
    reason = reason.strip()
    if not 30 <= len(reason) <= 2000:
        raise ValueError("Review rejection reason must be 30-2000 characters")
    if (output / "rewards.json").exists() or (output / "update_report.json").exists():
        raise ValueError("Batch already scored or updated; cannot change source review")
    data = json.loads((output / "rollout.json").read_text())
    matches = [sample for sample in data["samples"]
               if Path(sample["run_dir"]).resolve() == Path(run_dir).resolve()]
    if len(matches) != 1:
        raise ValueError("Review target must be exactly one recorded rollout sample")
    sample = matches[0]
    if sample["static_failed"]:
        raise ValueError("Statically invalid source already receives the static rejection reward")
    if sample["source_sha256"] != sha256:
        raise ValueError("Typed source SHA-256 does not match the rollout")
    details = inspect(sample["run_dir"])
    if details["sha256"] != sha256 or details["request"]["task_id"] != data["task_id"]:
        raise ValueError("Source inspection and rollout identity disagree")
    folder = Path(sample["run_dir"])
    if (folder / "review_approval.json").exists() or (folder / "review_revoked.json").exists():
        raise ValueError("Cannot reject an already approved or revoked candidate")
    evidence_path = folder / "experiment_records.jsonl"
    if (evidence_path.exists() or evidence_path.is_symlink() or
            _recorded_sessions(data, sample)):
        raise ValueError("Cannot reject a sample with GPU execution records")
    if (output / "evaluation.json").exists():
        receipt = _receipt(output, data)
        item = next(item for item in receipt["samples"]
                    if item["run_dir"] == sample["run_dir"])
        if item["sessions"]:
            raise ValueError("Cannot reject a sample after GPU execution")
    path = folder / "rl_review_rejection.json"
    write(path, {"schema_version": 1,
                 "record_type": "rl_manual_source_review_rejection",
                 "rollout_sha256": digest(output / "rollout.json"),
                 "run_dir": sample["run_dir"],
                 "task_id": data["task_id"],
                 "source_sha256": sha256,
                 "reviewed_source": True,
                 "reason": reason,
                 "execution_performed": False})
    print("Recorded reviewed rejection:", folder.name, sha256)


def _all_non_gpu(data, output):
    """True iff no sample needs GPU execution, with valid review evidence."""
    return all(sample["static_failed"] or
               _review_rejection(output, data, sample) is not None
               for sample in data["samples"])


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
        if sample["static_failed"] or _review_rejection(output, data, sample):
            if expected or actual:
                raise ValueError("Non-executable/rejected source must not have GPU sessions")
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
        if not sample["static_failed"] and _review_rejection(output, data, sample) is None:
            if verify(folder)["source_sha256"] != sample["source_sha256"]:
                raise ValueError("Exact source approval required")
    if all(sample["static_failed"] or
           _review_rejection(output, data, sample) is not None or
           len(item["sessions"]) == 2
           for sample, item in zip(data["samples"], receipt["samples"])):
        if not path.exists() and _all_non_gpu(data, output):
            _save_receipt(path, receipt)
            print(json.dumps(receipt, indent=2))
            return
        raise ValueError("All evaluated or rejected; no GPU sessions remaining")
    # No automatic second session; the operator invokes this phase again later.
    # Persist each completed session before continuing, including failures.
    for sample, item in zip(data["samples"], receipt["samples"]):
        if (sample["static_failed"] or
                _review_rejection(output, data, sample) is not None or
                len(item["sessions"]) >= 2):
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
    if data.get("reward_version") not in (VERSION, VERSION_V2, LEGACY_VERSION):
        raise ValueError("Unsupported rollout reward policy version")
    if not (output / "evaluation.json").exists() and _all_non_gpu(data, output):
        # No candidate can execute: write the empty audit receipt without a
        # meaningless GPU-risk acknowledgement or Docker invocation.
        _save_receipt(output / "evaluation.json", {
            "rollout_sha256": digest(output / "rollout.json"),
            "samples": [{"run_dir": sample["run_dir"],
                         "source_sha256": sample["source_sha256"],
                         "sessions": []} for sample in data["samples"]]})
    receipt = _receipt(output, data)
    if any(not sample["static_failed"] and
           _review_rejection(output, data, sample) is None and
           len(item["sessions"]) != 2
           for sample, item in zip(data["samples"], receipt["samples"])):
        raise ValueError("Complete two separately initiated GPU sessions before scoring")
    scoring_policy = VERSION_V2 if data["reward_version"] == VERSION_V2 else VERSION
    result = {"reward_version": scoring_policy, "rollout_reward_version": data["reward_version"],
              "reward_policy_amendment": ("New manual review-rejection category introduced "
                 "after sampling; previous numeric outcomes unchanged")
                 if data["reward_version"] == LEGACY_VERSION else None,
              "rollout_sha256": digest(output / "rollout.json"),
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
        review = _review_rejection(output, data, sample)
        sessions = []
        if not failed and review is None:
            verify(folder)
            sessions = _recorded_sessions(data, sample)
        value = reward(sessions, parent_hash=data["reference_sha256"],
                       child_hash=sample["source_sha256"], static_failed=failed,
                       review_rejected=review is not None, policy=scoring_policy)
        rejection_path = folder / "rl_review_rejection.json"
        entry = {
            "run_dir": str(folder), "reward": value,
            "review_rejection_sha256": digest(rejection_path) if review else None,
            "evidence_sha256": digest(folder / "experiment_records.jsonl")
                if (folder / "experiment_records.jsonl").exists() else None}
        if scoring_policy == VERSION_V2:
            # Snapshot-derived, not model-asserted. Ignore comments and spacing
            # but never claim this establishes semantic equivalence.
            entry["syntax_fingerprint"] = syntax_fingerprint(source)
        result["samples"].append(entry)
    write(output / "rewards.json", result)
    print(json.dumps(result, indent=2))

def update(output):
    import torch
    from peft import get_peft_model_state_dict, PeftModel
    data = json.loads((output/"rollout.json").read_text())
    rewards = json.loads((output/"rewards.json").read_text())
    expected_policy = VERSION_V2 if data.get("reward_version") == VERSION_V2 else VERSION
    if (rewards["rollout_sha256"] != digest(output/"rollout.json") or
            data.get("reward_version") not in (VERSION, VERSION_V2, LEGACY_VERSION) or
            rewards.get("reward_version") != expected_policy or
            rewards.get("rollout_reward_version") != data["reward_version"]):
        raise ValueError("Rollout/reward policy identity changed")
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
        review = _review_rejection(output, data, sample)
        rejection_path = folder / "rl_review_rejection.json"
        if item.get("review_rejection_sha256") != (digest(rejection_path) if review else None):
            raise ValueError("Review rejection evidence changed after scoring")
        sessions = []
        if not failed and review is None:
            verify(folder)
            sessions = _recorded_sessions(data, sample)
        recomputed = reward(sessions, parent_hash=data["reference_sha256"],
                            child_hash=sample["source_sha256"], static_failed=failed,
                            review_rejected=review is not None, policy=expected_policy)
        if recomputed != item["reward"]:
            raise ValueError("Reward differs from current evidence")
        if (expected_policy == VERSION_V2 and
                item.get("syntax_fingerprint") !=
                syntax_fingerprint((folder / "attempt-001.py").read_text())):
            raise ValueError("V2 syntax fingerprint differs from source")
    if any(not sample["static_failed"] and
           _review_rejection(output, data, sample) is None and
           len(item["sessions"]) != 2
           for sample, item in zip(data["samples"], receipt["samples"])):
        raise ValueError("Incomplete GPU evaluation receipt")
    if expected_policy == VERSION_V2:
        plan = v2_weight_plan(rewards["samples"])
        if plan["status"] != "ready":
            write(output/"update_report.json", {
                "status": "skipped", "reason": plan["reason"],
                "reward_version": expected_policy, "v2_group_plan": plan})
            print("V2 update skipped:", plan["reason"], flush=True)
            return
        selected = [(i, data["samples"][i], rewards["samples"][i], weight)
                    for i, weight in sorted(plan["weights"].items())]
    else:
        plan = None
        selected = [(i, s, r, r["reward"]["value"])
                    for i, (s, r) in enumerate(zip(data["samples"], rewards["samples"]))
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
    for i, sample, item, weight in selected:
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
        # V1: original uncentered REINFORCE; V2: centered advantage with
        # equal total weight per distinct Python AST group.
        loss=weight*nll(model,tokens,len(prefix))/(len(selected) if plan is None else 1)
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
        "baseline":plan["baseline"] if plan is not None else 0,
        "v2_group_plan": ({k:v for k,v in plan.items() if k != "weights"}
                          if plan is not None else None),
        "sequence_log_probability":"sum over sampled completion tokens",
        "steps":1,"learning_rate":1e-6,"gradient_clip":1.,"gradient_norm":float(norm),
        "losses":losses,"used_samples":len(selected),"changed_adapter_tensors":changed,
        "reload_weights_exact":True,"quality_improvement_demonstrated":False,
        "reward_sha256":digest(output/"rewards.json"),
        "reward_version": rewards["reward_version"],
        "rollout_reward_version": rewards["rollout_reward_version"],
        "reward_policy_amendment": rewards.get("reward_policy_amendment"),
        "limitations":"One bounded update, no KL regularizer or multi-iteration scheduler. Not GRPO/PPO; no deployment."})
    print("Updated adapter; exact saved-weight reload verified.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=["rollout","reject","evaluate","score","update"])
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--parent",type=Path,default=ROOT/"autokernel_runs/run-6fmzpl30")
    p.add_argument("--samples",type=int,default=2)
    p.add_argument("--seed",type=int,default=42,
                   help="Reproducible sampling seed; set a different seed for a fresh batch")
    p.add_argument("--prompt-mode",choices=("open_v1","warp_launch_only_v1"),
                   default="open_v1",help="Versioned training-only generation prompt")
    p.add_argument("--adapter",type=Path,help="Optional prior adapter for a fresh on-policy batch")
    p.add_argument("--reward-policy",choices=("v1","v2"),default="v1",
                   help="Versioned prospective policy; never rescore an old rollout")
    p.add_argument("--acknowledge-gpu-container-risk",action="store_true")
    p.add_argument("--run-dir",type=Path,help="Exact rollout candidate to manually reject")
    p.add_argument("--sha256",help="Full hash from source inspection")
    p.add_argument("--reason",help="Detailed reason for rejecting reviewed source")
    p.add_argument("--reviewed-source",action="store_true",
                   help="Attest to reviewing the exact source before rejecting")
    a=p.parse_args()
    if a.phase=="rollout":
        rollout(a.output,a.parent,a.samples,a.adapter,
                seed=a.seed,prompt_mode=a.prompt_mode,reward_policy=a.reward_policy)
    elif a.phase=="reject":
        if not a.run_dir or not a.sha256 or not a.reason:
            p.error("reject requires --run-dir, --sha256 and --reason")
        reject(a.output,a.run_dir,a.sha256,a.reason,a.reviewed_source)
    elif a.phase=="evaluate": evaluate(a.output,a.acknowledge_gpu_container_risk)
    elif a.phase=="score": score(a.output)
    else: update(a.output)


if __name__=="__main__":
    main()

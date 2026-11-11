"""v0.38: on-policy REINFORCE on task-aware general-validator feedback.

The model and LoRA train on CUDA. Generated source is always inert text:
NEVER imported, compiled, launched, approved or executed on CPU/GPU.
This optimizes structural review-readiness, NOT functional GPU correctness.
All original 50 eligible TRAIN tasks can be used, but reserved holdouts
remain untouched. Separate post-training GPU correctness tests require
explicit human inspection/approval under the v0.37 worker.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from autokernel.ollama import extract_source, task_prompt
from autokernel.general_validation import validate_general, GENERAL_PROFILE
from training.multitask_collect import eligible_ids, select_tasks
from training.rl_pilot import load_model, nll, resolve_checkpoint
from training.rl_v2_policy import syntax_fingerprint, v2_weight_plan
from training.update_progress import GradientProgress

POLICY = "v38_general_validator_reinforce_v1"
MAX_SAMPLES_PER_TASK = 4


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _read_json(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or symlinked evidence: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def static_reward(source, task_id):
    """Task-aware, non-executing feedback; NEVER award positive GPU reward.

    The general AST validator is permissive by design. Distinguish syntax,
    signature, recognizable JIT, and known incorrect Triton API idioms.
    A code sample that passes these checks is NOT known mathematically correct.
    All structural rewards are <= 0, avoiding false positive quality claims.
    """
    report = validate_general(source, task_id)
    blocked = [x["code"] for x in report["blocking_issues"]]
    warnings = [x["code"] for x in report["advisories"]]
    if not report["python_syntax"]:
        value = -1.0
        reason = "invalid_python"
    elif not report["candidate_signature"]:
        value = -0.80
        reason = "wrong_task_entrypoint"
    elif not report["triton_evidence"]:
        value = -0.55
        reason = "no_triton_jit_detected"
    else:
        # Only penalize high-confidence error patterns, not legitimate
        # non-template layouts or optional masking/tiling choices.
        severe = sum(code in (
            "suspicious_triton_api", "torch_inside_triton_kernel",
            "review_high_risk_call") for code in warnings)
        value = -min(0.45, 0.12 * severe)
        reason = ("known_problematic_api_pattern" if severe else
                  "structural_pass_unverified_correctness")
    score = {
        "version": POLICY, "validator_profile": GENERAL_PROFILE,
        "value": round(value, 6), "static_pass": value == 0.0,
        "review_eligible": report["review_eligible"],
        "triton_evidence": report["triton_evidence"],
        "issue_codes": blocked + warnings,
        "reason": reason, "gpu_correctness": "not_tested",
        "gpu_performance": "not_measured", "training_eligible_for_gpu_rl": False,
    }
    return score


def _source_file(output, item):
    task_id = item["task_id"]
    index = item["sample_index"]
    expected = f"snapshots/{task_id}-{index:02d}.py"
    if item.get("source_file") != expected or task_id not in eligible_ids():
        raise ValueError("Source path or training task identity mismatch")
    path = output / expected
    if path.is_symlink() or not path.is_file():
        raise ValueError("Candidate snapshot missing or symlinked")
    if sha256(path) != item["source_sha256"]:
        raise ValueError("Candidate source changed after rollout")
    return path


def _load_rollout(output):
    data = _read_json(output / "rollout.json")
    tasks = data.get("task_ids")
    samples = data.get("samples")
    per_task = data.get("samples_per_task")
    if (data.get("policy") != POLICY or not isinstance(tasks, list)
            or not tasks or len(tasks) != len(set(tasks))
            or not set(tasks).issubset(eligible_ids())
            or type(per_task) is not int or not 2 <= per_task <= MAX_SAMPLES_PER_TASK
            or not isinstance(samples, list)
            or len(samples) != len(tasks) * per_task):
        raise ValueError("Invalid or held-out multi-task rollout")
    expected = [(t, i) for t in tasks for i in range(1, per_task + 1)]
    if [(s.get("task_id"), s.get("sample_index")) for s in samples] != expected:
        raise ValueError("Rollout task/sample order mismatch")
    for s in samples:
        _source_file(output, s)
    return data


def plan(*, tasks, samples, seed, max_new_tokens):
    if (not tasks or len(tasks) != len(set(tasks))
            or not set(tasks).issubset(eligible_ids())):
        raise ValueError("Only distinct eligible training tasks may be sampled")
    if type(samples) is not int or not 2 <= samples <= MAX_SAMPLES_PER_TASK:
        raise ValueError("Samples per task must be 2-4")
    if type(max_new_tokens) is not int or not 128 <= max_new_tokens <= 1536:
        raise ValueError("Generation length must be 128-1536 tokens")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be uint32")
    return {"policy": POLICY, "task_ids": list(tasks),
            "samples_per_task": samples, "seed": seed,
            "max_new_tokens": max_new_tokens,
            "total_rollouts": len(tasks) * samples,
            "candidate_gpu_execution": "prohibited",
            "validator_profile": GENERAL_PROFILE,
            "objective": "general_review_structure_only_not_correctness"}


def rollout(output, *, tasks, samples=3, seed=42, max_new_tokens=1024, adapter=None,
            checkpoint_path=None):
    import torch
    metadata = plan(tasks=tasks, samples=samples, seed=seed,
                    max_new_tokens=max_new_tokens)
    if output.exists() or output.is_symlink():
        raise ValueError("Output already exists; refusing to overwrite trajectories")
    # Load before creating the immutable output, to avoid an orphaned directory
    # when the local checkpoint is missing.
    tokenizer, model, checkpoint = load_model(adapter, checkpoint_path=checkpoint_path)
    output.mkdir(parents=True, exist_ok=False)
    (output / "snapshots").mkdir()
    model.save_pretrained(output / "initial_adapter", safe_serialization=True)
    model.eval()
    model.config.use_cache = True
    torch.manual_seed(seed)
    prompts = {}
    trajectory = []
    for task_id in tasks:
        prompt = task_prompt(task_id)
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True)
        prompts[task_id] = {"prompt": prompt, "prompt_ids": prefix}
        for sample_index in range(1, samples + 1):
            inp = torch.tensor([prefix], device="cuda")
            with torch.no_grad():
                generated = model.generate(
                    input_ids=inp, attention_mask=torch.ones_like(inp),
                    do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id)
            tokens = generated[0].tolist()
            response = tokenizer.decode(tokens[len(prefix):], skip_special_tokens=True)
            source = extract_source(response, allow_surrounding_prose=True)
            relative = f"snapshots/{task_id}-{sample_index:02d}.py"
            source_path = output / relative
            with source_path.open("x", encoding="utf-8") as handle:
                handle.write(source)
            model.config.use_cache = False
            with torch.no_grad():
                old_nll = float(nll(model, tokens, len(prefix)))
            model.config.use_cache = True
            evaluation = static_reward(source, task_id)
            trajectory.append({
                "task_id": task_id, "sample_index": sample_index,
                "source_file": relative, "source_sha256": sha256(source_path),
                "tokens": tokens, "old_nll": old_nll,
                "static_pass_at_rollout": evaluation["static_pass"],
                "issue_codes_at_rollout": evaluation["issue_codes"],
                "truncated": tokens[-1] != tokenizer.eos_token_id,
            })
            print(task_id, sample_index,
                  "static_pass" if evaluation["static_pass"] else "static_fail",
                  "reward", evaluation["value"], flush=True)
    metadata.update({
        "algorithm": "on_policy_reinforce_one_update",
        "checkpoint": checkpoint, "prompts": prompts, "samples": trajectory,
        "initial_adapter_sha256": sha256(
            output / "initial_adapter/adapter_model.safetensors"),
        "input_adapter_path": (
            str(Path(adapter).resolve()) if adapter is not None else None),
        "input_adapter_sha256": (
            sha256(Path(adapter) / "adapter_model.safetensors")
            if adapter is not None else None),
        "gpu_training_of_model": True, "generated_kernel_executed": False,
        "rewards_are_structural_not_gpu": True,
    })
    _write_json(output / "rollout.json", metadata)
    return metadata


def _scored_rows(output, data):
    rows = []
    for sample in data["samples"]:
        source = _source_file(output, sample).read_text(encoding="utf-8")
        graded = static_reward(source, sample["task_id"])
        if (sample["static_pass_at_rollout"] != graded["static_pass"]
                or sample["issue_codes_at_rollout"] != graded["issue_codes"]):
            raise ValueError("Static validation policy or rollout evidence changed")
        rows.append({
            "task_id": sample["task_id"],
            "sample_index": sample["sample_index"],
            "source_sha256": sample["source_sha256"],
            "syntax_fingerprint": syntax_fingerprint(source),
            "reward": graded,
        })
    return rows


def weight_plan(task_ids, scored):
    """Center rewards *within each task* and give each informative task equal mass."""
    details = []
    task_plans = []
    for task_id in task_ids:
        indices = [i for i, item in enumerate(scored) if item["task_id"] == task_id]
        subset = [scored[i] for i in indices]
        policy = v2_weight_plan(subset)
        details.append({"task_id": task_id, "status": policy["status"],
                        "reason": policy.get("reason"),
                        "group_count": policy["group_count"]})
        if policy["status"] == "ready":
            task_plans.append((indices, policy))
    if not task_plans:
        return {"status": "skipped", "reason": "no_within_task_reward_contrast",
                "tasks": details, "weights": {}}
    weights = {}
    for indices, policy in task_plans:
        for local_index, weight in policy["weights"].items():
            weights[str(indices[local_index])] = weight / len(task_plans)
    if not math.isclose(sum(weights.values()), 0.0, abs_tol=1e-12):
        raise ValueError("Per-task centered weights do not sum to zero")
    return {"status": "ready", "reason": None, "tasks": details,
            "informative_tasks": len(task_plans), "weights": weights}


def score(output):
    data = _load_rollout(output)
    rows = _scored_rows(output, data)
    scores = {"policy": POLICY, "rollout_sha256": sha256(output / "rollout.json"),
              "generated_kernels_executed": False, "rows": rows}
    scores["weight_plan"] = weight_plan(data["task_ids"], rows)
    _write_json(output / "scores.json", scores)
    print(json.dumps({"scores": len(rows), "passed_static":
        sum(row["reward"]["static_pass"] for row in rows),
        "weight_plan_status": scores["weight_plan"]["status"],
        "informative_tasks": scores["weight_plan"].get("informative_tasks", 0)},
        indent=2))
    return scores


def _verify_token_trajectories(output, data, tokenizer):
    """Verify saved token completions reproduce exact UTF-8 source bytes.

    Path.read_text() performs universal-newline conversion, which can change
    CRLF-containing generated sources. The SHA-256 authenticates raw bytes, so
    replay validation must compare the same raw bytes, not normalized text.
    """
    verified = 0
    for sample in data["samples"]:
        identity = f'{sample["task_id"]} sample {sample["sample_index"]}'
        prompt_ids = data["prompts"][sample["task_id"]]["prompt_ids"]
        tokens = sample["tokens"]
        if (not isinstance(tokens, list)
                or tokens[:len(prompt_ids)] != prompt_ids
                or len(tokens) <= len(prompt_ids)):
            raise ValueError(f"Token trajectory does not belong to prompt: {identity}")
        response = tokenizer.decode(tokens[len(prompt_ids):],
                                    skip_special_tokens=True)
        expected = extract_source(response, allow_surrounding_prose=True)
        source_path = _source_file(output, sample)
        actual = source_path.read_bytes().decode("utf-8")
        if expected != actual:
            mismatch = next((i for i, (a, b) in enumerate(zip(expected, actual))
                             if a != b), min(len(expected), len(actual)))
            raise ValueError(
                f"Action bytes differ from on-policy token trajectory: {identity}; "
                f"first_character_difference={mismatch}, "
                f"replayed_chars={len(expected)}, source_chars={len(actual)}; "
                f"replayed_excerpt={expected[max(0,mismatch-24):mismatch+40]!r}, "
                f"source_excerpt={actual[max(0,mismatch-24):mismatch+40]!r}"
            )
        verified += 1
    return verified


def audit(output, *, checkpoint_path=None):
    """Offline tokenizer-only integrity check; NEVER load model or GPU."""
    from transformers import AutoTokenizer
    data = _load_rollout(output)
    checkpoint = resolve_checkpoint(checkpoint_path)
    if checkpoint != data.get("checkpoint"):
        raise ValueError("Checkpoint differs from rollout; pass the matching --checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint["snapshot"], local_files_only=True, trust_remote_code=False)
    verified = _verify_token_trajectories(output, data, tokenizer)
    result = {"status": "verified", "samples": verified,
              "checkpoint": checkpoint["model"],
              "source_token_replay_exact": True,
              "generated_kernels_executed": False}
    print(json.dumps(result, indent=2))
    return result


def update(output, *, checkpoint_path=None):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    data = _load_rollout(output)
    scored = _read_json(output / "scores.json")
    if (scored.get("policy") != POLICY
            or scored.get("rollout_sha256") != sha256(output / "rollout.json")
            or scored.get("rows") != _scored_rows(output, data)):
        raise ValueError("Rewards or rollout evidence changed")
    computed_plan = weight_plan(data["task_ids"], scored["rows"])
    if scored.get("weight_plan") != computed_plan:
        raise ValueError("Stored advantage policy differs from verified scores")
    if sha256(output / "initial_adapter/adapter_model.safetensors") != data[
            "initial_adapter_sha256"]:
        raise ValueError("Initial LoRA adapter changed since sampling")
    if (output / "updated_adapter").exists() or (output / "update_report.json").exists():
        raise ValueError("This rollout already has a training outcome")
    if computed_plan["status"] != "ready":
        _write_json(output / "update_report.json", {
            "status": "skipped", "reason": computed_plan["reason"],
            "quality_improvement_demonstrated": False})
        return
    # Compare checkpoint identity before allocating a different large base.
    expected_checkpoint = resolve_checkpoint(checkpoint_path)
    if expected_checkpoint != data["checkpoint"]:
        raise ValueError("Frozen checkpoint differs from rollout; pass matching --checkpoint")
    # Verify the tokenizer replay on CPU BEFORE allocating the 14B policy.
    # The same pinned tokenizer is reloaded by load_model.
    audit(output, checkpoint_path=checkpoint_path)
    tokenizer, model, checkpoint = load_model(
        output / "initial_adapter", checkpoint_path=checkpoint_path)
    model.config.use_cache = False
    before = {k: v.detach().cpu().clone()
              for k, v in get_peft_model_state_dict(model).items()}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-6, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    losses = []
    progress = GradientProgress(len(computed_plan["weights"]))
    for index_text, weight in sorted(computed_plan["weights"].items(),
                                     key=lambda pair: int(pair[0])):
        sample = data["samples"][int(index_text)]
        prefix = data["prompts"][sample["task_id"]]["prompt_ids"]
        tokens = sample["tokens"]
        model.eval()
        with torch.no_grad():
            current_nll = float(nll(model, tokens, len(prefix)))
        if (not math.isfinite(current_nll) or
                abs(current_nll - sample["old_nll"]) > 0.5):
            raise ValueError("Current policy differs from the sampling adapter")
        model.train()
        loss = weight * nll(model, tokens, len(prefix))
        if not torch.isfinite(loss):
            raise ValueError("Non-finite REINFORCE loss")
        loss.backward()
        losses.append(float(loss.detach()))
        progress.advance(task_id=sample["task_id"])
    progress.phase("all gradient contributions accumulated; clipping and optimizer step")
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    progress.phase("optimizer step completed; saving and verifying updated adapter")
    after = {k: v.detach().cpu().clone()
             for k, v in get_peft_model_state_dict(model).items()}
    changed = sum(not torch.equal(before[k], value) for k, value in after.items())
    if not changed:
        raise ValueError("Adapter did not change")
    model.save_pretrained(output / "updated_adapter", safe_serialization=True)
    base = model.unload()
    restored = PeftModel.from_pretrained(base, output / "updated_adapter")
    reloaded = get_peft_model_state_dict(restored)
    if any(not torch.equal(value, reloaded[key].detach().cpu())
           for key, value in after.items()):
        raise ValueError("Saved adapter failed exact reload check")
    report = {
        "status": "updated", "policy": POLICY,
        "algorithm": "on_policy_reinforce_one_update",
        "objective": "general_review_structure_only_not_correctness",
        "quality_improvement_demonstrated": False,
        "samples_total": len(data["samples"]), "samples_used": len(losses),
        "informative_tasks": computed_plan["informative_tasks"],
        "learning_rate": 1e-6, "gradient_clip": 1.0,
        "gradient_norm": float(norm), "losses": losses,
        "changed_adapter_tensors": changed, "reload_weights_exact": True,
        "rollout_sha256": sha256(output / "rollout.json"),
        "scores_sha256": sha256(output / "scores.json"),
        "limitations": "One update without KL control or GPU correctness reward; not proven kernel optimization.",
    }
    _write_json(output / "update_report.json", report)
    print(json.dumps(report, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "rollout", "score", "audit", "update"))
    parser.add_argument("--output", type=Path,
                        help="New audit directory; required except for plan")
    parser.add_argument("--task", action="append", default=[],
                        help="Eligible training task; repeatable")
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--per-task", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--adapter", type=Path,
                        help="Existing adapter, only for sampling a fresh rollout")
    parser.add_argument("--checkpoint", type=Path,
                        help="Pinned local HF checkpoint config; use for both rollout and update")
    args = parser.parse_args(argv)
    if args.phase in ("plan", "rollout"):
        tasks = select_tasks(explicit=args.task, limit=args.limit, seed=args.seed)
        summary = plan(tasks=tasks, samples=args.per_task, seed=args.seed,
                       max_new_tokens=args.max_new_tokens)
        if args.phase == "plan":
            print(json.dumps(summary, indent=2))
            return
    if args.output is None:
        parser.error("--output is required for this phase")
    if args.phase == "rollout":
        rollout(args.output, tasks=tasks, samples=args.per_task,
                seed=args.seed, max_new_tokens=args.max_new_tokens,
                adapter=args.adapter, checkpoint_path=args.checkpoint)
    elif args.phase == "score":
        score(args.output)
    elif args.phase == "audit":
        audit(args.output, checkpoint_path=args.checkpoint)
    else:
        update(args.output, checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()

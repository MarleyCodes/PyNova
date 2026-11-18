"""DrKernel-8B fresh on-policy QLoRA batch sampling + existing v46 RLOO update.

This is a full-corpus-capable trainer connection, NOT a one-example pilot.
No source imports, Triton execution, reference execution or judging occurs.
Generation, human review, execution and optimizer stages remain separate.
Do not start a GPU run until Dataset delivers ≥100 independent TRAIN parents.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import random
import time

from training.drkernel_corpus_bridge import (
    ROLLOUT_VERSION, SPLITS, digest, read, obj, load_task_bundle,
    validate_rollouts, import_reviews, rloo_plan,
)
from training.drkernel_poc_train import (
    snapshot_path, tokenizer_for, load_trainable, load_model, CONFIG,
)
from training.v47_generation_ab import MODEL, REVISION
from training.v43_git_review import parse_candidate
from training.rl_pilot import nll

RUNTIME = "pynova_drkernel_corpus_qlora_rloo_runtime_v1"
GENERATION = {
    "do_sample": True,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "max_new_tokens": 4096,
    "max_context_tokens": 8192,
    "samples_per_task": 4,
}
MIN_PARENTS = 100
MIN_SIGNAL_GROUPS = 10


def now():
    return datetime.now(timezone.utc).isoformat()


def fresh_output(root):
    if root.exists() or root.is_symlink() or not root.parent.is_dir():
        raise ValueError("Output must be new with an existing parent")


def verify_full_train_corpus(tasks):
    parents = {row["parent_task_id"] for row in tasks["train"]}
    if len(parents) < MIN_PARENTS:
        raise ValueError(
            f"Missing substantial training corpus: {len(parents)} independent TRAIN "
            f"parents available; require at least {MIN_PARENTS}. "
            "No tiny GPU pilot or override.")
    return len(parents)


def choose_shard(rows, index: int, target_parents: int = 128):
    """Deterministic parent-disjoint sized batches; no artificial tiny pilot."""
    if not 100 <= target_parents <= 1024 or type(index) is not int or index < 0:
        raise ValueError("Invalid corpus shard parameters")
    parents = sorted({r["parent_task_id"] for r in rows})
    if len(parents) < MIN_PARENTS:
        raise ValueError("Corpus has too few independent task parents")
    shard_count = max(1, len(parents) // target_parents)
    if index >= shard_count:
        raise ValueError("Requested shard index outside accepted corpus partition")
    selected = {p for i, p in enumerate(parents) if i % shard_count == index}
    if len(selected) < MIN_PARENTS:
        raise ValueError("Selected shard too small for a model run")
    return [r for r in rows if r["parent_task_id"] in selected], {
        "shard_index": index, "shard_count": shard_count,
        "shard_parent_count": len(selected), "target_parents": target_parents,
    }


def enforce_same_dropout_policy(model):
    """Match behavior sampling and policy-gradient likelihood, without RNG dropout."""
    import torch
    changed = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            if module.p != 0:
                module.p = 0.0
                changed += 1
    return changed


def gpu_preflight(torch, minimum_free_gib=12.0):
    if not torch.cuda.is_available():
        raise ValueError("CUDA not available")
    if torch.cuda.get_device_capability(0) != (12, 0):
        raise ValueError("Expected RTX 5080 capability 12.0")
    free, total = torch.cuda.mem_get_info(0)
    if free < minimum_free_gib * (1024 ** 3):
        raise ValueError(
            f"GPU contention: only {free/1024**3:.2f} GiB free "
            f"of {total/1024**3:.2f}; free GPU before running")
    return {"free_gib": round(free / 1024**3, 3),
            "total_gib": round(total / 1024**3, 3)}


def tokenizer_hash(snapshot):
    path = snapshot / "tokenizer.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Pinned local snapshot has no auditable tokenizer.json")
    return digest(read(path, 32 * 1024 * 1024))


def prompt_for(row):
    """Reuse the pinned, previously evaluated DrKernel v47 prompt-B policy."""
    from training.drkernel_poc_contract import build_prompt
    return build_prompt(row["reference_python_text"])


def make_rollout(row, task_manifest_sha, prompt, raw, tokens, prompt_len,
                 initial_adapter_sha, tok_sha, step, index, status):
    settings = {
        "do_sample": True, "temperature": 1.0, "top_p": 1.0,
        "top_k": 0, "max_new_tokens": GENERATION["max_new_tokens"],
        "max_context_tokens": GENERATION["max_context_tokens"],
        "samples_per_task": GENERATION["samples_per_task"],
    }
    candidate, _ = parse_candidate(raw)
    return {
        "schema_version": ROLLOUT_VERSION,
        "rollout_id": f"{row['task_id']}--{index:04d}",
        "task_id": row["task_id"],
        "parent_task_id": row["parent_task_id"],
        "task_group_id": row["task_group_id"],
        "split": row["split"],
        "reference_sha256": row["reference_sha256"],
        "contract_sha256": row["correctness_contract"]["sha256"],
        "task_manifest_sha256": task_manifest_sha,
        "prompt_sha256": digest(prompt.encode()),
        "raw_response_sha256": digest(raw.encode()),
        "candidate_sha256": digest(candidate.encode()),
        "generation_status": status,
        "generation": settings,
        "origin": "fresh_on_policy",
        "sampled_policy_step": step,
        "base_model_id": MODEL,
        "base_model_revision": REVISION,
        "base_revision_sha256": digest(REVISION.encode()),
        "tokenizer_sha256": tok_sha,
        "policy_adapter_sha256": initial_adapter_sha,
        "token_ids": tokens,
        "prefix_length": prompt_len,
        "source_executed": False,
        "candidate_correctness_verified": False,
    }


def sample(args):
    import torch
    from training.drkernel_corpus_bridge import rows
    manifest, tasks, task_sha = load_task_bundle(args.dataset)
    parents = verify_full_train_corpus(tasks)
    selected_rows, shard = choose_shard(
        tasks["train"], args.shard_index, args.shard_target_parents)
    if args.split != "train":
        raise ValueError("RL rollouts are train-only; use separate frozen eval for dev/final")
    if args.samples_per_task != GENERATION["samples_per_task"]:
        raise ValueError("Samples/task is frozen to the v46 four-sample grouped policy")
    fresh_output(args.output)
    tokenizer_snapshot, _ = snapshot_path()
    tok = tokenizer_for(tokenizer_snapshot)
    tok_sha = tokenizer_hash(tokenizer_snapshot)
    # Tokenize the full Dataset task inventory BEFORE taking GPU time.
    inputs = []
    for row in selected_rows:
        prompt = prompt_for(row)
        ids = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True)
        if len(ids) + GENERATION["max_new_tokens"] > GENERATION["max_context_tokens"]:
            raise ValueError(f"Prompt exceeds frozen context: {row['task_id']}")
        inputs.append((row, prompt, ids))
    policy_step = 0
    policy_start = "released_base_with_zero_B_initial_QLoRA"
    ancestor_adapter_sha256 = None
    if args.starting_adapter is not None:
        if args.starting_policy_report is None:
            raise ValueError("An adapter requires a source SFT/RL policy report")
        report = obj(read(args.starting_policy_report, 1_000_000))
        kind = report.get("status")
        if kind == "one_on_policy_RLOO_update":
            if report.get("version") != RUNTIME:
                raise ValueError("RL ancestor implementation version mismatch")
            policy_step = report["updated_policy_step"]
            expected_sha = report["final_adapter_sha256"]
        elif kind == "completed_full_corpus_SFT":
            if (report.get("model") != MODEL or
                    report.get("revision") != REVISION):
                raise ValueError("SFT ancestor pinned model differs")
            policy_step = 0
            expected_sha = report["adapter_sha256"]
        else:
            raise ValueError("Unknown SFT/RL ancestor provenance")
        if (type(policy_step) is not int or policy_step < 0 or
                digest(read(args.starting_adapter / "adapter_model.safetensors",
                            256 * 1024 * 1024)) != expected_sha):
            raise ValueError("Adapter ancestry/source SHA mismatch")
        policy_start = kind
        ancestor_adapter_sha256 = expected_sha
    elif args.starting_policy_report is not None:
        raise ValueError("Source report requires original adapter")
    pre = gpu_preflight(torch)
    torch.manual_seed(args.seed)
    if args.starting_adapter is None:
        model = load_trainable(tokenizer_snapshot)
    else:
        from peft import PeftModel, prepare_model_for_kbit_training
        model = load_model(tokenizer_snapshot)
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        model = PeftModel.from_pretrained(
            model, str(args.starting_adapter),
            is_trainable=True, local_files_only=True,
        )
    model.eval()
    policy_dropout_overrides = enforce_same_dropout_policy(model)
    model.config.use_cache = True
    args.output.mkdir()
    (args.output / "responses").mkdir()
    policy_dir = args.output / "starting_adapter"
    model.save_pretrained(policy_dir, safe_serialization=True)
    adapter_sha = digest(read(policy_dir / "adapter_model.safetensors",
                              256 * 1024 * 1024))
    run_meta = {
        "schema_version": RUNTIME, "stage": "sampled_training_policy",
        "task_manifest_sha256": task_sha,
        "source_revision": manifest["source_revision"],
        "model": MODEL, "revision": REVISION,
        "tokenizer_sha256": tok_sha,
        "starting_adapter_sha256": adapter_sha,
        "policy_step": policy_step,
        "starting_checkpoint_kind": policy_start,
        "ancestor_adapter_sha256": ancestor_adapter_sha256,
        "effective_dropout_probability": 0.0,
        "dropout_modules_overridden": policy_dropout_overrides,
        "generation": GENERATION,
        "seed": args.seed,
        "distinct_train_parents": parents,
        "shard": shard,
        "candidate_source_executed": False,
        "gpu_memory_preflight": pre,
        "started_utc": now(),
    }
    with (args.output / "policy.json").open("x") as f:
        json.dump(run_meta, f, indent=2, sort_keys=True)
        f.write("\n")
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats(0)
    start = time.monotonic()
    count, total_generated = 0, 0
    with (args.output / "rollouts.jsonl").open("x", encoding="utf-8") as stream:
        for row, prompt, ids in inputs:
            for i in range(GENERATION["samples_per_task"]):
                prefix = len(ids)
                input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
                began = time.monotonic()
                with torch.inference_mode():
                    output = model.generate(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        do_sample=True, temperature=1.0, top_p=1.0,
                        top_k=0, max_new_tokens=GENERATION["max_new_tokens"],
                        eos_token_id=tok.eos_token_id,
                        pad_token_id=tok.pad_token_id or tok.eos_token_id,
                    )
                output_ids = output[0].tolist()
                answer_ids = output_ids[prefix:]
                raw = tok.decode(answer_ids, skip_special_tokens=True)
                _, status = parse_candidate(raw)
                rollout = make_rollout(
                    row, task_sha, prompt, raw, output_ids, prefix,
                    adapter_sha, tok_sha, policy_step, i, status)
                rid = rollout["rollout_id"]
                response_file = args.output / "responses" / (rid + ".txt")
                with response_file.open("x", encoding="utf8") as f:
                    f.write(raw)
                stream.write(json.dumps(rollout, sort_keys=True) + "\n")
                stream.flush()
                elapsed = time.monotonic() - began
                count += 1
                total_generated += len(answer_ids)
                print(json.dumps({
                    "stage": "inert_policy_response",
                    "rollout_id": rid,
                    "status": status,
                    "tokens": len(answer_ids),
                    "seconds": round(elapsed, 2),
                    "candidate_executed": False,
                }), flush=True)
    summary = {
        **run_meta, "status": "completed",
        "responses": count,
        "generated_tokens": total_generated,
        "generated_tokens_per_second_end_to_end": (
            total_generated / max(time.monotonic()-start, 0.000001)),
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated(0)/2**30,
        "rollouts_sha256": digest(read(args.output/"rollouts.jsonl")),
        "costs": {
            "generation_wall_seconds": round(time.monotonic()-start, 3),
            "review_wall_seconds": None,
            "execution_wall_seconds": None,
            "update_wall_seconds": None,
        },
        "completed_utc": now(),
    }
    with (args.output/"generation_report.json").open("x") as f:
        json.dump(summary, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps({
        "status": "full_corpus_rollouts_saved",
        "n": count, "tokens": total_generated,
        "rollouts": str(args.output/"rollouts.jsonl"),
        "report": str(args.output/"generation_report.json"),
        "source_executed": False,
    }, indent=2))


def update(args):
    """One fresh, exact-policy RLOO update; no external/off-policy actions."""
    import torch
    from peft import PeftModel, prepare_model_for_kbit_training
    manifest, tasks, task_sha = load_task_bundle(args.dataset)
    parents = verify_full_train_corpus(tasks)
    rollouts, sha_roll = validate_rollouts(
        args.rollouts, manifest, tasks, task_sha,
        require_source_files=True)
    reviews = import_reviews(args.reviews, rollouts, tasks)
    first = next(iter(rollouts.values()))
    policy_sha = first["policy_adapter_sha256"]
    # Trust only frozen provenance written at generation time.
    source_run = args.rollouts.parent
    generated = obj(read(source_run / "generation_report.json"))
    policy = obj(read(source_run / "policy.json"))
    if (generated.get("rollouts_sha256") != sha_roll
            or generated.get("status") != "completed"
            or generated.get("starting_adapter_sha256") != policy_sha
            or policy.get("starting_adapter_sha256") != policy_sha
            or policy.get("task_manifest_sha256") != task_sha
            or generated.get("task_manifest_sha256") != task_sha
            or type(policy.get("policy_step")) is not int
            or policy.get("policy_step") < 0
            or policy.get("effective_dropout_probability") != 0.0
            or first.get("sampled_policy_step") != policy["policy_step"]):
        raise ValueError("Original sampled policy provenance is incomplete or stale")
    starting = source_run / "starting_adapter"
    if digest(read(starting/"adapter_model.safetensors", 256*1024*1024)) != policy_sha:
        raise ValueError("Original initial adapter changed after sampling")
    plan = rloo_plan(rollouts, reviews,
                     current_step=policy["policy_step"],
                     current_adapter_sha256=policy_sha)
    active = plan["active"]
    if (len(set(x["task_group_id"] for x in active)) < MIN_SIGNAL_GROUPS
            or len(active) < 2*MIN_SIGNAL_GROUPS):
        raise ValueError("Insufficient safe within-task reward variation; "
                         "no optimizer step. Need >=10 contrasting groups.")
    if args.lr < 1e-7 or args.lr > 1e-5:
        raise ValueError("Outside v46 conservative optimizer learning-rate bounds")
    fresh_output(args.output)
    snapshot, _ = snapshot_path()
    tok = tokenizer_for(snapshot)
    if tokenizer_hash(snapshot) != first["tokenizer_sha256"]:
        raise ValueError("Tokenizer identity differs from sampled trajectories")
    # Verify exact token sequence reconstructs the reviewed candidate BEFORE GPU.
    for item in active:
        rollout = rollouts[item["rollout_id"]]
        row = next(r for r in tasks["train"] if r["task_id"] == rollout["task_id"])
        expected_prefix = tok.apply_chat_template(
            [{"role": "user", "content": prompt_for(row)}],
            tokenize=True, add_generation_prompt=True)
        ids = rollout["token_ids"]
        prefix_len = rollout["prefix_length"]
        if ids[:prefix_len] != expected_prefix:
            raise ValueError("Token prefix/checkpoint/task mismatch")
        raw = tok.decode(ids[prefix_len:], skip_special_tokens=True)
        candidate, _ = parse_candidate(raw)
        if (digest(raw.encode()) != rollout["raw_response_sha256"]
                or digest(candidate.encode()) != rollout["candidate_sha256"]
                or digest(read(source_run/"responses"/
                               (rollout["rollout_id"] + ".txt")))
                != rollout["raw_response_sha256"]):
            raise ValueError("Original sampled tokens/source changed; no RL replay")
        if len(ids) > args.max_total_tokens:
            raise ValueError("Active sequence exceeds RL training budget; "
                             "do not silently drop after RLOO baseline")
    gpu = gpu_preflight(torch)
    model = load_model(snapshot)
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model = PeftModel.from_pretrained(
        model, str(starting), is_trainable=True,
        local_files_only=True,
    )
    model.train()
    enforce_same_dropout_policy(model)
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("No trainable QLoRA policy weights")
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0)
    torch.cuda.reset_peak_memory_stats(0)
    start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    for i, item in enumerate(active, 1):
        rollout = rollouts[item["rollout_id"]]
        advantage = max(-3., min(3., item["advantage"] / .10))
        objective = (
            advantage * nll(model, rollout["token_ids"],
                            rollout["prefix_length"]) / len(active))
        if not torch.isfinite(objective):
            raise ValueError("Nonfinite on-policy sequence loss")
        objective.backward()
        if i % 20 == 0 or i == len(active):
            print(json.dumps({"step_progress": i, "of": len(active),
                              "policy": "v46_rloo_review_only_unmixed_v1"}),
                  flush=True)
    torch.nn.utils.clip_grad_norm_(
        params, 1., error_if_nonfinite=True)
    optimizer.step()
    args.output.mkdir()
    final_adapter = args.output / "adapter"
    model.save_pretrained(final_adapter, safe_serialization=True)
    report = {
        "version": RUNTIME, "status": "one_on_policy_RLOO_update",
        "model": MODEL, "revision": REVISION,
        "source_rollouts_sha256": sha_roll,
        "source_reviews_sha256": digest(read(args.reviews)),
        "initial_adapter_sha256": policy_sha,
        "final_adapter_sha256": digest(read(
            final_adapter/"adapter_model.safetensors", 256*1024*1024)),
        "sampled_policy_step": policy["policy_step"],
        "updated_policy_step": policy["policy_step"] + 1,
        "active_samples": len(active),
        "contrasting_task_groups": len(set(x["task_group_id"] for x in active)),
        "reward_policy": "v46_rloo_review_only_unmixed_v1",
        "execution_reward_mixture": None,
        "optimizer_steps": 1,
        "peak_gpu_allocated_gib": torch.cuda.max_memory_allocated(0)/2**30,
        "update_wall_seconds": round(time.monotonic()-start, 3),
        "gpu_preflight": gpu,
        "candidate_source_executed": False,
        "improved_correctness_claim": False,
        "created_utc": now(),
    }
    with (args.output/"update_report.json").open("x") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps(report, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    ro = sub.add_parser("sample")
    ro.add_argument("--dataset", type=Path, required=True)
    ro.add_argument("--split", choices=("train",), default="train")
    ro.add_argument("--output", type=Path, required=True)
    ro.add_argument("--seed", type=int, default=20261118)
    ro.add_argument("--shard-index", type=int, default=0)
    ro.add_argument("--shard-target-parents", type=int, default=128)
    ro.add_argument("--starting-adapter", type=Path)
    ro.add_argument("--starting-policy-report", type=Path)
    ro.add_argument("--samples-per-task", type=int, default=4)
    up = sub.add_parser("update")
    up.add_argument("--dataset", type=Path, required=True)
    up.add_argument("--rollouts", type=Path, required=True)
    up.add_argument("--reviews", type=Path, required=True)
    up.add_argument("--output", type=Path, required=True)
    up.add_argument("--lr", type=float, default=1e-6)
    up.add_argument("--max-total-tokens", type=int, default=8192)
    a = p.parse_args(argv)
    if a.action == "sample":
        sample(a)
    else:
        update(a)


if __name__ == "__main__":
    main()

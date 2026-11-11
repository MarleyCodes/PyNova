"""v45: 20 on-policy QLoRA samples -> Git reviews -> one bounded REINFORCE update.

Reviews are static LLM opinions, NOT executed correctness or GPU benchmarks.
This module never imports, compiles, or executes external candidate/reference code.
Sampling and optimization use the local GPU only for the pinned Qwen policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from training.rl_pilot import load_model, nll
from training.v43_git_review import (
    PROMPT, ROOT as BATCH_ROOT, category, choose, forward, git,
    parse_candidate, prepare, publish, records, regular,
)
from training.v44_scoring_contract import validate_record, verify_policy

VERSION = "v45_onpolicy_static_feedback_reinforce_v1"
BRANCH = "feat/v45-20-sample-git-rl-pilot"
STATE_ROOT = Path("training/v45-local-state")


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(regular(path).read_bytes())


def write_new(path: Path, data: dict):
    with path.open("x", encoding="utf8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def read_json(path: Path) -> dict:
    data = json.loads(regular(path).read_text(encoding="utf8"))
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object: " + str(path))
    return data


def balanced_selection(rows, count):
    """Mix difficult and mid-complexity training references for reward contrast."""
    import ast

    hard = choose(rows, count)
    result = hard[::2][:count // 2]
    group_ids = {row["task_group_id"] for row, _ in result}
    moderate = {cat: [] for cat in (
        "matrix_attention", "convolution", "normalization",
        "reduction", "transform", "fused_stateful")}
    for row, meta in rows:
        if row["task_group_id"] in group_ids:
            continue
        source = row["python_reference_text"]
        try:
            node = forward(source)
            if node is None:
                continue
            complexity = sum(
                isinstance(n, (ast.Call, ast.BinOp, ast.UnaryOp, ast.If, ast.IfExp))
                for n in ast.walk(node))
        except (SyntaxError, RecursionError, ValueError):
            continue
        if not 3 <= complexity <= 18 or len(source) > 4000:
            continue
        family = category(source, node)
        moderate[family].append((abs(complexity - 8), row["upstream_id"],
                                 row, meta))
    for values in moderate.values():
        values.sort(key=lambda x: (x[0], int(x[1].split(":")[1])))
    while len(result) < count:
        progressed = False
        for family in moderate:
            while moderate[family]:
                _, _, row, meta = moderate[family].pop(0)
                if row["task_group_id"] not in group_ids:
                    result.append((row, meta))
                    group_ids.add(row["task_group_id"])
                    progressed = True
                    break
            if len(result) == count:
                break
        if not progressed:
            for row, meta in hard:
                if row["task_group_id"] not in group_ids:
                    result.append((row, meta))
                    group_ids.add(row["task_group_id"])
                    break
            else:
                raise ValueError("Not enough distinct eligible pilot tasks")
    return result


def rollout(*, batch_name: str, count: int = 20, max_new_tokens: int = 1536,
            seed: int = 20261111, checkpoint: Path = Path("training/base_checkpoint.json"),
            prior_adapter: Path | None = None,
            recovery: Path = Path("training/v40-references/recovered-20261111"),
            inventory: Path = Path("training/v41-inventory/audit-20261111"),
            do_publish: bool = False):
    if not 1 <= count <= 20 or not 256 <= max_new_tokens <= 2048:
        raise ValueError("Pilot count must be 1..20; output budget 256..2048")
    if not 0 <= seed < 2**32:
        raise ValueError("Invalid sampling seed")
    if do_publish and git("branch", "--show-current") != BRANCH:
        raise ValueError("Checkout " + BRANCH + " before publishing")
    BATCH_ROOT.mkdir(parents=True, exist_ok=True)
    STATE_ROOT.mkdir(parents=True, exist_ok=True)
    batch = BATCH_ROOT / batch_name
    state = STATE_ROOT / batch_name
    if batch.exists() or state.exists() or batch.is_symlink() or state.is_symlink():
        raise ValueError("Pilot batch/state already exists: choose a new name")
    # Preflight all sources, policy, and task selection BEFORE loading the GPU model.
    verify_policy()
    selected = balanced_selection(records(recovery, inventory), count)
    if prior_adapter is not None:
        if sha_file(Path(prior_adapter) / "adapter_model.safetensors") is None:
            raise ValueError("Missing initial LoRA weights")

    import torch

    if not torch.cuda.is_available():
        raise ValueError("CUDA required for local Qwen rollout")
    torch.manual_seed(seed)
    tokenizer, model, pinned = load_model(adapter=prior_adapter,
                                           checkpoint_path=checkpoint)
    model.eval()
    model.config.use_cache = True
    # Save the exact starting adapter BEFORE any token is sampled; no updates
    # may occur between generation and the later reviewed-reward update.
    state.mkdir(parents=True)
    adapter_dir = state / "initial_adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    # load_model pins its own initialization seed; reset to the requested
    # rollout seed AFTER model construction for reproducible sampling.
    torch.manual_seed(seed)
    adapter_sha = sha_file(adapter_dir / "adapter_model.safetensors")
    checkpoint_revision = pinned["revision"]
    rollouts = []

    def sample(prompt, ignored_model_name, ignored_timeout):
        i = len(rollouts)
        if i >= len(selected):
            raise ValueError("Generation callback invoked too often")
        ref = selected[i][0]
        if prompt != PROMPT + ref["python_reference_text"]:
            raise ValueError("Prompt/selection changed during generation")
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True)
        ids = torch.tensor([prefix], dtype=torch.long, device="cuda")
        with torch.no_grad():
            output = model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
        tokens = output[0].tolist()
        response = tokenizer.decode(tokens[len(prefix):],
                                    skip_special_tokens=True)
        candidate, generation_status = parse_candidate(response)
        rollouts.append({
            "challenge_index": i + 1, "task_id": ref["upstream_id"],
            "prompt": prompt, "prompt_sha256": sha_bytes(prompt.encode()),
            "token_ids": tokens, "prefix_length": len(prefix),
            "candidate_sha256": sha_bytes(candidate.encode()),
            "generation_status": generation_status,
            "finished_eos": tokens[-1] == tokenizer.eos_token_id,
            "policy_adapter_sha256": adapter_sha,
        })
        print(f"Sampled {i+1}/{count}: {ref['upstream_id']} "
              f"tokens={len(tokens)-len(prefix)}", flush=True)
        return response

    # v43 prepare only writes inert .py/.md/.txt; local GPU is used solely
    # for generating next-token distributions, never for running output code.
    manifest = prepare(batch, recovery, inventory, count=count,
                       model="Qwen/Qwen2.5-Coder-7B-Instruct+QLoRA",
                       generator=sample, do_publish=False,
                       selected_tasks=selected)
    if len(rollouts) != count:
        raise ValueError(f"Only {len(rollouts)}/{count} complete policy samples; "
                         "do not publish the incomplete batch")
    for task, item in zip(manifest["tasks"], rollouts):
        if (task["task_id"] != item["task_id"]
                or task["candidate_sha256"] != item["candidate_sha256"]
                or task["prompt_sha256"] != item["prompt_sha256"]):
            raise ValueError("Generated candidate and policy tokens diverged")
    rollouts_path = batch / "policy_rollouts.jsonl"
    with rollouts_path.open("x", encoding="utf8") as stream:
        for item in rollouts:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    manifest.update({
        "selection": "v45_train_only_balanced_moderate_hard_ast_heuristic",
        "policy_training_pilot": VERSION,
        "policy_adapter_sha256": adapter_sha,
        "checkpoint_revision": checkpoint_revision,
        "tokenizer_checkpoint_model": pinned["model"],
        "policy_rollouts_sha256": sha_file(rollouts_path),
        "sampling": {"seed": seed, "temperature": 1.0, "top_p": 1.0, "top_k": 0,
                     "max_new_tokens": max_new_tokens},
        "score_file_for_review": "scores-v1.jsonl",
        "scoring_policy": "autokernel_static_review_v1",
        "policy_sample_count": len(rollouts),
    })
    (batch / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf8")
    write_new(state / "policy_state.json", {
        "version": VERSION,
        "batch_name": batch_name,
        "initial_adapter_sha256": adapter_sha,
        "checkpoint": pinned,
        "published_rollouts_sha256": sha_file(rollouts_path),
        "sample_count": count,
        "initial_adapter": str(adapter_dir.resolve()),
        "candidate_source_executed": False,
        "gpu_used_only_for_policy_generation": True,
        "policy_updated": False,
    })
    del model
    if do_publish:
        publish(batch, branch=BRANCH)
    print(json.dumps({
        "stage": "rollout_complete",
        "count": count, "batch": str(batch), "local_policy": str(state),
        "published": do_publish, "next": "Request v1 scoring in ChatGPT",
    }, indent=2))
    return manifest


def load_scored(batch: Path, state: Path):
    """CPU-only audit of Git-received review rows and pinned local trajectories."""
    verify_policy()
    manifest = read_json(batch / "manifest.json")
    if (manifest.get("policy_training_pilot") != VERSION
            or manifest.get("score_file_for_review") != "scores-v1.jsonl"):
        raise ValueError("Batch lacks approved v45 rollout provenance")
    sampling = manifest.get("sampling", {})
    if (not isinstance(sampling, dict)
            or sampling.get("temperature") != 1.0
            or sampling.get("top_p") != 1.0
            or sampling.get("top_k") != 0):
        raise ValueError("RL samples must use the untruncated frozen model distribution")
    local = read_json(state / "policy_state.json")
    if (local.get("version") != VERSION
            or local.get("batch_name") != manifest.get("batch_id")
            or local.get("initial_adapter_sha256") != manifest["policy_adapter_sha256"]
            or local.get("checkpoint", {}).get("revision") != manifest["checkpoint_revision"]
            or local.get("published_rollouts_sha256") != manifest["policy_rollouts_sha256"]):
        raise ValueError("Local policy and Git batch do not match")
    if sha_file(state / "initial_adapter" / "adapter_model.safetensors") != manifest["policy_adapter_sha256"]:
        raise ValueError("Original policy adapter was changed after sampling")
    if sha_file(batch / "policy_rollouts.jsonl") != manifest["policy_rollouts_sha256"]:
        raise ValueError("Policy token trajectories were changed after sampling")
    tasks = manifest["tasks"]
    with regular(batch / "policy_rollouts.jsonl").open(encoding="utf8") as stream:
        rollout_rows = [json.loads(line) for line in stream if line.strip()]
    with regular(batch / "scores-v1.jsonl").open(encoding="utf8") as stream:
        score_rows = [json.loads(line) for line in stream if line.strip()]
    if not (len(tasks) == len(rollout_rows) == len(score_rows)
            == local["sample_count"] == manifest["policy_sample_count"]):
        raise ValueError("Incomplete batch/score/trajectory coverage")
    score_by_id = {}
    for row in score_rows:
        key = row.get("challenge_id")
        if key in score_by_id:
            raise ValueError("Duplicate score " + str(key))
        score_by_id[key] = row
    selected = []
    for i, (task, trace) in enumerate(zip(tasks, rollout_rows), 1):
        if (trace.get("challenge_index") != i or task["task_id"] != trace.get("task_id")
                or task["candidate_sha256"] != trace.get("candidate_sha256")
                or task["prompt_sha256"] != trace.get("prompt_sha256")
                or sha_bytes(trace["prompt"].encode()) != trace["prompt_sha256"]
                or trace["policy_adapter_sha256"] != manifest["policy_adapter_sha256"]):
            raise ValueError("Incorrect policy trajectory identity")
        token_ids = trace.get("token_ids")
        prefix = trace.get("prefix_length")
        if (not isinstance(token_ids, list)
                or any(type(x) is not int or x < 0 for x in token_ids)
                or type(prefix) is not int or not 0 < prefix < len(token_ids)
                or len(token_ids) > 8192):
            raise ValueError("Invalid saved token sequence")
        if sha_file(batch / task["candidate_path"]) != task["candidate_sha256"]:
            raise ValueError("Candidate source differs from the reviewed source")
        row = score_by_id.pop(task["challenge_id"], None)
        if row is None:
            raise ValueError("Missing v1 score for " + task["challenge_id"])
        reward = validate_record(row, task)
        selected.append((task, trace, row, reward))
    if score_by_id:
        raise ValueError("Unknown extra score IDs")
    return local, manifest, selected


def audit(batch: Path, state: Path):
    _, _, selected = load_scored(batch, state)
    rewards = [r for _, _, _, r in selected if r is not None]
    result = {
        "status": "ready" if len(rewards) > 1 and max(rewards) > min(rewards)
                  else "no_reward_variation",
        "total_candidates": len(selected),
        "scored": len(rewards),
        "unscorable": len(selected) - len(rewards),
        "nonzero_rewards": sum(v > 0 for v in rewards),
        "mean_proxy_reward": sum(rewards) / len(rewards) if rewards else None,
        "source_executed": False,
        "benchmark_measured": False,
    }
    print(json.dumps(result, indent=2))
    return result


def update(*, batch: Path, state: Path, lr: float = 1e-6,
           max_total_tokens: int = 4096):
    if not 1e-7 <= lr <= 1e-5 or not 512 <= max_total_tokens <= 8192:
        raise ValueError("Training hyperparameters exceed bounded pilot limits")
    if (state / "training_report.json").exists() or (state / "final_adapter").exists():
        raise ValueError("This policy batch already has training output; no repeat update")
    local, manifest, selected = load_scored(batch, state)
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    tokenizer, model, pinned = load_model(
        adapter=state / "initial_adapter",
        checkpoint_path=Path("training/base_checkpoint.json"))
    if pinned != local["checkpoint"]:
        raise ValueError("Pinned model snapshot changed")
    # Verify tokens precisely reproduce the reviewed candidate. This is an
    # on-policy update only if the original policy+tokens match the rollout.
    train = []
    excluded = []
    for task, trace, score, value in selected:
        if value is None:
            excluded.append((task["challenge_id"], "unscorable"))
            continue
        ids = trace["token_ids"]
        prefix = trace["prefix_length"]
        expected = tokenizer.apply_chat_template(
            [{"role": "user", "content": trace["prompt"]}],
            tokenize=True, add_generation_prompt=True)
        if ids[:prefix] != expected:
            raise ValueError("Saved prompt tokens don't match frozen tokenizer")
        raw = tokenizer.decode(ids[prefix:], skip_special_tokens=True)
        source, status = parse_candidate(raw)
        if (sha_bytes(source.encode()) != task["candidate_sha256"]
                or status != trace["generation_status"]):
            raise ValueError("Model tokens do not reconstruct reviewed source")
        if len(ids) > max_total_tokens:
            excluded.append((task["challenge_id"], "sequence_exceeds_training_cap"))
            continue
        train.append((task, ids, prefix, value))
    rewards = [x[-1] for x in train]
    do_step = len(rewards) > 1 and max(rewards) > min(rewards)
    output = state / "final_adapter"
    model.eval()
    model.config.use_cache = False
    if do_step:
        params = [p for p in model.parameters() if p.requires_grad]
        if not params:
            raise ValueError("No trainable LoRA parameters")
        std = math.sqrt(sum((r - sum(rewards)/len(rewards))**2 for r in rewards)
                        / len(rewards))
        denom = max(std, 0.05)
        optim = torch.optim.AdamW(params, lr=lr, weight_decay=0.)
        optim.zero_grad(set_to_none=True)
        for task, token_ids, prefix_len, reward in train:
            other_mean = (sum(rewards) - reward) / (len(rewards) - 1)
            advantage = max(-3.0, min(3.0, (reward - other_mean) / denom))
            # REINFORCE score-function estimator: negative reward-weighted
            # log-probability of the exact sampled completion.
            objective = advantage * nll(model, token_ids, prefix_len) / len(train)
            if not torch.isfinite(objective):
                raise ValueError("Nonfinite policy-gradient objective")
            objective.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0,
                                        error_if_nonfinite=True)
        optim.step()
    model.save_pretrained(output, safe_serialization=True)
    report = {
        "version": VERSION,
        "status": "one_reinforce_update_complete" if do_step else "no_learning_signal",
        "train_samples": len(train), "excluded": excluded,
        "reviewed_scores": len(selected),
        "nonzero_rewards": sum(x > 0 for x in rewards),
        "reward_min": min(rewards) if rewards else None,
        "reward_max": max(rewards) if rewards else None,
        "initial_adapter_sha256": manifest["policy_adapter_sha256"],
        "final_adapter_sha256": sha_file(output / "adapter_model.safetensors"),
        "optimizer_steps": 1 if do_step else 0,
        "learning_rate": lr if do_step else None,
        "reward_type": "unverified_llm_static_opinion_proxy",
        "gpu_correctness_verified": False,
        "gpu_speedup_measured": False,
        "candidate_source_executed": False,
        "model_quality_improvement_established": False,
        "final_adapter_path": str(output.resolve()),
    }
    write_new(state / "training_report.json", report)
    print(json.dumps(report, indent=2))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    ro = sub.add_parser("rollout")
    ro.add_argument("--batch", default="policy20-20261111")
    ro.add_argument("--count", type=int, default=20)
    ro.add_argument("--max-new-tokens", type=int, default=1536)
    ro.add_argument("--seed", type=int, default=20261111)
    ro.add_argument("--checkpoint", type=Path,
                    default=Path("training/base_checkpoint.json"))
    ro.add_argument("--adapter", type=Path)
    ro.add_argument("--publish", action="store_true")
    for name in ("audit", "update"):
        action = sub.add_parser(name)
        action.add_argument("--batch", default="policy20-20261111")
        if name == "update":
            action.add_argument("--lr", type=float, default=1e-6)
            action.add_argument("--max-total-tokens", type=int, default=4096)
    a = p.parse_args(argv)
    try:
        if a.action == "rollout":
            rollout(batch_name=a.batch, count=a.count,
                    max_new_tokens=a.max_new_tokens, seed=a.seed,
                    checkpoint=a.checkpoint, prior_adapter=a.adapter,
                    do_publish=a.publish)
        elif a.action == "audit":
            audit(BATCH_ROOT / a.batch, STATE_ROOT / a.batch)
        else:
            update(batch=BATCH_ROOT / a.batch, state=STATE_ROOT / a.batch,
                   lr=a.lr, max_total_tokens=a.max_total_tokens)
    except (OSError, ValueError) as exc:
        p.exit(2, "v45 pilot refused: " + str(exc) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

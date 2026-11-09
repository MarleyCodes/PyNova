"""Frozen 14B QLoRA baseline-vs-trained evaluation (static-only, no candidate execution).

Runs the initial and updated adapters independently, pairing generation by a
fixed seed per holdout task/trial. Each sample is committed to a new immutable
JSON record so a stopped run can resume without regenerating finished samples.

Generated Python is NEVER imported, compiled or executed. The reward is only
a structural AST-validator result, NOT proof of correctness or speed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from autokernel.ollama import extract_source, task_prompt
from autokernel.task_catalog import BY_ID, RESERVED_RL_HOLDOUT
from training.multitask_rl_static import (
    POLICY, _load_rollout, _read_json, sha256, static_reward,
)
from training.rl_pilot import load_model, resolve_checkpoint

VERSION = "heldout_qlora_14b_static_v1"
ARMS = ("baseline", "trained")
HOLDOUTS = tuple(sorted(RESERVED_RL_HOLDOUT))


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sample_seed(base_seed, task_id, trial):
    message = f"{VERSION}|{base_seed}|{task_id}|{trial}"
    return int.from_bytes(hashlib.sha256(message.encode()).digest()[:4], "big")


def _atomic_json(path, data):
    """Create new evidence atomically, without overwriting an existing file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise ValueError(f"Evidence already exists: {path}")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp",
        delete=False,
    ) as handle:
        tmp = Path(handle.name)
        try:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        # Atomic no-replace on the same filesystem, even if another process
        # creates the file between the existence check and this link.
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def verify_training_run(training_run, checkpoint_path):
    """Reject mismatched/modified training evidence before loading any GPU model."""
    run = Path(training_run)
    data = _load_rollout(run)
    report = _read_json(run / "update_report.json")
    checkpoint = resolve_checkpoint(checkpoint_path)
    if checkpoint != data["checkpoint"]:
        raise ValueError("Evaluation checkpoint differs from frozen training checkpoint")
    if set(data["task_ids"]) & set(HOLDOUTS):
        raise ValueError("Holdout task leaked into RL training rollout")
    if not HOLDOUTS or any(
        name not in BY_ID or name in data["task_ids"] for name in HOLDOUTS
    ):
        raise ValueError("Frozen RL holdout catalog is inconsistent")
    if (report.get("status") != "updated"
            or report.get("reload_weights_exact") is not True
            or report.get("rollout_sha256") != sha256(run / "rollout.json")
            or report.get("scores_sha256") != sha256(run / "scores.json")
            or report.get("samples_total") != len(data["samples"])):
        raise ValueError("Training report is absent, incomplete or mismatched")
    initial = run / "initial_adapter"
    trained = run / "updated_adapter"
    if (initial.is_symlink() or trained.is_symlink()
            or not initial.is_dir() or not trained.is_dir()):
        raise ValueError("Missing or symlinked initial/updated LoRA adapter")
    hashes = {
        "baseline": sha256(initial / "adapter_model.safetensors"),
        "trained": sha256(trained / "adapter_model.safetensors"),
    }
    if hashes["baseline"] != data["initial_adapter_sha256"]:
        raise ValueError("The frozen initial LoRA adapter changed")
    if hashes["baseline"] == hashes["trained"]:
        raise ValueError("The updated adapter is byte-identical to the baseline")
    return {"checkpoint": checkpoint, "adapter_sha256": hashes,
            "training_rollout_sha256": sha256(run / "rollout.json"),
            "training_scores_sha256": sha256(run / "scores.json"),
            "training_update_report_sha256": sha256(run / "update_report.json")}


def make_plan(training_run, checkpoint_path, *, trials=5, seed=20261110,
              max_new_tokens=1024):
    if type(trials) is not int or not 1 <= trials <= 100:
        raise ValueError("trials must be between 1 and 100")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a 32-bit unsigned integer")
    if type(max_new_tokens) is not int or not 128 <= max_new_tokens <= 1536:
        raise ValueError("max_new_tokens must be 128-1536")
    verified = verify_training_run(training_run, checkpoint_path)
    return {
        "version": VERSION, "policy": POLICY,
        "holdouts": list(HOLDOUTS), "trials_per_task": trials,
        "seed": seed, "max_new_tokens": max_new_tokens,
        "sampling": {"do_sample": True, "temperature": 1.0,
                     "top_p": 1.0, "top_k": 0},
        "prompt_sha256": {t: text_sha(task_prompt(t)) for t in HOLDOUTS},
        "candidate_gpu_execution": "prohibited",
        "measurement": "static_structure_only_not_gpu_correctness_or_speed",
        **verified,
    }


def _record_path(output, arm, task_id, trial):
    if arm not in ARMS or task_id not in HOLDOUTS or not 1 <= trial <= 100:
        raise ValueError("Invalid evaluation record identity")
    return Path(output) / arm / f"{task_id}-{trial:03d}.json"


def check_record(path, arm, task_id, trial, plan):
    rec = _read_json(path)
    if (rec.get("version") != VERSION
            or rec.get("arm") != arm
            or rec.get("task_id") != task_id
            or rec.get("trial") != trial
            or rec.get("seed") != sample_seed(plan["seed"], task_id, trial)
            or rec.get("prompt_sha256") != plan["prompt_sha256"][task_id]
            or rec.get("adapter_sha256") != plan["adapter_sha256"][arm]):
        raise ValueError(f"Sample provenance mismatch: {path}")
    src = rec.get("source")
    if (not isinstance(src, str)
            or rec.get("source_sha256") != text_sha(src)
            or rec.get("reward") != static_reward(src)):
        raise ValueError(f"Sample source or structural score changed: {path}")
    return rec


def collect_records(output, arm, plan, *, require_complete):
    folder = Path(output) / arm
    expected = {
        _record_path(output, arm, task_id, trial).name
        for task_id in HOLDOUTS for trial in range(1, plan["trials_per_task"] + 1)
    }
    if folder.exists() and (folder.is_symlink() or not folder.is_dir()):
        raise ValueError(f"Record directory is not a normal directory: {folder}")
    actual = {p.name for p in folder.glob("*.json")} if folder.exists() else set()
    if actual - expected:
        raise ValueError(f"Unexpected records for {arm}: {sorted(actual - expected)}")
    if require_complete and actual != expected:
        raise ValueError(f"{arm} is incomplete: {len(actual)}/{len(expected)} records")
    result = {}
    for task_id in HOLDOUTS:
        for trial in range(1, plan["trials_per_task"] + 1):
            p = _record_path(output, arm, task_id, trial)
            if p.name in actual:
                result[(task_id, trial)] = check_record(p, arm, task_id, trial, plan)
    return result


def _load_plan(output, expected):
    plan_path = Path(output) / "evaluation_plan.json"
    if plan_path.exists() or plan_path.is_symlink():
        plan = _read_json(plan_path)
        if plan != expected:
            raise ValueError("Existing evaluation plan differs; choose a new output")
    else:
        if Path(output).is_symlink():
            raise ValueError("Output directory cannot be a symlink")
        _atomic_json(plan_path, expected)
    return expected


def run_arm(*, training_run, output, checkpoint_path, arm,
            trials=5, seed=20261110, max_new_tokens=1024):
    if arm not in ARMS:
        raise ValueError("arm must be baseline or trained")
    plan = make_plan(training_run, checkpoint_path, trials=trials, seed=seed,
                     max_new_tokens=max_new_tokens)
    _load_plan(output, plan)
    done = collect_records(output, arm, plan, require_complete=False)
    total = len(HOLDOUTS) * trials
    if len(done) == total:
        print(f"{arm} already complete: {total}/{total}", flush=True)
        return
    adapter = Path(training_run) / ("initial_adapter" if arm == "baseline"
                                    else "updated_adapter")
    import torch
    tokenizer, model, loaded = load_model(adapter, checkpoint_path=checkpoint_path)
    if loaded != plan["checkpoint"]:
        raise ValueError("Loaded checkpoint differs from frozen evaluation plan")
    model.eval()
    model.config.use_cache = True

    completed = len(done)
    print(f"{arm}: resuming at {completed}/{total} frozen-holdout samples", flush=True)
    for task_id in HOLDOUTS:
        prompt = task_prompt(task_id)
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True,
        )
        ids = torch.tensor([prefix], device="cuda")
        for trial in range(1, trials + 1):
            if (task_id, trial) in done:
                continue
            local_seed = sample_seed(seed, task_id, trial)
            # Exactly the same prompt, sampling settings and independent seed
            # are used for this task/trial in both arms.
            torch.manual_seed(local_seed)
            with torch.no_grad():
                generated = model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids),
                    do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                )
            tokens = generated[0].tolist()
            completion = tokens[len(prefix):]
            response = tokenizer.decode(completion, skip_special_tokens=True)
            source = extract_source(response, allow_surrounding_prose=True)
            graded = static_reward(source)
            record = {
                "version": VERSION, "arm": arm, "task_id": task_id,
                "trial": trial, "seed": local_seed,
                "prompt_sha256": plan["prompt_sha256"][task_id],
                "adapter_sha256": plan["adapter_sha256"][arm],
                "response_sha256": text_sha(response),
                "source_sha256": text_sha(source),
                "source": source, "reward": graded,
                "prompt_tokens": len(prefix),
                "completion_tokens": len(completion),
                "length_limit_reached": len(completion) >= max_new_tokens,
            }
            _atomic_json(_record_path(output, arm, task_id, trial), record)
            completed += 1
            print(f"{arm} {completed}/{total} {task_id} trial={trial} "
                  f"static_{'pass' if graded['static_pass'] else 'fail'} "
                  f"reward={graded['value']:+.3f}", flush=True)
    print(f"{arm}: complete, {completed}/{total}. Generated kernels were NOT executed.",
          flush=True)


def compare(*, training_run, output, checkpoint_path):
    """Verify both complete arms and produce a non-execution paired summary."""
    saved = _read_json(Path(output) / "evaluation_plan.json")
    if saved.get("version") != VERSION or tuple(saved.get("holdouts", ())) != HOLDOUTS:
        raise ValueError("Invalid frozen-holdout evaluation plan")
    expected = make_plan(training_run, checkpoint_path,
                         trials=saved["trials_per_task"], seed=saved["seed"],
                         max_new_tokens=saved["max_new_tokens"])
    if saved != expected:
        raise ValueError("Evaluation plan differs from frozen training evidence")
    baseline = collect_records(output, "baseline", saved, require_complete=True)
    trained = collect_records(output, "trained", saved, require_complete=True)

    details = []
    b_total = t_total = improved = regressed = 0
    for task_id in HOLDOUTS:
        b_pass = t_pass = better = worse = both = neither = 0
        for trial in range(1, saved["trials_per_task"] + 1):
            b = baseline[(task_id, trial)]["reward"]["static_pass"]
            t = trained[(task_id, trial)]["reward"]["static_pass"]
            b_pass += int(b)
            t_pass += int(t)
            better += int(t and not b)
            worse += int(b and not t)
            both += int(b and t)
            neither += int(not b and not t)
        b_total += b_pass
        t_total += t_pass
        improved += better
        regressed += worse
        details.append({
            "task_id": task_id, "trials": saved["trials_per_task"],
            "baseline_static_pass": b_pass, "trained_static_pass": t_pass,
            "trained_only_pass": better, "baseline_only_pass": worse,
            "both_pass": both, "neither_pass": neither,
            "difference_percentage_points": round(
                100 * (t_pass - b_pass) / saved["trials_per_task"], 3),
        })
    n = len(HOLDOUTS) * saved["trials_per_task"]
    result = {
        "version": VERSION,
        "status": "complete", "samples_per_arm": n,
        "baseline_static_pass": b_total,
        "trained_static_pass": t_total,
        "baseline_static_pass_rate": b_total / n,
        "trained_static_pass_rate": t_total / n,
        "difference_percentage_points": round(100 * (t_total-b_total)/n, 3),
        "trained_only_pass": improved, "baseline_only_pass": regressed,
        "by_task": details,
        "source_training_update_report_sha256":
            saved["training_update_report_sha256"],
        "generated_kernel_executed": False,
        "gpu_correctness_or_speed_evaluated": False,
        "quality_improvement_demonstrated": False,
        "limitations": (
            "Only three fixed held-out tasks and multiple stochastic samples "
            "per task; paired-seed static validity is descriptive, not a "
            "GPU-correctness or speed claim. Samples within tasks are not "
            "independent task-level replications."
        ),
    }
    report_path = Path(output) / "evaluation_report.json"
    if report_path.exists() or report_path.is_symlink():
        if _read_json(report_path) != result:
            raise ValueError("Existing evaluation report differs from recomputed result")
    else:
        _atomic_json(report_path, result)
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    for phase in ("run", "report"):
        p = sub.add_parser(phase)
        p.add_argument("--training-run", type=Path, required=True)
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        if phase == "run":
            p.add_argument("--arm", choices=ARMS, required=True)
            p.add_argument("--trials", type=int, default=5)
            p.add_argument("--seed", type=int, default=20261110)
            p.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args(argv)
    if args.phase == "run":
        run_arm(training_run=args.training_run, output=args.output,
                checkpoint_path=args.checkpoint, arm=args.arm,
                trials=args.trials, seed=args.seed,
                max_new_tokens=args.max_new_tokens)
    else:
        compare(training_run=args.training_run, output=args.output,
                checkpoint_path=args.checkpoint)


if __name__ == "__main__":
    main()

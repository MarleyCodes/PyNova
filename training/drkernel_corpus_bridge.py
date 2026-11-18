"""CPU-only Dataset/Training boundary for corpus-scale DrKernel-8B RL.

Use Dataset's *versioned* task bundles, never source-only row-count claims.
The five-axis v46 rubric and grouped RLOO implementation are IMPORTED from
the existing project. Execution truth is a distinct Dataset-owned evidence
channel. This module never runs generated source or launches CUDA.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from training.v46_grouped_rl import (
    POLICY_ID, POLICY_PATH, active_advantages, score_reward,
)

VERSION = "pynova_drkernel_corpus_task_manifest_v1"
ROLLOUT_VERSION = "pynova_drkernel_policy_rollout_v1"
EXECUTION_VERSION = "pynova_dataset_native_audited_outcome_v1"
SPLITS = ("train", "dev", "final")
SHA = re.compile(r"^[0-9a-f]{64}$")
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_REFERENCE = 500_000
MAX_TASKS = 150_000


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def read(path: Path, cap=MAX_FILE_BYTES) -> bytes:
    path = Path(path)
    if (path.is_symlink() or not path.is_file()
            or path.stat().st_size > cap):
        raise ValueError("Absent, symbolic, or oversized evidence: " + str(path))
    return path.read_bytes()


def obj(blob):
    value = json.loads(blob, parse_constant=lambda x: (_ for _ in ()).throw(
        ValueError("Nonfinite JSON is disallowed")))
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def rows(path: Path) -> list[dict]:
    blob = read(path)
    if not blob.endswith(b"\n") or not blob:
        raise ValueError("JSONL must be nonempty and newline terminated")
    result = [obj(line) for line in blob.splitlines()]
    if len(result) > MAX_TASKS:
        raise ValueError("Exceeded supported corpus row count")
    return result


def safe_child(root: Path, filename: str) -> Path:
    if (not isinstance(filename, str) or not filename
            or Path(filename).is_absolute() or Path(filename).name != filename
            or filename.startswith(".") or "\\" in filename):
        raise ValueError("Artifact filenames must be immediate children")
    return root / filename


def require_sha(value, meaning):
    if not isinstance(value, str) or SHA.fullmatch(value) is None:
        raise ValueError("Invalid SHA-256 for " + meaning)


def verify_reference(row: dict):
    ref = row.get("reference_python_text")
    if not isinstance(ref, str) or not 1 <= len(ref) <= MAX_REFERENCE:
        raise ValueError("Missing original PyTorch Model reference")
    if digest(ref.encode()) != row.get("reference_sha256"):
        raise ValueError("Reference source SHA mismatch")
    try:
        tree = ast.parse(ref)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Original reference is not parseable Python") from exc
    if len([n for n in tree.body if isinstance(n, ast.ClassDef)
            and n.name == "Model"]) != 1:
        raise ValueError("Reference must contain exactly one original Model class")
    provider = row.get("input_provider")
    if provider == "source_helpers":
        for function in ("get_inputs", "get_init_inputs"):
            if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                       and n.name == function for n in tree.body):
                raise ValueError("Missing source input helper: " + function)
    elif provider == "trusted_native_contract":
        if row.get("reference_origin") != "dataset_native_contract":
            raise ValueError("Native contract helper exception requires Dataset provenance")
    else:
        raise ValueError("Unknown input_provider; cannot fabricate fixtures")
    return ref


def load_task_bundle(root: Path):
    """Read only; require Dataset-owned sealed train/dev/final parent partition."""
    root = Path(root)
    manifest_raw = read(root / "manifest.json", 300_000)
    manifest = obj(manifest_raw)
    if (manifest.get("schema_version") != VERSION
            or manifest.get("owner") != "Dataset"
            or manifest.get("required_interface") != "triton_python_ModelNew"
            or not isinstance(manifest.get("source_revision"), str)
            or not manifest["source_revision"].strip()
            or set(manifest.get("files", {})) != set(SPLITS)):
        raise ValueError("Not a compatible Dataset-owned v1 task manifest")
    tasks, parent_splits, seen_task_ids = {}, {}, set()
    for split in SPLITS:
        spec = manifest["files"][split]
        if (not isinstance(spec, dict)
                or set(spec) != {"path", "sha256", "count"}
                or type(spec["count"]) is not int or spec["count"] < 1):
            raise ValueError("Missing full frozen split specification")
        require_sha(spec["sha256"], f"{split} split")
        file = safe_child(root, spec["path"])
        blob = read(file)
        if digest(blob) != spec["sha256"]:
            raise ValueError("Split data digest differs: " + split)
        items = rows(file)
        if len(items) != spec["count"]:
            raise ValueError("Split count differs from immutable manifest")
        tasks[split] = items
        for row in items:
            if not isinstance(row, dict):
                raise ValueError("Invalid task")
            task_id = row.get("task_id")
            parent = row.get("parent_task_id")
            group = row.get("task_group_id")
            if (not all(isinstance(x, str) and x.strip()
                        for x in (task_id, parent, group))
                    or not re.fullmatch(r"[A-Za-z0-9_.:-]+", task_id)
                    or row.get("split") != split or task_id in seen_task_ids):
                raise ValueError("Duplicate/invalid task identity or split")
            if parent in parent_splits and parent_splits[parent] != split:
                raise ValueError("Parent ancestry leaks across splits")
            if group in parent_splits and parent_splits[group] != split:
                raise ValueError("Task group leaks across splits")
            parent_splits[parent] = split
            parent_splits[group] = split
            seen_task_ids.add(task_id)
            verify_reference(row)
            contract = row.get("correctness_contract")
            if (not isinstance(contract, dict)
                    or not isinstance(contract.get("task_id"), str)
                    or contract.get("task_id") != task_id
                    or not isinstance(contract.get("verifier"), str)
                    or not contract["verifier"].strip()
                    or not isinstance(contract.get("backend_requirements"), dict)
                    or contract["backend_requirements"].get("must_execute_triton")
                    is not True):
                raise ValueError("No explicit trusted ModelNew Triton correctness contract")
            require_sha(contract.get("sha256"), "native correctness contract")
            require_sha(row.get("reference_sha256"), "reference code")
            if row.get("target_source") is not None and split != "train":
                raise ValueError("Evaluation split includes a target solution")
    return manifest, tasks, digest(manifest_raw)


def validate_rollouts(path: Path, manifest: dict, tasks: dict, task_digest: str,
                      *, require_source_files: bool = False):
    """Fresh, exact-policy sampled tokens; historical trajectories are NOT on-policy."""
    raw = read(path)
    samples = rows(path)
    lookup = {r["task_id"]: r for split in SPLITS for r in tasks[split]}
    by_id, policy_identity = {}, None
    for sample in samples:
        key = sample.get("rollout_id")
        task = lookup.get(sample.get("task_id"))
        if (sample.get("schema_version") != ROLLOUT_VERSION
                or not isinstance(key, str) or not key.strip()
                or key in by_id or task is None):
            raise ValueError("Invalid or duplicate rollout identity")
        for k in ("task_id", "parent_task_id", "task_group_id", "split"):
            if sample.get(k) != task[k]:
                raise ValueError("Rollout task ancestry mismatch: " + k)
        for key_hash in ("raw_response_sha256", "candidate_sha256",
                         "prompt_sha256", "policy_adapter_sha256",
                         "tokenizer_sha256", "base_revision_sha256"):
            require_sha(sample.get(key_hash), key_hash)
        if sample.get("task_manifest_sha256") != task_digest:
            raise ValueError("Rollout task manifest identity mismatch")
        if sample.get("reference_sha256") != task["reference_sha256"]:
            raise ValueError("Rollout reference source changed")
        if sample.get("contract_sha256") != task["correctness_contract"]["sha256"]:
            raise ValueError("Rollout correctness contract changed")
        settings = sample.get("generation")
        if (not isinstance(settings, dict)
                or settings.get("do_sample") is not True
                or not isinstance(settings.get("max_new_tokens"), int)
                or settings["max_new_tokens"] < 1
                or not all(isinstance(settings.get(k), (int, float))
                           for k in ("temperature", "top_p"))
                or sample.get("sampled_policy_step") is None):
            raise ValueError("Missing frozen stochastic generation settings")
        if sample.get("origin") not in ("fresh_on_policy", "historical_external"):
            raise ValueError("Unknown trajectory origin")
        tokens, prefix = sample.get("token_ids"), sample.get("prefix_length")
        if sample["origin"] == "fresh_on_policy":
            if (not isinstance(tokens, list) or len(tokens) < 2
                    or any(type(i) is not int or i < 0 for i in tokens)
                    or type(prefix) is not int or not 0 < prefix < len(tokens)
                    or len(tokens) > 32768):
                raise ValueError("On-policy samples must keep original full tokens")
        elif tokens is not None:
            raise ValueError("Historical/external tokens cannot masquerade as on-policy")
        if sample.get("source_executed") is not False:
            raise ValueError("Generation record cannot assert code execution")
        if require_source_files:
            from training.v43_git_review import parse_candidate
            response_path = safe_child(path.parent / "responses",
                                       sample["rollout_id"] + ".txt")
            raw_response = read(response_path, 1_000_000)
            if digest(raw_response) != sample["raw_response_sha256"]:
                raise ValueError("Saved model response bytes differ from rollout")
            text = raw_response.decode("utf-8")
            candidate, status = parse_candidate(text)
            if (digest(candidate.encode()) != sample["candidate_sha256"]
                    or status != sample.get("generation_status")):
                raise ValueError("Extracted source/parse state differs from original output")
        identity = (sample["base_revision_sha256"],
                    sample["tokenizer_sha256"],
                    sample["policy_adapter_sha256"],
                    sample["sampled_policy_step"],
                    json.dumps(settings, sort_keys=True))
        if policy_identity is None:
            policy_identity = identity
        elif identity != policy_identity:
            raise ValueError("Mixed policy/checkpoint/generation settings in one batch")
        by_id[key] = sample
    return by_id, digest(raw)


def import_reviews(review_file: Path, rollouts: dict, tasks: dict):
    """Use existing v46 score_reward verbatim; NEVER turn review into GPU pass."""
    lookup = {r["task_id"]: r for split in SPLITS for r in tasks[split]}
    records = rows(review_file)
    policy_blob = read(POLICY_PATH, 50_000)
    policy_sha = digest(policy_blob)
    by_rollout = {}
    for record in records:
        rid = record.get("rollout_id")
        sample = rollouts.get(rid)
        if sample is None or rid in by_rollout:
            raise ValueError("Duplicate/unknown review rollout identity")
        task = lookup[sample["task_id"]]
        if (record.get("raw_response_sha256") != sample["raw_response_sha256"]
                or record.get("prompt_sha256") != sample["prompt_sha256"]
                or record.get("execution_risk_status") == "not_assessed" and
                record.get("candidate_executed") is True):
            raise ValueError("Reviewer score/source association invalid")
        dummy = {
            "challenge_id": rid,
            "task_id": sample["task_id"],
            "reference_sha256": task["reference_sha256"],
            "candidate_sha256": sample["candidate_sha256"],
        }
        value = score_reward(record, dummy,
                             {"scoring_policy_sha256": policy_sha})
        by_rollout[rid] = {
            "review_policy": POLICY_ID, "review_policy_sha256": policy_sha,
            "axes": record["axes"], "evidence": record["evidence"],
            "quality": 100.0 * value if value is not None else (
                100.0 * quality_any_risk(record)),
            "review_training_reward": value,
            "review_eligible": value is not None,
            "risk_status": record["execution_risk_status"],
            "risk_findings": record["execution_risk_findings"],
            "verified_correctness": None,
            "measured_speedup": None,
        }
    return by_rollout


def quality_any_risk(record):
    """Diagnostic quality never disappears because code has execution risk."""
    from training.v46_grouped_rl import quality_from_axes
    return quality_from_axes(record["axes"])


def import_execution(execution_file: Path, rollouts: dict, tasks: dict,
                     independent_replay=None):
    """Link Dataset's auditor-backed outcomes; do NOT independently award pass.

    This bridge requires an external Dataset-issued audit proof. Structural
    checks alone are insufficient for GPU success. For now only records with
    an auditor-controlled result and backend trace can become usable labels.
    """
    lookup = {r["task_id"]: r for split in SPLITS for r in tasks[split]}
    results = {}
    for item in rows(execution_file):
        rid = item.get("rollout_id")
        sample = rollouts.get(rid)
        if rid in results or sample is None:
            raise ValueError("Unknown/duplicate execution result")
        task = lookup[sample["task_id"]]
        if (item.get("schema_version") != EXECUTION_VERSION
                or item.get("task_id") != sample["task_id"]
                or item.get("candidate_sha256") != sample["candidate_sha256"]
                or item.get("raw_response_sha256") != sample["raw_response_sha256"]
                or item.get("contract_sha256") != task["correctness_contract"]["sha256"]):
            raise ValueError("Execution/provenance identity mismatch")
        status = item.get("status")
        if status not in ("correctness_passed", "correctness_failed",
                          "candidate_execution_failed", "static_safety_rejection",
                          "infrastructure_failure", "not_attempted"):
            raise ValueError("Unknown distinct execution/infrastructure status")
        authenticated = (item.get("dataset_audit_status") ==
                         "independently_audited_from_worker_logs")
        verified = False
        backend_launches = None
        if status in ("correctness_passed", "correctness_failed",
                      "candidate_execution_failed"):
            require_sha(item.get("audit_receipt_sha256"), "Dataset audit receipt")
            require_sha(item.get("worker_log_sha256"), "worker evidence")
            if not authenticated:
                raise ValueError("No independent Dataset audit for candidate result")
            # Only a separately trusted Dataset-owned replay function may
            # promote execution results. Never trust self-attesting booleans.
            if independent_replay is not None:
                evidence = independent_replay(item, sample, task)
                if (not isinstance(evidence, dict)
                        or evidence.get("source") != "trusted_dataset_worker_replay"
                        or evidence.get("task_id") != sample["task_id"]
                        or evidence.get("status") != status
                        or evidence.get("candidate_sha256") != sample["candidate_sha256"]
                        or evidence.get("contract_sha256") !=
                        task["correctness_contract"]["sha256"]
                        or evidence.get("worker_log_sha256") !=
                        item["worker_log_sha256"]
                        or evidence.get("audit_receipt_sha256") !=
                        item["audit_receipt_sha256"]
                        or evidence.get("numerical_reference_replayed") is not True):
                    raise ValueError("Independent execution replay has invalid identity")
                backend_launches = evidence.get("audited_triton_launch_count")
                verified = (type(backend_launches) is int
                            and backend_launches >= 1
                            and evidence.get("backend_trace_replayed") is True)
        if status == "correctness_passed":
            if (item.get("triton_launches") is None
                    or type(item.get("triton_launches")) is not int
                    or item["triton_launches"] < 1
                    or item.get("backend_trace_status") != "actual_triton_execution_verified"):
                raise ValueError("Unexecuted Triton or reference-only fallback cannot pass")
            if verified and item["triton_launches"] != backend_launches:
                raise ValueError("Reported backend launches disagree with audited evidence")
        results[rid] = {
            "status": status, "claimed_auditor": authenticated,
            "gpu_verified": verified, "execution_success": (
                status == "correctness_passed" if verified else None),
            "measured_speedup": item.get("measured_speedup") if verified else None,
            "infrastructure_failure": status == "infrastructure_failure",
            "backend_launches_reported": item.get("triton_launches"),
            "requires_dataset_audit_replay": not verified,
            "audited_triton_launch_count": backend_launches,
        }
    return results


def rloo_plan(rollouts: dict, reviews: dict, *, current_step: int | None = None,
              current_adapter_sha256: str | None = None):
    """Reuse v46's within-task leave-one-out contrasts, never mix rewards."""
    selected = []
    excluded = []
    for rid, sample in rollouts.items():
        review = reviews.get(rid)
        if review is None:
            excluded.append([rid, "unreviewed"])
            continue
        if sample["split"] != "train":
            excluded.append([rid, "not_train"])
            continue
        if sample["origin"] != "fresh_on_policy":
            excluded.append([rid, "not_on_policy"])
            continue
        if (current_step is None or current_adapter_sha256 is None
                or sample["sampled_policy_step"] != current_step
                or sample["policy_adapter_sha256"] != current_adapter_sha256):
            excluded.append([rid, "stale_policy_or_missing_identity"])
            continue
        selected.append((
            {"task_id": sample["task_id"],
             "task_group_id": sample["task_group_id"],
             "challenge_id": rid},
            sample, review, review["review_training_reward"]))
    active, groups, skipped = active_advantages(selected)
    plan = [{
        "rollout_id": task["challenge_id"],
        "task_id": task["task_id"],
        "task_group_id": task["task_group_id"],
        "advantage": advantage,
        "review_reward": value,
        "policy_adapter_sha256": trace["policy_adapter_sha256"],
        "sampled_policy_step": trace["sampled_policy_step"],
    } for task, trace, _, value, advantage in active]
    return {
        "policy": "v46_rloo_review_only_unmixed_v1",
        "update_plan_is_not_a_weight_update": True,
        "active": plan, "groups": groups,
        "excluded": excluded + skipped, "active_count": len(plan),
        "gradient_update_allowed": bool(plan),
    }


def reviewer_execution_alignment(rollouts: dict, reviews: dict, execution: dict):
    """DEV-only within-task concordance; abstain on unverified GPU labels."""
    compared, excluded = defaultdict(list), Counter()
    for rid, sample in rollouts.items():
        if sample["split"] != "dev":
            continue
        rev, exe = reviews.get(rid), execution.get(rid)
        if rev is None or exe is None:
            excluded["missing_joint_evidence"] += 1
            continue
        if not exe["gpu_verified"] or exe["execution_success"] is None:
            excluded["unverified_execution"] += 1
            continue
        compared[sample["parent_task_id"]].append((rev["quality"],
                                                    int(exe["execution_success"])))
    concordant, discordant, tied = 0, 0, 0
    positive, negative = 0, 0
    for group in compared.values():
        positive += sum(success for _, success in group)
        negative += sum(not success for _, success in group)
        for i, (score_a, pass_a) in enumerate(group):
            for score_b, pass_b in group[i+1:]:
                if pass_a == pass_b:
                    continue
                dist = (score_a - score_b) * (pass_a - pass_b)
                if dist > 0:
                    concordant += 1
                elif dist < 0:
                    discordant += 1
                else:
                    tied += 1
    pairs = concordant + discordant + tied
    return {
        "metric": "within_parent_review_rank_vs_verified_execution_v1",
        "verified_shared_dev_responses": positive + negative,
        "positive": positive, "negative": negative,
        "comparable_pairs": pairs, "concordant": concordant,
        "discordant": discordant, "review_ties": tied,
        "concordance": (
            (concordant + 0.5 * tied) / pairs if pairs else None),
        "status": "measured" if pairs else "insufficient_verified_dev_comparisons",
        "excluded": dict(excluded),
        "review_execution_reward_combination": None,
        "combination_not_selected_without_dev_evidence": True,
    }


def observed_costs(rollout_file: Path, reviews_file: Path | None,
                   execution_file: Path | None):
    """Account only recorded time/cost; never invent reviewer throughput."""
    rollouts = rows(rollout_file)
    output = {"generation_wall_seconds": None,
              "review_wall_seconds": None,
              "execution_wall_seconds": None,
              "update_wall_seconds": None,
              "review_seconds_per_candidate": None,
              "reviewed_candidates_with_timing": 0,
              "gpu_generation_cost_measured": False}
    report = rollout_file.parent / "generation_report.json"
    if report.is_file():
        info = obj(read(report, 2_000_000))
        if (info.get("rollouts_sha256") == digest(read(rollout_file))
                and info.get("status") == "completed"):
            value = info.get("costs", {}).get("generation_wall_seconds")
            if type(value) in (int, float) and math.isfinite(value) and value > 0:
                output["generation_wall_seconds"] = value
                output["gpu_generation_cost_measured"] = True
    for key, path in (("review", reviews_file), ("execution", execution_file)):
        if path is None:
            continue
        events = rows(path)
        values = [x.get(key + "_wall_seconds") for x in events]
        valid = [float(x) for x in values
                 if type(x) in (int, float) and math.isfinite(x) and x >= 0]
        if len(valid) == len(events):
            output[key + "_wall_seconds"] = sum(valid)
            if key == "review":
                output["reviewed_candidates_with_timing"] = len(valid)
                output["review_seconds_per_candidate"] = (
                    sum(valid)/len(valid) if valid else None)
    return output


def audit(args):
    manifest, tasks, manifest_sha = load_task_bundle(args.dataset)
    stats = {
        "schema_version": "pynova_drkernel_bridge_audit_v1",
        "task_manifest_sha256": manifest_sha,
        "dataset_source_revision": manifest["source_revision"],
        "counts": {split: len(tasks[split]) for split in SPLITS},
        "distinct_parent_counts": {
            split: len({r["parent_task_id"] for r in tasks[split]})
            for split in SPLITS
        },
        "no_generated_candidate_executed": True,
        "reward_combination": None,
    }
    if args.rollouts:
        samples, roll_sha = validate_rollouts(
            args.rollouts, manifest, tasks, manifest_sha,
            require_source_files=True)
        stats["rollout_count"] = len(samples)
        stats["rollout_sha256"] = roll_sha
        stats["observed_costs"] = observed_costs(
            args.rollouts, args.reviews, args.execution)
        stats["rollout_origin_counts"] = dict(Counter(x["origin"] for x in samples.values()))
        reviews = import_reviews(args.reviews, samples, tasks) if args.reviews else {}
        execution = import_execution(args.execution, samples, tasks) if args.execution else {}
        stats["reviewed_count"] = len(reviews)
        stats["execution_records_count"] = len(execution)
        stats["execution_status_counts"] = dict(Counter(
            x["status"] for x in execution.values()))
        stats["review_execution_alignment"] = reviewer_execution_alignment(
            samples, reviews, execution)
        if args.current_step is not None and args.policy_adapter_sha256:
            stats["review_rl_update_plan"] = rloo_plan(
                samples, reviews, current_step=args.current_step,
                current_adapter_sha256=args.policy_adapter_sha256)
        if args.reviews:
            stats["review_source_sha256"] = digest(read(args.reviews))
        if args.execution:
            stats["execution_source_sha256"] = digest(read(args.execution))
    if args.output:
        if args.output.exists() or args.output.is_symlink():
            raise ValueError("Audit output exists; never overwrite provenance")
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(stats, out, sort_keys=True, indent=2, allow_nan=False)
            out.write("\n")
    print(json.dumps(stats, sort_keys=True, indent=2, allow_nan=False))
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit",))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--rollouts", type=Path)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--execution", type=Path)
    p.add_argument("--current-step", type=int)
    p.add_argument("--policy-adapter-sha256")
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    if (args.reviews or args.execution) and args.rollouts is None:
        p.error("--rollouts required before review/execution join")
    audit(args)


if __name__ == "__main__":
    main()

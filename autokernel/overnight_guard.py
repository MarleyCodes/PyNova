"""Fail-closed scope guard for unattended AutoKernel v0.31 experiments.

The overnight runner MUST NOT silently expand to a different task roster,
free-form generated Python, an unexpected study manifest, or any source that
lacks exact canonical-template verification. This module never runs GPU code.
"""
import argparse
import json
from pathlib import Path

from .approval import inspect, verify, _canonical_template_proof
from .batch_workflow import DEFAULT_TASKS, BASE_PARAMS, _read_seed, _studies

EXPECTED_CONFIGS = {(128, 4), (512, 4), (1024, 4)}
EXPECTED_PAIRED_SESSIONS = len(DEFAULT_TASKS) * (2 + 3 * len(EXPECTED_CONFIGS))
EXPECTED_BASELINE_SESSIONS = len(DEFAULT_TASKS)
CANONICAL_RECORD = "candidate_trusted_template_verification"
MANUAL_RECORD = "candidate_review_approval"


def _canonical(run_dir, expected_hash):
    """Require canonical fixed-template source, regardless of existing review type.

    Workspaces created before overnight mode may already contain a genuine
    manual review approval instead of the newer canonical verification record.
    Neither route alone is proof of source identity: independently re-render
    the current trusted template and verify the exact snapshot and provenance.
    This NEVER turns a manual record into a fictitious automatic attestation.
    """
    attestation = verify(run_dir)
    details = inspect(run_dir)
    if (attestation.get("source_sha256") != expected_hash
            or details["sha256"] != expected_hash
            or attestation.get("execution_authorized") is not False
            or attestation.get("candidate_executed") is not False
            or attestation.get("training_eligible") is not False):
        raise ValueError("Overnight mode requires an unchanged, non-executed exact source authorization")

    # This check is mandatory even when verify() accepted an existing
    # human-reviewed snapshot. The overnight allowlist is stricter than
    # a general manual approval.
    _canonical_template_proof(details)

    kind = attestation.get("record_type")
    if kind == CANONICAL_RECORD:
        if (attestation.get("human_source_reviewed") is not False
                or attestation.get("operator_attestation") is not None):
            raise ValueError("Overnight canonical verification must not claim human review")
    elif kind == MANUAL_RECORD:
        if (attestation.get("review_status") != "reviewed_exact_snapshot"
                or attestation.get("operator_attestation")
                != "I have personally reviewed the exact source snapshot"):
            raise ValueError("Invalid existing manual source review")
    else:
        raise ValueError("Overnight requires a canonical verification or valid existing manual review")
    return attestation


def check_baselines(workspace):
    manifest = _read_seed(workspace)
    rows = manifest["baselines"]
    ids = [row["task_id"] for row in rows]
    if len(rows) != EXPECTED_BASELINE_SESSIONS or set(ids) != set(DEFAULT_TASKS):
        raise ValueError("Overnight mode requires the five predefined TRAIN tasks")
    for row in rows:
        if row.get("config") != BASE_PARAMS:
            raise ValueError("Unexpected overnight baseline launch configuration")
        _canonical(row["run_dir"], row["source_sha256"])
    return {
        "scope": "five_fixed_training_baselines",
        "task_ids": sorted(ids),
        "max_total_baseline_evaluations": EXPECTED_BASELINE_SESSIONS,
        "human_source_review_claimed": False,
        "gpu_executed_by_check": False,
    }


def check_studies(workspace, root):
    check_baselines(workspace)
    by_task = {r["task_id"]: r for r in _read_seed(workspace)["baselines"]}
    studies = _studies(root)
    if len(studies) != len(DEFAULT_TASKS) or (
            {manifest["task_id"] for _, manifest, _, _ in studies}
            != set(DEFAULT_TASKS)):
        raise ValueError("Overnight study roster changed unexpectedly")
    for path, manifest, baseline, candidates in studies:
        item = by_task[manifest["task_id"]]
        if (baseline["run_dir"] != Path(item["run_dir"]).resolve()
                or baseline["sha256"] != item["source_sha256"]
                or manifest.get("baseline_parameters") != BASE_PARAMS
                or len(candidates) != len(EXPECTED_CONFIGS)
                or manifest.get("required_candidate_sessions") != 3
                or manifest.get("required_control_sessions") != 2):
            raise ValueError("Unexpected baseline or repetition policy in overnight study")
        configs = set()
        for candidate, candidate_dir in candidates:
            params = candidate["config"]
            config = (params["block_size"], params["num_warps"])
            configs.add(config)
            _canonical(candidate_dir, candidate["source_sha256"])
        if configs != EXPECTED_CONFIGS:
            raise ValueError("Overnight candidates differ from preregistered grid")
    return {
        "scope": "five_predefined_training_tasks_three_fixed_configs_each",
        "task_ids": sorted(by_task),
        "max_total_paired_evaluations": EXPECTED_PAIRED_SESSIONS,
        "human_source_review_claimed": False,
        "gpu_executed_by_check": False,
        "training_eligible": False,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("baselines", "studies"))
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--study-root", type=Path)
    args = p.parse_args(argv)
    if args.mode == "baselines":
        if args.study_root:
            p.error("--study-root only for studies")
        result = check_baselines(args.workspace)
    else:
        if not args.study_root:
            p.error("studies requires --study-root")
        result = check_studies(args.workspace, args.study_root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

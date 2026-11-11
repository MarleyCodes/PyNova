"""AutoKernel v1 approved GitHub static-review record validator.

Only reads inert source and scoring JSON. Never imports or executes candidates.
This is a machine-readable schema check, NOT proof of substantive review or safety.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

POLICY_ID = "autokernel_static_review_v1"
POLICY_SHA256 = "400a88640cf4255ab1b2d4b03030e518e6296b52aaf9b0878f150e316b6569ab"
POLICY_PATH = Path(__file__).resolve().parents[1] / "docs" / "SCORING_POLICY_V1.md"
CHECKSUM_PATH = POLICY_PATH.with_suffix(".sha256")
REVIEW_TYPE = "llm_static_opinion"
RISK = {"blocked", "needs_manual_review", "no_obvious_risk_identified", "not_assessed"}
CONFIDENCE = {"low", "medium", "high"}
EVIDENCE = {"source_confirmed", "likely", "unknown"}
SEVERITY = {"blocker", "major", "minor"}
REQUIRED = {
    "policy_id", "policy_sha256", "challenge_id", "task_id",
    "reference_sha256", "candidate_sha256", "scored_entrypoint",
    "review_status", "correctness_score", "optimization_score",
    "confidence", "issues", "rationale", "evaluation_type",
    "verified_correctness", "measured_speedup",
    "execution_risk_status", "execution_risk_findings",
    "static_review_execution_permission", "requires_separate_operator_approval",
}


def hash_bytes(contents: bytes) -> str:
    return hashlib.sha256(contents).hexdigest()


def regular(path: Path) -> Path:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("File missing or symlinked: " + str(path))
    return path


def verify_policy() -> str:
    actual = hash_bytes(regular(POLICY_PATH).read_bytes())
    checksum_text = regular(CHECKSUM_PATH).read_text(encoding="ascii")
    expected_line = POLICY_SHA256 + "  SCORING_POLICY_V1.md\n"
    if actual != POLICY_SHA256 or checksum_text != expected_line:
        raise ValueError("Approved scoring policy content/hash differs from frozen v1")
    return POLICY_SHA256


def _strings(row: dict, keys: tuple[str, ...]):
    if any(not isinstance(row.get(k), str) or not row[k].strip() for k in keys):
        raise ValueError("Required non-empty string absent: " + ", ".join(keys))


def _findings(items, keys, allowed, label):
    if not isinstance(items, list):
        raise ValueError(label + " must be a list")
    for issue in items:
        if not isinstance(issue, dict) or not set(keys) <= set(issue):
            raise ValueError(label + " missing required finding fields")
        _strings(issue, tuple(keys))
        if issue.get("evidence") not in EVIDENCE:
            raise ValueError(label + " has invalid evidence level")
        if allowed is not None and issue.get("severity") not in allowed:
            raise ValueError(label + " has invalid severity")


def validate_record(row: dict, task: dict):
    if not isinstance(row, dict) or not REQUIRED <= set(row):
        raise ValueError("Policy v1 score missing mandatory fields")
    _strings(row, ("policy_id", "policy_sha256", "challenge_id", "task_id",
                   "reference_sha256", "candidate_sha256", "scored_entrypoint",
                   "rationale", "evaluation_type"))
    if (row["policy_id"] != POLICY_ID or row["policy_sha256"] != POLICY_SHA256
            or row["challenge_id"] != task["challenge_id"]
            or row["task_id"] != task["task_id"]
            or row["reference_sha256"] != task["reference_sha256"]
            or row["candidate_sha256"] != task["candidate_sha256"]):
        raise ValueError("Policy or task/source identity mismatch")
    if (row["evaluation_type"] != REVIEW_TYPE
            or row["verified_correctness"] is not None
            or row["measured_speedup"] is not None
            or row["static_review_execution_permission"] is not False
            or row["requires_separate_operator_approval"] is not True):
        raise ValueError("Static opinion cannot certify execution, speed or safety")
    if row["confidence"] not in CONFIDENCE:
        raise ValueError("Invalid reviewer confidence")
    _findings(row["issues"], ("severity", "evidence", "location", "description"),
              SEVERITY, "issues")
    _findings(row["execution_risk_findings"],
              ("location", "hazard", "evidence"), None, "execution_risk_findings")
    risk = row["execution_risk_status"]
    if risk not in RISK:
        raise ValueError("Invalid execution-risk classification")
    status = row["review_status"]
    if status == "unscorable":
        if row["correctness_score"] is not None or row["optimization_score"] is not None:
            raise ValueError("Unscorable tasks must have null scores")
        return None
    if status != "scored":
        raise ValueError("Unknown review status")
    if risk == "not_assessed":
        raise ValueError("Cannot issue v1 scores without risk triage")
    c, o = row["correctness_score"], row["optimization_score"]
    if (type(c) is not int or not 0 <= c <= 10
            or type(o) is not int or not 0 <= o <= 8):
        raise ValueError("Static-review score outside approved 0–10/0–8 bands")
    if c == 0 and o != 0:
        raise ValueError("Definite blocker must have O=0")
    return round((c / 10) ** 2 * (o / 10), 6)


def export(batch: Path, *, scores: Path | None = None, output: Path):
    verify_policy()
    batch = Path(batch)
    manifest = json.loads(regular(batch / "manifest.json").read_text(encoding="utf8"))
    if (manifest.get("version") != "v43_git_static_review_batch_v1"
            or not isinstance(manifest.get("tasks"), list)
            or not manifest["tasks"]):
        raise ValueError("Unknown/empty review-batch manifest")
    score_path = regular(scores or batch / "scores-v1.jsonl")
    raw_scores = {}
    for line in score_path.open(encoding="utf8"):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("challenge_id"), str):
            raise ValueError("Malformed review record")
        challenge = record["challenge_id"]
        if challenge in raw_scores:
            raise ValueError("Duplicate scoring record: " + challenge)
        raw_scores[challenge] = record
    results = []
    for task in manifest["tasks"]:
        challenge = task["challenge_id"]
        if challenge not in raw_scores:
            raise ValueError("Missing v1 review for " + challenge)
        record = raw_scores.pop(challenge)
        candidate = regular(batch / task["candidate_path"])
        if hash_bytes(candidate.read_bytes()) != task["candidate_sha256"]:
            raise ValueError("Candidate source changed after review: " + challenge)
        value = validate_record(record, task)
        results.append({
            "policy_id": POLICY_ID,
            "policy_sha256": POLICY_SHA256,
            "version": "v44_offline_static_proxy_reward_v1",
            "challenge_id": challenge,
            "task_id": task["task_id"],
            "task_group_id": task["task_group_id"],
            "reference_sha256": task["reference_sha256"],
            "candidate_sha256": task["candidate_sha256"],
            "review_status": record["review_status"],
            "correctness_plausibility": record["correctness_score"],
            "optimization_plausibility": record["optimization_score"],
            "execution_risk_status": record["execution_risk_status"],
            "confidence": record["confidence"],
            "reward": value,
            "reward_type": "unverified_llm_source_opinion",
            "verified_correctness": None,
            "measured_speedup": None,
            "auto_execution_authorized": False,
            "on_policy_rl_trajectory": False,
        })
    if raw_scores:
        raise ValueError("Unknown review IDs: " + str(sorted(raw_scores)))
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("New output file with existing parent required")
    with output.open("x", encoding="utf8") as stream:
        for record in results:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return {"total": len(results),
            "scored": sum(x["review_status"] == "scored" for x in results),
            "unscorable": sum(x["review_status"] == "unscorable" for x in results),
            "output": str(output)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--scores", type=Path,
                        help="Defaults to <batch>/scores-v1.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = export(args.batch, scores=args.scores, output=args.output)
    except (OSError, ValueError) as err:
        parser.exit(2, "Refused policy-v1 reward export: " + str(err) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""PY//NOVA reviewer calibration: blinded five-axis static reviews vs upstream outcomes.

Read-only. Joins one GitHub review batch against source-bound original
candidate execution evidence AFTER reviews have been committed. Upstream
correctness is not universal correctness; reviewer recommendations are not
execution outcomes. No source code is imported/executed and no SFT is relabeled.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

AXES = ("extraction", "interface", "semantic_fidelity",
        "backend_feasibility", "optimization_idea")
WEIGHTS = {
    "extraction": .10, "interface": .20,
    "semantic_fidelity": .45, "backend_feasibility": .20,
    "optimization_idea": .05,
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def file_hash(path):
    return sha(path.read_bytes())

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2,
                  allow_nan=False)
        f.write("\n")

def outcome_group(e):
    o = e.get("upstream_execution_outcome") or {}
    source = e.get("source")
    if source == "makora":
        return "measured_latency_only_no_explicit_numerical_label"
    if source != "coldstart":
        return "unsupported_source"
    if o.get("status") == "completed" and o.get("compile") is True \
            and o.get("numerical_correctness") is True \
            and o.get("decoy_kernel") is False:
        return "upstream_reported_compiled_and_correct"
    if o.get("status") in ("timeout", "pending", "queued") \
            or o.get("failure_attribution") == "infrastructure_or_queuing":
        return "upstream_infrastructure_or_queue"
    if o.get("numerical_correctness") is False:
        return "upstream_reported_numerical_failure"
    if o.get("compile") is False:
        return "upstream_reported_compilation_failure"
    if o.get("status") == "no_code":
        return "upstream_reported_no_code"
    return "upstream_unknown_or_unattributed_failure"

def validate_entry(item, packet, review, evidence):
    keys = ("candidate_id", "parent_id", "source", "source_sha256", "packet_id")
    for field in keys:
        assert packet.get(field) == item.get(field), ("packet", field)
        assert review.get(field) == item.get(field), ("review", field)
        assert evidence.get(field) == item.get(field), ("evidence", field)
    assert packet.get("candidate_execution_outcome_blinded") is True
    assert review.get("candidate_execution_outcome_blinded") is True
    assert review.get("reviewer_is_execution_evidence") is False
    assert review.get("local_gpu_correctness_verified") is False
    assert evidence.get("local_gpu_correctness_verified") is False
    assert review.get("training_approved") is False
    assert review.get("review_status") == "completed_static_review"
    assert review.get("reviewer_packet_sha256") == item["reviewer_packet_sha256"]
    assert review.get("rubric_version") == "pynova_review_5axis_v1"
    assert review.get("rubric_weights") == WEIGHTS
    obj = review.get("review")
    assert isinstance(obj, dict)
    scores = []
    for axis in AXES:
        field = obj.get(axis)
        assert isinstance(field, dict)
        assert set(field) == {"score","evidence","uncertainty"}
        score = field["score"]
        assert score is None or (type(score) is int and 0 <= score <= 10)
        assert isinstance(field["evidence"], str)
        assert isinstance(field["uncertainty"], str)
        if score is not None:
            assert field["evidence"].strip(), "Scored axis lacks evidence"
        scores.append(score)
    # Insufficiently reviewed axes must remain null, not forced to zero.
    if any(score is None for score in scores):
        assert review["weighted_review_score_0_to_10"] is None
    else:
        value = round(sum(WEIGHTS[a] * s for a,s in zip(AXES,scores)), 4)
        assert abs(value - review["weighted_review_score_0_to_10"]) < 1e-7
    assert obj["risk_triage"] in ("low","medium","high","critical","unassessable")
    assert obj["curation_recommendation"] in (
        "retain_as_candidate", "manual_review",
        "exclude_from_positive_sft","retain_for_repair_only")
    assert obj["failure_attribution"] in (
        "candidate","infrastructure","unknown","not_applicable")
    assert type(obj["confidence_0_to_100"]) is int \
        and 0 <= obj["confidence_0_to_100"] <= 100
    assert isinstance(obj.get("concrete_findings"),list)
    assert evidence.get("schema_version") == "pynova_separate_execution_evidence_v1"
    assert packet.get("schema_version") == "pynova_blinded_github_review_packet_v1"
    source_code = packet.get("extracted_candidate_source")
    if isinstance(source_code,str):
        assert sha(source_code.encode("utf-8")) == item["source_sha256"]
    else:
        assert source_code is None and item.get("source_sha256") is None

def selftest():
    assert outcome_group({
        "source":"coldstart",
        "upstream_execution_outcome":{"status":"completed","compile":True,
                                      "numerical_correctness":True,"decoy_kernel":False}
    }) == "upstream_reported_compiled_and_correct"
    assert outcome_group({
        "source":"coldstart",
        "upstream_execution_outcome":{"status":"timeout","compile":None}
    }) == "upstream_infrastructure_or_queue"
    assert outcome_group({
        "source":"coldstart",
        "upstream_execution_outcome":{"status":"failed","compile":None}
    }) == "upstream_unknown_or_unattributed_failure"
    assert outcome_group({
        "source":"makora",
        "upstream_execution_outcome":{"status":"measured_latency_reported"}
    }) == "measured_latency_only_no_explicit_numerical_label"
    assert round(sum(WEIGHTS.values()),8) == 1.
    print("Calibration self-test: 5 checks passed")

def main(args):
    root = args.batch.expanduser().resolve()
    manifest_path = root/"manifest.json"
    summary_path = root/"review_summary.json"
    if not manifest_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Batch manifest or completed review summary is missing")
    manifest = read(manifest_path)
    review_summary = read(summary_path)
    assert manifest["version"] == "pynova_github_review_handoff_v1"
    assert manifest["candidate_execution_outcome_blinded"] is True
    assert manifest["rubric_weights"] == WEIGHTS
    assert review_summary["review_records_verified"] == len(manifest["items"])
    assert len(manifest["items"]) > 0
    assert review_summary["rubric_weights"] == WEIGHTS
    assert review_summary["rubric_version"] == manifest["rubric_version"]

    out=args.output.expanduser().resolve()
    if out.exists():
        raise FileExistsError("Refusing to overwrite existing calibration output: "+str(out))
    out.mkdir(parents=True)
    joined=[]
    errors=[]
    table=Counter()
    grouped=defaultdict(list)
    for item in manifest["items"]:
        packet_path = root/item["reviewer_packet"]
        evidence_path = root/item["execution_evidence"]
        review_path = root/item["expected_review_path"]
        assert all(p.is_file() for p in (packet_path,evidence_path,review_path))
        assert file_hash(packet_path) == item["reviewer_packet_sha256"]
        assert file_hash(evidence_path) == item["execution_evidence_sha256"]
        packet=read(packet_path)
        review=read(review_path)
        evidence=read(evidence_path)
        validate_entry(item,packet,review,evidence)
        group=outcome_group(evidence)
        judgment=review["review"]
        score=review["weighted_review_score_0_to_10"]
        contradiction=(group == "upstream_reported_compiled_and_correct"
                       and judgment["curation_recommendation"] == "exclude_from_positive_sft")
        caution=(
            "reviewer_rejected_upstream_pass" if contradiction else
            "measured_latency_not_numerical_proof" if item["source"] == "makora" else
            "not_an_automatic_label_disagreement")
        entry={
            "stem":item["stem"],
            "candidate_id":item["candidate_id"],
            "parent_id":item["parent_id"],
            "source":item["source"],
            "mode":item["mode"],
            "source_sha256":item["source_sha256"],
            "review_packet_sha256":item["reviewer_packet_sha256"],
            "execution_evidence_sha256":item["execution_evidence_sha256"],
            "review_record_sha256":file_hash(review_path),
            "reviewer_weighted_score_0_to_10":score,
            "reviewer_axis_scores":{k:judgment[k]["score"] for k in AXES},
            "reviewer_recommendation":judgment["curation_recommendation"],
            "reviewer_risk_triage":judgment["risk_triage"],
            "upstream_outcome_group":group,
            "upstream_performance":(evidence.get("upstream_execution_outcome") or {}).get("performance"),
            "local_correctness_verified":False,
            "review_is_execution_evidence":False,
            "review_outcome_conflict_for_investigation":contradiction,
            "interpretation":caution,
            "priority":"inspect_upstream_test_scope_and_static_risks" if contradiction else
                       "separate_evidence_tiers",
        }
        joined.append(entry)
        table[(item["source"],group,judgment["curation_recommendation"])]+=1
        grouped[(item["source"],group)].append(score)
        if contradiction: errors.append(entry)
    with (out/"joined_evidence.jsonl").open("x",encoding="utf-8") as f:
        for row in joined:
            f.write(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
    with (out/"followup_disagreements.jsonl").open("x",encoding="utf-8") as f:
        for row in errors:
            f.write(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
    breakdown=[
        {
            "source":key[0],
            "upstream_outcome_group":key[1],
            "reviewer_recommendation":key[2],
            "count":val
        }
        for key,val in sorted(table.items())
    ]
    means=[
        {
            "source":s,"upstream_outcome_group":g,
            "n_reviewed":len(scores),
            "n_fully_scored":sum(v is not None for v in scores),
            "mean_score_fully_scored":round(sum(v for v in scores if v is not None)/
                                         sum(v is not None for v in scores),4)
                if any(v is not None for v in scores) else None
        }
        for (s,g),scores in sorted(grouped.items())
    ]
    report={
        "schema_version":"pynova_blinded_review_execution_calibration_v1",
        "status":"completed_exploratory_not_ground_truth",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "source_review_batch_manifest_sha256":file_hash(manifest_path),
        "source_review_summary_sha256":file_hash(summary_path),
        "joined_candidates":len(joined),
        "sources":dict(Counter(row["source"] for row in joined)),
        "outcomes":dict(Counter(row["upstream_outcome_group"] for row in joined)),
        "recommendations":dict(Counter(row["reviewer_recommendation"] for row in joined)),
        "disagreements_requiring_inspection":len(errors),
        "source_outcome_recommendation_matrix":breakdown,
        "source_outcome_mean_scores":means,
        "linked_evidence_sha256":file_hash(out/"joined_evidence.jsonl"),
        "disagreements_sha256":file_hash(out/"followup_disagreements.jsonl"),
        "limits":[
            "Upstream passing an exact harness does not imply universal semantic, gradient, or state compatibility.",
            "Static reviewer scores do not prove a GPU candidate fails or passes.",
            "Makora latency is an outcome proxy, not an independently reported numerical check in these records.",
            "Twelve sampled, deliberately stratified packets cannot estimate corpus-wide error rates.",
            "DrKernel-8B was already exposed to coldstart upstream material.",
            "No SFT label, RL reward calibration, or model training changed automatically.",
            "No generated Triton code executed.",
        ]
    }
    save(out/"calibration_report.json",report)
    print("=== PY//NOVA REVIEW CALIBRATION ===")
    print("Joined records:",len(joined))
    print("Upstream outcomes:",report["outcomes"])
    print("Reviewer recommendations:",report["recommendations"])
    print("Disagreements to investigate:",len(errors))
    print("Output:",out)
    print("No training labels changed; source evidence preserved.")
    return 0

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch",type=Path,default=Path("review_handoffs/v2/batch-001"))
    ap.add_argument("--output",type=Path,default=Path.home()/"pynova-corpus-v2"/"review-calibration-001")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        selftest()
    else:
        raise SystemExit(main(args))

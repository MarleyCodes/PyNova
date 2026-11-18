#!/usr/bin/env python3
"""PY//NOVA calibration v2: audit TWO-SIDED static review/outcome discordance.

Consumes already-verified, read-only calibration outputs + matching GitHub
review batches, without executing candidate code, relabeling SFT, or making API
requests. Abstentions and non-comparable upstream outcomes remain distinct.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

WEIGHTS = {
    "extraction":0.10, "interface":0.20, "semantic_fidelity":0.45,
    "backend_feasibility":0.20, "optimization_idea":0.05
}
PASS = "upstream_reported_compiled_and_correct"
FAILURES = {"upstream_reported_numerical_failure",
            "upstream_reported_compilation_failure"}
RETAIN = "retain_as_candidate"
EXCLUDE = "exclude_from_positive_sft"
ABSTAIN = {"manual_review", "retain_for_repair_only"}
OUTCOMES = {
    PASS, *FAILURES,
    "upstream_infrastructure_or_queue",
    "upstream_reported_no_code",
    "upstream_unknown_or_unattributed_failure",
    "measured_latency_only_no_explicit_numerical_label",
    "unsupported_source",
}

def sha(b):
    return hashlib.sha256(b).hexdigest()

def sha_file(p):
    return sha(p.read_bytes())

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        for n,line in enumerate(f, 1):
            if line.strip():
                try: yield json.loads(line)
                except ValueError as e: raise ValueError(f"Bad JSONL in {path}:{n}") from e

def new_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,sort_keys=True,
                  indent=2,allow_nan=False)
        f.write("\n")

def classification(group, rec):
    if group == PASS:
        if rec == RETAIN: return "explicit_pass_retained"
        if rec == EXCLUDE: return "discordance_pass_excluded"
        if rec in ABSTAIN: return "explicit_pass_abstained"
    if group in FAILURES:
        if rec == RETAIN: return "discordance_failure_retained"
        if rec == EXCLUDE: return "explicit_failure_excluded"
        if rec in ABSTAIN: return "explicit_failure_abstained"
    if group == "upstream_reported_no_code":
        return "no_code_excluded" if rec == EXCLUDE else "no_code_non_exclusion"
    if group == "upstream_infrastructure_or_queue":
        return "unresolved_infrastructure_or_queue"
    if group == "measured_latency_only_no_explicit_numerical_label":
        return "latency_only_not_numerical_ground_truth"
    return "upstream_outcome_unknown_or_unattributed"

def check_pair(batch, cal):
    b_manifest = batch/"manifest.json"
    b_summary = batch/"review_summary.json"
    c_report = cal/"calibration_report.json"
    joined = cal/"joined_evidence.jsonl"
    for path in (b_manifest,b_summary,c_report,joined):
        if not path.is_file():
            raise FileNotFoundError(path)
    bm = load(b_manifest)
    bs = load(b_summary)
    cr = load(c_report)
    assert bm["version"]=="pynova_github_review_handoff_v1"
    assert bm["rubric_weights"]==WEIGHTS
    assert bs["rubric_weights"]==WEIGHTS
    assert cr["source_review_batch_manifest_sha256"]==sha_file(b_manifest)
    assert cr["source_review_summary_sha256"]==sha_file(b_summary)
    assert cr["linked_evidence_sha256"]==sha_file(joined)
    assert cr["joined_candidates"]==len(bm["items"])
    assert bs["review_records_verified"]==len(bm["items"])
    entries = list(read_jsonl(joined))
    assert len(entries)==len(bm["items"])
    by_candidate = {(it["source"],it["candidate_id"]):it for it in bm["items"]}
    assert len(by_candidate)==len(bm["items"])
    seen=set()
    version=bs.get("review_scope_policy_version","legacy_scope_v1")
    out=[]
    for row in entries:
        key=(row["source"],row["candidate_id"])
        assert key in by_candidate and key not in seen, ("duplicate/unknown",key)
        seen.add(key)
        it=by_candidate[key]
        assert row["parent_id"]==it["parent_id"]
        assert row["source_sha256"]==it["source_sha256"]
        assert row["review_packet_sha256"]==it["reviewer_packet_sha256"]
        assert row["execution_evidence_sha256"]==it["execution_evidence_sha256"]
        assert row["upstream_outcome_group"] in OUTCOMES
        review_path=batch/it["expected_review_path"]
        assert review_path.is_file()
        assert sha_file(review_path)==row["review_record_sha256"]
        r=load(review_path)
        assert r["candidate_id"]==it["candidate_id"]
        assert r["reviewer_packet_sha256"]==it["reviewer_packet_sha256"]
        assert r["candidate_execution_outcome_blinded"] is True
        assert r["training_approved"] is False
        assert r["local_gpu_correctness_verified"] is False
        scores=r["review"]
        assert r["review"]["curation_recommendation"]==row["reviewer_recommendation"]
        for axis in WEIGHTS:
            v=scores[axis]["score"]
            assert v is None or (type(v) is int and 0<=v<=10)
            assert v==row["reviewer_axis_scores"][axis]
        vals=[scores[axis]["score"] for axis in WEIGHTS]
        score=(None if any(v is None for v in vals)
               else round(sum(WEIGHTS[axis]*scores[axis]["score"] for axis in WEIGHTS),4))
        assert r["weighted_review_score_0_to_10"]==score==row["reviewer_weighted_score_0_to_10"]
        assert row["local_correctness_verified"] is False
        assert row["review_is_execution_evidence"] is False
        group=row["upstream_outcome_group"]
        verdict=row["reviewer_recommendation"]
        cls=classification(group,verdict)
        out.append({
            "source_batch":batch.name,
            "review_scope_policy_version":version,
            "source":row["source"], "mode":row["mode"],
            "candidate_id":row["candidate_id"],
            "parent_id":row["parent_id"],
            "source_sha256":row["source_sha256"],
            "upstream_group":group,
            "reviewer_recommendation":verdict,
            "review_score_0_to_10":score,
            "classification":cls,
            "candidate_reported_execution_is_not_ground_truth":True,
            "review_record_path":str(review_path),
            "review_record_sha256":sha_file(review_path),
        })
    assert len(seen)==len(bm["items"])
    return out,{
        "batch":batch.name,"review_scope_policy_version":version,
        "batch_manifest_sha256":sha_file(b_manifest),
        "review_summary_sha256":sha_file(b_summary),
        "calibration_report_sha256":sha_file(c_report),
        "joined_evidence_sha256":sha_file(joined),
        "records":len(out),
    }

def self_test():
    checks=[
        (PASS,RETAIN,"explicit_pass_retained"),
        (PASS,EXCLUDE,"discordance_pass_excluded"),
        ("upstream_reported_numerical_failure",RETAIN,"discordance_failure_retained"),
        ("upstream_reported_compilation_failure",EXCLUDE,"explicit_failure_excluded"),
        ("upstream_reported_numerical_failure","manual_review","explicit_failure_abstained"),
        ("upstream_infrastructure_or_queue",RETAIN,"unresolved_infrastructure_or_queue"),
        ("measured_latency_only_no_explicit_numerical_label",EXCLUDE,
         "latency_only_not_numerical_ground_truth"),
        ("upstream_reported_no_code",EXCLUDE,"no_code_excluded"),
    ]
    for group,rec,expected in checks:
        assert classification(group,rec)==expected
    assert abs(sum(WEIGHTS.values())-1)<1e-10
    print("Bidirectional calibration self-test: 9 checks passed")

def main(args):
    if not args.batch or len(args.batch)!=len(args.calibration):
        raise SystemExit("Supply matching --batch and --calibration pairs")
    output=args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError("Refusing existing output directory: "+str(output))
    events=[]
    receipts=[]
    for bp,cp in zip(args.batch,args.calibration):
        rows,receipt=check_pair(bp.expanduser().resolve(),cp.expanduser().resolve())
        events.extend(rows)
        receipts.append(receipt)
    keys=[(x["source"],x["candidate_id"]) for x in events]
    assert len(set(keys))==len(keys),"Duplicate candidate across calibration batches"
    statuses=Counter(x["classification"] for x in events)
    groups=Counter((x["source_batch"],x["review_scope_policy_version"],
                    x["upstream_group"],x["reviewer_recommendation"]) for x in events)
    outcomes=Counter(x["upstream_group"] for x in events)
    total_explicit=sum(outcomes[k] for k in [PASS,*FAILURES])
    discord=[x for x in events if x["classification"].startswith("discordance_")]
    reviewed_both=sum(statuses[k] for k in
        ("explicit_pass_retained","discordance_pass_excluded",
         "discordance_failure_retained","explicit_failure_excluded"))
    declined=sum(statuses[k] for k in
        ("explicit_pass_abstained","explicit_failure_abstained"))
    report={
        "schema_version":"pynova_review_calibration_bidirectional_v2",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "status":"descriptive_calibration_not_ground_truth",
        "rows_total":len(events),
        "rows_with_explicit_upstream_pass_or_failure":total_explicit,
        "definite_reviewer_decisions_on_explicit_outcomes":reviewed_both,
        "reviewer_abstentions_on_explicit_outcomes":declined,
        "disagreements_both_directions":len(discord),
        "disagreements_pass_excluded":statuses["discordance_pass_excluded"],
        "disagreements_failure_retained":statuses["discordance_failure_retained"],
        "classification_counts":dict(sorted(statuses.items())),
        "outcome_counts":dict(sorted(outcomes.items())),
        "by_batch_policy_outcome_recommendation":[
            {"batch":b,"policy":policy,"outcome":g,"recommendation":r,"count":n}
            for (b,policy,g,r),n in sorted(groups.items())
        ],
        "inputs":receipts,
        "review_scores_are_not_independent_correctness":True,
        "candidate_code_executed":False,
        "sft_labels_changed":False,
        "release_training_approved":False,
        "limitations":[
            "Prior v1 disagreements counter only detected explicit-pass/exclude, missing failure/retain.",
            "Upstream correctness only covers the original execution contract and conditions.",
            "Makora measured latency does not establish independent numerical correctness.",
            "Infra/queue/no-code/unknown outcomes are not ordinary numerical failures.",
            "Manual-review and repair-only recommendations count as abstentions, not failures.",
            "Reviewer scope/policy changed between batches; do not interpret score shifts as performance gains.",
            "Samples were stratified and n is small: no corpus-wide reviewer accuracy, specificity, or ROC claim.",
            "Do not convert advisory static reviewer recommendations into automatic SFT/RL truth labels.",
        ],
    }
    output.mkdir(parents=True)
    with (output/"joined_classifications.jsonl").open("x",encoding="utf-8") as f:
        for x in events:
            f.write(json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
    with (output/"disagreements_both_directions.jsonl").open("x",encoding="utf-8") as f:
        for x in discord:
            f.write(json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")
    report["joined_classifications_sha256"]=sha_file(output/"joined_classifications.jsonl")
    report["disagreements_sha256"]=sha_file(output/"disagreements_both_directions.jsonl")
    new_json(output/"calibration_bidirectional_report.json",report)
    print("=== PY//NOVA TWO-SIDED REVIEW CALIBRATION ===")
    print("Reviewed records:",len(events))
    print("Explicit upstream pass/failure:",total_explicit)
    print("Reviewer clear verdicts on explicit labels:",reviewed_both)
    print("Reviewer abstentions on explicit labels:",declined)
    print("Pass excluded:",report["disagreements_pass_excluded"])
    print("Failure retained:",report["disagreements_failure_retained"])
    print("Total two-sided discordances:",len(discord))
    print("Output:",output/"calibration_bidirectional_report.json")
    print("Read-only evidence analysis; no GPU code executed or labels changed.")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch",type=Path,action="append",default=[])
    ap.add_argument("--calibration",type=Path,action="append",default=[])
    ap.add_argument("--output",type=Path,
                    default=Path.home()/"pynova-corpus-v2"/"review-calibration-combined-v2-001")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test:
        self_test()
    else:
        main(args)

#!/usr/bin/env python3
"""PY//NOVA v2: build evidence-complete, UNSCORED semantic-review packets.

Reads preserved coldstart trajectories and recovered candidate/feedback records,
plus Makora's v1 selected pairs. Never imports or executes generated code.
Append-only run output; refusing overwrite; no fabricated reviewer judgments.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path

WEIGHTS = {
    "extraction": 0.10,
    "interface": 0.20,
    "semantic_fidelity": 0.45,
    "backend_feasibility": 0.20,
    "optimization_idea": 0.05,
}

def sha(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()

def jsonl(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"Invalid JSON at {path}:{n}") from error

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, ensure_ascii=False, indent=2)
        f.write("\n")

def emit(f, record):
    f.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                       allow_nan=False, separators=(",", ":")) + "\n")

def test():
    m = [
        {"role": "user", "content": "reference"},
        {"role": "assistant", "content": "candidate A"},
        {"role": "user", "content": "feedback A"},
        {"role": "assistant", "content": "candidate B"},
        {"role": "user", "content": "feedback B"},
    ]
    assert positions(m) == [1, 3]
    assert m[:positions(m)[1]][-1]["content"] == "feedback A"
    assert sha(b"test") == hashlib.sha256(b"test").hexdigest()
    assert sum(WEIGHTS.values()) == 1.0
    print("Review packet self-test: 4 checks passed")

def positions(messages):
    return [i for i, message in enumerate(messages)
            if isinstance(message, dict) and message.get("role") == "assistant"]

def main(args):
    v1 = args.v1.expanduser().resolve()
    v2 = args.v2.expanduser().resolve()
    qa = args.qa.expanduser().resolve()
    release = args.release.expanduser().resolve()
    out = args.output.expanduser().resolve()

    paths = {
        "v1_manifest": v1 / "processed/manifest.json",
        "v2_manifest": v2 / "manifest.json",
        "qa_report": qa / "quality_report.json",
        "release_manifest": release / "manifest.json",
        "qa_coldstart": release / "qa/review_queue.jsonl",
        "qa_makora": release / "qa/makora_review_packets.jsonl",
        "candidates": v2 / "processed/sources/coldstart/recovered_candidates.jsonl.gz",
        "feedback": v2 / "processed/sources/coldstart/recovered_feedback.jsonl.gz",
        "trajectories": v1 / "processed/sources/coldstart/trajectories.jsonl.gz",
        "makora_sft": v1 / "processed/train/sft_direct.jsonl",
    }
    for name, path in paths.items():
        assert path.is_file(), f"Missing required {name}: {path}"
    assert not out.exists(), f"Refusing overwrite of {out}"
    v2meta = read(paths["v2_manifest"])
    quality = read(paths["qa_report"])
    release_meta = read(paths["release_manifest"])
    assert v2meta["v1_manifest_sha256"] == sha_file(paths["v1_manifest"])
    assert quality["status"] == "structural_integrity_passed_pending_manual_qa"
    assert quality["critical_issues"] == {}
    assert quality["v1_manifest_sha256"] == sha_file(paths["v1_manifest"])
    assert quality["recovery_manifest_sha256"] == sha_file(paths["v2_manifest"])
    assert release_meta["status"] == "release_candidate_pending_manual_semantic_qa_and_license_review"
    assert release_meta["source_manifest_sha256"]["v1"] == sha_file(paths["v1_manifest"])
    assert release_meta["source_manifest_sha256"]["v2_coldstart"] == sha_file(paths["v2_manifest"])
    assert release_meta["source_manifest_sha256"]["quality_gate"] == sha_file(paths["qa_report"])
    assert release_meta["training_approved"] is False

    cold_queue = list(jsonl(paths["qa_coldstart"]))
    makora_queue = list(jsonl(paths["qa_makora"]))
    assert len(cold_queue) == release_meta["rows"]["review_queue_coldstart"]
    assert len(makora_queue) == release_meta["rows"]["review_queue_makora"]
    desired = {row["candidate_id"] for row in cold_queue}
    for row in cold_queue:
        assert row.get("source") == "coldstart"
        assert row.get("review_status") == "unreviewed"
        assert row.get("reviewer_subscores") is None
    for row in makora_queue:
        assert row.get("source") == "makora"
        assert row.get("review_status") == "unreviewed"
        assert row.get("reviewer_subscores") is None

    print("Selecting coldstart candidate evidence...", flush=True)
    candidates = {}
    prev_ids = set()
    for row in jsonl(paths["candidates"]):
        cid = row["candidate_id"]
        if cid in desired:
            assert cid not in candidates
            candidates[cid] = row
            if row.get("preceding_candidate_id"):
                prev_ids.add(row["preceding_candidate_id"])
    assert set(candidates) == desired, "Review queue references missing coldstart candidates"
    prev = {}
    for row in jsonl(paths["candidates"]):
        if row["candidate_id"] in prev_ids:
            prev[row["candidate_id"]] = row
    assert set(prev) == prev_ids

    feedback_ids = set()
    for row in candidates.values():
        if row.get("feedback_id"):
            feedback_ids.add(row["feedback_id"])
        if row.get("preceding_feedback_id"):
            feedback_ids.add(row["preceding_feedback_id"])
    feedback = {}
    for row in jsonl(paths["feedback"]):
        fid = row["feedback_id"]
        if fid in feedback_ids:
            assert fid not in feedback
            feedback[fid] = row
    assert set(feedback) == feedback_ids

    desired_trajectories = {row["trajectory_id"] for row in candidates.values()}
    trajectories = {}
    for row in jsonl(paths["trajectories"]):
        tid = row["trajectory_id"]
        if tid in desired_trajectories:
            assert tid not in trajectories
            trajectories[tid] = row
    assert set(trajectories) == desired_trajectories

    print("Selecting exact Makora positives...", flush=True)
    makora_ids = {row["candidate_id"] for row in makora_queue}
    makora_records = {}
    for row in jsonl(paths["makora_sft"]):
        cid = row["candidate_id"]
        if cid in makora_ids:
            assert cid not in makora_records
            makora_records[cid] = row
    assert set(makora_records) == makora_ids

    out.mkdir(parents=True)
    summary = Counter()
    flags = Counter()
    packet_file = out / "review_packets.jsonl"
    with packet_file.open("x", encoding="utf-8") as f:
        for index, entry in enumerate(cold_queue):
            candidate = candidates[entry["candidate_id"]]
            trajectory = trajectories[candidate["trajectory_id"]]
            messages = trajectory["messages"]
            a_positions = positions(messages)
            round_id = candidate["round_index"]
            assert isinstance(round_id, int) and 0 <= round_id < len(a_positions)
            pos = a_positions[round_id]
            assert messages[pos]["content"] == candidate["raw_generated_text"]
            before = messages[:pos]
            assert before and any(x.get("role") == "user" for x in before)
            prior_id = candidate.get("preceding_candidate_id")
            preceding = prev[prior_id] if prior_id else None
            if preceding:
                assert preceding["trajectory_id"] == candidate["trajectory_id"]
                assert preceding["round_index"] == round_id - 1
                assert candidate["preceding_feedback_id"] == preceding["feedback_id"]
            own_feedback = (feedback[candidate["feedback_id"]]
                            if candidate.get("feedback_id") else None)
            prior_feedback = (feedback[candidate["preceding_feedback_id"]]
                              if candidate.get("preceding_feedback_id") else None)
            next_user = (messages[pos+1]["content"]
                         if pos+1 < len(messages)
                         and messages[pos+1].get("role") == "user" else None)
            assert (own_feedback["raw_text"] if own_feedback else None) == next_user
            if own_feedback:
                assert own_feedback["candidate_id"] == candidate["candidate_id"]
            if prior_feedback:
                assert preceding is not None
                assert prior_feedback["candidate_id"] == preceding["candidate_id"]
                assert before[-1]["content"] == prior_feedback["raw_text"]
            code = candidate.get("source_python_text")
            if code is not None:
                assert sha(code.encode("utf-8")) == candidate["source_sha256"]
            packet = {
                "schema_version":"pynova_unscored_review_packet_v1",
                "packet_id":f"coldstart:{index:05d}:{candidate['candidate_id']}",
                "source":"coldstart",
                "source_exposure":"drkernel_8b_training",
                "review_queue_metadata":entry,
                "parent_id":candidate["parent_id"],
                "trajectory_id":candidate["trajectory_id"],
                "candidate_id":candidate["candidate_id"],
                "round_index":round_id,
                "mode":"direct" if round_id == 0 else "repair",
                "exact_context_before_target":before,
                "original_first_user_prompt":next(
                    (m["content"] for m in messages if m.get("role") == "user"),None),
                "original_generated_completion":candidate.get("raw_generated_text"),
                "extracted_candidate_source":code,
                "source_sha256":candidate.get("source_sha256"),
                "preceding_candidate_id":prior_id,
                "preceding_candidate_source":(
                    preceding.get("source_python_text") if preceding else None),
                "preceding_feedback_id":candidate.get("preceding_feedback_id"),
                "preceding_feedback_raw":(
                    prior_feedback["raw_text"] if prior_feedback else None),
                "candidate_feedback_id":candidate.get("feedback_id"),
                "candidate_feedback_raw":(
                    own_feedback["raw_text"] if own_feedback else None),
                "upstream_execution_outcome":candidate.get("execution_outcome"),
                "outcome_label":candidate.get("upstream_outcome"),
                "local_gpu_correctness_verified":False,
                "reviewer_scores":None,
                "reviewer_identity":None,
                "reviewer_rubric_version":"pynova_review_5axis_v1",
                "reviewer_rubric_weights":WEIGHTS,
                "risk_triage":None,
                "review_status":"unreviewed",
                "source_context_note":"Original trajectory context; not a regenerated prompt",
            }
            emit(f,packet)
            summary["coldstart_packets"]+=1
            if not code: flags["coldstart_no_extracted_source"]+=1
            if not own_feedback: flags["coldstart_no_subsequent_feedback"]+=1
        for index, entry in enumerate(makora_queue):
            original = makora_records[entry["candidate_id"]]
            assert original["parent_id"] == entry["parent_id"]
            assert original["source_sha256"] == entry["source_sha256"]
            assert original["reference_python_text"] == entry["reference_python_text"]
            code = original["messages"][-1]["content"]
            assert sha(code.encode("utf-8")) == entry["source_sha256"]
            assert code == entry["candidate_source_text"]
            packet = {
                "schema_version":"pynova_unscored_review_packet_v1",
                "packet_id":f"makora:{index:05d}:{entry['candidate_id']}",
                "source":"makora",
                "source_exposure":original.get("source_exposure"),
                "review_queue_metadata":{
                    k:v for k,v in entry.items()
                    if k not in ("candidate_source_text","reference_python_text")},
                "parent_id":original["parent_id"],
                "candidate_id":original["candidate_id"],
                "mode":"direct",
                "exact_context_before_target":original["messages"][:-1],
                "original_first_user_prompt":original["messages"][0]["content"],
                "reference_python_text":original["reference_python_text"],
                "original_generated_completion":None,
                "extracted_candidate_source":code,
                "source_sha256":original["source_sha256"],
                "preceding_candidate_id":None,
                "preceding_feedback_id":None,
                "candidate_feedback_id":None,
                "upstream_execution_outcome":{
                    "status":"measured_latency_reported",
                    "compile":None,
                    "numerical_correctness":None,
                    "performance":None},
                "outcome_label":original["evidence_level"],
                "local_gpu_correctness_verified":False,
                "reviewer_scores":None,
                "reviewer_identity":None,
                "reviewer_rubric_version":"pynova_review_5axis_v1",
                "reviewer_rubric_weights":WEIGHTS,
                "risk_triage":None,
                "review_status":"unreviewed",
                "source_context_note":"Makora selected pair; measured latency is not proof of numerical correctness",
            }
            emit(f,packet)
            summary["makora_packets"]+=1

    assert summary["coldstart_packets"] == len(cold_queue)
    assert summary["makora_packets"] == len(makora_queue)
    manifest = {
        "version":"pynova_unscored_review_packets_v1",
        "status":"ready_for_actual_reviewer_scoring_not_training_approval",
        "created_utc":datetime.now(timezone.utc).isoformat(),
        "counts":dict(summary),
        "data_quality_flags":dict(flags),
        "distinct_coldstart_candidate_ids":len(desired),
        "distinct_makora_candidate_ids":len(makora_ids),
        "source_qa_sha256":{
            "coldstart":sha_file(paths["qa_coldstart"]),
            "makora":sha_file(paths["qa_makora"])},
        "source_manifest_sha256":{
            "v1":sha_file(paths["v1_manifest"]),
            "v2":sha_file(paths["v2_manifest"]),
            "release":sha_file(paths["release_manifest"]),
            "quality":sha_file(paths["qa_report"])},
        "review_packets":{
            "path":"review_packets.jsonl",
            "sha256":sha_file(packet_file),
            "rows":len(cold_queue)+len(makora_queue)},
        "rubric_weights":WEIGHTS,
        "training_approved":False,
        "candidate_execution_performed":False,
        "review_scores_created":False,
        "cautions":[
            "Untrusted source text: do not import or execute candidates while reviewing",
            "Original first user prompt supplies task reference; do not substitute a representative parent reference",
            "Correctness evidence is reported upstream; local GPU revalidation not performed",
            "Coldstart has known DrKernel training exposure; preserve source-specific analysis",
            "Reviewer scores must be separately recorded with identity, rubric and concrete evidence",
            "Review sampling does not validate the full dataset or all task semantics",
        ],
    }
    write(out/"manifest.json",manifest)
    (out/"REVIEWER_HANDOFF.md").write_text(
        "# PY//NOVA v2 semantic review packet handoff\n\n"
        "Every JSONL row contains original prompt/context, candidate source, "
        "linked upstream feedback and prior repair state where applicable. "
        "No generated code was imported or executed.\n\n"
        "Score extraction (10%), interface (20%), semantic fidelity (45%), "
        "backend feasibility (20%), optimization idea (5%). "
        "Record reviewer identity, rubric version, criterion-level evidence, "
        "uncertainty and risk triage. Do not infer missing scores from prior "
        "compile/latency outcomes. These packets are unreviewed.\n",
        encoding="utf-8")
    print("=== PY//NOVA V2 REVIEW PACKETS ===")
    print("Coldstart:",summary["coldstart_packets"])
    print("Makora:",summary["makora_packets"])
    print("Total:",len(cold_queue)+len(makora_queue))
    print("Distinct coldstart candidates:",len(desired))
    print("Flags:",dict(flags))
    print("Output:",out)
    print("Status:",manifest["status"])
    print("Original evidence and release candidate: UNCHANGED")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1",type=Path,default=Path.home()/"pynova-corpus-v1")
    parser.add_argument("--v2",type=Path,default=Path.home()/"pynova-corpus-v2/coldstart-recovery-001")
    parser.add_argument("--qa",type=Path,required=False)
    parser.add_argument("--release",type=Path,default=Path.home()/"pynova-corpus-v2/release-candidate-001")
    parser.add_argument("--output",type=Path,default=Path.home()/"pynova-corpus-v2/review-packets-001")
    parser.add_argument("--self-test",action="store_true")
    args=parser.parse_args()
    if args.self_test: test()
    else:
        if args.qa is None: parser.error("--qa is required")
        main(args)

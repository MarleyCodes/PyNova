"""Tests for the approved v1 review policy: CPU only, source remains inert."""
import hashlib
import json

import pytest

from training.v44_scoring_contract import (
    POLICY_ID, POLICY_SHA256, export, validate_record, verify_policy,
)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def make_fixture(tmp_path, *, status="scored", risk="no_obvious_risk_identified"):
    batch = tmp_path / "batch"
    batch.mkdir()
    source = b"def candidate(x): return x\n"
    candidate = batch / "candidate.py"
    candidate.write_bytes(source)
    task = {
        "challenge_id": "01-example", "task_id": "drkernel:5",
        "task_group_id": "0" * 64,
        "reference_sha256": "1" * 64,
        "candidate_sha256": sha(source),
        "candidate_path": "candidate.py",
    }
    manifest = {
        "version": "v43_git_static_review_batch_v1",
        "tasks": [task],
    }
    (batch / "manifest.json").write_text(json.dumps(manifest))
    score = {
        "policy_id": POLICY_ID, "policy_sha256": POLICY_SHA256,
        "challenge_id": task["challenge_id"], "task_id": task["task_id"],
        "reference_sha256": task["reference_sha256"],
        "candidate_sha256": task["candidate_sha256"],
        "scored_entrypoint": "candidate", "review_status": status,
        "correctness_score": 8 if status == "scored" else None,
        "optimization_score": 6 if status == "scored" else None,
        "confidence": "medium", "issues": [],
        "rationale": "Traceably equivalent for the sample inputs; static opinion only.",
        "evaluation_type": "llm_static_opinion",
        "verified_correctness": None, "measured_speedup": None,
        "execution_risk_status": risk, "execution_risk_findings": [],
        "static_review_execution_permission": False,
        "requires_separate_operator_approval": True,
    }
    (batch / "scores-v1.jsonl").write_text(json.dumps(score) + "\n")
    return batch, task, score


def test_approved_document_checksum():
    assert verify_policy() == POLICY_SHA256


def test_valid_score_exports_unverified_reward(tmp_path):
    batch, _, score = make_fixture(tmp_path)
    result = export(batch, output=tmp_path / "rewards.jsonl")
    assert result["scored"] == 1
    row = json.loads((tmp_path / "rewards.jsonl").read_text())
    assert row["reward"] == 0.384
    assert row["policy_id"] == POLICY_ID
    assert row["policy_sha256"] == POLICY_SHA256
    assert row["verified_correctness"] is None
    assert row["auto_execution_authorized"] is False


def test_review_risk_does_not_authorize_execution(tmp_path):
    _, task, row = make_fixture(tmp_path, risk="blocked")
    assert validate_record(row, task) == 0.384
    row["static_review_execution_permission"] = True
    with pytest.raises(ValueError, match="cannot certify"):
        validate_record(row, task)


@pytest.mark.parametrize("field,value", [
    ("optimization_score", 9),
    ("correctness_score", True),
    ("execution_risk_status", "safe"),
    ("execution_risk_status", "not_assessed"),
    ("policy_sha256", "0" * 64),
    ("review_status", "approved"),
    ("verified_correctness", True),
    ("measured_speedup", 2.0),
])
def test_refuse_noncompliant_score(tmp_path, field, value):
    _, task, row = make_fixture(tmp_path)
    row[field] = value
    with pytest.raises(ValueError):
        validate_record(row, task)


def test_unscorable_has_null_reward(tmp_path):
    batch, task, row = make_fixture(tmp_path, status="unscorable", risk="not_assessed")
    assert validate_record(row, task) is None
    export(batch, output=tmp_path / "rewards.jsonl")
    value = json.loads((tmp_path / "rewards.jsonl").read_text())
    assert value["reward"] is None
    assert value["review_status"] == "unscorable"


def test_rejects_changed_candidate(tmp_path):
    batch, _, _ = make_fixture(tmp_path)
    (batch / "candidate.py").write_text("modified\n")
    with pytest.raises(ValueError, match="changed"):
        export(batch, output=tmp_path / "rewards.jsonl")
    assert not (tmp_path / "rewards.jsonl").exists()


def test_unscorable_rejects_nonnull_scores(tmp_path):
    _, task, row = make_fixture(tmp_path, status="unscorable")
    row["correctness_score"] = 5
    with pytest.raises(ValueError, match="null"):
        validate_record(row, task)

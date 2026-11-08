"""Manual source-review rejection is distinct from static and GPU failures."""
import hashlib
import json
from unittest.mock import patch

import pytest

from autokernel.approval import inspect
from autokernel.rl_reward import VERSION, LEGACY_VERSION, reward
from autokernel.task_catalog import SUM_TASK
from training.rl_pilot import (_review_rejection, evaluate, reject,
                               score as score_batch, _receipt)
from test_v15_rl_reward import parent


REASON = ("The generated source uses an invalid Triton atomic_add context "
          "manager and attempts a mismatched sliced-vector accumulation; "
          "reject before any GPU execution.")


def setup_batch(tmp_path, *, approved=False, add_static_invalid=False):
    reference = parent(tmp_path / "reference")
    child = parent(tmp_path / "child", approved=approved)
    ref_details = inspect(reference)
    child_details = inspect(child)
    batch = tmp_path / "batch"
    batch.mkdir()
    samples = [{"run_dir": str(child),
                "source_sha256": child_details["sha256"],
                "static_failed": False}]
    if add_static_invalid:
        bad = tmp_path / "invalid"
        bad.mkdir()
        source = "not valid Python!\n"
        (bad / "attempt-001.py").write_text(source)
        samples.append({"run_dir": str(bad),
                        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                        "static_failed": True})
    data = {"task_id": SUM_TASK, "reward_version": LEGACY_VERSION,
            "reference_run": str(reference),
            "reference_sha256": ref_details["sha256"],
            "samples": samples}
    (batch / "rollout.json").write_text(json.dumps(data))
    return batch, child, samples[0]["source_sha256"], data


def test_review_rejection_scores_without_approving_or_running_gpu(tmp_path):
    batch, child, sha, data = setup_batch(tmp_path, add_static_invalid=True)
    with pytest.raises(ValueError, match="reviewed-source"):
        reject(batch, child, sha, REASON, False)
    with pytest.raises(ValueError, match="SHA-256"):
        reject(batch, child, "0" * 64, REASON, True)
    with pytest.raises(ValueError, match="reason"):
        reject(batch, child, sha, "bad", True)

    reject(batch, child, sha, REASON, True)
    reviewed = _review_rejection(batch, data, data["samples"][0])
    assert reviewed["source_sha256"] == sha
    assert reviewed["execution_performed"] is False
    assert not (child / "review_approval.json").exists()
    assert not (child / "experiment_records.jsonl").exists()
    with patch("autokernel.paired_runner.execute_pair") as runner:
        score_batch(batch)
        runner.assert_not_called()
    rewards = json.loads((batch / "rewards.json").read_text())
    assert rewards["reward_version"] == VERSION
    assert rewards["rollout_reward_version"] == LEGACY_VERSION
    assert rewards["reward_policy_amendment"]
    assert [row["reward"]["reason"] for row in rewards["samples"]] == [
        "manual_source_review_rejection", "static_rejection"]
    assert [row["reward"]["value"] for row in rewards["samples"]] == [-1, -1]
    assert all(not row["sessions"] for row in
               json.loads((batch / "evaluation.json").read_text())["samples"])


def test_rejection_cannot_override_approval(tmp_path):
    batch, child, sha, data = setup_batch(tmp_path, approved=True)
    with pytest.raises(ValueError, match="already approved"):
        reject(batch, child, sha, REASON, True)
    assert not (child / "rl_review_rejection.json").exists()


def test_review_rejection_requires_original_record_and_reason(tmp_path):
    batch, child, sha, data = setup_batch(tmp_path)
    reject(batch, child, sha, REASON, True)
    with pytest.raises(FileExistsError):
        reject(batch, child, sha, REASON, True)
    path = child / "rl_review_rejection.json"
    record = json.loads(path.read_text())
    record["source_sha256"] = "f" * 64
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="identity"):
        score_batch(batch)


def test_source_rejection_forbidden_after_matching_gpu_record(tmp_path):
    batch, child, sha, data = setup_batch(tmp_path)
    ref = data["reference_run"]
    row = {"record_type": "paired_container_candidate_evaluation",
           "child_run_id": child.name, "child_sha256": sha,
           "parent_run_id": __import__("pathlib").Path(ref).name,
           "parent_sha256": data["reference_sha256"],
           "benchmark_profile": "reduction-train-v2"}
    (child / "experiment_records.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="GPU execution"):
        reject(batch, child, sha, REASON, True)


def test_reject_flag_mutually_exclusive_with_static_and_gpu_evidence():
    kwargs = {"parent_hash": "a" * 64, "child_hash": "b" * 64}
    assert reward([], review_rejected=True, **kwargs)["reason"] == (
        "manual_source_review_rejection")
    with pytest.raises(ValueError, match="also"):
        reward([], static_failed=True, review_rejected=True, **kwargs)
    with pytest.raises(ValueError, match="GPU evidence"):
        reward([{}], review_rejected=True, **kwargs)


def test_evaluator_skips_manual_rejection_no_gpu(tmp_path):
    batch, child, sha, data = setup_batch(tmp_path)
    reject(batch, child, sha, REASON, True)
    with patch("autokernel.paired_runner.execute_pair") as runner:
        evaluate(batch, True)
        runner.assert_not_called()
    assert _receipt(batch, data)["samples"][0]["sessions"] == []

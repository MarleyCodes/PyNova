"""Frozen holdout comparison regression tests; no Qwen or GPU execution."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from autokernel.task_catalog import RESERVED_RL_HOLDOUT
from training import heldout_qlora_eval as m
from training.multitask_collect import eligible_ids


def fake_training_identity():
    return {
        "checkpoint": {"model": "Qwen/test", "revision": "a" * 40},
        "adapter_sha256": {"baseline": "baseline-sha", "trained": "trained-sha"},
        "training_rollout_sha256": "rollout-sha",
        "training_scores_sha256": "scores-sha",
        "training_update_report_sha256": "report-sha",
    }


def fake_reward(source):
    return {"version": "test", "static_pass": source == "PASS",
            "value": 0. if source == "PASS" else -0.27,
            "issue_codes": [] if source == "PASS" else ["mask"]}


def test_holdouts_remain_frozen_and_separate_from_training():
    assert m.HOLDOUTS == (
        "elementwise_clamp_004",
        "reduction_max_003",
        "reduction_variance_004",
    )
    assert set(m.HOLDOUTS) == RESERVED_RL_HOLDOUT
    assert not set(m.HOLDOUTS) & set(eligible_ids())


def test_paired_seed_is_stable_and_task_specific():
    assert m.sample_seed(20261110, m.HOLDOUTS[0], 1) == m.sample_seed(
        20261110, m.HOLDOUTS[0], 1)
    assert m.sample_seed(20261110, m.HOLDOUTS[0], 1) != m.sample_seed(
        20261110, m.HOLDOUTS[0], 2)
    assert m.sample_seed(20261110, m.HOLDOUTS[0], 1) != m.sample_seed(
        20261110, m.HOLDOUTS[1], 1)


@pytest.mark.parametrize(
    "kwargs", [{"trials": 0}, {"trials": 101}, {"seed": -1},
               {"seed": 2 ** 32}, {"max_new_tokens": 127},
               {"max_new_tokens": 1537}, {"trials": True}],
)
def test_invalid_plan_refused_before_model_load(kwargs):
    with patch.object(m, "verify_training_run", return_value=fake_training_identity()):
        with pytest.raises(ValueError):
            m.make_plan("training", "checkpoint", **kwargs)


def test_atomic_evidence_does_not_overwrite(tmp_path):
    path = tmp_path / "new" / "sample.json"
    m._atomic_json(path, {"value": 1})
    with pytest.raises(ValueError, match="already exists"):
        m._atomic_json(path, {"value": 2})
    assert json.loads(path.read_text()) == {"value": 1}


def _make_synthetic_eval(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "verify_training_run", lambda *a: fake_training_identity())
    monkeypatch.setattr(m, "static_reward", fake_reward)
    plan = m.make_plan("training", "checkpoint", trials=2, seed=42)
    out = tmp_path / "evaluation"
    m._atomic_json(out / "evaluation_plan.json", plan)

    outcomes = {
        m.HOLDOUTS[0]: {"baseline": (True, False), "trained": (True, True)},
        m.HOLDOUTS[1]: {"baseline": (False, True), "trained": (False, False)},
        m.HOLDOUTS[2]: {"baseline": (False, False), "trained": (True, False)},
    }
    for task_id in m.HOLDOUTS:
        for arm in m.ARMS:
            for trial, passed in enumerate(outcomes[task_id][arm], start=1):
                source = "PASS" if passed else "FAIL"
                m._atomic_json(m._record_path(out, arm, task_id, trial), {
                    "version": m.VERSION,
                    "arm": arm, "task_id": task_id, "trial": trial,
                    "seed": m.sample_seed(42, task_id, trial),
                    "prompt_sha256": plan["prompt_sha256"][task_id],
                    "adapter_sha256": plan["adapter_sha256"][arm],
                    "source": source,
                    "source_sha256": m.text_sha(source),
                    "reward": fake_reward(source),
                })
    return out, plan


def test_report_is_paired_and_does_not_execute_candidates(tmp_path, monkeypatch):
    out, plan = _make_synthetic_eval(tmp_path, monkeypatch)
    result = m.compare(training_run="training", output=out,
                       checkpoint_path="checkpoint")
    assert result["status"] == "complete"
    assert result["samples_per_arm"] == 6
    assert result["baseline_static_pass"] == 2
    assert result["trained_static_pass"] == 3
    assert result["difference_percentage_points"] == 16.667
    assert result["trained_only_pass"] == 2
    assert result["baseline_only_pass"] == 1
    assert result["generated_kernel_executed"] is False
    assert result["gpu_correctness_or_speed_evaluated"] is False
    assert (out / "evaluation_report.json").is_file()
    assert m.compare(training_run="training", output=out,
                     checkpoint_path="checkpoint") == result


def test_resume_skips_completed_arm_without_loading_model(tmp_path, monkeypatch):
    out, plan = _make_synthetic_eval(tmp_path, monkeypatch)
    with patch.object(m, "load_model", side_effect=AssertionError("GPU load")):
        m.run_arm(training_run="training", output=out,
                  checkpoint_path="checkpoint", arm="baseline",
                  trials=2, seed=42)


def test_tampering_and_missing_arms_are_detected(tmp_path, monkeypatch):
    out, plan = _make_synthetic_eval(tmp_path, monkeypatch)
    target = m._record_path(out, "trained", m.HOLDOUTS[0], 1)
    original = json.loads(target.read_text())
    original["source"] = "REPLACED"
    target.write_text(json.dumps(original))
    with pytest.raises(ValueError, match="source or structural score"):
        m.compare(training_run="training", output=out, checkpoint_path="checkpoint")
    target.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        m.compare(training_run="training", output=out, checkpoint_path="checkpoint")


def test_conflicting_plan_refused(tmp_path, monkeypatch):
    out, plan = _make_synthetic_eval(tmp_path, monkeypatch)
    another = dict(plan)
    another["seed"] += 1
    with pytest.raises(ValueError, match="plan differs"):
        m._load_plan(out, another)

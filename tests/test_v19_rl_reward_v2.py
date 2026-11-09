"""Prospective v2 reward and duplicate-aware RL objective (no GPU execution)."""
import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from autokernel.rl_reward import reward, VERSION, VERSION_V2
from training.rl_v2_policy import syntax_fingerprint, v2_weight_plan
from test_v15_rl_reward import evidence, parent
from autokernel.approval import inspect


def v2(rows, **kwargs):
    return reward(rows, parent_hash="a" * 64, child_hash="b" * 64,
                  policy=VERSION_V2, **kwargs)


def v1(rows, **kwargs):
    return reward(rows, parent_hash="a" * 64, child_hash="b" * 64,
                  **kwargs)


def test_v1_deadband_preserved_v2_continuous():
    assert v1(evidence(1.01))["speed_component"] == 0.
    result = v2(evidence(1.01))
    assert result["version"] == VERSION_V2
    assert result["speed_component"] > 0
    assert result["value"] > .25
    assert result["worst_shape_penalty"] == 0


def test_v2_penalizes_small_overall_slowdowns_without_deadband():
    result = v2(evidence(.99))
    assert -.05 < result["speed_component"] < 0.
    assert result["value"] < .25
    assert result["worst_shape_penalty"] == 0.


def test_v2_repeatable_worst_shape_penalized():
    sessions = evidence(1.0)
    for session in sessions:
        for rnd in session["benchmarks"][0]["paired_rounds"]:
            rnd["timings_us"] = [
                10. if label == "parent" else 12.5 for label in rnd["order"]]
    result = v2(sessions)
    assert result["repeatable_worst_shape_ratio"] == pytest.approx(.8)
    assert result["worst_shape_penalty"] > 0.
    assert result["value"] < .25


def test_v2_one_session_worst_shape_does_not_trigger_penalty():
    sessions = evidence(1.0)
    for rnd in sessions[0]["benchmarks"][0]["paired_rounds"]:
        rnd["timings_us"] = [
            10. if label == "parent" else 12.5 for label in rnd["order"]]
    result = v2(sessions)
    assert result["worst_session_shape_ratio"] == pytest.approx(.8)
    assert result["repeatable_worst_shape_ratio"] == pytest.approx(1.0)
    assert result["worst_shape_penalty"] == 0.


def test_v2_noise_refuses_numeric_reward():
    sessions = evidence(1.02)
    sessions[0]["benchmarks"][0]["paired_rounds"][0]["timings_us"][0] = 1000.
    assert v2(sessions)["value"] is None
    assert v2(sessions)["reason"] == "noisy_timing"


def test_v2_rejects_identity_mismatch_and_wrong_profile():
    sessions = evidence(1.02)
    sessions[0]["benchmark_profile"] = "reduction-validation-v2"
    with pytest.raises(ValueError, match="profile"):
        v2(sessions)
    with pytest.raises(ValueError, match="policy"):
        reward([], parent_hash="a" * 64, child_hash="b" * 64,
               static_failed=True, policy="unknown")


@pytest.mark.parametrize("ratio", [0.1, 0.3, 1., 1.02, 1.2, 2., 100.])
def test_v2_bounded_numeric_rewards(ratio):
    out = v2(evidence(ratio))
    assert out["value"] is not None
    assert -.75 <= out["value"] <= .95
    assert math.isfinite(out["value"])


def test_syntax_fingerprint_ignores_comments_and_whitespace_not_operations():
    a = syntax_fingerprint("x=1\ny=x+1\n")
    b = syntax_fingerprint("x = 1  # note\ny = x + 1\n")
    c = syntax_fingerprint("x = 1\ny = x * 1\n")
    assert a == b
    assert a != c
    assert a.startswith("ast:")
    assert syntax_fingerprint("not valid Python!?") == syntax_fingerprint(
        "not valid Python!?")
    assert syntax_fingerprint("not valid Python!?") != syntax_fingerprint(
        "not valid Python?!?!")
    assert syntax_fingerprint("not valid Python!?").startswith("raw:")


def row(source, value):
    return {"syntax_fingerprint": syntax_fingerprint(source),
            "reward": {"version": VERSION_V2, "value": value}}


def test_duplicate_group_weight_is_equal_not_frequency_weighted():
    rows = [
        row("x=1\n", .1),
        row("x = 1  # same AST\n", .1),
        row("x=1 # again\n", .1),
        row("x=2\n", .4),
    ]
    plan = v2_weight_plan(rows)
    assert plan["status"] == "ready"
    assert plan["group_count"] == 2
    weights = plan["weights"]
    assert weights[0] == pytest.approx(weights[1])
    assert weights[1] == pytest.approx(weights[2])
    assert sum(weights[i] for i in (0, 1, 2)) == pytest.approx(-weights[3])
    assert sum(weights.values()) == pytest.approx(0)
    assert weights[3] > 0 > weights[0]


def test_skip_no_relative_signal_or_only_one_group():
    assert v2_weight_plan([row("x=1\n", .1), row("x=2\n", .1)])[
        "reason"] == "no_distinguishable_group_reward"
    assert v2_weight_plan([row("x=1\n", .1), row("x=1 #same\n", .3)])[
        "reason"] == "fewer_than_two_reliable_distinct_groups"


def test_abstaining_or_conflicting_duplicates_do_not_contribute():
    rows = [row("x=1\n", .1), row("x = 1\n", None),
            row("x=2\n", .3), row("x=3\n", .5)]
    plan = v2_weight_plan(rows)
    assert plan["status"] == "ready"
    assert set(plan["weights"]) == {2, 3}
    assert plan["excluded_groups"][0]["reason"] == "abstaining_duplicate"
    rows[1] = row("x=1\n", .5)
    plan = v2_weight_plan(rows)
    assert plan["excluded_groups"][0]["reason"] == "inconsistent_duplicate_rewards"


def test_invalid_reward_values_and_identity_refused():
    bad = row("x=1\n", math.inf)
    with pytest.raises(ValueError, match="numeric reward"):
        v2_weight_plan([bad])
    bad = row("x=1\n", 0.25)
    bad["syntax_fingerprint"] = "untrusted"
    with pytest.raises(ValueError, match="fingerprint"):
        v2_weight_plan([bad])


def test_v2_rollout_policy_rejects_unknown_choice_before_creating_files(tmp_path):
    from training.rl_pilot import rollout
    with pytest.raises(ValueError, match="reward policy"):
        rollout(tmp_path / "batch", tmp_path / "missing",
                2, reward_policy="v3")
    assert not (tmp_path / "batch").exists()


def test_v2_static_reward_has_prospective_policy_and_fingerprint(tmp_path):
    from training.rl_pilot import score
    import hashlib
    from unittest.mock import patch
    reference = parent(tmp_path)
    details = inspect(reference)
    child = tmp_path / "invalid-run"
    child.mkdir()
    source = "this is not valid Python!\n"
    (child / "attempt-001.py").write_text(source)
    sha = hashlib.sha256(source.encode()).hexdigest()
    batch = tmp_path / "v2-static-batch"
    batch.mkdir()
    (batch / "rollout.json").write_text(json.dumps({
        "task_id": "reduction_sum_001",
        "reward_version": VERSION_V2,
        "reference_run": str(reference), "reference_sha256": details["sha256"],
        "samples": [{"run_dir": str(child), "source_sha256": sha,
                     "static_failed": True}]}))
    with patch("autokernel.paired_runner.execute_pair") as execute:
        score(batch)
        execute.assert_not_called()
    scored = json.loads((batch / "rewards.json").read_text())
    assert scored["reward_version"] == VERSION_V2
    assert scored["samples"][0]["reward"] == {
        "version": VERSION_V2, "value": -1., "reason": "static_rejection"}
    assert scored["samples"][0]["syntax_fingerprint"].startswith("raw:")


def test_historical_v1_rewards_unchanged():
    result = v1(evidence(1.01))
    assert result["version"] == VERSION
    assert result["value"] == .25
    assert "worst_shape_penalty" not in result

"""v0.21: static-validator regressions and safe multi-task RL provenance."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from autokernel.static import validate
from test_autokernel import SOURCE
from training.multitask_rl_static import (
    POLICY, _load_rollout, plan, score, sha256, static_reward, weight_plan,
)
from training.rl_v2_policy import syntax_fingerprint


def codes(source):
    return {issue.code for issue in validate(source)}


def test_successful_old_sincos_shape_now_fails_missing_constexpr_and_boolean_indexing():
    # Reproduce the two material defects from run-o1zd7iu6 without executing it.
    broken = """import torch
import triton
import triton.language as tl

@triton.jit
def sincos_sum_kernel(x, output, n, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    indices = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    indices = indices[indices < n]
    values = tl.load(x + indices, mask=indices < n)
    tl.store(output + indices, tl.sin(values) + tl.cos(values), mask=indices < n)

def candidate(x):
    output = torch.empty_like(x)
    n = x.numel()
    BLOCK_SIZE = 256
    grid_size = triton.cdiv(n, BLOCK_SIZE)
    sincos_sum_kernel[grid_size, BLOCK_SIZE](x, output, n)
    return output
"""
    assert {"dynamic_boolean_indexing", "missing_launch_argument"}.issubset(
        codes(broken))


def test_unchanged_correct_static_fixture_remains_valid():
    assert validate(SOURCE) == []
    assert static_reward(SOURCE) == {
        "version": POLICY, "value": 0.0, "static_pass": True,
        "issue_codes": [], "reason": "static_only_pass_not_gpu_verified"}


def test_missing_constexpr_detected_without_2d_grid_assumption():
    missing = SOURCE.replace(
        "(x, y, x.numel(), 256)", "(x, y, x.numel())")
    assert "missing_launch_argument" in codes(missing)


def test_keyword_constexpr_supplies_required_argument():
    keyword = SOURCE.replace(
        "(x, y, x.numel(), 256)", "(x, y, x.numel(), BLOCK=256)")
    assert validate(keyword) == []


def test_dynamic_variadic_launch_argument_is_not_assumed_safe():
    dynamic = SOURCE.replace(
        "(x, y, x.numel(), 256)", "(*args)")
    assert "dynamic_launch_args" in codes(dynamic)


def test_statically_invalid_reward_is_bounded_and_pure():
    result = static_reward("this is not valid python !!!")
    assert -1.0 <= result["value"] < 0.
    assert result["static_pass"] is False
    assert result["issue_codes"]
    assert result == static_reward("this is not valid python !!!")


def test_plan_blocks_holdout_and_duplicate_or_invalid_budget():
    assert plan(tasks=("elementwise_sigmoid_005", "reduction_min_009"),
                samples=3, seed=42, max_new_tokens=512)["total_rollouts"] == 6
    with pytest.raises(ValueError):
        plan(tasks=("reduction_max_003",), samples=3,
             seed=42, max_new_tokens=512)
    with pytest.raises(ValueError):
        plan(tasks=("elementwise_sigmoid_005",) * 2, samples=3,
             seed=42, max_new_tokens=512)
    with pytest.raises(ValueError):
        plan(tasks=("elementwise_sigmoid_005",), samples=1,
             seed=42, max_new_tokens=512)


def _row(task, source, value):
    return {"task_id": task, "syntax_fingerprint": syntax_fingerprint(source),
            "reward": {"version": POLICY, "value": value}}


def test_center_rewards_within_task_not_across_task_difficulties():
    a, b = "elementwise_sigmoid_005", "reduction_min_009"
    rows = [
        _row(a, "x=1", -.2), _row(a, "x=2", -.8),
        _row(b, "x=3", -.1), _row(b, "x=4", -.9),
    ]
    policy = weight_plan([a, b], rows)
    assert policy["status"] == "ready"
    assert policy["informative_tasks"] == 2
    assert set(policy["weights"]) == {"0", "1", "2", "3"}
    assert sum(policy["weights"].values()) == pytest.approx(0)
    assert policy["weights"]["0"] > 0 > policy["weights"]["1"]
    assert policy["weights"]["2"] > 0 > policy["weights"]["3"]


def test_no_reward_contrast_skips_update_even_with_multiple_tasks():
    a, b = "elementwise_sigmoid_005", "reduction_min_009"
    rows = [_row(a, "x=1", -.5), _row(a, "x=2", -.5),
            _row(b, "x=3", -.7), _row(b, "x=4", -.7)]
    assert weight_plan([a, b], rows)["status"] == "skipped"


def _fake_batch(tmp_path):
    a = "elementwise_sigmoid_005"
    output = tmp_path / "batch"
    (output / "snapshots").mkdir(parents=True)
    source_files = []
    samples = []
    for i, source in enumerate((SOURCE, "invalid("), 1):
        name = f"snapshots/{a}-{i:02d}.py"
        path = output / name
        path.write_text(source)
        grade = static_reward(source)
        source_files.append(path)
        samples.append({
            "task_id": a, "sample_index": i, "source_file": name,
            "source_sha256": sha256(path),
            "static_pass_at_rollout": grade["static_pass"],
            "issue_codes_at_rollout": grade["issue_codes"],
        })
    (output / "rollout.json").write_text(json.dumps({
        "policy": POLICY, "task_ids": [a], "samples_per_task": 2,
        "samples": samples,
    }))
    return output, source_files


def test_score_is_read_only_to_snapshots_and_never_calls_gpu(tmp_path):
    output, files = _fake_batch(tmp_path)
    with patch("training.multitask_rl_static.load_model",
               side_effect=AssertionError("Do not load model while scoring")), (
         patch("training.multitask_rl_static.nll",
               side_effect=AssertionError("No forward training pass"))):
        result = score(output)
    assert result["rows"][0]["reward"]["static_pass"]
    assert result["rows"][1]["reward"]["value"] < 0
    assert result["weight_plan"]["status"] == "ready"
    assert len(result["rows"]) == 2
    assert (output / "scores.json").is_file()
    with pytest.raises(FileExistsError):
        score(output)


def test_tampered_source_refused_before_scoring(tmp_path):
    output, files = _fake_batch(tmp_path)
    files[0].write_text(SOURCE + "\n# later edit")
    with pytest.raises(ValueError, match="changed"):
        _load_rollout(output)
    assert not (output / "scores.json").exists()


def test_training_holdout_masquerading_as_train_refused(tmp_path):
    output, files = _fake_batch(tmp_path)
    payload = json.loads((output / "rollout.json").read_text())
    payload["task_ids"] = ["reduction_max_003"]
    (output / "rollout.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="held-out"):
        score(output)

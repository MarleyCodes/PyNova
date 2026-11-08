"""Offline RL holdout freezing and reward evidence consistency tests."""

import hashlib
import json

import pytest

from training.rl_freeze_eval import freeze, HELDOUT
from autokernel.ollama import task_prompt
from autokernel.task_catalog import SUM_TASK, BY_ID, EVALUATIONS, EVALUATION_VERSION
from test_v15_rl_reward import evidence, score


def test_holdout_freeze_is_unique_model_independent_and_hash_stable(tmp_path):
    output = tmp_path / "frozen.json"
    result = freeze(output)
    assert result["purpose"] == "rl_heldout_v1"
    assert result["training_task_id"] == SUM_TASK
    assert result["evaluation_version"] == EVALUATION_VERSION
    assert tuple(row["task_id"] for row in result["tasks"]) == HELDOUT
    assert len(result["tasks"]) == 3
    assert result["repairs_allowed"] is False
    assert result["attempts_per_task"] == 1
    for item in result["tasks"]:
        task = item["task_id"]
        assert task != SUM_TASK and task in EVALUATIONS
        assert item["prompt"] == task_prompt(task)
        assert hashlib.sha256(item["prompt"].encode()).hexdigest() == item["prompt_sha256"]
        assert item["catalog_split"] == BY_ID[task].split
    assert json.loads(output.read_text()) == result
    with pytest.raises(ValueError, match="already exists"):
        freeze(output)


@pytest.mark.parametrize("field,value", [
    ("input_size", 999999),
    ("dtype", "float16"),
    ("input_shape", [999, 999]),
])
def test_reward_rejects_mismatched_benchmark_metadata(field, value):
    rows = evidence()
    rows[0]["benchmarks"][0][field] = value
    with pytest.raises(ValueError, match="benchmark|coverage"):
        score(rows)


def test_reward_refuses_unreviewed_validation_profile():
    rows = evidence()
    rows[1]["benchmark_profile"] = "reduction-validation-v2"
    with pytest.raises(ValueError, match="identity|profile"):
        score(rows)

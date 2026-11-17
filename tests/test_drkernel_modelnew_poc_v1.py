"""No GPU, model fine-tuning, import of generated kernels, or benchmark."""
import ast
import json
from pathlib import Path

import pytest

from training import drkernel_modelnew_poc as poc


def test_verified_first_batch_is_complete_and_modelnew_compatible():
    result=poc.audit()
    assert result["status"]=="verified_read_only"
    assert result["train_examples"]==1
    assert result["distinct_train_parents"]==1
    assert result["development_tasks"]==1
    assert result["final_tasks"]==2
    assert result["interface"]=="ModelNew"
    assert result["benchmark_executed_now"] is False
    assert result["training_performed_now"] is False
    assert len(result["train_sha256"])==64
    assert result["binary_evidence"]["outputs_bytes"]==3874520


def test_first_batch_format_can_be_consumed_as_chat_sft():
    train=poc.records(poc.DATA/"train.jsonl")
    assert len(train)==1
    row=train[0]
    assert [m["role"] for m in row["messages"]]==["user","assistant"]
    assert row["metadata"]["task_id"]=="elementwise_polynomial_001"
    assert row["metadata"]["split"]=="train"
    assert row["metadata"]["language"]=="triton_python"
    assert row["metadata"]["source_sha256"]==poc.EXPECTED_SOURCE_SHA
    assert poc.source_interface_check(row["messages"][1]["content"])


@pytest.mark.parametrize("text", [
    "",
    "def candidate(x): return x",
    "class ModelNew:\n    def forward(self, x): return x",
    "class ModelNew:\n    def __init__(self): pass\n    def forward(self, x): return x",
])
def test_missing_or_truncated_modelnew_source_rejected(text):
    with pytest.raises(ValueError):
        poc.source_interface_check(text)


def test_parent_split_is_pre_frozen_and_no_heldout_solution_leakage():
    parent=poc.json_obj(poc.DATA/"parent_splits.json")
    train=poc.records(poc.DATA/"train.jsonl")
    dev=poc.records(poc.DATA/"development_tasks.jsonl")
    final=poc.records(poc.DATA/"final_tasks.jsonl")
    groups={k:set() for k in poc.EXPECTED_PARENTS}
    for row in train:groups["train"].add(row["metadata"]["task_group_id"])
    for row in dev:groups["development"].add(row["task_group_id"])
    for row in final:groups["final"].add(row["task_group_id"])
    assert groups==poc.EXPECTED_PARENTS
    assert not(groups["train"]&groups["development"])
    assert not(groups["train"]&groups["final"])
    assert not(groups["development"]&groups["final"])
    assert all(row["target_source"] is None for row in dev+final)
    assert parent["parent_groups"]["native:polynomial"]["excludes_all_polynomial_variants_from_final"]


def test_correctness_only_policy_does_not_invalidate_older_gpu_records():
    policy=poc.json_obj(poc.POLICY)
    historical=poc.json_obj(poc.EVIDENCE/"summary.json")
    assert policy["benchmark_required_for_sft"] is False
    assert policy["speed_reward_allowed"] is False
    assert policy["may_reinterpret_historical_training_flag"] is False
    assert historical["training_eligible"] is False
    assert policy["new_dataset_only_sft_eligible"] is True
    assert policy["approved_source_sha256"]==poc.EXPECTED_SOURCE_SHA


def test_input_and_output_evidence_remains_identical():
    sha=poc.verify_binary_evidence()
    assert sha["inputs_bytes"]==3874520
    assert sha["outputs_bytes"]==3874520
    assert len(sha["inputs_sha256"])==64
    assert len(sha["outputs_sha256"])==64


def test_inventory_does_not_promote_static_or_old_unadapted_solutions():
    inv=poc.json_obj(poc.DATA/"inventory.json")
    records={r["category"]:r for r in inv["categories"]}
    assert records["locally_tested_catalog_solutions"]["unique_task_parents"]==8
    assert records["locally_tested_catalog_solutions"]["sft_targets_eligible"]==0
    assert records["static_only_generated_candidates"]["candidate_files"]==60
    assert records["static_only_generated_candidates"]["sft_targets_eligible"]==0
    assert records["locally_tested_manual_ModelNew_repair"]["complete_verified_targets"]==1

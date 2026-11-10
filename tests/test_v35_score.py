"""CPU-only tests for GPU evaluation receipt scoring; never runs candidate code."""
import json

import pytest

from training.v35_score import summarize
from training import v35_compare as c


def test_missing_gpu_receipts_are_never_success(tmp_path):
    root = tmp_path / "experiment"
    root.mkdir()
    c.write_json(root / "manifest.json", {
        "version":"v35_base_adapter_generation_v1",
        "task_ids":["normalization_softmax_001"],
        "gpu_runner_supported":{"normalization_softmax_001":True}})
    for name in ("base","adapted"):
        c.record(root,"normalization_softmax_001",name,
                 "def candidate(x):\n    return x\n",
                 25,True,root/"review_requests")
    result = summarize(root)
    assert result["model_results"]["base"]["correct"] == 0
    assert result["model_results"]["adapted"]["correct"] == 0
    assert result["all_gpu_supported_tasks_evaluated"] is False
    assert result["tasks_with_both_correct"] == []
    assert result["model_improvement_proven"] is False


def test_generated_snapshot_tampering_fails_closed(tmp_path):
    root = tmp_path / "experiment"
    root.mkdir()
    c.write_json(root / "manifest.json", {
        "version":"v35_base_adapter_generation_v1",
        "task_ids":["normalization_softmax_001"],
        "gpu_runner_supported":{"normalization_softmax_001":True}})
    c.record(root,"normalization_softmax_001","base",
             "def candidate(x):\n    return x\n",
             20,True,root/"review_requests")
    code = root/"outputs"/"normalization_softmax_001"/"base"/"candidate.py"
    code.write_text("print('changed')")
    with pytest.raises(ValueError,match="changed"):
        summarize(root)

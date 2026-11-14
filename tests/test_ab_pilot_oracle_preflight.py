"""CPU-only tests for safe GPU-oracle preflight; never load generated candidates."""
import json
from pathlib import Path

import pytest
import torch

from autokernel.ab_pilot_semantics import load_spec
from autokernel.ab_pilot_oracle_preflight import run_one, execute, sha

SPEC = Path(__file__).resolve().parents[1] / "docs/research/ab-pilot-v1/frozen-contracts-v1.json"
DATA = load_spec(SPEC)


@pytest.mark.parametrize("task_id", ["drkernel:5026", "drkernel:2605",
                                    "drkernel:1202", "drkernel:7202"])
def test_trusted_cpu_float32_oracle_and_receipt(task_id):
    task = next(t for t in DATA["tasks"] if t["task_id"] == task_id)
    rows = [case for case in task["cases"] if case["dtype"]=="float32"]
    assert rows
    for case in rows:
        rec = run_one(torch,task,case,device="cpu")
        assert rec["status"]=="trusted_oracle_passed"
        assert rec["candidate_executed"] is False
        assert rec["original_source_imported"] is False
        assert rec["benchmark_executed"] is False
        assert rec["training_eligible"] is False
        assert len(rec["output"]["sha256"])==64
        assert all(len(item["sha256"])==64 for item in rec["inputs"])
        assert rec["output"]["dtype"]=="torch.float32"
        if task_id=="drkernel:1202" and case["mode"]=="eval":
            assert rec["state_before_sha256"]==rec["state_after_sha256"]


def test_preflight_unknown_task_rejected():
    task={"task_id":"not-a-task","cases":[]}
    with pytest.raises(ValueError):
        run_one(torch,task,{"shape":[2],"dtype":"float32","seed":1},device="cpu")


def test_preflight_refuses_existing_directory(tmp_path):
    folder=tmp_path/"already"
    folder.mkdir()
    sentinel=folder/"preserve"
    sentinel.write_text("do-not-change")
    with pytest.raises(ValueError,match="already exists"):
        execute(SPEC,folder,device="cpu")
    assert sentinel.read_text()=="do-not-change"


def test_manifest_is_distinct_from_candidate_training_claim():
    spec=load_spec(SPEC)
    assert spec["benchmark_enabled"] is False
    assert spec["training_eligible"] is False
    assert sha(SPEC.read_bytes())
    assert all(x["task_id"].startswith("drkernel:") for x in spec["tasks"])

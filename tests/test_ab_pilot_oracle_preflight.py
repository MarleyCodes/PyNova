"""CPU-only tests for safe GPU-oracle preflight; never load generated candidates."""
import json
from pathlib import Path

import pytest
import torch

from autokernel.ab_pilot_semantics import load_spec
from autokernel.ab_pilot_oracle_preflight import run_one, execute, sha, tensor_digest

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


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_digest_handles_singleton_with_nonunit_stride(dtype):
    source = torch.tensor([1.0, -3.5, 2.0], dtype=dtype)
    singleton = source[::2][-1:]
    assert singleton.numel() == 1 and singleton.stride(0) == 2
    # Logical values, not backing storage: identical to a freshly allocated
    # dense tensor, including exact fp16/bfloat16 bytes.
    dense = torch.tensor([2.0], dtype=dtype)
    assert tensor_digest(torch, singleton) == tensor_digest(torch, dense)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_digest_preserves_logical_values_on_multielement_strided_views(dtype):
    source = torch.tensor([1.5, 20.0, -2.0, 30.0, 0.0, 40.0], dtype=dtype)
    view = source[::2]
    assert view.stride(0) == 2
    expected = torch.tensor([1.5, -2.0, 0.0], dtype=dtype)
    assert tensor_digest(torch, view) == tensor_digest(torch, expected)
    assert tensor_digest(torch, view) != tensor_digest(torch, source)


def test_digest_handles_empty_scalar_and_int64_state():
    assert tensor_digest(torch, torch.empty((0,), dtype=torch.float16)) == sha(b"")
    scalar = torch.tensor(7, dtype=torch.int64)
    assert tensor_digest(torch, scalar) == tensor_digest(torch, scalar.reshape(1))
    assert tensor_digest(torch, scalar) != tensor_digest(torch, torch.tensor(8, dtype=torch.int64))


def test_reported_failed_fixture_5026_05_cpu_receipt():
    """Regression from preserved RTX 5080 v1 error; GPU candidate not executed."""
    case = next(c for c in DATA["tasks"][0]["cases"] if c["case_id"]=="5026-05")
    assert case["dtype"] == "float16"
    assert case["layout"] == "stride2"
    assert case["y_length"] == 1
    record = run_one(torch, DATA["tasks"][0], case, device="cpu")
    assert record["status"] == "trusted_oracle_passed"
    assert record["output"]["shape"] == [7,1]
    assert record["inputs"][1]["shape"] == [1]
    assert record["inputs"][1]["stride"] == [2]

import copy
import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from autokernel.__main__ import run
from autokernel.approval import approve, inspect
from autokernel.records import append_jsonl
from autokernel.rl_reward import reward
from autokernel.task_catalog import paired_benchmark_profile,SUM_TASK
from test_v11_warp_sweep import mock_pair_result

REDUCTION_SOURCE = """import torch
import triton
import triton.language as tl

@triton.jit
def row_sum(x, xstride0, xstride1, y, nrows, ncols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(x + row*xstride0 + col*xstride1,
                    mask=col < ncols, other=0.)
    tl.store(y + row, tl.sum(value, axis=0), mask=row < nrows)

def candidate(x):
    nrows, ncols = x.shape
    if nrows == 0:
        return torch.empty((0,), device=x.device, dtype=torch.float32)
    out = torch.empty((nrows,), device=x.device, dtype=torch.float32)
    row_sum[(nrows,)](x, x.stride(0), x.stride(1), out, nrows, ncols,
                      triton.next_power_of_2(ncols), num_warps=4)
    return out
"""


def parent(root, *, approved=True):
    args = SimpleNamespace(task=SUM_TASK, runs_dir=root / "runs", model="test",
                           timeout=1, seed=None, max_attempts=1,
                           benchmark_trusted_fixture=False)
    with contextlib.redirect_stdout(io.StringIO()):
        assert run(args, request=Mock(return_value=REDUCTION_SOURCE)) == 0
    folder, = args.runs_dir.iterdir()
    details = inspect(folder)
    if approved:
        approve(folder, expected_sha256=details["sha256"], reviewed=True)
    return folder

def evidence(ratio=1.1):
    rows=[]
    for i in range(2):
        r=mock_pair_result("a"*64,"b"*64)
        template=copy.deepcopy(r["benchmarks"][0])
        for round in template["paired_rounds"]:
            round["timings_us"]=[10. if who=="parent" else 10./ratio for who in round["order"]]
        r.update(record_type="paired_container_candidate_evaluation",
                 task_id=SUM_TASK,benchmark_profile="reduction-train-v2",
                 benchmark_profile_version=2,evaluation_version=1,
                 timestamp=f"session-{i}",image_id="sha256:image",
                 worker_metadata={"gpu":"test"},correctness={"passed":True,"tests_passed":{"parent":22,"child":22}})
        r["benchmarks"]=[]
        for shape in paired_benchmark_profile(SUM_TASK,"reduction-train-v2")[0]:
            b=copy.deepcopy(template); b["input_shape"]=list(shape)
            b["input_size"]=shape[0]*shape[1]; b["dtype"]="float32"
            r["benchmarks"].append(b)
        rows.append(r)
    return rows

def score(rows,**kw):
    return reward(rows,parent_hash="a"*64,child_hash="b"*64,**kw)

def test_correct_and_faster():
    r=score(evidence())
    assert .25 < r["value"] <= 1
    assert r["speed_component"]>0

def test_incorrect_never_speed_reward():
    rows=evidence(10)
    rows[0].update(status="correctness_failed",correctness={"passed":False,"failed_candidate":"child"})
    assert score(rows)["value"]==-1

def test_reference_failure_abstains():
    rows=evidence()
    rows[0].update(status="correctness_failed",correctness={"passed":False,"failed_candidate":"parent"})
    assert score(rows)["value"] is None

def test_timeout_abstains():
    rows=evidence()
    rows[0].update(status="execution_failed",evaluation_version=None,benchmark_profile_version=None)
    assert score(rows)["value"] is None

def test_noise_abstains():
    rows=evidence()
    rows[0]["benchmarks"][0]["paired_rounds"][0]["timings_us"][0]=1000.
    assert score(rows)["value"] is None

def test_static_failure_penalty():
    assert score([],static_failed=True)["value"]==-1

def test_insufficient_repeats():
    assert score(evidence()[:1])["value"] is None

def test_duplicate_session_rejected():
    rows=evidence();rows[1]["timestamp"]=rows[0]["timestamp"]
    with pytest.raises(ValueError):score(rows)

def test_validation_leak_rejected():
    rows=evidence();rows[0]["benchmark_profile"]="reduction-validation-v2"
    with pytest.raises(ValueError):score(rows)

def test_tampered_hash_rejected():
    rows=evidence();rows[0]["child_sha256"]="c"*64
    with pytest.raises(ValueError):score(rows)

def test_regression_penalty_and_deadband():
    assert score(evidence(.8))["speed_component"]<0
    assert score(evidence(1.01))["speed_component"]==0

def test_partial_coverage_rejected():
    rows=evidence();rows[1]["benchmarks"].pop()
    with pytest.raises(ValueError):score(rows)


def test_evaluator_keeps_approval_gate(tmp_path):
    from unittest.mock import patch
    from training.rl_pilot import evaluate
    from autokernel.approval import ApprovalError
    folder=parent(tmp_path,approved=False)
    details=inspect(folder)
    batch=tmp_path/"batch";batch.mkdir()
    (batch/"rollout.json").write_text(json.dumps({
        "reference_run":str(folder), "reference_sha256":details["sha256"],
        "samples":[{
            "run_dir":str(folder),"source_sha256":details["sha256"],"static_failed":False}]}))
    with patch("autokernel.paired_runner.execute_pair") as runner:
        with pytest.raises(ValueError):evaluate(batch,False)
        with pytest.raises(ApprovalError):evaluate(batch,True)
        runner.assert_not_called()


def test_evaluator_connects_approved_action_to_two_sessions(tmp_path):
    from unittest.mock import patch
    from training.rl_pilot import evaluate, _receipt
    folder=parent(tmp_path); details=inspect(folder)
    batch=tmp_path/"batch";batch.mkdir()
    (batch/"rollout.json").write_text(json.dumps({
        "reference_run":str(folder),"reference_sha256":details["sha256"],
        "samples":[{"run_dir":str(folder),"source_sha256":details["sha256"],"static_failed":False}]}))
    calls = []
    def fake_pair(ref, child, *, parent_sha256, child_sha256, **kw):
        record = {
            "record_type": "paired_container_candidate_evaluation",
            "parent_run_id": ref.name, "child_run_id": child.name,
            "parent_sha256": parent_sha256, "child_sha256": child_sha256,
            "benchmark_profile": kw["benchmark_profile"],
            "timestamp": f"mock-session-{len(calls)}", "status": "evaluated",
        }
        append_jsonl(child / "experiment_records.jsonl", record)
        calls.append(record)
        return record
    with patch("autokernel.paired_runner.execute_pair", side_effect=fake_pair) as runner:
        evaluate(batch, True)
        assert runner.call_count == 1
        assert len(_receipt(batch, json.loads((batch / "rollout.json").read_text()))["samples"][0]["sessions"]) == 1
        evaluate(batch, True)
        assert runner.call_count == 2
        assert all(c.kwargs["benchmark_profile"] == "reduction-train-v2" for c in runner.call_args_list)
    with pytest.raises(ValueError, match="no GPU sessions remaining"):
        evaluate(batch, True)
    # Source identity alone is insufficient: any changed host benchmark record
    # must invalidate its receipt before the reward function sees the timings.
    log = folder / "experiment_records.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    rows[0]["status"] = "correctness_failed"
    log.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="receipt does not match"):
        _receipt(batch, json.loads((batch / "rollout.json").read_text()))


def test_all_static_failures_can_be_scored_without_gpu(tmp_path):
    from unittest.mock import patch
    from training.rl_pilot import evaluate, score
    from autokernel.rl_reward import LEGACY_VERSION
    reference = parent(tmp_path)
    details = inspect(reference)
    bad = tmp_path / "bad_run"
    bad.mkdir()
    code = "this is not valid Python!\n"
    (bad / "attempt-001.py").write_text(code)
    import hashlib
    digest = hashlib.sha256(code.encode()).hexdigest()
    batch = tmp_path / "static_batch"
    batch.mkdir()
    (batch / "rollout.json").write_text(json.dumps({
        "reference_run": str(reference), "reference_sha256": details["sha256"],
        "reward_version": LEGACY_VERSION,
        "samples": [{"run_dir": str(bad), "source_sha256": digest,
                     "static_failed": True}],
    }))
    with patch("autokernel.paired_runner.execute_pair") as runner:
        evaluate(batch, True)
        runner.assert_not_called()
    score(batch)
    scored = json.loads((batch / "rewards.json").read_text())
    assert scored["samples"][0]["reward"]["value"] == -1.0
    assert scored["evaluation_sha256"]

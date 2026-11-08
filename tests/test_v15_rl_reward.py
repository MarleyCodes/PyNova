import copy
import pytest
from autokernel.rl_reward import reward
from autokernel.task_catalog import paired_benchmark_profile,SUM_TASK
from test_v11_warp_sweep import mock_pair_result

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
    import json
    from unittest.mock import patch
    from training.rl_pilot import evaluate
    from test_v14_reduction_proposals import parent
    from autokernel.approval import inspect, ApprovalError
    folder=parent(tmp_path,approved=False)
    details=inspect(folder)
    batch=tmp_path/"batch";batch.mkdir()
    (batch/"rollout.json").write_text(json.dumps({"samples":[{
        "run_dir":str(folder),"source_sha256":details["sha256"],"static_failed":False}]}))
    with patch("autokernel.paired_runner.execute_pair") as runner:
        with pytest.raises(ValueError):evaluate(batch,False)
        with pytest.raises(ApprovalError):evaluate(batch,True)
        runner.assert_not_called()


def test_evaluator_connects_approved_action_to_two_sessions(tmp_path):
    import json
    from unittest.mock import patch
    from training.rl_pilot import evaluate
    from test_v14_reduction_proposals import parent
    from autokernel.approval import inspect
    folder=parent(tmp_path); details=inspect(folder)
    batch=tmp_path/"batch";batch.mkdir()
    (batch/"rollout.json").write_text(json.dumps({
        "reference_run":str(folder),"reference_sha256":details["sha256"],
        "samples":[{"run_dir":str(folder),"source_sha256":details["sha256"],"static_failed":False}]}))
    with patch("autokernel.paired_runner.execute_pair",return_value={"timestamp":"mock","status":"evaluated"}) as runner:
        evaluate(batch,True)
        assert runner.call_count==2
        assert all(c.kwargs["benchmark_profile"]=="reduction-train-v2" for c in runner.call_args_list)
    with pytest.raises(ValueError):evaluate(batch,True)

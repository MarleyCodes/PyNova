"""CPU-only regression for v0.37 general GPU correctness infrastructure.

GPU kernel fixture source is treated as inert text. Docker and candidate
execution are mocked; actual CUDA calibration is explicitly manual.
"""
import ast
from argparse import Namespace
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from autokernel.approval import ApprovalError, approve, inspect
from autokernel.container_runner import RunnerError
from autokernel.general_container_runner import (
    PREFIX, parse_worker_receipt, execute_reviewed_general, _command)
from autokernel.general_validation import validate_general
from autokernel.general_workloads import SUPPORTED, cases_for, suite_identity
from autokernel.correctness_reward_preview import preview_reward
from autokernel.v37_fixture_sources import FIXTURES, get_fixture
from autokernel.task_catalog import BY_ID
from training.v36_revalidate import _review_request
from training.v37_pilot import prepare, summarize

IMAGE = "sha256:" + "e" * 64


def _worker_result(task, digest, *, failed_at=None,
                   stage="output_validation", status=None):
    suite, suite_sha = suite_identity(task)
    rows = []
    for i, case in enumerate(suite["cases"]):
        if status == "candidate_load_failed":
            break
        failed = failed_at == i
        rows.append({
            **case, "passed": not failed,
            "failure_stage": stage if failed else None,
            "error": "Test mismatch" if failed else None,
        })
        if failed and stage == "candidate_execution":
            break
    passed = sum(x["passed"] for x in rows)
    failed = len(rows)-passed
    output_status = (
        status if status is not None else
        "correctness_failed" if failed else "correctness_passed")
    obj = {
        "version": "general_gpu_correctness_v1",
        "task_id": task, "source_sha256": digest,
        "suite_sha256": suite_sha,
        "status": output_status, "benchmark_performed": False,
        "performance": None, "cases": rows,
        "correctness": {
            "passed": output_status == "correctness_passed",
            "tests_total":len(suite["cases"]),
            "tests_passed":passed, "tests_failed":failed,
        },
    }
    if status == "candidate_load_failed":
        obj["failure"] = {"stage":"candidate_import",
                          "error":"Syntax import failed"}
    return obj


def test_catalog_coverage_and_reproducible_testcases():
    assert len(SUPPORTED) == 65
    for task in BY_ID:
        manifest, digest = suite_identity(task)
        assert len(cases_for(task)) >= 6
        assert manifest["task_id"] == task
        assert manifest["dtype"] == "float32"
        assert len(digest) == 64
        assert suite_identity(task) == (manifest, digest)
        assert len({x["name"] for x in manifest["cases"]}) == len(manifest["cases"])
    assert "matmul_bias_relu_004" in SUPPORTED
    assert any(len(c.shapes) == 3 for c in cases_for("matmul_bias_relu_004"))
    assert any(c.kind == "strided" for c in cases_for("matmul_batched_002"))
    assert any(c.kind == "transposed" for c in cases_for("matmul_basic_001"))
    assert any(c.shapes[0][0] == 0 for c in cases_for("matmul_basic_001"))


def test_known_good_and_deliberately_bad_fixtures_are_parseable_and_reviewable():
    assert len(FIXTURES) == 8
    expected = {"correctness_passed", "correctness_failed"}
    for fixture in FIXTURES:
        assert fixture.expected in expected
        ast.parse(fixture.source)
        report = validate_general(fixture.source, fixture.task_id)
        assert report["review_eligible"], fixture.name
        assert report["triton_evidence"], fixture.name
        assert not report["blocking_issues"], fixture.name
    assert "triton.tid(0)" in get_fixture("bad_invalid_triton_api").source
    assert "a.fill_(0)" in get_fixture("bad_mutates_input").source
    assert "torch.zeros" in get_fixture("bad_wrong_output").source


def test_valid_and_incorrect_receipt_evidence():
    task = "matmul_bias_relu_004"
    digest = "a"*64
    _, ssha = suite_identity(task)
    valid = _worker_result(task, digest)
    result = parse_worker_receipt(PREFIX + json.dumps(valid), digest, task, ssha)
    assert result["status"] == "correctness_passed"
    incorrect = _worker_result(task, digest, failed_at=1)
    assert parse_worker_receipt(PREFIX+json.dumps(incorrect),digest,task,ssha
                                )["status"] == "correctness_failed"


@pytest.mark.parametrize("modification", [
    lambda x: x.update(source_sha256="b"*64),
    lambda x: x.update(suite_sha256="a"*64),
    lambda x: x.update(benchmark_performed=True),
    lambda x: x.update(performance={"fake_speedup":2.0}),
    lambda x: x["correctness"].update(tests_passed=0),
    lambda x: x["cases"].pop(),
    lambda x: x["cases"][0].update(name="fake_case"),
    lambda x: x["cases"][0].update(passed=True,error="suspicious"),
])
def test_runner_rejects_malformed_receipts(modification):
    task="matmul_basic_001"
    digest="c"*64
    _,suite = suite_identity(task)
    record=_worker_result(task,digest)
    modification(record)
    with pytest.raises(RunnerError):
        parse_worker_receipt(PREFIX+json.dumps(record),digest,task,suite)


def test_runner_rejects_double_spoofed_receipts():
    task="matmul_basic_001"
    digest="c"*64
    _,suite=suite_identity(task)
    line=PREFIX+json.dumps(_worker_result(task,digest))
    with pytest.raises(RunnerError):
        parse_worker_receipt(line+"\n"+line,digest,task,suite)


def test_docker_command_keeps_containment_and_task_identity(tmp_path):
    task="matmul_basic_001"
    suite=suite_identity(task)[1]
    path=tmp_path/"source.py"
    worker=tmp_path/"worker.py"
    args=_command(path,worker,IMAGE,"ak-general-"+"d"*16,"a"*64,task,suite)
    assert "--network" in args and args[args.index("--network")+1]=="none"
    assert "--read-only" in args
    assert "--cap-drop" in args and args[args.index("--cap-drop")+1]=="ALL"
    assert "--gpus" in args
    assert "--mount" in args
    assert all("docker.sock" not in x for x in args)
    assert args[args.index("--entrypoint")+1]=="python"
    with pytest.raises(RunnerError):
        _command(path,worker,"bad-image","ak-general-"+"d"*16,
                 "a"*64,task,suite)


def _reviewed(tmp_path, fixture_name="good_matmul"):
    fixture=get_fixture(fixture_name)
    preflight=validate_general(fixture.source,fixture.task_id)
    run=_review_request(tmp_path/"reviews", fixture.task_id,
                        "fixture_test", fixture.source,preflight)
    digest=hashlib.sha256(fixture.source.encode()).hexdigest()
    return Path(run),fixture,digest


def test_no_gpu_runner_launch_without_manual_review_and_new_ack(tmp_path):
    run, fixture, digest = _reviewed(tmp_path)
    def should_not_run(*_):
        raise AssertionError("GPU execution must not be reached")
    with pytest.raises(RunnerError,match="acknowledge"):
        execute_reviewed_general(run,sha256=digest,timeout=10,
                                 acknowledged=False,runner=should_not_run)
    with pytest.raises(ApprovalError):
        execute_reviewed_general(run,sha256=digest,timeout=10,
                                 acknowledged=True,runner=should_not_run)
    assert not (run/"general_correctness_records.jsonl").exists()


def test_one_reviewed_fixture_can_reach_mock_gpu_evaluator(tmp_path):
    run,fixture,digest = _reviewed(tmp_path)
    approve(run,expected_sha256=digest,reviewed=True)
    calls = []
    def fake_worker(command,name,timeout):
        calls.append((command,name,timeout))
        return 0,PREFIX+json.dumps(_worker_result(fixture.task_id,digest)),False,False
    result=execute_reviewed_general(
        run,sha256=digest,timeout=30,acknowledged=True,
        image_lookup=lambda:IMAGE,runner=fake_worker)
    assert result["status"]=="correctness_passed"
    assert result["correctness"]["passed"] is True
    assert result["benchmark_performed"] is False
    assert result["performance"] is None
    assert len(calls) == 1
    assert (run/"general_correctness_records.jsonl").exists()
    score=preview_reward(result)
    assert score["diagnostic_score"]==1.0
    assert score["training_eligible"] is False


def test_manual_approval_binding_and_revocation(tmp_path):
    run,fixture,digest=_reviewed(tmp_path)
    with pytest.raises(ApprovalError):
        approve(run,expected_sha256="e"*64,reviewed=True)
    approve(run,expected_sha256=digest,reviewed=True)
    (run/"review_revoked.json").write_text("{}")
    with pytest.raises(ApprovalError):
        execute_reviewed_general(
            run,sha256=digest,timeout=30,acknowledged=True,
            image_lookup=lambda:IMAGE,
            runner=lambda *_: (_ for _ in ()).throw(
                AssertionError("revoked source must not execute")))


def test_reward_policy_retains_missing_infrastructure_vs_model_distinction():
    assert preview_reward(None)["diagnostic_score"] is None
    assert preview_reward({"status":"correctness_passed"})["diagnostic_score"] is None
    base = {
        "record_type":"general_gpu_correctness_receipt",
        "source_reviewed":True, "gpu_launch_acknowledged":True,
        "status":"infrastructure_failure",
        "correctness":{"tests_total":10,"tests_passed":0,"tests_failed":0},
    }
    assert preview_reward(base)["diagnostic_score"] is None
    good = dict(base,status="correctness_passed",
                correctness={"passed":True,"tests_total":10,
                             "tests_passed":10,"tests_failed":0})
    assert preview_reward(good)["diagnostic_score"]==1.0
    assert preview_reward(good)["training_eligible"] is False
    partial = dict(base,status="correctness_failed",
                   correctness={"passed":False,"tests_total":10,
                                "tests_passed":9,"tests_failed":1},
                   cases=[{"passed":True}]*9+
                         [{"passed":False,"failure_stage":"output_validation"}])
    assert 0 < preview_reward(partial)["diagnostic_score"] < 1
    compile_error=dict(partial,cases=[
        {"passed":False,"failure_stage":"candidate_execution"}]+
        [{"passed":True}]*9)
    assert preview_reward(compile_error)["diagnostic_score"]==0


def _make_fake_v35(tmp_path):
    f = get_fixture("good_matmul")
    exp=tmp_path/"old"/"experiment"
    exp.mkdir(parents=True)
    (exp/"manifest.json").write_text(json.dumps({
        "version":"v35_base_adapter_generation_v1",
        "task_ids":[f.task_id]}))
    for model in ("base","adapted"):
        folder=exp/"outputs"/f.task_id/model
        folder.mkdir(parents=True)
        (folder/"candidate.py").write_text(f.source)
        (folder/"result.json").write_text(json.dumps({
            "model":model, "task":f.task_id,
            "finished_before_token_budget":True,
            "source_sha256":hashlib.sha256(f.source.encode()).hexdigest(),
            "static":{"auto_kernel_static":False}}))
    return exp


def test_prepare_reuses_frozen_v35_and_creates_only_inert_review_requests(tmp_path):
    old=_make_fake_v35(tmp_path)
    work=tmp_path/"new"
    prepared=prepare(work,old)
    assert prepared["candidate_code_executed"] is False
    assert len(prepared["entries"])==len(FIXTURES)+2
    assert prepared["source_v35_unchanged"]
    assert not any((Path(x["review_dir"])/"review_approval.json").exists()
                   for x in prepared["entries"] if x["review_dir"])
    result=summarize(work)
    assert result["models"]["base"]["reviewable_tasks"]==1
    assert result["models"]["adapted"]["reviewable_tasks"]==1
    assert result["fixtures_matching_expectations"]==0
    assert result["all_calibration_fixtures_match"] is False
    assert result["training_rewards_issued"] is False


def test_source_modification_is_detected_on_pilot_read(tmp_path):
    old=_make_fake_v35(tmp_path)
    work=tmp_path/"new"
    pilot=prepare(work,old)
    first=next(x for x in pilot["entries"] if x["review_dir"])
    snapshot=Path(first["review_dir"])/"attempt-001.py"
    snapshot.write_text("# tampered\n"+snapshot.read_text())
    with pytest.raises(ApprovalError):
        summarize(work)


def test_worker_and_launcher_are_python_parseable_and_bash_valid():
    root=Path(__file__).resolve().parents[1]
    for name in ("autokernel/_general_container_worker.py",
                 "autokernel/general_container_runner.py",
                 "autokernel/general_workloads.py",
                 "training/v37_pilot.py"):
        ast.parse((root/name).read_text())

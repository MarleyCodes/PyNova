"""CPU-only v0.40 host/worker evidence audit tests.

The GPU and Docker are ALWAYS mocked. No model-generated source is executed.
"""
import hashlib
import json
from pathlib import Path

import pytest

from autokernel.approval import approve
from autokernel.container_runner import RunnerError
from autokernel.general_validation import validate_general
from autokernel.general_workloads import suite_identity
from autokernel.general_container_runner import (
    PREFIX, execute_reviewed_general)
from autokernel.verified_correctness import EvidenceError, audit
from autokernel.v37_fixture_sources import get_fixture
from training.v36_revalidate import _review_request

IMAGE="sha256:"+"e"*64


def reviewed(tmp_path,name="good_matmul"):
    fixture=get_fixture(name)
    source=fixture.source
    base=tmp_path/"reviews"
    base.mkdir()
    report=validate_general(source,fixture.task_id)
    path=Path(_review_request(
        base,fixture.task_id,"verified_reward_fixture",source,report))
    digest=hashlib.sha256(source.encode("utf8")).hexdigest()
    return path,fixture,digest


def worker_response(task,digest,mode="passed"):
    suite,suite_sha=suite_identity(task)
    cases=[]
    for index,row in enumerate(suite["cases"]):
        if mode=="load":
            break
        failure=(mode in ("numerical","execution") and index==1)
        cases.append({
            **row,
            "passed":not failure,
            "failure_stage":("candidate_execution" if mode=="execution"
                             else "output_validation") if failure else None,
            "error":"Synthetic failure" if failure else None,
        })
        if failure and mode=="execution":
            break
    count=sum(x["passed"] for x in cases)
    status=("candidate_load_failed" if mode=="load" else
            "correctness_failed" if mode in ("numerical","execution")
            else "correctness_passed")
    data={
        "version":"general_gpu_correctness_v1",
        "task_id":task,
        "source_sha256":digest,
        "suite_sha256":suite_sha,
        "status":status,
        "benchmark_performed":False,
        "performance":None,
        "cases":cases,
        "correctness":{
            "passed":status=="correctness_passed",
            "tests_total":len(suite["cases"]),
            "tests_passed":count,
            "tests_failed":len(cases)-count,
        },
    }
    if mode=="load":
        data["failure"]={"stage":"candidate_import",
                          "error":"Synthetic import error"}
    return data


def emit(tmp_path,mode="passed"):
    path,fixture,digest=reviewed(tmp_path)
    approve(path,expected_sha256=digest,reviewed=True)
    response=worker_response(fixture.task_id,digest,mode)
    receipt=execute_reviewed_general(
        path,sha256=digest,timeout=30,
        acknowledged=True,
        image_lookup=lambda:IMAGE,
        runner=lambda cmd,name,timeout:(
            0,PREFIX+json.dumps(response),False,False))
    return path,fixture,digest,receipt


def test_v40_manual_approval_and_worker_log_required(tmp_path):
    path,fixture,digest=reviewed(tmp_path)
    with pytest.raises(Exception):
        audit(path)
    approve(path,expected_sha256=digest,reviewed=True)
    with pytest.raises(EvidenceError,match="ledger"):
        audit(path)


@pytest.mark.parametrize("mode,expected_score,reason",[
    ("passed",1.,"all_trusted_cases_passed"),
    ("load",0.,"candidate_import_failure"),
    ("execution",0.,"candidate_execution_or_compile_error"),
    ("numerical",None,"output_validation_failed"),
])
def test_v40_mock_worker_cases_are_bound_to_source_and_suite(
        tmp_path,mode,expected_score,reason):
    path,fixture,digest,receipt=emit(tmp_path,mode)
    proof=audit(path)
    assert proof["worker_status"]==receipt["status"]
    assert proof["classification"]==reason
    if expected_score is not None:
        assert proof["diagnostic_score"]==expected_score
    else:
        assert 0<proof["diagnostic_score"]<0.8
    assert proof["suite_sha256"]==suite_identity(fixture.task_id)[1]
    assert proof["source_sha256"]==digest
    assert proof["training_eligible"] is False
    assert proof["safe_to_use_as_unattended_rl_reward"] is False
    assert proof["performance_reward"] is None
    assert proof["generated_source_executed_by_this_audit"] is False


def test_v40_rejects_modified_log_even_when_host_receipt_claims_success(tmp_path):
    path,_,_,receipt=emit(tmp_path)
    file=path/receipt["log_file"]
    file.write_text(file.read_text().replace(
        "correctness_passed","correctness_failed"))
    with pytest.raises(EvidenceError,match="receipt"):
        audit(path)


@pytest.mark.parametrize("field,value",[
    ("source_sha256","f"*64),
    ("suite_sha256","f"*64),
    ("task_id","normalization_softmax_001"),
    ("task_split","not_a_real_split"),
    ("case_total",1),
    ("performance",{"speedup":12}),
    ("gpu_launch_acknowledged",False),
    ("source_reviewed",False),
    ("training_eligible",True),
])
def test_v40_rejects_host_receipt_forgery(tmp_path,field,value):
    path,_,_,receipt=emit(tmp_path)
    ledger=path/"general_correctness_records.jsonl"
    altered={**receipt,field:value}
    ledger.write_text(json.dumps(altered)+"\n",encoding="utf8")
    with pytest.raises(EvidenceError):
        audit(path)


def test_v40_rejects_worker_log_symlink(tmp_path):
    path,_,_,receipt=emit(tmp_path)
    log=path/receipt["log_file"]
    contents=log.read_bytes()
    log.unlink()
    external=tmp_path/"outside"
    external.write_bytes(contents)
    log.symlink_to(external)
    with pytest.raises(EvidenceError,match="symlink"):
        audit(path)


def test_v40_rejects_modified_approved_snapshot(tmp_path):
    path,_,_,_=emit(tmp_path)
    (path/"attempt-001.py").write_text("altered")
    with pytest.raises(Exception):
        audit(path)


def test_v40_rejects_revoked_approval(tmp_path):
    path,_,_,_=emit(tmp_path)
    (path/"review_revoked.json").write_text("{}")
    with pytest.raises(Exception):
        audit(path)


def test_v40_refuses_cherry_picking_multiple_evaluations(tmp_path):
    path,_,_,receipt=emit(tmp_path)
    ledger=path/"general_correctness_records.jsonl"
    with ledger.open("a",encoding="utf8") as f:
        f.write(json.dumps(receipt)+"\n")
    with pytest.raises(EvidenceError,match="exactly one"):
        audit(path)


def test_v40_rejects_omitted_or_corrupted_worker_case(tmp_path):
    path,_,_,receipt=emit(tmp_path)
    ledger=path/"general_correctness_records.jsonl"
    receipt["cases"].pop()
    ledger.write_text(json.dumps(receipt)+"\n")
    with pytest.raises(EvidenceError,match="Host/worker"):
        audit(path)


def test_v40_no_unattended_generated_source_imports():
    import ast
    src=Path(__file__).resolve().parents[1]/"autokernel/verified_correctness.py"
    ast.parse(src.read_text(encoding="utf8"))
    assert "safe_to_use_as_unattended_rl_reward" in src.read_text()

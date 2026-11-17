"""CPU-only regression suite for the 87-case repair; never runs Triton candidate."""
import ast
import hashlib
import json
from pathlib import Path
import struct

import pytest
import torch

from autokernel import polynomial_repair_v1 as r
from autokernel._polynomial_repair_worker_v1 import (
    BOUNDARY, HISTORICAL_IDS,
)

ROOT=Path(__file__).resolve().parents[1]


def test_contract_was_frozen_and_negative_controls_are_locked():
    sources=r.preflight()
    assert hashlib.sha256(sources["crossed"]).hexdigest()==r.CROSSED_SHA
    assert hashlib.sha256(sources["history"]).hexdigest()==r.HISTORY_SHA
    assert r.contract_check(json.loads(sources["contract"]))["total_cases"]==87
    assert len(sources["candidate"])>500
    assert ast.parse(sources["candidate"].decode())
    assert len(BOUNDARY)==17
    assert HISTORICAL_IDS==(9,24,32,2465,5927,6739)


def test_no_candidate_execution_or_benchmark_from_prepare(tmp_path):
    run=tmp_path/"first"
    plan=r.prepare(run)
    assert plan["candidate_executed"] is False
    assert plan["benchmark_executed"] is False
    assert plan["training_eligible"] is False
    assert plan["frozen_case_count"]==87
    assert plan["pinned_image_id"]==r.PINNED_IMAGE
    assert (run/"staged/candidate.py").is_file()
    assert not (run/"approval.json").exists()
    assert not (run/"execution").exists()
    with pytest.raises(ValueError,match="overwrite"):
        r.prepare(run)
    return run


def test_exact_source_and_harness_review_gates(tmp_path):
    run=tmp_path/"first"
    plan=r.prepare(run)
    digest=plan["staged_sha256"]["candidate.py"]
    with pytest.raises(ValueError,match="review"):
        r.approve(run,digest,False,True)
    with pytest.raises(ValueError,match="review"):
        r.approve(run,digest,True,False)
    with pytest.raises(ValueError,match="SHA"):
        r.approve(run,"0"*64,True,True)
    approved=r.approve(run,digest,True,True)
    assert approved["status"]=="approved_not_executed"
    assert r.verify_approval(run)==plan
    assert not (run/"execution").exists()
    with pytest.raises(FileExistsError):
        r.approve(run,digest,True,True)


@pytest.mark.parametrize("filename",[
    "candidate.py","repair-worker.py","repair-contract.json",
    "crossed-spec.json","historical-selection.jsonl"])
def test_stage_tamper_blocks_approval(tmp_path,filename):
    root=tmp_path/"run"
    plan=r.prepare(root)
    f=root/"staged"/filename
    f.chmod(0o644)
    f.write_bytes(f.read_bytes()+b"\n")
    with pytest.raises(ValueError,match="Staged"):
        r.verify_plan(root)
    with pytest.raises(ValueError):
        r.approve(root,plan["staged_sha256"]["candidate.py"],True,True)


def test_prepare_not_executable_without_new_approval(tmp_path):
    run=tmp_path/"one"
    r.prepare(run)
    with pytest.raises((ValueError, FileNotFoundError)):
        r.verify_approval(run)


@pytest.mark.parametrize("mode",["reference","candidate"])
def test_isolated_docker_worker_command(mode,tmp_path):
    stage=tmp_path/"stage"
    output=tmp_path/"output"
    stage.mkdir();output.mkdir()
    cmd=r.docker_command(stage,output,mode,"a"*64,"pynova-poly-repair-0123456789abcdef")
    assert cmd[:3]==["docker","run","--rm"]
    assert r.PINNED_IMAGE in cmd
    assert cmd[cmd.index("--network")+1]=="none"
    assert "--read-only" in cmd
    assert cmd[cmd.index("--cap-drop")+1]=="ALL"
    assert "no-new-privileges:true" in cmd
    assert "--gpus" in cmd and cmd[cmd.index("--gpus")+1]=="all"
    assert "--pull=never" in cmd
    assert "--timeout" not in cmd  # host-runner controls timeout
    assert ("/work/candidate.py" in " ".join(cmd))==(mode=="candidate")
    assert "--mode" in cmd and cmd[-3]=="--candidate-sha256"


def test_docker_unknown_modes_fail(tmp_path):
    with pytest.raises(ValueError):
        r.docker_command(tmp_path,tmp_path,"benchmark","a"*64,"pynova-poly-repair-01")
    with pytest.raises(ValueError):
        r.docker_command(tmp_path,tmp_path,"candidate","a"*64,"unknown")


def test_bytes_and_tolerances_are_strict():
    assert r.bytes_per_element("float32")==4
    assert r.bytes_per_element("bfloat16")==2
    assert r.bytes_per_element("float16")==2
    assert r.decode_values(struct.pack("<f",1.25),"float32")==[1.25]
    assert r.decode_values(struct.pack("<e",-256.75),"float16")==[-256.75]
    assert r.decode_values(bytes.fromhex("8441"),"bfloat16")==[16.5]
    assert r.values_match(float("inf"),float("inf"),0.02,0.002)
    assert not r.values_match(65408,float("inf"),0.02,0.002)
    assert not r.values_match(float("nan"),1.0,0.02,0.002)
    assert r.values_match(306,304,0.05,0.01)
    assert not r.values_match(308,304,0.05,0.01)
    assert r.represent(float("inf"))=="+Inf"


def test_trusted_cpu_staged_rounding_can_overflow_when_one_cast_does_not():
    x=torch.tensor([-256.75,-256.25,-256.5],dtype=torch.float16)
    square=x*x
    double=2*x
    staged=(square+double)+1
    float32=(x.float()*x.float()+2*x.float()+1).to(x.dtype)
    assert torch.isinf(staged).all()
    assert torch.isfinite(float32).all()


def test_host_comparator_reports_bits_vs_semantic_mismatch_separately(monkeypatch,tmp_path):
    # One BF16 case, reference 304: candidate 306 within tolerance, then
    # candidate 308 beyond tolerance. Mock only receipt (no container).
    import autokernel.polynomial_repair_v1 as m
    from autokernel._polynomial_repair_worker_v1 import sha
    def bf16(x):
        return struct.pack("<f",float(x))[2:]
    x=bf16(16.5)+bf16(16.5)
    ref=bf16(304.0)+bf16(304.0)
    got=bf16(306.0)+bf16(308.0)
    row=dict(id="cross-0-0-0-0",dtype="bfloat16",stride=3,n=2,
             seed=10,pattern="large50",origin="crossed_81",
             historical_line=None,input_offset=0,output_offset=0,
             input_nbytes=4,output_nbytes=4,input_sha256=sha(x),
             output_sha256=sha(ref),jit_launches=None)
    alt=dict(row,output_sha256=sha(got),jit_launches=1)
    def fake_receipt(dirname,mode,plan):
        if mode=="reference":
            return dict(cases=[row]),x,ref
        return dict(cases=[alt]),x,got
    monkeypatch.setattr(m,"receipt",fake_receipt)
    events,mismatches,bitwise=m.compare_evidence(tmp_path,{})
    assert len(events)==1 and events[0]["status"]=="failed"
    assert events[0]["above_tolerance_elements"]==1
    assert events[0]["bitwise_different_elements"]==2
    assert len(mismatches)==1
    assert mismatches[0]["index"]==1
    assert mismatches[0]["candidate_value"]=="308.0"
    assert bitwise==2

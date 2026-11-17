"""CPU-only tests of frozen repair benchmark approval and performance scoring."""
import hashlib
import json
import math
import statistics
from pathlib import Path

import pytest

from autokernel import polynomial_repair_benchmark_v2 as b


def test_preflight_87_correctness_dependency():
    source=b.preflight()
    assert hashlib.sha256(source["candidate"]).hexdigest()==b.CANDIDATE_SHA
    contract=b.verify_contract(json.loads(source["spec"]))
    assert contract["test_count"]==18
    assert contract["graph_calls"]==16
    assert contract["blocks"]*contract["samples_per_block"]==15
    assert contract["historical_candidate_executed"] is False
    assert contract["benchmark_for_training_eligible"] is False


def test_separate_prepare_and_approve_not_gpu_execution(tmp_path):
    out=tmp_path/"attempt"
    plan=b.prepare(out)
    assert plan["status"]=="prepared_not_approved"
    assert plan["candidate_sha256"]==b.CANDIDATE_SHA
    assert (out/"staged/candidate.py").is_file()
    assert not (out/"approval.json").exists()
    assert not (out/"execution").exists()
    with pytest.raises(ValueError,match="Preserve"):
        b.prepare(out)
    with pytest.raises(ValueError,match="review"):
        b.approve(out,b.CANDIDATE_SHA,False,True)
    with pytest.raises(ValueError,match="review"):
        b.approve(out,b.CANDIDATE_SHA,True,False)
    with pytest.raises(ValueError,match="SHA"):
        b.approve(out,"f"*64,True,True)
    status=b.approve(out,b.CANDIDATE_SHA,True,True)
    assert status["status"]=="approved_not_executed"
    assert b.verify_approval(out)==plan
    assert not (out/"execution").exists()
    with pytest.raises(FileExistsError):
        b.approve(out,b.CANDIDATE_SHA,True,True)


@pytest.mark.parametrize("filename",["candidate.py","worker.py","contract.json"])
def test_staged_file_tampering_blocks_approval(tmp_path,filename):
    out=tmp_path/"attempt"
    b.prepare(out)
    staged=out/"staged"/filename
    staged.chmod(0o644)
    staged.write_bytes(staged.read_bytes()+b"\n")
    with pytest.raises(ValueError,match="Staged"):
        b.verify_plan(out)
    with pytest.raises(ValueError):
        b.approve(out,b.CANDIDATE_SHA,True,True)


def test_new_benchmark_does_not_inherit_prior_87_case_approval(tmp_path):
    out=tmp_path/"attempt"
    b.prepare(out)
    with pytest.raises((FileNotFoundError,ValueError)):
        b.verify_approval(out)


def test_docker_command_honors_isolation(tmp_path):
    staged=tmp_path/"stage"
    out=tmp_path/"output"
    staged.mkdir()
    out.mkdir()
    cmd=b.docker_command(staged,out,"pynova-repair-bench-abcdef0123456789")
    assert cmd[:3]==["docker","run","--rm"]
    assert cmd[cmd.index("--network")+1]=="none"
    assert "--read-only" in cmd
    assert "--pull=never" in cmd
    assert cmd[cmd.index("--cap-drop")+1]=="ALL"
    assert "no-new-privileges:true" in cmd
    assert cmd[cmd.index("--gpus")+1]=="all"
    assert b.PINNED_IMAGE in cmd
    assert "/work/candidate.py" in " ".join(cmd)
    assert "/work/worker.py" in " ".join(cmd)
    assert "historical_candidate" not in " ".join(cmd)
    assert cmd[-2:]==["--candidate-sha256",b.CANDIDATE_SHA]
    with pytest.raises(ValueError):
        b.docker_command(staged,out,"unknown-container")


def test_scoring_validation_rejects_fabricated_or_invalid_timings():
    xs=[1.0+0.01*i for i in range(15)]
    med=statistics.median(xs)
    mad=statistics.median(abs(v-med) for v in xs)
    row=dict(sample_count=15,median_us=med,mad_us=mad,
             min_us=min(xs),max_us=max(xs),raw_timings_us=xs)
    spec=b.verify_contract(b.json_file(b.CONTRACT,200000))
    assert b.validate_samples(row,spec)
    with pytest.raises(ValueError,match="statistic"):
        b.validate_samples(dict(row,median_us=med+0.02),spec)
    with pytest.raises(ValueError,match="Incomplete"):
        b.validate_samples(dict(row,raw_timings_us=xs[:14]),spec)
    with pytest.raises(ValueError,match="Incomplete"):
        b.validate_samples(dict(row,raw_timings_us=xs[:14]+[float("nan")]),spec)
    assert not b.acceptable_number(0)
    assert not b.acceptable_number(float("inf"))
    assert not b.acceptable_number(float("nan"))


def test_contract_safety_and_coverage_changes_rejected():
    original=b.json_file(b.CONTRACT,200000)
    bad=dict(original,graph_calls=1)
    with pytest.raises(ValueError):
        b.verify_contract(bad)
    bad=dict(original,workloads=original["workloads"][:-1])
    with pytest.raises(ValueError):
        b.verify_contract(bad)
    bad=dict(original,historical_candidate_eligible=True)
    with pytest.raises(ValueError):
        b.verify_contract(bad)
    bad=dict(original,compile_isolation='reuse one interpreter')
    with pytest.raises(ValueError):
        b.verify_contract(bad)
    bad=dict(original,training_eligible=True)
    with pytest.raises(ValueError):
        b.verify_contract(bad)


def test_isolation_contract_and_hard_compilation_evidence():
    from autokernel import _polynomial_repair_benchmark_worker_v2 as w
    contract=b.json_file(b.CONTRACT,200000)
    assert contract["per_profile_timeout_seconds"]==180
    assert contract["compile_isolation"].startswith("Exactly one distinct Python process")
    assert contract["compiled_backend"].startswith("torch.compile")
    assert w.VERSION=="pynova_polynomial_repair_benchmark_worker_v2"
    assert w.SPEC_VERSION=="pynova_polynomial_repair_benchmark_contract_v2_isolated"


def test_backend_wrapper_counts_true_inductor_compilation_and_execution(monkeypatch):
    import torch._dynamo.backends.registry as registry
    from autokernel import _polynomial_repair_benchmark_worker_v2 as w
    trace=[]
    def fake_inductor(gm,inputs):
        trace.append(("compile",gm,inputs))
        def emitted(*args):
            trace.append(("execute",args))
            return ("compiled",args)
        return emitted
    monkeypatch.setattr(registry,"lookup_backend",lambda name:
        fake_inductor if name=="inductor" else None)
    counts=dict(inductor_graph_compilations=0,inductor_runtime_calls=0)
    hook=w.verified_inductor_backend(None,counts)
    result=hook("gm",["inputs"])
    assert counts["inductor_graph_compilations"]==1
    assert counts["inductor_runtime_calls"]==0
    assert result(5)==("compiled",(5,))
    assert counts["inductor_runtime_calls"]==1
    assert trace[0]==("compile","gm",["inputs"])
    assert trace[1]==("execute",(5,))


def test_historical_correctness_source_is_not_modified_or_imported():
    previous=b.json_file(b.VALIDATION)
    assert previous["cases_completed"]==87
    assert previous["bitwise_different_elements"]==0
    assert previous["benchmark_executed"] is False
    candidate=b.regular(b.CANDIDATE,100000)
    assert hashlib.sha256(candidate).hexdigest()==b.CANDIDATE_SHA


def test_host_rejects_fabricated_inductor_capture_proof(tmp_path):
    """Synthetic receipts exercise the full trusted host acceptance path."""
    import hashlib
    from autokernel import polynomial_repair_benchmark_v2 as b
    contract=b.json_file(b.CONTRACT,200000)
    staged=tmp_path/"staged"
    staged.mkdir()
    (staged/"contract.json").write_text(json.dumps(contract)+"\n")
    out=tmp_path/"execution"
    out.mkdir()
    samples=[float(1+i*0.01) for i in range(15)]
    med=statistics.median(samples)
    mad=statistics.median(abs(t-med) for t in samples)
    timed=dict(sample_count=15,median_us=med,mad_us=mad,
               min_us=min(samples),max_us=max(samples),raw_timings_us=samples)
    rows=[]
    for i in range(18):
        d=contract["dtypes"][i//6]
        w=contract["workloads"][i%6]
        rows.append(dict(
            case_id=f"{d}-{w['id']}",dtype=d,**w,
            seed=contract["seed_base"]+(i//6)*100000+(i%6)*1009,
            repaired_bitwise_correct=True,repaired_jit_launches=1,
            isolated_profile_process=True,profile_interpreter_pid=2000+i,
            historical_candidate_eligible=False,benchmark_for_training_eligible=False,
            input_sha256="a"*64,reference_output_sha256="b"*64,
            repaired_output_sha256="b"*64,compiled_correctness="passed",
            compiled_backend_evidence=dict(inductor_graph_compilations=1,
                inductor_runtime_calls=18),
            compiled_graph_capture_invocations=17,
            raw_timings=dict(eager=timed,compiled=timed,repair=timed),
            speedup_vs_compiled=1.0))
    def write():
        raw=("\n".join(json.dumps(r,sort_keys=True) for r in rows)+"\n").encode()
        (out/"cases.jsonl").write_bytes(raw)
        receipt=dict(version="pynova_polynomial_repair_benchmark_worker_v2",
            status="completed",case_count=18,
            repaired_correctness_passed=18,expected_repaired_cases=18,
            isolated_interpreters=18,profile_infrastructure_failures=[],
            compiled_inductor_proven_profiles=18,candidate_sha256=b.CANDIDATE_SHA,
            contract_sha256=hashlib.sha256((staged/"contract.json").read_bytes()).hexdigest(),
            cases_sha256=hashlib.sha256(raw).hexdigest(),benchmark_for_training_eligible=False,
            historical_candidate_executed=False,torch_version="2.15.0+cu132",
            triton_version="3.9.0",cuda="13.2",gpu="NVIDIA GeForce RTX 5080")
        (out/"receipt.json").write_text(json.dumps(receipt))
        return dict(staged_sha256={"contract.json":receipt["contract_sha256"]})
    plan=write()
    result=b.validate_worker(out,plan)
    assert result["compiled_vs_repair_comparisons"]==18
    assert result["status"]=="benchmark_measured_full_compiled"
    rows[8]["compiled_graph_capture_invocations"]=0
    plan=write()
    with pytest.raises(ValueError,match="Inductor graph/capture"):
        b.validate_worker(out,plan)
    rows[8]["compiled_graph_capture_invocations"]=17
    rows[8]["compiled_correctness"]="compile_or_runtime_failed"
    plan=write()
    with pytest.raises(ValueError,match="Incorrect compiled"):
        b.validate_worker(out,plan)

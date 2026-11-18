"""Trusted GPU Docker worker for preregistered PY//NOVA repair benchmark.

Only execute after explicit source-bound operator approval. No old generated
candidate is imported; it has failed historical correctness.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import subprocess
import traceback
import sys
import os

VERSION="pynova_polynomial_repair_benchmark_worker_v2"
SPEC_VERSION="pynova_polynomial_repair_benchmark_contract_v2_isolated"
CANDIDATE_SHA="d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484"
EXPECTED_IMAGE="sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5"
REFERENCE_REPAIR_COMMIT="f992085ac22d0b9300a9a4acd4c8ee19a010cba8"
SIZES=(257,100000,1000000,4194304,1000000,4194304)
STRIDES=(1,1,1,1,3,3)
PATTERNS=("random","random","random","random","large50","large50")
DTypes=("float32","float16","bfloat16")
METHODS=("eager","compiled","repair")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def load_spec():
    raw=Path("/work/contract.json").read_bytes()
    spec=json.loads(raw)
    if (spec.get("version")!=SPEC_VERSION
            or spec.get("prior_success_commit")!=REFERENCE_REPAIR_COMMIT
            or spec.get("candidate_source_sha256")!=CANDIDATE_SHA
            or spec.get("pinned_image_id")!=EXPECTED_IMAGE
            or spec.get("prior_passed_cases")!=87
            or spec.get("prior_bitwise_different_elements")!=0
            or spec.get("test_count")!=18
            or spec.get("dtypes")!=list(DTypes)
            or spec.get("implementations")!=list(METHODS)
            or spec.get("graph_calls")!=16
            or spec.get("blocks")!=3
            or spec.get("samples_per_block")!=5
            or spec.get("warmup_graph_replays")!=3
            or spec.get("historical_candidate_executed") is not False
            or spec.get("training_eligible") is not False
            or spec.get("benchmark_for_training_eligible") is not False
            or spec.get("per_profile_timeout_seconds")!=180
            or not spec.get("compile_isolation","").startswith("Exactly one distinct Python process")):
        raise ValueError("Unexpected/future benchmark contract")
    workloads=spec.get("workloads",[])
    if (len(workloads)!=6 or
            any((c.get("n"),c.get("stride"),c.get("pattern")) !=
                (SIZES[i],STRIDES[i],PATTERNS[i])
                for i,c in enumerate(workloads)) or
            len({c.get("id") for c in workloads})!=6):
        raise ValueError("Changed pre-registered benchmark shapes")
    if spec.get("seed_base")!=2026111707:
        raise ValueError("Changed frozen inputs")
    return spec,raw


def make_input(torch,case):
    generator=torch.Generator(device="cpu").manual_seed(case["seed"])
    n,step=case["n"],case["stride"]
    x=torch.randn(n*step,generator=generator,
                  dtype=torch.float32).to(
                  device="cuda",dtype=getattr(torch,case["dtype"]))[::step]
    if case["pattern"]=="large50":
        x.mul_(50)
    if x.numel()!=n or x.stride()!=(step,):
        raise ValueError("Unexpected deterministic benchmark input layout")
    return x


def tensor_sha(torch,tensor):
    packed=tensor.detach().contiguous().cpu().view(torch.uint8)
    return digest(packed.numpy().tobytes())


@contextmanager
def trace_candidate_jit():
    from triton.runtime.jit import JITFunction
    original=JITFunction.run
    launches=[]
    def monitor(self,*args,**kwargs):
        result=original(self,*args,**kwargs)
        fn=getattr(self,"fn",None)
        if getattr(fn,"__module__",None)=="approved_native" and not kwargs.get("warmup",False):
            launches.append(getattr(fn,"__name__","unknown"))
        return result
    JITFunction.run=monitor
    try:
        yield launches
    finally:
        JITFunction.run=original


def load_repair():
    source=Path("/work/candidate.py")
    if digest(source.read_bytes())!=CANDIDATE_SHA:
        raise ValueError("Repair source is not the exact 87-case validated SHA")
    spec=importlib.util.spec_from_file_location("approved_native",str(source))
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load exact repair candidate")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ModelNew().cuda().eval()


def eager(x):
    return x*x+2*x+1


def sample_gpu():
    try:
        p=subprocess.run(
            ["nvidia-smi","--query-gpu=temperature.gpu,clocks.sm,power.draw,"
             "memory.used,utilization.gpu","--format=csv,noheader,nounits"],
            capture_output=True,text=True,timeout=6)
        return {"available":p.returncode==0,
                "raw":p.stdout.strip()[:200] if p.returncode==0 else None}
    except (OSError,subprocess.SubprocessError):
        return {"available":False,"raw":None}


def make_graph(torch,fn,calls,warmup):
    # Warm up on a side stream, as documented for torch.cuda.CUDAGraph.
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def one_sample_us(torch,graph,calls):
    start=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    value=start.elapsed_time(end)*1000.0/calls
    if not math.isfinite(value) or value<=0:
        raise ValueError("Nonfinite or nonpositive CUDA Graph timing")
    return value


def summarize(samples):
    xs=sorted(samples)
    median=statistics.median(xs)
    mad=statistics.median(abs(v-median) for v in xs)
    return dict(sample_count=len(xs),median_us=median,mad_us=mad,
                min_us=min(xs),max_us=max(xs),raw_timings_us=samples)


def timed_case(torch,methods,case_index,spec):
    names=[name for name in METHODS if name in methods]
    graphs={}
    errors={}
    for name in names:
        try:
            graphs[name]=make_graph(torch,methods[name],spec["graph_calls"],
                                    spec["warmup_graph_replays"])
        except Exception as exc:
            errors[name]={"error_type":type(exc).__name__,
                          "message":str(exc)[:300]}
    # Do not report partially measured methods as successes.
    raw={name:[] for name in graphs}
    for block in range(spec["blocks"]):
        order=list(METHODS)
        offset=(block+case_index)%len(order)
        order=order[offset:]+order[:offset]
        for name in order:
            if name not in graphs:
                continue
            for _ in range(spec["samples_per_block"]):
                raw[name].append(one_sample_us(torch,graphs[name],
                                               spec["graph_calls"]))
    stats={name:summarize(values) for name,values in raw.items()}
    return stats,errors


def validate_repair(torch,reference,candidate):
    if (candidate.shape!=reference.shape or candidate.dtype!=reference.dtype
            or candidate.device!=reference.device):
        return False,0,"metadata_mismatch"
    # SHA is bitwise (including NaN payloads and signed zeros).
    return tensor_sha(torch,reference)==tensor_sha(torch,candidate),0,None


def correctness(torch,ref,result,dtype,spec):
    if (result.shape!=ref.shape or result.dtype!=ref.dtype or result.device!=ref.device):
        return False,None,"metadata_mismatch"
    raw_equal=tensor_sha(torch,ref)==tensor_sha(torch,result)
    tol=spec["tolerances"][dtype]
    close=torch.isclose(ref,result,atol=tol["atol"],
                        rtol=tol["rtol"],equal_nan=True)
    failed=int((~close).sum().item())
    return failed==0,raw_equal,failed


def verified_inductor_backend(torch, metrics):
    """Count actual Inductor compilation and calls; never substitute FX eager."""
    from torch._dynamo.backends.registry import lookup_backend
    real_inductor = lookup_backend("inductor")
    def backend(gm, example_inputs):
        compiled = real_inductor(gm, example_inputs)
        metrics["inductor_graph_compilations"] += 1
        def verified_call(*args):
            metrics["inductor_runtime_calls"] += 1
            return compiled(*args)
        return verified_call
    return backend


def run_case(case_index):
    import torch
    import triton
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable in exact pinned image")
    spec,raw_spec=load_spec()
    versions=spec["expected_versions"]
    if (str(torch.__version__)!=versions["torch"]
            or str(triton.__version__)!=versions["triton"]
            or str(torch.version.cuda)!=versions["cuda"]
            or str(torch.cuda.get_device_name(0))!=versions["gpu"]):
        raise ValueError("Pinned software/hardware environment differs")
    if type(case_index) is not int or not 0<=case_index<18:
        raise ValueError("Unregistered case index")
    model=load_repair()
    di,wi=divmod(case_index,len(spec["workloads"]))
    dtype=spec["dtypes"][di]
    w=spec["workloads"][wi]
    case=dict(case_id=f"{dtype}-{w['id']}",dtype=dtype,**w,
        seed=spec["seed_base"]+di*100000+wi*1009)
    x=make_input(torch,case)
    before=tensor_sha(torch,x)
    expected=eager(x)
    with trace_candidate_jit() as launches:
        repaired=model(x)
    torch.cuda.synchronize()
    repair_ok,_,reason=validate_repair(torch,expected,repaired)
    if not launches:
        repair_ok=False
        reason="missing_candidate_defined_triton_launch"
    if tensor_sha(torch,x)!=before:
        repair_ok=False
        reason="repaired_model_mutated_input"
    metrics=dict(inductor_graph_compilations=0,inductor_runtime_calls=0)
    record=dict(**case,input_sha256=before,
        reference_output_sha256=tensor_sha(torch,expected),
        repaired_output_sha256=tensor_sha(torch,repaired),
        repaired_bitwise_correct=repair_ok,
        repaired_jit_launches=len(launches),
        repaired_failure_reason=reason,
        compiled_correctness="not_attempted",
        compiled_bitwise_equal=None,compiled_mismatch_elements=None,
        compiled_output_sha256=None,raw_timings={},
        speedup_vs_compiled=None,compiled_backend_evidence=metrics,
        compiled_graph_capture_invocations=0,
        profile_interpreter_pid=os.getpid(),
        isolated_profile_process=True,
        benchmark_for_training_eligible=False,
        historical_candidate_eligible=False,
        gpu_snapshot_before=sample_gpu())
    if not repair_ok:
        record["status"]="repair_correctness_failed"
    else:
        compiled=None
        try:
            torch._dynamo.config.suppress_errors=False
            if hasattr(torch._dynamo.config, "fail_on_recompile_limit_hit"):
                torch._dynamo.config.fail_on_recompile_limit_hit=True
            compiled=torch.compile(
                eager,
                backend=verified_inductor_backend(torch,metrics),
                fullgraph=True,dynamic=False,
            )
            observed=compiled(x)
            torch.cuda.synchronize()
            if metrics["inductor_graph_compilations"]<1 or metrics["inductor_runtime_calls"]<1:
                raise RuntimeError("Inductor backend not compiled/executed: suspected Dynamo fallback")
            correct,equal,count=correctness(torch,expected,observed,dtype,spec)
            record["compiled_correctness"]="passed" if correct else "failed"
            record["compiled_bitwise_equal"]=equal
            record["compiled_mismatch_elements"]=count
            record["compiled_output_sha256"]=tensor_sha(torch,observed)
        except Exception as exc:
            record["compiled_correctness"]="compile_or_runtime_failed"
            record["compiled_error_type"]=type(exc).__name__
            record["compiled_error"]=str(exc)[:600]
            compiled=None
        methods={"eager":lambda x=x:eager(x),
                 "repair":lambda x=x:model(x)}
        compiled_calls_before=metrics["inductor_runtime_calls"]
        if compiled is not None and record["compiled_correctness"]=="passed":
            methods["compiled"]=lambda x=x,fn=compiled:fn(x)
        stats,errors=timed_case(torch,methods,case_index,spec)
        if "compiled" in stats:
            capture_calls=metrics["inductor_runtime_calls"]-compiled_calls_before
            record["compiled_graph_capture_invocations"]=capture_calls
            if capture_calls<1 or metrics["inductor_graph_compilations"]<1:
                errors["compiled"]={"error_type":"UnverifiedCapture",
                    "message":"Inductor backend not observed during CUDA Graph capture"}
                stats.pop("compiled")
                record["compiled_correctness"]="compiled_capture_unverified"
        elif "compiled" in methods:
            record["compiled_correctness"]="compiled_capture_failed"
        record["raw_timings"]=stats
        record["timing_errors"]=errors
        if ("compiled" in stats and "repair" in stats and
                record["compiled_correctness"]=="passed"):
            record["speedup_vs_compiled"]=(
                stats["compiled"]["median_us"]/stats["repair"]["median_us"])
        record["status"]="measured" if "eager" in stats and "repair" in stats else "timing_incomplete"
    record["compiled_backend_evidence"]=dict(metrics)
    record["gpu_snapshot_after"]=sample_gpu()
    path=Path("/results")/f"profile-{case_index:02d}.json"
    with path.open("x") as f:
        json.dump(record,f,sort_keys=True,allow_nan=False)
        f.write("\n")
    return record


def run_parent():
    # Each independent interpreter sees exactly one dtype/shape and starts
    # with a fresh Dynamo recompile budget; preserve failures per profile.
    spec,raw_spec=load_spec()
    root=Path("/results")
    if not root.is_dir():
        raise ValueError("Missing benchmark evidence output mount")
    before=sample_gpu()
    rows=[]
    child_errors=[]
    for i in range(18):
        command=[sys.executable,"-I","-B","/work/worker.py",
                 "--case-index",str(i),"--candidate-sha256",CANDIDATE_SHA]
        try:
            completed=subprocess.run(
                command,capture_output=True,text=True,
                timeout=spec["per_profile_timeout_seconds"],check=False,
                cwd="/tmp",
            )
            detail=(completed.stdout+"\n"+completed.stderr)[-10000:]
            if completed.returncode!=0:
                raise RuntimeError(f"Profile {i} child rc={completed.returncode}: {detail}")
            row=json.loads((root/f"profile-{i:02d}.json").read_text())
            if row.get("isolated_profile_process") is not True or row.get("profile_interpreter_pid")==os.getpid():
                raise ValueError("Profile was not executed in independent interpreter")
        except Exception as exc:
            # Fail closed: preserve explicit profile infrastructure error, no timings.
            dtype=spec["dtypes"][i//6]
            workload=spec["workloads"][i%6]
            row=dict(case_id=f"{dtype}-{workload['id']}",dtype=dtype,**workload,
                seed=spec["seed_base"]+(i//6)*100000+(i%6)*1009,
                status="profile_infrastructure_failed",repaired_bitwise_correct=False,
                repaired_jit_launches=0,compiled_correctness="not_attempted",
                raw_timings={},speedup_vs_compiled=None,
                benchmark_for_training_eligible=False,historical_candidate_eligible=False,
                profile_error_type=type(exc).__name__,profile_error=str(exc)[-1600:],
                isolated_profile_process=False)
            child_errors.append(i)
        rows.append(row)
        with (root/f"profile-{i:02d}.status").open("x") as f:
            json.dump(dict(case_index=i,status=row["status"],
                profile_interpreter_pid=row.get("profile_interpreter_pid")),f,
                allow_nan=False)
            f.write("\n")
    with (root/"cases.jsonl").open("x") as f:
        for row in rows:
            f.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
    receipt=dict(version=VERSION,status="completed_with_profile_failures"
        if child_errors else "completed",case_count=18,
        repaired_correctness_passed=sum(r.get("repaired_bitwise_correct") is True for r in rows),
        expected_repaired_cases=18,
        compiled_inductor_proven_profiles=sum(
            r.get("compiled_correctness")=="passed" and
            r.get("compiled_graph_capture_invocations",0)>0 and
            r.get("compiled_backend_evidence",{}).get("inductor_graph_compilations",0)>0
            for r in rows),
        isolated_interpreters=sum(r.get("isolated_profile_process") is True for r in rows),
        profile_infrastructure_failures=child_errors,
        candidate_sha256=CANDIDATE_SHA,
        contract_sha256=digest(raw_spec),
        torch_version=spec["expected_versions"]["torch"],
        triton_version=spec["expected_versions"]["triton"],
        cuda=spec["expected_versions"]["cuda"],
        gpu=spec["expected_versions"]["gpu"],
        gpu_snapshot_before=before,gpu_snapshot_after=sample_gpu(),
        cases_sha256=digest((root/"cases.jsonl").read_bytes()),
        benchmark_for_training_eligible=False,
        historical_candidate_executed=False)
    with (root/"receipt.json").open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate-sha256",required=True)
    p.add_argument("--case-index",type=int,default=None)
    args=p.parse_args()
    if args.candidate_sha256!=CANDIDATE_SHA:
        raise ValueError("Incorrect approved repair source SHA")
    if args.case_index is not None:
        row=run_case(args.case_index)
        print(json.dumps(dict(status=row["status"],case_id=row["case_id"],
            compiled=row["compiled_correctness"]),sort_keys=True))
    else:
        receipt=run_parent()
        print(json.dumps(dict(status=receipt["status"],case_count=18,
            compiled_inductor_proven_profiles=receipt["compiled_inductor_proven_profiles"],
            benchmark_for_training_eligible=False),sort_keys=True))


if __name__=="__main__":
    main()

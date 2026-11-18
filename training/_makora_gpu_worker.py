"""Container-only Makora Model/ModelNew reference and candidate verifier.

This file is never imported by the host controller. Both original reference
and candidate are untrusted Makora Python and execute ONLY in isolated GPU
containers after separate SHA-specific operator review and acknowledgement.
The source-provided get_inputs helpers are not independent trusted fixtures.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

PFX = "PYNOVA_MAKORA_WORKER_JSON="
BASE=Path("/work")
RESULTS=Path("/results")
CASE_COUNT=3
VERSION="pynova_makora_gpu_worker_v1"


class WorkerInfrastructureFailure(RuntimeError):
    """Failure in profiling, fixture transport or worker environment."""


class CandidateCompilationFailure(RuntimeError):
    """Candidate source import or generated Triton compile failed."""


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_source(path, name, expected_hash):
    if hash_file(path)!=expected_hash:
        raise ValueError("mounted_source_sha256_mismatch")
    spec=importlib.util.spec_from_file_location(name,str(path))
    if not spec or not spec.loader:
        raise RuntimeError("source_loader_unavailable")
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


def cpu_tree(torch, val):
    if isinstance(val,torch.Tensor):
        return val.detach().cpu().clone()
    if isinstance(val,tuple):
        return tuple(cpu_tree(torch,v) for v in val)
    if isinstance(val,list):
        return [cpu_tree(torch,v) for v in val]
    if isinstance(val,dict):
        if not all(isinstance(k,(str,int)) for k in val):
            raise ValueError("unsupported_dictionary_keys")
        return {k:cpu_tree(torch,v) for k,v in val.items()}
    if val is None or type(val) in (bool,int,float,str):
        return val
    raise ValueError("non_serializable_fixture:"+type(val).__name__)


def gpu_tree(torch, val):
    if isinstance(val,torch.Tensor):
        return val.to("cuda")
    if isinstance(val,tuple):
        return tuple(gpu_tree(torch,v) for v in val)
    if isinstance(val,list):
        return [gpu_tree(torch,v) for v in val]
    if isinstance(val,dict):
        return {k:gpu_tree(torch,v) for k,v in val.items()}
    return val


def tensors(torch,val):
    if isinstance(val,torch.Tensor):
        yield val
    elif isinstance(val,(list,tuple)):
        for v in val:
            yield from tensors(torch,v)
    elif isinstance(val,dict):
        for k in sorted(val,key=str):
            yield from tensors(torch,val[k])


def close_tree(torch,actual,expected,rtol,atol):
    if isinstance(expected,torch.Tensor):
        if not isinstance(actual,torch.Tensor):
            raise AssertionError("output_not_tensor")
        if actual.device.type!="cuda":
            raise AssertionError("output_not_cuda")
        if actual.shape!=expected.shape or actual.dtype!=expected.dtype:
            raise AssertionError("output_shape_or_dtype_mismatch")
        torch.testing.assert_close(actual.cpu(),expected,rtol=rtol,atol=atol,equal_nan=True)
    elif isinstance(expected,(list,tuple)):
        if not isinstance(actual,(list,tuple)) or len(actual)!=len(expected):
            raise AssertionError("output_container_mismatch")
        for a,b in zip(actual,expected):
            close_tree(torch,a,b,rtol,atol)
    elif isinstance(expected,dict):
        if not isinstance(actual,dict) or actual.keys()!=expected.keys():
            raise AssertionError("output_mapping_mismatch")
        for k in expected:
            close_tree(torch,actual[k],expected[k],rtol,atol)
    else:
        if actual!=expected:
            raise AssertionError("output_scalar_mismatch")


def trace_triton():
    """Count *returned* JITFunction.run calls, not unused @jit definitions."""
    from triton.runtime.jit import JITFunction
    if not callable(getattr(JITFunction,"run",None)):
        raise WorkerInfrastructureFailure("triton_JITFunction_run_unavailable")
    original=JITFunction.run
    stats={"calls":0,"names":[],"enabled":False}
    def traced(self,*args,**kwargs):
        ans=original(self,*args,**kwargs)
        if stats["enabled"]:
            stats["calls"]+=1
            stats["names"].append(str(getattr(self,"__name__","unknown"))[:120])
        return ans
    JITFunction.run=traced
    return stats,original,JITFunction


def profiler_cuda_events(torch, fn):
    # Profiling is diagnostic; actual observed CUDA activity is required
    # *as well as* a successful traced Triton JIT launch API return.
    if not hasattr(torch,"profiler"):
        raise WorkerInfrastructureFailure("cuda_profiler_unavailable")
    activities=[torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA]
    try:
        with torch.profiler.profile(activities=activities) as p:
            output=fn()
            torch.cuda.synchronize()
    except Exception as exc:
        # A profiler setup/teardown problem must never be counted as
        # evidence that otherwise-valid candidate output is incorrect.
        if "profiler" in str(exc).lower() or "kineto" in str(exc).lower():
            raise WorkerInfrastructureFailure("cuda_profiler_failed") from exc
        raise
    event_count=0
    for event in p.events():
        dtype=str(getattr(event,"device_type","")).upper()
        if "CUDA" in dtype or "PRIVATEUSE" in dtype:
            event_count+=1
    return output,event_count


def reference_run(torch,mod,meta):
    rows=[]
    for index in range(CASE_COUNT):
        torch.manual_seed(260110+index*173)
        init=getattr(mod,"get_init_inputs")()
        inputs=getattr(mod,"get_inputs")()
        if not isinstance(init,(list,tuple)) or not isinstance(inputs,(list,tuple)):
            raise ValueError("source_helpers_must_return_sequences")
        init=tuple(init);inputs=tuple(inputs)
        model=mod.Model(*init).to("cuda").eval()
        cuda_inputs=tuple(gpu_tree(torch,x) for x in inputs)
        original_inputs=cpu_tree(torch,cuda_inputs)
        original_state=cpu_tree(torch,model.state_dict())
        with torch.inference_mode():
            expected=model(*cuda_inputs)
            torch.cuda.synchronize()
        payload={
            "inputs":original_inputs,
            "reference_inputs_after":cpu_tree(torch,cuda_inputs),
            "init":cpu_tree(torch,init),
            "state":original_state,
            "reference_state_after":cpu_tree(torch,model.state_dict()),
            "expected":cpu_tree(torch,expected),
        }
        if not list(tensors(torch,payload["expected"])):
            raise ValueError("reference_output_without_tensor")
        path=RESULTS/f"case-{index:02d}.pt"
        if path.exists():
            raise ValueError("reference_output_exists")
        torch.save(payload,str(path))
        rows.append({"case_index":index,"fixture_sha256":hash_file(path),
                     "status":"reference_generated"})
    return {"status":"reference_generated","cases":rows,
            "fixture_origin":"untrusted_makora_reference_helpers"}


def candidate_run(torch,mod,meta):
    stats,old,jit_cls=trace_triton()
    rows=[]
    status="correctness_passed"
    try:
        for index in range(CASE_COUNT):
            path=RESULTS/f"case-{index:02d}.pt"
            fixture=torch.load(path,map_location="cpu",weights_only=True)
            args=fixture["init"]
            if not isinstance(args,(list,tuple)):
                raise ValueError("saved_init_not_sequence")
            torch.manual_seed(260110+index*173)
            candidate=mod.ModelNew(*gpu_tree(torch,args)).to("cuda").eval()
            state=fixture["state"]
            if state:
                # State alignment cannot be assumed if optimized ModelNew
                # has changed/renamed parameters. Keep such cases unknown.
                cand_keys=set(candidate.state_dict())
                if cand_keys!=set(state):
                    raise RuntimeError("state_alignment_unavailable")
                candidate.load_state_dict(state,strict=True)
            input_args=gpu_tree(torch,fixture["inputs"])
            if not isinstance(input_args,(list,tuple)):
                raise ValueError("saved_inputs_not_sequence")
            stats["enabled"]=True
            before=stats["calls"]
            try:
                with torch.inference_mode():
                    output,kernel_events=profiler_cuda_events(
                        torch,lambda:candidate(*input_args))
            finally:
                stats["enabled"]=False
            delta=stats["calls"]-before
            try:
                close_tree(torch,output,fixture["expected"],rtol=2e-3,atol=2e-3)
                # Match source reference mutation semantics, not a blanket
                # no-input-mutation assumption. Source helpers are untrusted.
                expected_inputs=fixture["reference_inputs_after"]
                if len(list(tensors(torch,input_args)))!=len(list(tensors(torch,expected_inputs))):
                    raise AssertionError("input_structure_mismatch")
                for actual,expected_input in zip(
                        tensors(torch,input_args),tensors(torch,expected_inputs)):
                    torch.testing.assert_close(
                        actual.cpu(),expected_input,rtol=0,atol=0,equal_nan=True)
                actual_state=candidate.state_dict()
                expected_state=fixture["reference_state_after"]
                if set(actual_state)!=set(expected_state):
                    raise WorkerInfrastructureFailure(
                        "state_comparison_not_applicable")
                for name in actual_state:
                    torch.testing.assert_close(
                        actual_state[name].cpu(),expected_state[name],
                        rtol=0,atol=0,equal_nan=True)
                if delta==0:
                    raise AssertionError("candidate_did_not_launch_triton")
                if kernel_events==0:
                    raise WorkerInfrastructureFailure(
                        "triton_launch_profiler_cuda_events_missing")
            except AssertionError as exc:
                status=("runtime_failure" if
                    "candidate_did_not_launch_triton" in str(exc)
                    else "numerical_mismatch")
                rows.append({"case_index":index,"status":status,"failure":str(exc)[:400],
                             "triton_jit_returns":delta,"cuda_profiler_events":kernel_events})
                break
            rows.append({"case_index":index,"status":"passed",
                         "triton_jit_returns":delta,
                         "cuda_profiler_events":kernel_events,
                         "jit_names":stats["names"][-12:]})
    finally:
        jit_cls.run=old
    return {"status":status,"cases":rows,
            "triton_jit_launch_api_trace":True,
            "all_passed":status=="correctness_passed" and len(rows)==CASE_COUNT,
            "actual_triton_execution_verified":(
                status=="correctness_passed" and len(rows)==CASE_COUNT and
                all(r.get("triton_jit_returns",0)>0
                    and r.get("cuda_profiler_events",0)>0 for r in rows)),
            "verification_scope":"upstream_reference_generated_inputs_only"}


def main():
    import torch
    mode=os.environ.get("PYNOVA_MODE")
    meta=json.loads((BASE/"case.json").read_text())
    record={"worker_version":VERSION,"mode":mode,
            "task_id":meta["task_id"],"target_sha256":meta["target_sha256"],
            "reference_sha256":meta["reference_sha256"],
            "status":"infrastructure_failure",
            "actual_triton_execution_verified":False,
            "cases":[]}
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA_unavailable")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        record["gpu"]=torch.cuda.get_device_name(0)
        record["torch"]=str(torch.__version__)
        record["cuda"]=str(torch.version.cuda)
        if mode=="reference":
            mod=load_source(BASE/"reference.py","pynova_makora_ref",
                            meta["reference_sha256"])
            if not callable(getattr(mod,"get_inputs",None)) or not callable(
                    getattr(mod,"get_init_inputs",None)):
                raise ValueError("reference_input_helpers_missing")
            record.update(reference_run(torch,mod,meta))
        elif mode=="candidate":
            # Reference code is deliberately NOT imported in candidate mode.
            try:
                mod=load_source(BASE/"candidate.py","pynova_makora_candidate",
                                meta["target_sha256"])
            except (SyntaxError,ImportError,NameError) as exc:
                raise CandidateCompilationFailure(
                    type(exc).__name__+":"+str(exc)[:250]) from exc
            record.update(candidate_run(torch,mod,meta))
        else:
            raise ValueError("invalid_worker_mode")
    except Exception as exc:
        # Do not label missing/untrusted reference-contract inputs as
        # candidate correctness failures.
        txt=f"{type(exc).__name__}: {str(exc)[:300]}"
        record["error"]=txt
        if mode=="reference":
            record["status"]="reference_failure"
        elif isinstance(exc,WorkerInfrastructureFailure) or (
                mode=="candidate" and "state_alignment_unavailable" in txt):
            record["status"]="infrastructure_failure"
        elif mode=="candidate" and (
                isinstance(exc,CandidateCompilationFailure) or
                "CompilationError" in type(exc).__name__ or
                "compile" in str(exc).lower()):
            record["status"]="compile_failure"
        elif mode=="candidate" and isinstance(exc,AssertionError):
            record["status"]="numerical_mismatch"
        elif mode=="candidate":
            record["status"]="runtime_failure"
        else:
            record["status"]="infrastructure_failure"
        record["traceback_tail"]=traceback.format_exc(limit=2)[-750:]
    print(PFX+json.dumps(record,sort_keys=True,allow_nan=False),flush=True)
    return 0 if record["status"] in (
        "reference_generated","correctness_passed","numerical_mismatch",
        "runtime_failure","reference_failure") else 2


if __name__=="__main__":
    raise SystemExit(main())

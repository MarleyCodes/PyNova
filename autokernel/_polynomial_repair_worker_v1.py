"""Trusted, bounded 87-case GPU container worker for PyNova polynomial repair v1.

Reference mode never mounts/loads a candidate. Candidate mode executes one
manually approved, exact-SHA file. No benchmark, no training labels.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path

VERSION = "pynova_polynomial_repair_gpu_worker_v1"
CROSSED_SPEC_SHA = "dcdfeee45427032f0b12955d2868f605c56ada7b7009bfb3229aedb2f65b786a"
HISTORICAL_SELECTION_SHA = "669a3fe379db31e0171ecc483442ecd342ee45578b1d03ff38d43b1f65e90223"
HISTORICAL_IDS = (9, 24, 32, 2465, 5927, 6739)
BOUNDARY = (-258.0, -256.5, -256.25, -256.0, -255.75, -255.5,
            -254.5, -1.0, 0.0, 1.0, 254.5, 255.5, 255.75, 256.0,
            256.25, 256.5, 258.0)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def load_cases():
    spec_raw=Path("/work/crossed-spec.json").read_bytes()
    history_raw=Path("/work/historical-selection.jsonl").read_bytes()
    contract=json.loads(Path("/work/repair-contract.json").read_bytes())
    if sha(spec_raw)!=CROSSED_SPEC_SHA or sha(history_raw)!=HISTORICAL_SELECTION_SHA:
        raise ValueError("Frozen crossed or historical records differ")
    spec=json.loads(spec_raw)
    if (spec["dtypes"]!=["float32","float16","bfloat16"]
            or spec["strides"]!=[1,2,3]
            or spec["patterns"]!=["random","large50","overflow_boundary"]
            or spec["sizes"]!=[257,1023,4097]
            or spec["expected_case_count"]!=81
            or spec["benchmark_enabled"] is not False):
        raise ValueError("Crossed coverage changed")
    if (contract["version"]!="pynova_poly_staged_rounding_repair_contract_v1"
            or contract["total_cases"]!=87
            or contract["benchmark_enabled"] is not False
            or contract["training_eligible"] is not False
            or contract["crossed_spec_sha256"]!=CROSSED_SPEC_SHA
            or contract["historical_selected_raw_sha256"]!=HISTORICAL_SELECTION_SHA):
        raise ValueError("New repair contract is not approved coverage")
    cases=[]
    for di,dtype in enumerate(spec["dtypes"]):
        for si,stride in enumerate(spec["strides"]):
            for pi,pattern in enumerate(spec["patterns"]):
                for ni,n in enumerate(spec["sizes"]):
                    cases.append(dict(id=f"cross-{di}-{si}-{pi}-{ni}",dtype=dtype,
                        stride=stride,n=n,pattern=pattern,
                        seed=spec["seed_base"]+10000*di+1000*si+100*pi+ni,
                        origin="crossed_81",historical_line=None))
    records=[json.loads(s) for s in history_raw.splitlines()]
    if len(records)!=6:
        raise ValueError("Historical source selection has changed size")
    for i,(line,row,expected_hash) in enumerate(zip(
            HISTORICAL_IDS,records,contract["historical_replay_input_sha256"])):
        if (row["status"]!="failed" or row["pattern"]!="large"
                or row["dtype"] not in ("float16","bfloat16")
                or row["n"]<=0 or len(expected_hash)!=64):
            raise ValueError("Unexpected historical selected case")
        cases.append(dict(id=f"historical-{line}",dtype=row["dtype"],
            stride=row["stride"],n=row["n"],pattern="historical_large",
            seed=row["seed"],origin="historical_6",historical_line=line,
            expected_input_sha256=expected_hash))
    if len(cases)!=87 or len({x["id"] for x in cases})!=87:
        raise ValueError("Not exactly 87 unique cases")
    return cases,contract


def make_input(torch,c):
    n,stride=c["n"],c["stride"]
    generator=torch.Generator(device="cpu").manual_seed(c["seed"])
    base=torch.randn(n*stride,generator=generator,dtype=torch.float32)
    x=base.to(device="cuda",dtype=getattr(torch,c["dtype"]))[::stride]
    if c["pattern"] in ("large50","historical_large"):
        x.mul_(50)
    elif c["pattern"]=="overflow_boundary":
        repeated=(list(BOUNDARY)*((n+len(BOUNDARY)-1)//len(BOUNDARY)))[:n]
        x.copy_(torch.tensor(repeated,device="cuda",dtype=torch.float32).to(x.dtype))
    elif c["pattern"]!="random":
        raise ValueError("Unknown input pattern")
    if (x.ndim!=1 or x.numel()!=n or x.stride()!=(stride,)
            or x.dtype!=getattr(torch,c["dtype"])):
        raise ValueError("Incorrect input layout")
    return x


def raw_tensor(torch,tensor):
    t=tensor.detach().contiguous().cpu()
    return t.view(torch.uint8).numpy().tobytes()


@contextmanager
def candidate_trace():
    from triton.runtime.jit import JITFunction
    original=getattr(JITFunction,"run",None)
    if not callable(original):
        raise ValueError("Missing Triton JITFunction.run")
    launched=[]
    def monitored(self,*args,**kwargs):
        result=original(self,*args,**kwargs)
        fn=getattr(self,"fn",None)
        if (getattr(fn,"__module__",None)=="approved_native"
                and kwargs.get("warmup") is False):
            launched.append(getattr(fn,"__name__","unknown"))
        return result
    JITFunction.run=monitored
    try:
        yield launched
    finally:
        JITFunction.run=original


def load_candidate(sha256):
    source=Path("/work/candidate.py")
    raw=source.read_bytes()
    if sha(raw)!=sha256:
        raise ValueError("Approved candidate source changed")
    spec=importlib.util.spec_from_file_location("approved_native",str(source))
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load approved repair")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ModelNew().cuda().eval()


def execute(mode,source_sha256):
    if mode not in ("reference","candidate") or len(source_sha256)!=64:
        raise ValueError("Invalid mode or candidate source hash")
    import torch
    import triton
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable in pinned Docker")
    cases,contract=load_cases()
    model=load_candidate(source_sha256) if mode=="candidate" else None
    output=Path("/results")
    if not output.is_dir():
        raise ValueError("Results directory missing")
    results=[]
    input_offset=0
    output_offset=0
    with (output/"inputs.bin").open("xb") as input_file, (
        output/"outputs.bin").open("xb") as output_file:
        for c in cases:
            x=make_input(torch,c)
            before=raw_tensor(torch,x)
            if c["origin"]=="historical_6" and sha(before)!=c["expected_input_sha256"]:
                raise ValueError("Historical input differs from original pinned replay: "+c["id"])
            with torch.inference_mode():
                if mode=="reference":
                    y=x*x+2*x+1
                    launches=None
                else:
                    with candidate_trace() as observed:
                        y=model(x)
                    launches=len(observed)
            torch.cuda.synchronize()
            after=raw_tensor(torch,x)
            if before!=after:
                raise ValueError("Candidate mutated input: "+c["id"])
            if (not isinstance(y,torch.Tensor) or y.shape!=x.shape
                    or y.dtype!=x.dtype or y.device!=x.device):
                raise ValueError("Output shape/dtype/device mismatch: "+c["id"])
            if mode=="candidate" and launches<1:
                raise ValueError("No observed candidate-defined Triton JIT launch: "+c["id"])
            raw=raw_tensor(torch,y)
            if len(raw)!=len(before):
                raise ValueError("Output binary width mismatch: "+c["id"])
            input_file.write(before)
            output_file.write(raw)
            results.append(dict(**c,input_offset=input_offset,output_offset=output_offset,
                input_nbytes=len(before),output_nbytes=len(raw),
                input_sha256=sha(before),output_sha256=sha(raw),
                jit_launches=launches))
            input_offset+=len(before)
            output_offset+=len(raw)
            input_file.flush()
            output_file.flush()
    receipt=dict(version=VERSION,mode=mode,candidate_sha256=source_sha256
        if mode=="candidate" else None,cases=results,case_count=len(results),
        torch_version=str(torch.__version__),triton_version=str(triton.__version__),
        cuda_version=str(torch.version.cuda),
        gpu_name=str(torch.cuda.get_device_name(0)),
        crossed_spec_sha256=CROSSED_SPEC_SHA,
        selection_sha256=HISTORICAL_SELECTION_SHA,
        entire_inputs_sha256=sha((output/"inputs.bin").read_bytes()),
        entire_outputs_sha256=sha((output/"outputs.bin").read_bytes()),
        benchmark_executed=False,training_eligible=False)
    with (output/"receipt.json").open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
        f.write("\n")
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("reference","candidate"),required=True)
    p.add_argument("--candidate-sha256",required=True)
    a=p.parse_args()
    r=execute(a.mode,a.candidate_sha256)
    print(json.dumps(dict(status="completed",mode=a.mode,cases=r["case_count"],
        benchmark=False,training_eligible=False),sort_keys=True))


if __name__=="__main__":
    main()

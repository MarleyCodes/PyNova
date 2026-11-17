"""Approval-gated 87-case semantics-preserving polynomial Triton repair study.

Preparation is entirely inert. Only an explicit, fresh approved run launches
the fixed candidate in the old pinned, network-disabled GPU Docker image.
The experiment never benchmarks or exports positive training data.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import struct
import subprocess

from .container_runner import _run_bounded
from .historical_poly_candidate_replay import PINNED_IMAGE, raw_values, matches
from .historical_poly_inputs import CANDIDATE_SHA as HISTORICAL_CANDIDATE_SHA

VERSION = "pynova_poly_staged_rounding_repair_validation_v1"
CONTRACT_VERSION = "pynova_poly_staged_rounding_repair_contract_v1"
CROSSED_SHA = "dcdfeee45427032f0b12955d2868f605c56ada7b7009bfb3229aedb2f65b786a"
HISTORY_SHA = "669a3fe379db31e0171ecc483442ecd342ee45578b1d03ff38d43b1f65e90223"
PRIOR_COMMIT = "3a79645cc8de74ca16254503f697fce74e275953"
WORKER = Path(__file__).with_name("_polynomial_repair_worker_v1.py")
CONTROLLER = Path(__file__)
REPO = Path(__file__).resolve().parents[1]
CANDIDATE = REPO/"training/polynomial_repair_v1/candidate.py"
CONTRACT = REPO/"docs/research/polynomial-repair-v1/contract.json"
CROSSED = REPO/"docs/research/polynomial-crossed-v1/spec.json"
SELECTION = REPO/"docs/research/polynomial-crossed-v1/historical-fuzz-selection-v1/selected-raw.jsonl"
PREVIOUS_SUMMARY = REPO/"docs/research/polynomial-crossed-v1/historical-candidate-replay-rtx5080-v1/execution/summary.json"
MAX_RAW = 32 * 1024 * 1024


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def regular(path, limit=MAX_RAW):
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size > limit:
        raise ValueError("Missing, symlinked or oversized evidence/source: " + str(p))
    return p.read_bytes()


def read_json(path):
    return json.loads(regular(path,250000),
        parse_constant=lambda s: (_ for _ in ()).throw(ValueError("Nonfinite JSON: "+s)))


def contract_check(contract):
    if (contract.get("version")!=CONTRACT_VERSION
            or contract.get("historical_candidate_sha256")!=HISTORICAL_CANDIDATE_SHA
            or contract.get("historical_replay_commit")!=PRIOR_COMMIT
            or contract.get("crossed_spec_sha256")!=CROSSED_SHA
            or contract.get("historical_selected_raw_sha256")!=HISTORY_SHA
            or contract.get("crossed_cases")!=81
            or contract.get("historical_cases")!=6
            or contract.get("total_cases")!=87
            or contract.get("dtypes")!=["float32","float16","bfloat16"]
            or contract.get("strides")!=[1,2,3]
            or contract.get("patterns")!=[
                "random","large50","overflow_boundary","historical_large"]
            or contract.get("crossed_sizes")!=[257,1023,4097]
            or contract.get("benchmark_enabled") is not False
            or contract.get("training_eligible") is not False
            or len(contract.get("historical_replay_input_sha256",[]))!=6
            or contract.get("historical_replay_failures")!=[3,5240,2,1,1,1]):
        raise ValueError("Frozen 87-case correctness contract changed")
    return contract


def preflight():
    contract=contract_check(read_json(CONTRACT))
    candidate=regular(CANDIDATE,100000)
    ast.parse(candidate.decode("utf-8"))  # parsing, not importing/executing
    crossed=regular(CROSSED,200000)
    history=regular(SELECTION,200000)
    if sha(crossed)!=CROSSED_SHA or sha(history)!=HISTORY_SHA:
        raise ValueError("Pre-existing crossed/historical evidence changed")
    previous=read_json(PREVIOUS_SUMMARY)
    if (previous.get("status")!="candidate_replay_evaluated"
            or previous.get("total_cases")!=6
            or previous.get("current_replay_failed_cases")!=6
            or previous.get("current_replay_failed_elements")!=5248
            or previous.get("original_failure_counts")!=[3,5240,2,1,1,1]):
        raise ValueError("Historical negative controls unavailable")
    return dict(contract=regular(CONTRACT,200000),candidate=candidate,
        crossed=crossed,history=history,worker=regular(WORKER,200000),
        controller=regular(CONTROLLER,200000),
        previous_summary_sha256=sha(regular(PREVIOUS_SUMMARY,200000)))


def prepare(out):
    out=Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError("Refusing to overwrite any existing repair evidence")
    sources=preflight()
    stage_content={
        "candidate.py":sources["candidate"],
        "repair-worker.py":sources["worker"],
        "repair-contract.json":sources["contract"],
        "crossed-spec.json":sources["crossed"],
        "historical-selection.jsonl":sources["history"],
    }
    plan=dict(version=VERSION,status="prepared_not_approved",
        pinned_image_id=PINNED_IMAGE,
        previous_historical_candidate_sha256=HISTORICAL_CANDIDATE_SHA,
        previous_historical_replay_commit=PRIOR_COMMIT,
        previous_historical_replay_summary_sha256=sources["previous_summary_sha256"],
        frozen_case_count=87,
        staged_sha256={name:sha(value) for name,value in stage_content.items()},
        controller_sha256=sha(sources["controller"]),
        manual_source_review_required=True,
        manual_worker_controller_review_required=True,
        candidate_executed=False,benchmark_executed=False,
        training_eligible=False,
        warning="GPU Docker isolation is NOT a VM; no previous approval carries over")
    out.mkdir(parents=True,exist_ok=False)
    stage=out/"staged"
    stage.mkdir()
    for name,raw in stage_content.items():
        with (stage/name).open("xb") as f:
            f.write(raw)
        (stage/name).chmod(0o444)
    with (out/"plan.json").open("x") as f:
        json.dump(plan,f,indent=2,allow_nan=False)
        f.write("\n")
    return plan


def verify_plan(out):
    out=Path(out)
    stage=out/"staged"
    if out.is_symlink() or stage.is_symlink() or not stage.is_dir():
        raise ValueError("Missing/symlinked staged evidence")
    plan=read_json(out/"plan.json")
    if (plan.get("version")!=VERSION or plan.get("status")!="prepared_not_approved"
            or plan.get("pinned_image_id")!=PINNED_IMAGE
            or plan.get("frozen_case_count")!=87
            or plan.get("manual_source_review_required") is not True
            or plan.get("manual_worker_controller_review_required") is not True
            or plan.get("candidate_executed") is not False
            or plan.get("benchmark_executed") is not False
            or plan.get("training_eligible") is not False
            or plan.get("previous_historical_candidate_sha256")!=HISTORICAL_CANDIDATE_SHA
            or plan.get("previous_historical_replay_commit")!=PRIOR_COMMIT
            or plan.get("controller_sha256")!=sha(regular(CONTROLLER,200000))):
        raise ValueError("Unexpected prepared repair protocol identity")
    expected={
        "candidate.py":None,
        "repair-worker.py":sha(regular(WORKER,200000)),
        "repair-contract.json":sha(regular(CONTRACT,200000)),
        "crossed-spec.json":CROSSED_SHA,
        "historical-selection.jsonl":HISTORY_SHA,
    }
    if set(plan.get("staged_sha256",{}))!=set(expected):
        raise ValueError("Changed staged file list")
    for name,digest in expected.items():
        data=regular(stage/name,200000)
        if sha(data)!=plan["staged_sha256"][name] or (digest and sha(data)!=digest):
            raise ValueError("Staged source/contract changed: "+name)
    candidate=regular(stage/"candidate.py",100000)
    ast.parse(candidate.decode("utf-8"))  # never import here
    contract_check(read_json(stage/"repair-contract.json"))
    return plan,sha(regular(out/"plan.json",200000))


def approve(out,approved_source_sha,source_reviewed,harness_reviewed):
    if source_reviewed is not True or harness_reviewed is not True:
        raise ValueError("Explicit personal candidate AND worker/controller review required")
    plan,plan_sha=verify_plan(out)
    digest=plan["staged_sha256"]["candidate.py"]
    if approved_source_sha!=digest:
        raise ValueError("Operator SHA does not match staged repair source")
    p=Path(out)/"approval.json"
    record=dict(version=VERSION,plan_sha256=plan_sha,
        candidate_sha256=digest,
        worker_sha256=plan["staged_sha256"]["repair-worker.py"],
        controller_sha256=plan["controller_sha256"],
        image_id=PINNED_IMAGE,
        approved_exact_source=True,approved_worker_and_controller=True,
        scope="87 frozen correctness-only cases, no benchmark",
        training_eligible=False)
    with p.open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write("\n")
    return dict(status="approved_not_executed",source_sha256=digest,
        approval_sha256=sha(regular(p,200000)))


def verify_approval(out):
    plan,plan_sha=verify_plan(out)
    actual=read_json(Path(out)/"approval.json")
    expected=dict(version=VERSION,plan_sha256=plan_sha,
        candidate_sha256=plan["staged_sha256"]["candidate.py"],
        worker_sha256=plan["staged_sha256"]["repair-worker.py"],
        controller_sha256=plan["controller_sha256"],
        image_id=PINNED_IMAGE,
        approved_exact_source=True,approved_worker_and_controller=True,
        scope="87 frozen correctness-only cases, no benchmark",
        training_eligible=False)
    if actual!=expected:
        raise ValueError("No valid fresh repair experiment approval")
    return plan


def docker_command(stage,folder,mode,source_sha256,name):
    if mode not in ("reference","candidate"):
        raise ValueError("Unknown validation worker mode")
    if not name.startswith("pynova-poly-repair-"):
        raise ValueError("Unexpected Docker container name")
    stage=Path(stage).resolve(strict=True)
    folder=Path(folder).resolve(strict=True)
    mounts=[
        "--mount",f"type=bind,src={stage/'repair-worker.py'},dst=/work/worker.py,readonly",
        "--mount",f"type=bind,src={stage/'repair-contract.json'},dst=/work/repair-contract.json,readonly",
        "--mount",f"type=bind,src={stage/'crossed-spec.json'},dst=/work/crossed-spec.json,readonly",
        "--mount",f"type=bind,src={stage/'historical-selection.jsonl'},dst=/work/historical-selection.jsonl,readonly",
        "--mount",f"type=bind,src={folder},dst=/results",
    ]
    if mode=="candidate":
        mounts.extend(["--mount",
            f"type=bind,src={stage/'candidate.py'},dst=/work/candidate.py,readonly"])
    return [
        "docker","run","--rm","--pull=never","--name",name,
        "--gpus","all","--network","none","--read-only",
        "--cap-drop","ALL","--security-opt","no-new-privileges:true",
        "--pids-limit","256","--memory","10g","--cpus","4",
        "--shm-size","512m","--init",
        "--user",f"{os.getuid()}:{os.getgid()}",
        "--tmpfs","/tmp:rw,exec,nosuid,nodev,size=2g,mode=1777",
        "-e","HOME=/tmp","-e","TRITON_CACHE_DIR=/tmp/triton",
        "-e","TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
        *mounts,"--workdir","/tmp","--entrypoint","python",
        PINNED_IMAGE,"-I","-B","/work/worker.py","--mode",mode,
        "--candidate-sha256",source_sha256,
    ]


def bytes_per_element(dtype):
    if dtype=="float32":return 4
    if dtype in ("float16","bfloat16"):return 2
    raise ValueError("Unknown case dtype")


def decode_values(data,dtype):
    if len(data)%bytes_per_element(dtype):
        raise ValueError("Raw tensor byte length not aligned")
    if dtype=="float32":
        return [v[0] for v in struct.iter_unpack("<f",data)]
    return raw_values(data,dtype)


def values_match(actual,reference,atol,rtol):
    return matches(actual,reference,atol,rtol)


def receipt(directory,mode,plan):
    directory=Path(directory)
    doc=read_json(directory/"receipt.json")
    if (doc.get("version")!="pynova_polynomial_repair_gpu_worker_v1"
            or doc.get("mode")!=mode
            or doc.get("case_count")!=87
            or len(doc.get("cases",[]))!=87
            or doc.get("candidate_sha256")!=(
                plan["staged_sha256"]["candidate.py"] if mode=="candidate" else None)
            or doc.get("crossed_spec_sha256")!=CROSSED_SHA
            or doc.get("selection_sha256")!=HISTORY_SHA
            or doc.get("torch_version")!="2.15.0+cu132"
            or doc.get("triton_version")!="3.9.0"
            or doc.get("cuda_version")!="13.2"
            or doc.get("gpu_name")!="NVIDIA GeForce RTX 5080"
            or doc.get("benchmark_executed") is not False
            or doc.get("training_eligible") is not False):
        raise ValueError("Wrong pinned worker or device receipt")
    ins=regular(directory/"inputs.bin",MAX_RAW)
    outs=regular(directory/"outputs.bin",MAX_RAW)
    if sha(ins)!=doc.get("entire_inputs_sha256") or sha(outs)!=doc.get("entire_outputs_sha256"):
        raise ValueError("Worker binary evidence SHA mismatch")
    ioff=ooff=0
    for c in doc["cases"]:
        n=c.get("n")
        dtype=c.get("dtype")
        if (type(n) is not int or n<0 or n>1_000_000
                or type(c.get("seed")) is not int
                or type(c.get("stride")) is not int
                or c.get("input_offset")!=ioff or c.get("output_offset")!=ooff
                or c.get("input_nbytes")!=n*bytes_per_element(dtype)
                or c.get("output_nbytes")!=n*bytes_per_element(dtype)):
            raise ValueError("Bad offsets or unexpected tensor width")
        if mode=="candidate" and (type(c.get("jit_launches")) is not int
                                  or c.get("jit_launches")<1):
            raise ValueError("Missing actual Triton launches")
        if mode=="reference" and c.get("jit_launches") is not None:
            raise ValueError("Reference worker launched candidate kernel")
        ib=ins[ioff:ioff+c["input_nbytes"]]
        ob=outs[ooff:ooff+c["output_nbytes"]]
        if sha(ib)!=c.get("input_sha256") or sha(ob)!=c.get("output_sha256"):
            raise ValueError("Case input/output raw bytes failed hash")
        ioff+=len(ib);ooff+=len(ob)
    if ioff!=len(ins) or ooff!=len(outs):
        raise ValueError("Trailing or missing tensor data")
    return doc,ins,outs


def compare_evidence(folder,plan):
    folder=Path(folder)
    reference,rx,ry=receipt(folder/"reference","reference",plan)
    candidate,cx,cy=receipt(folder/"candidate","candidate",plan)
    if rx!=cx:
        raise ValueError("Reference and candidate were tested on different raw input bytes")
    events=[]
    mismatches=[]
    bitwise_total=0
    for rc,cc in zip(reference["cases"],candidate["cases"]):
        identifying=("id","dtype","stride","n","seed","pattern","origin",
                     "historical_line","input_offset","output_offset","input_nbytes",
                     "output_nbytes","input_sha256")
        if any(rc.get(k)!=cc.get(k) for k in identifying):
            raise ValueError("Candidate/reference record identities diverged")
        s=rc["output_offset"]
        e=s+rc["output_nbytes"]
        xs=rc["input_offset"]
        xe=xs+rc["input_nbytes"]
        x=decode_values(rx[xs:xe],rc["dtype"])
        ref=decode_values(ry[s:e],rc["dtype"])
        got=decode_values(cy[s:e],rc["dtype"])
        if len(x)!=rc["n"] or len(ref)!=rc["n"] or len(got)!=rc["n"]:
            raise ValueError("Incomplete decoded tensor")
        atol,rtol=((1e-5,1e-5) if rc["dtype"]=="float32"
                   else ((0.02,0.002) if rc["dtype"]=="float16"
                         else (0.05,0.01)))
        bad=0
        bits_changed=0
        width=bytes_per_element(rc["dtype"])
        for i,(input_val,reference_val,actual_val) in enumerate(zip(x,ref,got)):
            s0=s+i*width
            if ry[s0:s0+width]!=cy[s0:s0+width]:
                bits_changed+=1
            if not values_match(actual_val,reference_val,atol,rtol):
                bad+=1
                mismatches.append(dict(case_id=rc["id"],source=rc["origin"],
                    historical_line=rc.get("historical_line"),index=i,
                    dtype=rc["dtype"],input_value=represent(input_val),
                    reference_value=represent(reference_val),
                    candidate_value=represent(actual_val),
                    candidate_bits=cy[s0:s0+width].hex(),
                    reference_bits=ry[s0:s0+width].hex(),
                    input_bits=rx[xs+i*width:xs+(i+1)*width].hex(),
                    atol=atol,rtol=rtol,training_eligible=False))
        bitwise_total+=bits_changed
        events.append(dict(case_id=rc["id"],dtype=rc["dtype"],
            stride=rc["stride"],seed=rc["seed"],pattern=rc["pattern"],
            origin=rc["origin"],historical_line=rc.get("historical_line"),
            size=rc["n"],input_sha256=rc["input_sha256"],
            reference_sha256=rc["output_sha256"],
            candidate_sha256=cc["output_sha256"],
            jit_launches=cc["jit_launches"],
            bitwise_different_elements=bits_changed,
            above_tolerance_elements=bad,
            status="passed" if bad==0 else "failed",
            benchmark_executed=False,training_eligible=False))
    return events,mismatches,bitwise_total


def represent(value):
    if math.isnan(value): return "NaN"
    if math.isinf(value): return "+Inf" if value>0 else "-Inf"
    return repr(value)


def confirm_image():
    proc=subprocess.run(["docker","image","inspect","--format","{{.Id}}",PINNED_IMAGE],
        capture_output=True,text=True,timeout=30)
    if proc.returncode!=0 or proc.stdout.strip()!=PINNED_IMAGE:
        raise ValueError("Pinned historical Docker image unavailable")


def execute(out,acknowledge=False,timeout=300):
    if acknowledge is not True:
        raise ValueError("Explicit GPU container risk acknowledgement required")
    if not 30<=timeout<=600:
        raise ValueError("Per-container timeout outside bounded range")
    out=Path(out)
    plan=verify_approval(out)
    confirm_image()
    if (out/"execution").exists() or (out/"execution").is_symlink():
        raise ValueError("Already attempted; preserve existing evidence")
    root=out/"execution"
    root.mkdir()
    manifest=dict(version=VERSION,status="attempted",
        candidate_sha256=plan["staged_sha256"]["candidate.py"],
        worker_sha256=plan["staged_sha256"]["repair-worker.py"],
        controller_sha256=plan["controller_sha256"],
        contract_sha256=plan["staged_sha256"]["repair-contract.json"],
        plan_sha256=sha(regular(out/"plan.json",200000)),
        approval_sha256=sha(regular(out/"approval.json",200000)),
        pinned_image_id=PINNED_IMAGE,
        total_cases=87,benchmark_executed=False,training_eligible=False)
    with (root/"manifest.json").open("x") as f:
        json.dump(manifest,f,indent=2)
        f.write("\n")
    try:
        for mode in ("reference","candidate"):
            directory=root/mode
            directory.mkdir()
            name="pynova-poly-repair-"+secrets.token_hex(8)
            cmd=docker_command(out/"staged",directory,mode,
                plan["staged_sha256"]["candidate.py"],name)
            rc,logs,timed_out,oversized=_run_bounded(cmd,name,timeout)
            with (root/f"{mode}.log").open("x") as f:f.write(logs)
            if rc!=0 or timed_out or oversized:
                raise RuntimeError(f"{mode} container failed: rc={rc}, timeout={timed_out}, log_limit={oversized}")
        events,mismatches,bits=compare_evidence(root,plan)
        with (root/"events.jsonl").open("x") as f:
            for item in events:
                f.write(json.dumps(item,sort_keys=True,allow_nan=False)+"\n")
        with (root/"mismatches.jsonl").open("x") as f:
            for item in mismatches:
                f.write(json.dumps(item,sort_keys=True,allow_nan=False)+"\n")
        failed=sum(x["status"]=="failed" for x in events)
        summary=dict(version=VERSION,scope="87 prespecified diagnostic cases",
            cases_completed=87,failed_cases=failed,
            above_tolerance_elements=len(mismatches),
            bitwise_different_elements=bits,
            status="correctness_passed" if failed==0 else "repair_failed_correctness",
            candidate_executed_in_pinned_image=True,
            historical_replay_first_six_count=6,
            contract_sha256=plan["staged_sha256"]["repair-contract.json"],
            events_sha256=sha(regular(root/"events.jsonl",MAX_RAW)),
            mismatches_sha256=sha(regular(root/"mismatches.jsonl",MAX_RAW)),
            manifest_sha256=sha(regular(root/"manifest.json",MAX_RAW)),
            benchmark_executed=False,training_eligible=False)
        with (root/"summary.json").open("x") as f:
            json.dump(summary,f,indent=2,allow_nan=False)
            f.write("\n")
        return summary
    except Exception as e:
        with (root/"failure.json").open("x") as f:
            json.dump(dict(version=VERSION,status="infrastructure_or_validation_failure",
                error_type=type(e).__name__,error_message=str(e)[:1600],
                benchmark_executed=False,training_eligible=False),f,indent=2)
            f.write("\n")
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    p=sub.add_parser("prepare")
    p.add_argument("--output",type=Path,required=True)
    a=sub.add_parser("approve")
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--source-sha256",required=True)
    a.add_argument("--reviewed-exact-source",action="store_true")
    a.add_argument("--reviewed-trusted-harness",action="store_true")
    e=sub.add_parser("execute")
    e.add_argument("--output",type=Path,required=True)
    e.add_argument("--acknowledge-gpu-container-risk",action="store_true")
    e.add_argument("--timeout",type=int,default=300)
    args=parser.parse_args(argv)
    if args.action=="prepare": result=prepare(args.output)
    elif args.action=="approve":
        result=approve(args.output,args.source_sha256,
            args.reviewed_exact_source,args.reviewed_trusted_harness)
    else:
        result=execute(args.output,args.acknowledge_gpu_container_risk,args.timeout)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()

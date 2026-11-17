"""Approval-gated benchmark of previously validated PY//NOVA polynomial repair.

Three deliberate phases: prepare (inert), approve (human review only), execute
(approved bounded GPU Docker). Never runs original incorrect generated source.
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
import statistics
import subprocess

from .container_runner import _run_bounded
from .historical_poly_candidate_replay import PINNED_IMAGE

VERSION="pynova_polynomial_repair_benchmark_v2_isolated"
SPEC_VERSION="pynova_polynomial_repair_benchmark_contract_v2_isolated"
CANDIDATE_SHA="d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484"
PRIOR_COMMIT="f992085ac22d0b9300a9a4acd4c8ee19a010cba8"
ROOT=Path(__file__).resolve().parents[1]
WORKER=ROOT/"autokernel/_polynomial_repair_benchmark_worker_v2.py"
CONTROLLER=Path(__file__).resolve()
CONTRACT=ROOT/"docs/research/polynomial-benchmark-v2/contract.json"
CANDIDATE=ROOT/"training/polynomial_repair_v1/candidate.py"
VALIDATION=ROOT/"docs/research/polynomial-repair-v1/rtx5080-validation-v1/execution/summary.json"
MAX_BYTES=4*1024*1024


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def regular(path,limit=MAX_BYTES):
    p=Path(path)
    if p.is_symlink() or not p.is_file() or p.stat().st_size>limit:
        raise ValueError("Missing/symlinked/oversize file: "+str(p))
    return p.read_bytes()


def strict_json(raw):
    return json.loads(raw,parse_constant=lambda s: (_ for _ in ()).throw(
        ValueError("Nonfinite JSON literal: "+s)))


def json_file(path,limit=MAX_BYTES):
    return strict_json(regular(path,limit))


def verify_contract(contract):
    if (contract.get("version")!=SPEC_VERSION or
            contract.get("candidate_source_sha256")!=CANDIDATE_SHA or
            contract.get("prior_success_commit")!=PRIOR_COMMIT or
            contract.get("pinned_image_id")!=PINNED_IMAGE or
            contract.get("prior_passed_cases")!=87 or
            contract.get("prior_bitwise_different_elements")!=0 or
            contract.get("dtypes")!=["float32","float16","bfloat16"] or
            contract.get("implementations")!=["eager","compiled","repair"] or
            contract.get("test_count")!=18 or
            contract.get("seed_base")!=2026111707 or
            contract.get("graph_calls")!=16 or
            contract.get("blocks")!=3 or
            contract.get("samples_per_block")!=5 or
            contract.get("warmup_graph_replays")!=3 or
            contract.get("historical_candidate_executed") is not False or
            contract.get("historical_candidate_eligible") is not False or
            contract.get("training_eligible") is not False or
            contract.get("benchmark_for_training_eligible") is not False
            or contract.get("per_profile_timeout_seconds")!=180
            or not contract.get("compile_isolation","").startswith("Exactly one distinct Python process")):
        raise ValueError("Unexpected frozen benchmark policy")
    expected=[
        ("small-contiguous",257,1,"random"),
        ("100k-contiguous",100000,1,"random"),
        ("1m-contiguous",1000000,1,"random"),
        ("4m-contiguous",4194304,1,"random"),
        ("1m-stride3-large",1000000,3,"large50"),
        ("4m-stride3-large",4194304,3,"large50"),
    ]
    rows=contract.get("workloads")
    if not isinstance(rows,list) or len(rows)!=6 or [
        (row.get("id"),row.get("n"),row.get("stride"),row.get("pattern"))
        for row in rows]!=expected:
        raise ValueError("Unreviewed benchmark shape or input pattern")
    tolerances={"float32":(1e-5,1e-5),"float16":(0.02,0.002),
                "bfloat16":(0.05,0.01)}
    if (not isinstance(contract.get("tolerances"),dict) or any(
        tuple(contract["tolerances"].get(t,{}).get(k) for k in ("atol","rtol"))!=v
        for t,v in tolerances.items())):
        raise ValueError("Unexpected benchmark correctness tolerances")
    return contract


def preflight():
    spec_raw=regular(CONTRACT,200000)
    spec=verify_contract(strict_json(spec_raw))
    candidate=regular(CANDIDATE,100000)
    if sha(candidate)!=CANDIDATE_SHA:
        raise ValueError("Repaired candidate differs from the 87-case validated SHA")
    ast.parse(candidate.decode("utf-8"))  # inert source syntax only
    previous=json_file(VALIDATION,200000)
    if (previous.get("status")!="correctness_passed"
            or previous.get("cases_completed")!=87
            or previous.get("failed_cases")!=0
            or previous.get("above_tolerance_elements")!=0
            or previous.get("bitwise_different_elements")!=0
            or previous.get("candidate_executed_in_pinned_image") is not True
            or previous.get("benchmark_executed") is not False
            or previous.get("training_eligible") is not False):
        raise ValueError("Historical repaired correctness milestone is not intact")
    return dict(spec=spec_raw,candidate=candidate,worker=regular(WORKER,200000),
                controller=regular(CONTROLLER,200000),
                previous_validation_sha256=sha(regular(VALIDATION,200000)))


def prepare(out):
    out=Path(out)
    if out.exists() or out.is_symlink():
        raise ValueError("Preserve existing evidence; use new experiment version")
    source=preflight()
    staged={"candidate.py":source["candidate"],"worker.py":source["worker"],
            "contract.json":source["spec"]}
    plan=dict(version=VERSION,status="prepared_not_approved",
        pinned_image_id=PINNED_IMAGE,candidate_sha256=CANDIDATE_SHA,
        prior_success_commit=PRIOR_COMMIT,
        previous_validation_summary_sha256=source["previous_validation_sha256"],
        staged_sha256={k:sha(v) for k,v in staged.items()},
        controller_sha256=sha(source["controller"]),
        case_count=18,manual_source_review_required=True,
        manual_worker_controller_review_required=True,
        historical_candidate_executed=False,
        benchmark_executed=False,
        training_eligible=False,
        warning="GPU Docker isolation is NOT a security VM; fresh benchmark approval required")
    out.mkdir(parents=True,exist_ok=False)
    stage=out/"staged"
    stage.mkdir()
    for name,raw in staged.items():
        with (stage/name).open("xb") as f:f.write(raw)
        (stage/name).chmod(0o444)
    with (out/"plan.json").open("x") as f:
        json.dump(plan,f,indent=2,allow_nan=False)
        f.write("\n")
    return plan


def verify_plan(out):
    out=Path(out)
    if out.is_symlink() or (out/"staged").is_symlink():
        raise ValueError("Symlinked staged experiment")
    plan=json_file(out/"plan.json",200000)
    if (plan.get("version")!=VERSION or plan.get("status")!="prepared_not_approved"
            or plan.get("pinned_image_id")!=PINNED_IMAGE
            or plan.get("candidate_sha256")!=CANDIDATE_SHA
            or plan.get("prior_success_commit")!=PRIOR_COMMIT
            or plan.get("case_count")!=18
            or plan.get("manual_source_review_required") is not True
            or plan.get("manual_worker_controller_review_required") is not True
            or plan.get("historical_candidate_executed") is not False
            or plan.get("benchmark_executed") is not False
            or plan.get("training_eligible") is not False
            or plan.get("controller_sha256")!=sha(regular(CONTROLLER,200000))):
        raise ValueError("Incorrect plan identity")
    expected={"candidate.py":CANDIDATE_SHA,"worker.py":sha(regular(WORKER,200000)),
              "contract.json":sha(regular(CONTRACT,200000))}
    if set(plan.get("staged_sha256",{}))!=set(expected):
        raise ValueError("Staged file identity set changed")
    for name,digest in expected.items():
        observed=sha(regular(out/"staged"/name,200000))
        if observed!=digest or observed!=plan["staged_sha256"][name]:
            raise ValueError("Staged hash mismatch: "+name)
    verify_contract(json_file(out/"staged/contract.json",200000))
    ast.parse(regular(out/"staged/candidate.py",100000).decode())
    return plan,sha(regular(out/"plan.json",200000))


def approve(out,source_sha,reviewed_source,reviewed_harness):
    if not reviewed_source or not reviewed_harness:
        raise ValueError("Human exact-candidate and worker/controller review required")
    plan,plan_sha=verify_plan(out)
    if source_sha!=CANDIDATE_SHA:
        raise ValueError("Exact previously validated repair SHA required")
    record=dict(version=VERSION,plan_sha256=plan_sha,
        source_sha256=CANDIDATE_SHA,worker_sha256=plan["staged_sha256"]["worker.py"],
        controller_sha256=plan["controller_sha256"],
        contract_sha256=plan["staged_sha256"]["contract.json"],
        pinned_image_id=PINNED_IMAGE,
        reviewed_candidate_source=True,reviewed_worker_controller=True,
        scope="18 registered CUDA Graph profiles, correctness-before-timing",
        benchmark_for_training_eligible=False)
    with (Path(out)/"approval.json").open("x") as f:
        json.dump(record,f,indent=2,allow_nan=False)
        f.write("\n")
    return dict(status="approved_not_executed",approval_sha256=sha(
        regular(Path(out)/"approval.json",200000)))


def verify_approval(out):
    plan,plan_sha=verify_plan(out)
    expected=dict(version=VERSION,plan_sha256=plan_sha,
        source_sha256=CANDIDATE_SHA,worker_sha256=plan["staged_sha256"]["worker.py"],
        controller_sha256=plan["controller_sha256"],
        contract_sha256=plan["staged_sha256"]["contract.json"],
        pinned_image_id=PINNED_IMAGE,
        reviewed_candidate_source=True,reviewed_worker_controller=True,
        scope="18 registered CUDA Graph profiles, correctness-before-timing",
        benchmark_for_training_eligible=False)
    if json_file(Path(out)/"approval.json",200000)!=expected:
        raise ValueError("Missing or altered benchmark-specific approval")
    return plan


def docker_command(stage,output,name):
    if not name.startswith("pynova-repair-bench-"):
        raise ValueError("Unexpected Docker name")
    stage=Path(stage).resolve(strict=True)
    output=Path(output).resolve(strict=True)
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
        "--mount",f"type=bind,src={stage/'worker.py'},dst=/work/worker.py,readonly",
        "--mount",f"type=bind,src={stage/'candidate.py'},dst=/work/candidate.py,readonly",
        "--mount",f"type=bind,src={stage/'contract.json'},dst=/work/contract.json,readonly",
        "--mount",f"type=bind,src={output},dst=/results",
        "--workdir","/tmp","--entrypoint","python",
        PINNED_IMAGE,"-I","-B","/work/worker.py",
        "--candidate-sha256",CANDIDATE_SHA,
    ]


def median(samples):
    return statistics.median(samples)


def acceptable_number(value):
    return type(value) in (float,int) and math.isfinite(value) and value>0


def validate_samples(samples,spec):
    if (not isinstance(samples,dict) or
            set(samples)!={"sample_count","median_us","mad_us","min_us",
                          "max_us","raw_timings_us"}):
        raise ValueError("Invalid timed sample record")
    xs=samples["raw_timings_us"]
    n=spec["blocks"]*spec["samples_per_block"]
    if (not isinstance(xs,list) or len(xs)!=n or
            samples["sample_count"]!=n or
            any(not acceptable_number(v) for v in xs)):
        raise ValueError("Incomplete or nonpositive timing samples")
    med=statistics.median(xs)
    mad=statistics.median(abs(v-med) for v in xs)
    if not all(math.isclose(samples[k],target,rel_tol=1e-9,abs_tol=1e-9)
               for k,target in (("median_us",med),("mad_us",mad),
                                ("min_us",min(xs)),("max_us",max(xs)))):
        raise ValueError("Timing statistic does not reconcile with raw samples")
    return True


def validate_worker(output,plan):
    output=Path(output)
    spec=verify_contract(json_file(output.parent/"staged/contract.json",200000))
    receipt=json_file(output/"receipt.json",200000)
    if (receipt.get("version")!="pynova_polynomial_repair_benchmark_worker_v2"
            or receipt.get("status")!="completed"
            or receipt.get("case_count")!=18
            or receipt.get("isolated_interpreters")!=18
            or receipt.get("profile_infrastructure_failures")!=[]
            or receipt.get("repaired_correctness_passed") not in range(19)
            or receipt.get("expected_repaired_cases")!=18
            or receipt.get("candidate_sha256")!=CANDIDATE_SHA
            or receipt.get("contract_sha256")!=plan["staged_sha256"]["contract.json"]
            or receipt.get("benchmark_for_training_eligible") is not False
            or receipt.get("historical_candidate_executed") is not False
            or receipt.get("torch_version")!="2.15.0+cu132"
            or receipt.get("triton_version")!="3.9.0"
            or receipt.get("cuda")!="13.2"
            or receipt.get("gpu")!="NVIDIA GeForce RTX 5080"):
        raise ValueError("Untrusted or incomplete worker receipt")
    raw=regular(output/"cases.jsonl",MAX_BYTES)
    if sha(raw)!=receipt["cases_sha256"]:
        raise ValueError("Record-file SHA does not match worker receipt")
    rows=[strict_json(s) for s in raw.splitlines()]
    if len(rows)!=18:
        raise ValueError("Missing benchmark workloads")
    repaired_ok=0
    compiled_eligible=0
    comparison=[]
    for i,r in enumerate(rows):
        d=spec["dtypes"][i//6]
        w=spec["workloads"][i%6]
        if (r.get("case_id")!=f"{d}-{w['id']}"
                or r.get("dtype")!=d
                or r.get("n")!=w["n"]
                or r.get("stride")!=w["stride"]
                or r.get("pattern")!=w["pattern"]
                or r.get("seed")!=spec["seed_base"]+(i//6)*100000+(i%6)*1009
                or r.get("isolated_profile_process") is not True
                or type(r.get("profile_interpreter_pid")) is not int
                or r.get("historical_candidate_eligible") is not False
                or r.get("benchmark_for_training_eligible") is not False):
            raise ValueError(f"Unregistered benchmark shape or policy: {i}")
        for k in ("input_sha256","reference_output_sha256","repaired_output_sha256"):
            if not (isinstance(r.get(k),str) and len(r[k])==64
                    and all(c in "0123456789abcdef" for c in r[k])):
                raise ValueError("Malformed tensor SHA")
        if (type(r.get("repaired_jit_launches")) is not int
                or r["repaired_jit_launches"]<1):
            raise ValueError("No actual repaired Triton launch observed")
        stats=r.get("raw_timings")
        if not isinstance(stats,dict) or set(stats)-set(spec["implementations"]):
            raise ValueError("Unrecognized timing implementations")
        if r.get("repaired_bitwise_correct") is not True:
            if stats or r.get("speedup_vs_compiled") is not None:
                raise ValueError("Failed repair was timed or awarded performance credit")
        else:
            repaired_ok+=1
            if r["reference_output_sha256"]!=r["repaired_output_sha256"]:
                raise ValueError("Repaired SHA contradicts bitwise correctness")
        if r.get("compiled_correctness")=="passed":
            backend=r.get("compiled_backend_evidence",{})
            if (not isinstance(backend,dict)
                    or type(backend.get("inductor_graph_compilations")) is not int
                    or backend["inductor_graph_compilations"]<1
                    or type(backend.get("inductor_runtime_calls")) is not int
                    or backend["inductor_runtime_calls"]<1
                    or type(r.get("compiled_graph_capture_invocations")) is not int
                    or r["compiled_graph_capture_invocations"]<1):
                raise ValueError("Compiled timing has no Inductor graph/capture evidence")
        if r.get("compiled_correctness")!="passed":
            if "compiled" in stats or r.get("speedup_vs_compiled") is not None:
                raise ValueError("Incorrect compiled implementation timed/scored")
        for name,val in stats.items():
            if name=="repair" and r.get("repaired_bitwise_correct") is not True:
                raise ValueError("Invalid repair timing eligibility")
            validate_samples(val,spec)
        if "compiled" in stats and "repair" in stats:
            expected=stats["compiled"]["median_us"]/stats["repair"]["median_us"]
            if not acceptable_number(r.get("speedup_vs_compiled")) or not math.isclose(
                    r["speedup_vs_compiled"],expected,rel_tol=1e-9):
                raise ValueError("Speedup inconsistent with recorded timings")
            compiled_eligible+=1
            comparison.append(dict(id=r["case_id"],
                dtype=d,n=r["n"],stride=r["stride"],
                compiled_median_us=stats["compiled"]["median_us"],
                repair_median_us=stats["repair"]["median_us"],
                speedup_vs_compiled=expected))
        elif r.get("speedup_vs_compiled") is not None:
            raise ValueError("Unmeasured profile has an invented speedup")
    if receipt.get("compiled_inductor_proven_profiles")!=sum(
            r.get("compiled_correctness")=="passed" for r in rows):
        raise ValueError("Receipt Inductor proof differs from case records")
    if receipt["repaired_correctness_passed"]!=repaired_ok:
        raise ValueError("Repaired case count differs from receipt")
    measured=sum("eager" in r["raw_timings"] and "repair" in r["raw_timings"]
                 for r in rows)
    status=("repair_correctness_failed" if repaired_ok<18 else
            "partial_benchmark" if measured<18 else
            "benchmark_measured_full_compiled" if compiled_eligible==18 else
            "benchmark_measured_partial_compiled")
    result=dict(version=VERSION,status=status,
        repaired_correctness_cases=repaired_ok,total_profiles=18,
        measured_eager_and_repair_profiles=measured,
        compiled_vs_repair_comparisons=compiled_eligible,
        proven_inductor_profiles=compiled_eligible,
        isolated_interpreter_profiles=18,
        missing_or_invalid_compiled_profiles=18-compiled_eligible,
        per_profile_speedups=comparison,
        full_raw_case_sha256=sha(raw),
        worker_receipt_sha256=sha(regular(output/"receipt.json",200000)),
        contract_sha256=plan["staged_sha256"]["contract.json"],
        candidate_sha256=CANDIDATE_SHA,
        interpretation="descriptive CUDA Graph latency with independent Dynamo processes and observed Inductor capture; no aggregate champion score",
        old_incorrect_candidate_benchmarked=False,
        benchmark_for_training_eligible=False,training_eligible=False)
    return result


def confirm_image():
    p=subprocess.run(["docker","image","inspect","--format","{{.Id}}",
                      PINNED_IMAGE],capture_output=True,text=True,timeout=30)
    if p.returncode!=0 or p.stdout.strip()!=PINNED_IMAGE:
        raise ValueError("Exact original Docker GPU image is unavailable")


def execute(out,acknowledge=False,timeout=2400):
    if not acknowledge:
        raise ValueError("Explicit GPU Docker risk acknowledgment required")
    if type(timeout) is not int or not 30<=timeout<=3600:
        raise ValueError("Timeout must be 30..3600 seconds")
    out=Path(out)
    plan=verify_approval(out)
    confirm_image()
    if (out/"execution").exists() or (out/"execution").is_symlink():
        raise ValueError("Benchmark already attempted; preserve evidence")
    target=out/"execution"
    target.mkdir()
    with (target/"manifest.json").open("x") as f:
        json.dump(dict(version=VERSION,status="attempted",
            plan_sha256=sha(regular(out/"plan.json",200000)),
            approval_sha256=sha(regular(out/"approval.json",200000)),
            image_id=PINNED_IMAGE,worker_sha256=plan["staged_sha256"]["worker.py"],
            source_sha256=CANDIDATE_SHA,
            contract_sha256=plan["staged_sha256"]["contract.json"],
            training_eligible=False,benchmark_for_training_eligible=False),f,indent=2)
        f.write("\n")
    try:
        name="pynova-repair-bench-"+secrets.token_hex(8)
        command=docker_command(out/"staged",target,name)
        rc,log,timed_out,overflow=_run_bounded(command,name,timeout)
        with (target/"worker.log").open("x") as f:f.write(log)
        if rc!=0 or timed_out or overflow:
            raise RuntimeError(
                f"Bounded benchmark Docker failed: rc={rc}, timeout={timed_out}, log_overflow={overflow}")
        summary=validate_worker(target,plan)
        with (target/"summary.json").open("x") as f:
            json.dump(summary,f,indent=2,allow_nan=False)
            f.write("\n")
        return summary
    except Exception as exc:
        with (target/"failure.json").open("x") as f:
            json.dump(dict(version=VERSION,status="infrastructure_or_validation_failed",
                error_type=type(exc).__name__,error_message=str(exc)[:1500],
                training_eligible=False,benchmark_for_training_eligible=False),f,indent=2)
            f.write("\n")
        raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("prepare");a.add_argument("--output",type=Path,required=True)
    b=sub.add_parser("approve");b.add_argument("--output",type=Path,required=True)
    b.add_argument("--source-sha256",required=True)
    b.add_argument("--reviewed-exact-source",action="store_true")
    b.add_argument("--reviewed-trusted-harness",action="store_true")
    c=sub.add_parser("execute");c.add_argument("--output",type=Path,required=True)
    c.add_argument("--acknowledge-gpu-container-risk",action="store_true")
    c.add_argument("--timeout",type=int,default=2400)
    args=p.parse_args(argv)
    if args.action=="prepare":result=prepare(args.output)
    elif args.action=="approve":
        result=approve(args.output,args.source_sha256,args.reviewed_exact_source,
                       args.reviewed_trusted_harness)
    else:result=execute(args.output,args.acknowledge_gpu_container_risk,args.timeout)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()

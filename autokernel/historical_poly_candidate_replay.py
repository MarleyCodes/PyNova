"""Fresh-approval, bounded, separately isolated historical polynomial replay.

PREPARE and APPROVE never import/run candidate code. EXECUTE may run only
after explicit operator approval of the exact candidate and harness, inside
the original pinned Docker image with a reference-only container first.
No performance benchmark, SFT/RL scoring, or training-target export.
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
from .historical_poly_inputs import load_selection, CANDIDATE_SHA, SELECTED_RAW_SHA

VERSION = "pynova_historical_candidate_six_case_replay_v1"
PINNED_IMAGE = ("sha256:924707fa828f821c9a82d987b405675df6369eee"
                "5ce368aece6757b025ffcde5")
PINNED_CONTRACT = "61296ca6e5c8b5ebf1f71d50b001e578b91f148ec5dd58c2689ec508b9d5ba8e"
PINNED_HARNESS = "4d5541b871652d8aa9cd649dd108f19372b6ed5afc1d196fb40a4c20e080ac71"
PINNED_BENCH = "1cce29e0b112fcc4543cf2835efcdb7d15344c68ad0a2294c587a041c15d779b"
WORKER = Path(__file__).with_name("_historical_poly_replay_worker.py")
SELF = Path(__file__)
MAX_FILE = 40 * 1024 * 1024
PER_MODE_BYTES = 20 * 1024 * 1024


def sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def regular(path, limit=MAX_FILE):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing, symlinked or oversized file: " + str(path))
    return path.read_bytes()


def read_json(path, max_size=200000):
    return json.loads(regular(path, max_size),
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def historical_identity(experiment, original_approval):
    exp = Path(experiment)
    if exp.is_symlink() or not exp.is_dir():
        raise ValueError("Missing or symlinked historical experiment directory")
    manifest = read_json(exp / "manifest.json")
    approval = read_json(original_approval)
    if (manifest.get("version") != "pynova_poly_cudagraph_timeseries_v1"
            or manifest.get("source_sha256") != CANDIDATE_SHA
            or manifest.get("bench_module_sha256") != PINNED_BENCH
            or manifest.get("pytorch") != "2.15.0+cu132"
            or manifest.get("triton") != "3.9.0"
            or manifest.get("cuda") != "13.2"
            or (exp/"docker_image_id.txt").read_text().strip() != PINNED_IMAGE
            or approval.get("version") != "native_review_v1"
            or approval.get("task") != "polynomial"
            or approval.get("source_sha256") != CANDIDATE_SHA
            or approval.get("contract_sha256") != PINNED_CONTRACT
            or approval.get("harness_sha256") != PINNED_HARNESS
            or approval.get("image_id") != PINNED_IMAGE):
        raise ValueError("Historical candidate/image/approval provenance mismatch")
    return dict(
        original_manifest_sha256=sha(regular(exp/"manifest.json")),
        original_approval_sha256=sha(regular(original_approval)),
        original_benchmark_sha256=PINNED_BENCH,
        pinned_contract_sha256=PINNED_CONTRACT,
        pinned_harness_sha256=PINNED_HARNESS,
        original_pytorch=manifest["pytorch"],
        original_triton=manifest["triton"],
        original_cuda=manifest["cuda"],
    )


def prepare(source, selection, experiment, historical_approval, output):
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("Output already exists; refuse overwriting research evidence")
    candidate = regular(source, 100000)
    if sha(candidate) != CANDIDATE_SHA:
        raise ValueError("Source differs from explicitly reviewed historical candidate")
    ast.parse(candidate.decode("utf-8"))  # parse only; never exec at prepare
    rows, _, raw = load_selection(selection)
    if len(rows) != 6 or sha(raw) != SELECTED_RAW_SHA:
        raise ValueError("Historical six-input selection changed")
    identity = historical_identity(experiment,historical_approval)
    worker = regular(WORKER, 150000)
    controller = regular(SELF, 150000)
    output.mkdir(parents=True,exist_ok=False)
    stage = output/"staged"
    stage.mkdir()
    for name, data in (("candidate.py",candidate), ("worker.py",worker),
                       ("selected-raw.jsonl",raw)):
        with (stage/name).open("xb") as f:
            f.write(data)
        (stage/name).chmod(0o444)
    plan = dict(version=VERSION,status="prepared_not_approved",
        candidate_sha256=sha(candidate),worker_sha256=sha(worker),
        controller_sha256=sha(controller),selection_sha256=sha(raw),
        pinned_image_id=PINNED_IMAGE,
        selected_source_lines=[r[0] for r in rows],
        historical_provenance=identity, fresh_approval_required=True,
        original_candidate_executed_in_preparation=False,
        training_eligible=False,benchmark_executed=False,
        warning="Docker GPU isolation is not a VM security boundary")
    with (output/"plan.json").open("x") as f:
        json.dump(plan,f,indent=2)
        f.write("\n")
    return plan


def verify_plan(output):
    output = Path(output)
    stage=output/"staged"
    if output.is_symlink() or stage.is_symlink() or not stage.is_dir():
        raise ValueError("Missing/symlinked staging directory")
    plan = read_json(output/"plan.json")
    if (plan.get("version") != VERSION
            or plan.get("status") != "prepared_not_approved"
            or plan.get("candidate_sha256") != CANDIDATE_SHA
            or plan.get("selection_sha256") != SELECTED_RAW_SHA
            or plan.get("pinned_image_id") != PINNED_IMAGE
            or plan.get("fresh_approval_required") is not True
            or plan.get("training_eligible") is not False
            or plan.get("benchmark_executed") is not False):
        raise ValueError("Unknown or altered replay plan")
    for name,key,approved in (
        ("candidate.py","candidate_sha256",CANDIDATE_SHA),
        ("worker.py","worker_sha256",sha(regular(WORKER,150000))),
        ("selected-raw.jsonl","selection_sha256",SELECTED_RAW_SHA)):
        observed=sha(regular(stage/name,150000))
        if observed != approved or observed != plan[key]:
            raise ValueError("Approval-bound staged source changed: " + name)
    if plan.get("controller_sha256") != sha(regular(SELF,150000)):
        raise ValueError("Host controller code changed after source review")
    if plan.get("selected_source_lines") != [9,24,32,2465,5927,6739]:
        raise ValueError("Historical case selection changed")
    if (plan.get("historical_provenance",{}).get("pinned_contract_sha256") != PINNED_CONTRACT
            or plan["historical_provenance"].get("pinned_harness_sha256") != PINNED_HARNESS
            or plan["historical_provenance"].get("original_benchmark_sha256") != PINNED_BENCH):
        raise ValueError("Original provenance identity changed")
    # Read source as inert JSONL and inspect all six exact rows again.
    lines=[json.loads(s) for s in regular(stage/"selected-raw.jsonl").splitlines()]
    if len(lines)!=6 or [x["seed"] for x in lines] != [
        20261121,20261136,20271127,21281843,22722857,23063091]:
        raise ValueError("Historical seeds changed")
    return plan,sha(regular(output/"plan.json",150000))


def approve(output, source_sha256, reviewed_source, reviewed_harness):
    if reviewed_source is not True or reviewed_harness is not True:
        raise ValueError("Personal candidate AND trusted harness review required")
    plan, plan_sha = verify_plan(output)
    if source_sha256 != CANDIDATE_SHA:
        raise ValueError("Exact candidate hash must be supplied by reviewer")
    p=Path(output)/"approval.json"
    with p.open("x") as f:
        json.dump(dict(version=VERSION,plan_sha256=plan_sha,
            candidate_sha256=CANDIDATE_SHA,worker_sha256=plan["worker_sha256"],
            controller_sha256=plan["controller_sha256"],
            image_id=PINNED_IMAGE,
            reviewed_exact_source=True,reviewed_trusted_harness=True,
            scope="six fixed test cases; isolated execution; no benchmark",
            training_eligible=False), f,indent=2)
        f.write("\n")
    return dict(status="approved_but_not_executed",image_id=PINNED_IMAGE,
                approval_sha256=sha(regular(p)))


def verify_approval(output):
    plan, plan_sha=verify_plan(output)
    record=read_json(Path(output)/"approval.json")
    if record != dict(version=VERSION,plan_sha256=plan_sha,
            candidate_sha256=CANDIDATE_SHA,worker_sha256=plan["worker_sha256"],
            controller_sha256=plan["controller_sha256"],image_id=PINNED_IMAGE,
            reviewed_exact_source=True,reviewed_trusted_harness=True,
            scope="six fixed test cases; isolated execution; no benchmark",
            training_eligible=False):
        raise ValueError("Missing/altered fresh six-case replay approval")
    return plan


def confirm_image(inspect_fn=subprocess.run):
    result=inspect_fn(["docker","image","inspect","--format","{{.Id}}",PINNED_IMAGE],
        capture_output=True,text=True,timeout=30)
    if result.returncode!=0 or result.stdout.strip()!=PINNED_IMAGE:
        raise ValueError("Exact original Docker image not installed")
    return PINNED_IMAGE


def docker_command(stage, target, mode, name):
    if mode not in ("reference","candidate"):
        raise ValueError("Unknown execution mode")
    if not name.startswith("pynova-poly-replay-"):
        raise ValueError("Unexpected Docker container name")
    stage=Path(stage).resolve(strict=True)
    target=Path(target).resolve(strict=True)
    mounts=[
        "--mount",f"type=bind,src={stage/'worker.py'},dst=/work/worker.py,readonly",
        "--mount",f"type=bind,src={stage/'selected-raw.jsonl'},dst=/work/selected-raw.jsonl,readonly",
        "--mount",f"type=bind,src={target},dst=/results",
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
        "-e","TRITON_DEFAULT_FP_FUSION=1",
        *mounts,"--workdir","/tmp","--entrypoint","python",
        PINNED_IMAGE,"-I","-B","/work/worker.py","--mode",mode,
    ]


def raw_values(raw, dtype):
    if len(raw)%2:
        raise ValueError("Corrupted half/bfloat16 raw byte length")
    if dtype=="float16":
        return [x[0] for x in struct.iter_unpack("<e",raw)]
    if dtype=="bfloat16":
        return [struct.unpack("<f",b"\x00\x00"+raw[i:i+2])[0]
                for i in range(0,len(raw),2)]
    raise ValueError("Unexpected historical output dtype")


def number(value):
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value>0 else "-Inf"
    return repr(value)


def matches(candidate, reference, atol, rtol):
    if math.isnan(candidate) or math.isnan(reference):
        return math.isnan(candidate) and math.isnan(reference)
    if math.isinf(candidate) or math.isinf(reference):
        return candidate == reference
    return abs(candidate-reference)<=atol+rtol*abs(reference)


def compare_raw(input_raw, ref_raw, cand_raw, dtype, line_no, anchors):
    values=raw_values(input_raw,dtype)
    refs=raw_values(ref_raw,dtype)
    cands=raw_values(cand_raw,dtype)
    if not len(values)==len(refs)==len(cands):
        raise ValueError("Input/candidate/reference output lengths differ")
    atol,rtol=(0.05,0.01) if dtype=="bfloat16" else (0.02,0.002)
    full=[]
    failed={}
    anchor_set=set(anchors)
    for i,(x,reference,candidate) in enumerate(zip(values,refs,cands)):
        good=matches(candidate,reference,atol,rtol)
        if not good:
            record=dict(source_line_number=line_no,index=i,dtype=dtype,
                input_value=number(x),input_bits=input_raw[2*i:2*i+2].hex(),
                eager_value=number(reference),
                eager_bits=ref_raw[2*i:2*i+2].hex(),
                candidate_value=number(candidate),
                candidate_bits=cand_raw[2*i:2*i+2].hex(),
                finite_absolute_error=(number(abs(reference-candidate))
                    if math.isfinite(reference) and math.isfinite(candidate) else None),
                historical_reported_anchor=i in anchor_set,
                atol=atol,rtol=rtol)
            full.append(record)
            failed[i]=record
    observed_anchors=[]
    for i in anchors:
        if i<0 or i>=len(values):
            raise ValueError("Historical reported error anchor out of bounds")
        observed_anchors.append(dict(index=i,
            input=number(values[i]),eager=number(refs[i]),
            candidate=number(cands[i]),mismatch=i in failed))
    return full,observed_anchors


def read_receipt(directory, mode, selected):
    directory=Path(directory)
    receipt=read_json(directory/"receipt.json",250000)
    if (receipt.get("version") != VERSION
            or receipt.get("mode") != mode
            or receipt.get("selection_sha256") != SELECTED_RAW_SHA
            or receipt.get("candidate_executed") is not (mode=="candidate")
            or receipt.get("benchmark_executed") is not False
            or receipt.get("training_eligible") is not False
            or len(receipt.get("cases",[]))!=6
            or receipt.get("torch_version")!="2.15.0+cu132"
            or receipt.get("triton_version")!="3.9.0"
            or receipt.get("cuda_runtime")!="13.2"
            or receipt.get("gpu")!="NVIDIA GeForce RTX 5080"):
        raise ValueError("Unexpected worker receipt or original environment")
    if (mode=="candidate" and receipt.get("candidate_source_sha256")!=CANDIDATE_SHA) or (
        mode=="reference" and receipt.get("candidate_source_sha256") is not None):
        raise ValueError("Candidate source identity is not confined to candidate worker")
    data=[]
    for case, source in zip(receipt["cases"],selected):
        line_no,row,_=source
        if any(case.get(k)!=v for k,v in (
            ("source_line_number",line_no),("n",row["n"]),
            ("dtype",row["dtype"]),("stride",row["stride"]),
            ("seed",row["seed"]),("pattern","large"),
            ("input_name",f"input-{line_no}.bin"),
            ("output_name",f"output-{line_no}.bin"),
            ("input_byte_length",row["n"]*2),
            ("output_byte_length",row["n"]*2),
        )):
            raise ValueError("Worker recorded wrong historical case")
        if mode=="candidate" and (type(case.get("jit_launches")) is not int
                                  or case["jit_launches"]<1):
            raise ValueError("No candidate Triton launch in worker receipt")
        if mode=="reference" and case.get("jit_launches") is not None:
            raise ValueError("Reference unexpectedly reports candidate launch")
        both=[]
        for kind in ("input","output"):
            raw=regular(directory / case[f"{kind}_name"],PER_MODE_BYTES)
            if len(raw)!=row["n"]*2 or sha(raw)!=case[f"{kind}_sha256"]:
                raise ValueError("Binary value evidence failed SHA/length check")
            both.append(raw)
        data.append(both)
    return receipt,data


def analyze_evidence(directory,selected):
    directory=Path(directory)
    ref, ref_bytes=read_receipt(directory/"reference","reference",selected)
    candidate, cand_bytes=read_receipt(directory/"candidate","candidate",selected)
    events=[]
    mismatches=[]
    for i,(line_no,row,_) in enumerate(selected):
        ref_input,ref_output=ref_bytes[i]
        cand_input,cand_output=cand_bytes[i]
        if ref_input != cand_input:
            raise ValueError(f"Worker input differs between reference/candidate at line {line_no}")
        from .historical_poly_inputs import error_anchors
        positions=error_anchors(row["error"],row["n"])
        bad, anchors=compare_raw(ref_input,ref_output,cand_output,
                                row["dtype"],line_no,positions)
        mismatches.extend(bad)
        import re
        match=re.search(r"Mismatched elements: (\d+) /",row["error"])
        historical_count=int(match.group(1)) if match else None
        events.append(dict(source_line_number=line_no,
            source_error=row["error"],n=row["n"],seed=row["seed"],
            dtype=row["dtype"],stride=row["stride"],pattern="large",
            reconstructed_input_sha256=sha(ref_input),
            reference_output_sha256=sha(ref_output),
            candidate_output_sha256=sha(cand_output),
            candidate_jit_launches=candidate["cases"][i]["jit_launches"],
            actual_candidate_mismatch_count=len(bad),
            historical_reported_mismatch_count=historical_count,
            same_case_failed_again=bool(bad),
            historical_count_matches=(len(bad)==historical_count
                                      if historical_count is not None else None),
            reported_error_anchor_values=anchors,
            original_2026_input_bytes_available=False,
            original_input_identity_verified=False,
            correctness_claim_scope="current isolated candidate replay only",
            benchmark_executed=False,training_eligible=False))
    return events,mismatches


def execute(output, acknowledge=False, timeout=180):
    if acknowledge is not True:
        raise ValueError("Must acknowledge GPU Docker isolation and untrusted source risk")
    if not 30 <= timeout <= 600:
        raise ValueError("Timeout must be between 30 and 600 seconds per container")
    output=Path(output)
    plan=verify_approval(output)
    confirm_image()
    if (output/"execution").exists() or (output/"execution").is_symlink():
        raise ValueError("Replay already attempted; preserve existing evidence")
    selected,_,_=load_selection(output/"staged") if False else (
        load_staged_selection(output/"staged"/"selected-raw.jsonl"))
    result_dir=output/"execution"
    result_dir.mkdir()
    manifest=dict(version=VERSION,plan_sha256=sha(regular(output/"plan.json")),
        approval_sha256=sha(regular(output/"approval.json")),
        controller_sha256=plan["controller_sha256"],
        worker_sha256=plan["worker_sha256"],
        candidate_sha256=CANDIDATE_SHA,
        selection_sha256=SELECTED_RAW_SHA,
        pinned_image_id=PINNED_IMAGE,
        torch_version="2.15.0+cu132",triton_version="3.9.0",cuda="13.2",
        isolation="two separate bounded GPU Docker workers; reference has no candidate mount",
        original_historical_input_byte_identity_verified=False,
        source_review_performed_by_operator=True,
        benchmark_executed=False,training_eligible=False)
    with (result_dir/"manifest.json").open("x") as f:
        json.dump(manifest,f,indent=2)
        f.write("\n")
    try:
        for mode in ("reference","candidate"):
            folder=result_dir/mode
            folder.mkdir()
            name="pynova-poly-replay-"+secrets.token_hex(8)
            command=docker_command(output/"staged",folder,mode,name)
            rc,logs,timed_out,too_large=_run_bounded(command,name,timeout)
            with (result_dir/f"{mode}.log").open("x") as f:
                f.write(logs)
            if timed_out or too_large or rc!=0:
                raise RuntimeError(
                    f"{mode} worker failed: rc={rc}, timeout={timed_out}, log_limit={too_large}")
        events,bad=analyze_evidence(result_dir,selected)
        with (result_dir/"events.jsonl").open("x") as f:
            for x in events:
                f.write(json.dumps(x,sort_keys=True,allow_nan=False)+"\n")
        with (result_dir/"mismatches.jsonl").open("x") as f:
            for x in bad:
                f.write(json.dumps(x,sort_keys=True,allow_nan=False)+"\n")
        summary=dict(version=VERSION,scope="six selected historical polynomial cases",
            status="candidate_replay_evaluated",
            total_cases=6,current_replay_failed_cases=sum(
                x["same_case_failed_again"] for x in events),
            current_replay_failed_elements=len(bad),
            original_failure_counts=[x["historical_reported_mismatch_count"] for x in events],
            original_input_bytes_identical_to_historical=None,
            historical_candidate_executed_now=True,
            correctness_against_reconstructed_inputs_verified=True,
            complete_mismatch_rows=len(bad),
            event_sha256=sha(regular(result_dir/"events.jsonl",MAX_FILE)),
            mismatches_sha256=sha(regular(result_dir/"mismatches.jsonl",MAX_FILE)),
            manifest_sha256=sha(regular(result_dir/"manifest.json")),
            training_eligible=False,optimization_positive_eligible=False,
            benchmark_executed=False)
        with (result_dir/"summary.json").open("x") as f:
            json.dump(summary,f,indent=2)
            f.write("\n")
        return summary
    except Exception as e:
        with (result_dir/"failure.json").open("x") as f:
            json.dump(dict(version=VERSION,status="execution_or_audit_failed",
                error_type=type(e).__name__,error=str(e)[:1000],
                results_not_training_eligible=True),f,indent=2)
            f.write("\n")
        raise


def load_staged_selection(path):
    # Exact raw bytes approved at stage, plus six tuple identities.
    raw=regular(path,150000)
    if sha(raw)!=SELECTED_RAW_SHA:
        raise ValueError("Staged historical source selection changed")
    from .historical_poly_inputs import EXACT_ROWS, error_anchors
    records=[]
    for line_no, (expected_line,dtype,stride,n,seed) in enumerate(EXACT_ROWS):
        pass
    rows=raw.splitlines(keepends=True)
    for i,(line_no,dtype,stride,n,seed) in enumerate(EXACT_ROWS):
        row=json.loads(rows[i])
        if (row["dtype"],row["stride"],row["n"],row["seed"],row["pattern"])!=(
                dtype,stride,n,seed,"large"):
            raise ValueError("Changed historical input row")
        records.append((line_no,row,sha(rows[i])))
    return records,{},raw


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    create=sub.add_parser("prepare")
    create.add_argument("--source",type=Path,required=True)
    create.add_argument("--selection",type=Path,required=True)
    create.add_argument("--historical-experiment",type=Path,required=True)
    create.add_argument("--historical-approval",type=Path,required=True)
    create.add_argument("--output",type=Path,required=True)
    approve_p=sub.add_parser("approve")
    approve_p.add_argument("--output",type=Path,required=True)
    approve_p.add_argument("--source-sha256",required=True)
    approve_p.add_argument("--reviewed-exact-source",action="store_true")
    approve_p.add_argument("--reviewed-trusted-harness",action="store_true")
    run=sub.add_parser("execute")
    run.add_argument("--output",type=Path,required=True)
    run.add_argument("--acknowledge-gpu-container-risk",action="store_true")
    run.add_argument("--timeout",type=int,default=180)
    args=p.parse_args(argv)
    if args.action=="prepare":
        result=prepare(args.source,args.selection,
            args.historical_experiment,args.historical_approval,args.output)
    elif args.action=="approve":
        result=approve(args.output,args.source_sha256,
            args.reviewed_exact_source,args.reviewed_trusted_harness)
    else:
        result=execute(args.output,args.acknowledge_gpu_container_risk,args.timeout)
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()

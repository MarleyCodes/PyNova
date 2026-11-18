"""Makora-only 200-case source review and isolated GPU correctness coordinator.

No user-provided Python runs on the host, ever. An explicit, exact-source
human review is required before every GPU evaluation. Network-disabled Docker
with GPU access is containment but is NOT a security boundary against hostile
code. Inputs come from Makora's upstream helpers, not an independently
specified reference contract: agreement MUST be labelled accordingly.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil

from training.makora_audit_handoff import json_lines
from training.makora_release import file_hash
from autokernel.container_runner import _image_id, _run_bounded

VERSION="pynova_makora_gpu_audit_v1"
REPORT_VERSION="pynova_makora_dataset_audited_batch_v1"
PREFIX="PYNOVA_MAKORA_WORKER_JSON="
WORKER=Path(__file__).with_name("_makora_gpu_worker.py")
MAX_CASE_BYTES=400_000
UNSAFE_MODULES={"os","sys","subprocess","socket","ctypes","pickle","marshal",
                "pathlib","shutil","multiprocessing","requests","urllib",
                "http","importlib","inspect","builtins","resource","signal",
                "asyncio","threading","tempfile","glob","platform"}
UNSAFE_CALLS={"exec","eval","compile","__import__","open","getattr",
              "setattr","delattr","globals","locals","vars","input"}
UNSAFE_ATTR_CALLS={"torch.utils.cpp_extension.load",
                   "torch.utils.cpp_extension.load_inline",
                   "torch.hub.load","torch.ops.load_library",
                   "torch.classes.load_library"}


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def checked(path,limit=MAX_CASE_BYTES):
    if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=limit:
        raise ValueError("Missing, symlinked or oversized file: "+str(path))
    return path.read_bytes()


def now():
    return datetime.now(timezone.utc).isoformat()


def source_risks(raw):
    """Host AST-only, conservative screening; never import candidate source."""
    if not isinstance(raw,str) or len(raw.encode())>MAX_CASE_BYTES:
        return ["source_not_bounded_utf8"]
    try:
        tree=ast.parse(raw)
        compile(raw,"<untrusted_source>","exec",ast.PyCF_ONLY_AST)
    except (SyntaxError,ValueError,RecursionError,MemoryError):
        return ["source_invalid_python"]
    found=set()
    def dotted(node):
        if isinstance(node,ast.Name):return node.id
        if isinstance(node,ast.Attribute):
            v=dotted(node.value)
            return v+"."+node.attr if v else ""
        return ""
    for node in ast.walk(tree):
        if isinstance(node,ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in UNSAFE_MODULES:
                    found.add("unsafe_import:"+a.name)
        if isinstance(node,ast.ImportFrom):
            if node.level>0 or (node.module or "").split(".")[0] in UNSAFE_MODULES:
                found.add("unsafe_import_from:"+str(node.module))
        if isinstance(node,ast.Call):
            f=dotted(node.func)
            if f in UNSAFE_CALLS or f in UNSAFE_ATTR_CALLS:
                found.add("unsafe_call:"+f)
        if isinstance(node,ast.Attribute) and node.attr in (
                "__globals__","__dict__","__subclasses__","__code__"):
            found.add("unsafe_reflection:"+node.attr)
    return sorted(found)


def stage(handoff, release, output):
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Stage output must be a new directory")
    manifest_path=handoff/"audit_handoff_manifest.json"
    manifest=json.loads(checked(manifest_path,2_000_000))
    audit=handoff/"audit_inputs.jsonl"
    if (manifest.get("schema_version")!="pynova_makora_quality_audit_handoff_v1"
            or file_hash(audit)!=manifest["audit_inputs_sha256"]
            or file_hash(release/"manifest.json")!=manifest["source_release_manifest_sha256"]
            or file_hash(release/"audit_selection.jsonl")!=manifest["audit_selection_sha256"]):
        raise ValueError("Frozen source-bound handoff identity mismatch")
    rows=list(json_lines(audit))
    if len(rows)!=200 or len({x["parent_task_id"] for x in rows})!=200:
        raise ValueError("Expected exactly the original 200 distinct Makora parents")
    if sha(checked(WORKER,100_000))!=file_hash(WORKER):
        raise AssertionError("Worker source hashing inconsistency")
    worker_sha=file_hash(WORKER)
    output.mkdir()
    cases=output/"cases";cases.mkdir()
    source_counts=Counter()
    case_meta_sha256=[]
    for i,row in enumerate(rows):
        if row.get("audit_index")!=i or row.get("candidate_executed") is not False:
            raise ValueError("Frozen audit queue reordered or edited")
        ref=row["reference_python_text"]
        cand=row["target_source"]
        if sha(ref.encode())!=row["reference_sha256"] or sha(cand.encode())!=row["target_sha256"]:
            raise ValueError("Frozen candidate source hash drift")
        if row.get("task_evaluator_requirements",{}).get("verification_status")!="not_yet_instantiated":
            raise ValueError("Unexpected task evaluator status")
        folder=cases/f"{i:03d}"
        folder.mkdir()
        (folder/"reference.py").write_text(ref,encoding="utf8")
        (folder/"candidate.py").write_text(cand,encoding="utf8")
        core={
            "schema_version":VERSION,"audit_index":i,
            "task_id":row["task_id"],"parent_task_id":row["parent_task_id"],
            "task_group_id":row["task_group_id"],"family":row["operation_family"],
            "reference_sha256":row["reference_sha256"],
            "target_sha256":row["target_sha256"],
            "source_revision":row["source_revision"],
            "reference_risks":source_risks(ref),
            "candidate_risks":source_risks(cand),
            "input_origin":"upstream_makora_get_inputs_not_independent",
            "execution_authorized":False,
            "execution_performed":False}
        source_counts["static_blocked" if core["reference_risks"] or
                      core["candidate_risks"] else "review_required"]+=1
        (folder/"case.json").write_text(json.dumps(core,sort_keys=True,indent=2)+"\n")
        case_meta_sha256.append(file_hash(folder/"case.json"))
    record={
        "schema_version":VERSION,
        "handoff_manifest_sha256":file_hash(manifest_path),
        "source_audit_inputs_sha256":file_hash(audit),
        "source_release_manifest_sha256":file_hash(release/"manifest.json"),
        "source_audit_selection_sha256":file_hash(release/"audit_selection.jsonl"),
        "worker_sha256":worker_sha,
        "case_meta_sha256":case_meta_sha256,
        "candidates":len(rows),"unique_parents":200,
        "static_screen":dict(source_counts),
        "source_execution_authorized":False,
        "generated_code_executed":False,
        "gpu_verification_completed":False,
        "evidence_scope":"upstream_reference_seeded_inputs_not_independent_contract"}
    (output/"stage_manifest.json").write_text(json.dumps(record,sort_keys=True,indent=2)+"\n")
    print(json.dumps({"stage":str(output),"screen":dict(source_counts),
                      "worker_sha256":worker_sha,"candidate_executed":False},
                     indent=2))
    return record


def verify_stage(stage_path):
    m=json.loads(checked(stage_path/"stage_manifest.json",2_000_000))
    if (m.get("schema_version")!=VERSION or m.get("candidates")!=200
            or not isinstance(m.get("case_meta_sha256"),list)
            or len(m["case_meta_sha256"])!=200):
        raise ValueError("Not original Makora 200-stage manifest")
    if file_hash(WORKER)!=m["worker_sha256"]:
        raise ValueError("Trusted GPU worker changed after staging")
    return m


def case_data(stage_path,index):
    verify_stage(stage_path)
    if not 0<=index<200:
        raise ValueError("Candidate index must be 0..199")
    folder=stage_path/"cases"/f"{index:03d}"
    if stage_path.is_symlink() or folder.is_symlink():
        raise ValueError("Symlinked stage/case directory rejected")
    if file_hash(folder/"case.json")!=verify_stage(stage_path)["case_meta_sha256"][index]:
        raise ValueError("Staged case metadata changed from frozen selection")
    meta=json.loads(checked(folder/"case.json",100_000))
    if meta["audit_index"]!=index:
        raise ValueError("Case index identity drift")
    for path,key in (("reference.py","reference_sha256"),
                     ("candidate.py","target_sha256")):
        if sha(checked(folder/path))!=meta[key]:
            raise ValueError("Staged source changed since freezing")
    if (source_risks(checked(folder/"reference.py").decode())!=meta["reference_risks"]
            or source_risks(checked(folder/"candidate.py").decode())!=meta["candidate_risks"]):
        raise ValueError("Static source screening changed")
    return folder,meta


def inspect(stage_path,index,show_source=False):
    folder,meta=case_data(stage_path,index)
    report={"case_index":index,"task_id":meta["task_id"],
            "reference_sha256":meta["reference_sha256"],
            "target_sha256":meta["target_sha256"],
            "reference_risks":meta["reference_risks"],
            "candidate_risks":meta["candidate_risks"],
            "reference_file":str(folder/"reference.py"),
            "candidate_file":str(folder/"candidate.py"),
            "approved":(folder/"approval.json").is_file(),
            "result_exists":(folder/"result.json").is_file()}
    print(json.dumps(report,indent=2))
    if show_source:
        for name in ("reference.py","candidate.py"):
            print("\n=== "+name+" ===")
            print(checked(folder/name).decode())
    return report


def approve(stage_path,index,reference_sha,target_sha,reviewed):
    if reviewed is not True:
        raise ValueError("Exact source review not acknowledged")
    folder,meta=case_data(stage_path,index)
    if meta["reference_risks"] or meta["candidate_risks"]:
        raise ValueError("Source statically blocked; cannot approve for execution")
    if (reference_sha!=meta["reference_sha256"] or
            target_sha!=meta["target_sha256"]):
        raise ValueError("Approval hashes do not match reviewed code")
    if (folder/"result.json").exists():
        raise ValueError("Results exist; cannot retroactively approve")
    approval={
        "schema_version":VERSION,"audit_index":index,
        "reference_sha256":reference_sha,
        "target_sha256":target_sha,
        "case_sha256":file_hash(folder/"case.json"),
        "stage_sha256":file_hash(stage_path/"stage_manifest.json"),
        "worker_sha256":file_hash(WORKER),
        "operator_reviewed_exact_reference_and_candidate":True,
        "risk_notice":"GPU container is not a hostile-code security VM",
        "approved_at_utc":now()}
    with (folder/"approval.json").open("x") as f:
        json.dump(approval,f,sort_keys=True,indent=2)
        f.write("\n")
    print(json.dumps({"approved_index":index,"source_sha256":target_sha,
                      "gpu_executed":False},indent=2))
    return approval


def reject_static(stage_path,index):
    """Record known static safety disqualification without running anything."""
    folder,meta=case_data(stage_path,index)
    if not (meta["reference_risks"] or meta["candidate_risks"]):
        raise ValueError("No static safety finding: cannot fabricate rejection")
    if (folder/"approval.json").exists() or (folder/"result.json").exists():
        raise ValueError("Prior approval/result exists; do not overwrite")
    result={
        "schema_version":VERSION,"audit_index":index,
        "task_id":meta["task_id"],"parent_task_id":meta["parent_task_id"],
        "target_sha256":meta["target_sha256"],
        "reference_sha256":meta["reference_sha256"],
        "worker_sha256":file_hash(WORKER),
        "status":"static_safety_rejection",
        "actual_triton_execution_verified":False,
        "gpu_executed":False,
        "review_and_execution_status":"rejected_by_static_host_screen",
        "reference_risks":meta["reference_risks"],
        "candidate_risks":meta["candidate_risks"]}
    with (folder/"result.json").open("x") as f:
        json.dump(result,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({"case":index,"status":"static_safety_rejection",
                      "executed":False},indent=2))
    return result


def verify_approval(stage_path,index):
    folder,meta=case_data(stage_path,index)
    approval=json.loads(checked(folder/"approval.json",100_000))
    if (approval.get("schema_version")!=VERSION or
            approval.get("operator_reviewed_exact_reference_and_candidate") is not True or
            approval.get("audit_index")!=index or
            approval.get("reference_sha256")!=meta["reference_sha256"] or
            approval.get("target_sha256")!=meta["target_sha256"] or
            approval.get("case_sha256")!=file_hash(folder/"case.json") or
            approval.get("stage_sha256")!=file_hash(stage_path/"stage_manifest.json") or
            approval.get("worker_sha256")!=file_hash(WORKER) or
            meta["reference_risks"] or meta["candidate_risks"]):
        raise ValueError("Source review was revoked, stale or mismatched")
    return approval


def docker_cmd(stage_dir,mode,image_id,name):
    # Distinct containers: reference never mounts candidate, candidate never
    # mounts reference. Candidate accesses only readonly reference fixtures.
    source="reference.py" if mode=="reference" else "candidate.py"
    result_mount=(f"type=bind,src={stage_dir/'results'},dst=/results" +
                  (",readonly" if mode=="candidate" else ""))
    code=[
        "docker","run","--rm","--pull=never","--name",name,
        "--gpus","all","--network","none","--read-only",
        "--cap-drop","ALL","--security-opt","no-new-privileges:true",
        "--pids-limit","128","--memory","10g","--cpus","4",
        "--shm-size","512m","--init","--user",f"{os.getuid()}:{os.getgid()}",
        "--tmpfs","/tmp:rw,exec,nosuid,nodev,size=2g,mode=1777",
        "-e","HOME=/tmp","-e","TRITON_CACHE_DIR=/tmp/triton",
        "-e","TORCHINDUCTOR_CACHE_DIR=/tmp/inductor",
        "-e",f"PYNOVA_MODE={mode}",
        "--mount",f"type=bind,src={stage_dir/'worker.py'},dst=/work/worker.py,readonly",
        "--mount",f"type=bind,src={stage_dir/'case.json'},dst=/work/case.json,readonly",
        "--mount",f"type=bind,src={stage_dir/source},dst=/work/{source},readonly",
        "--mount",result_mount,
        "--workdir","/tmp","--entrypoint","python",
        image_id,"-I","-B","/work/worker.py"]
    return code


def parse_worker(log,meta,mode):
    lines=[line[len(PREFIX):] for line in log.splitlines()
           if line.startswith(PREFIX)]
    if len(lines)!=1 or len(lines[0])>100_000:
        raise ValueError("No unique bounded Makora worker receipt")
    result=json.loads(lines[0],parse_constant=lambda _:
                      (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    if (not isinstance(result,dict) or result.get("worker_version")!=
            "pynova_makora_gpu_worker_v1" or
            result.get("task_id")!=meta["task_id"] or
            result.get("target_sha256")!=meta["target_sha256"] or
            result.get("reference_sha256")!=meta["reference_sha256"] or
            result.get("mode")!=mode):
        raise ValueError("Worker identity/status mismatch")
    statuses=(
        {"reference_generated","reference_failure","infrastructure_failure"}
        if mode=="reference" else
        {"correctness_passed","numerical_mismatch","runtime_failure",
         "compile_failure","infrastructure_failure"})
    if result.get("status") not in statuses:
        raise ValueError("Unrecognized worker status")
    return result


def execute(stage_path,index,image_id,timeout,acknowledged):
    if acknowledged is not True:
        raise ValueError("Explicit GPU-container risk acknowledgement required")
    if not 20<=timeout<=600:
        raise ValueError("Per-container timeout must be 20..600 seconds")
    folder,meta=case_data(stage_path,index)
    approval=verify_approval(stage_path,index)
    if (folder/"result.json").exists():
        raise ValueError("Case already evaluated; preserve receipt")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}",image_id):
        raise ValueError("Docker image must be a pinned SHA256")
    # Ensure the specified pinned image is already present; no downloads.
    import subprocess
    probe=subprocess.run(["docker","image","inspect","--format","{{.Id}}",image_id],
                         check=True,capture_output=True,text=True,timeout=25)
    if probe.stdout.strip()!=image_id:
        raise ValueError("Pinned Docker image mismatch")
    outcome={
        "schema_version":VERSION,"audit_index":index,"task_id":meta["task_id"],
        "parent_task_id":meta["parent_task_id"],
        "target_sha256":meta["target_sha256"],
        "reference_sha256":meta["reference_sha256"],
        "source_review_sha256":file_hash(folder/"approval.json"),
        "worker_sha256":file_hash(WORKER),
        "image_id":image_id,
        "status":"infrastructure_failure",
        "actual_triton_execution_verified":False,
        "verification_scope":"upstream_reference_generated_inputs_only",
        "reference_worker":None,"candidate_worker":None,
        "gpu_executed":False,
        "started_at_utc":now()}
    import tempfile
    with tempfile.TemporaryDirectory(prefix="pynova-makora-gpu-") as tmp:
        tmpdir=Path(tmp)
        for name in ("case.json","reference.py","candidate.py"):
            shutil.copyfile(folder/name,tmpdir/name)
        shutil.copyfile(WORKER,tmpdir/"worker.py")
        result_folder=tmpdir/"results";result_folder.mkdir()
        # Non-root containers may write fixtures to this private host temp
        # directory. It is deleted after completion; never mount repository.
        result_folder.chmod(0o777)
        if (file_hash(tmpdir/"worker.py")!=approval["worker_sha256"] or
                file_hash(tmpdir/"case.json")!=approval["case_sha256"] or
                sha(checked(tmpdir/"reference.py"))!=approval["reference_sha256"] or
                sha(checked(tmpdir/"candidate.py"))!=approval["target_sha256"]):
            raise ValueError("Staged sources changed after approval")
        for mode in ("reference","candidate"):
            # Verify again immediately prior to each launch.
            verify_approval(stage_path,index)
            name="pynova-audit-"+secrets.token_hex(8)
            cmd=docker_cmd(tmpdir,mode,image_id,name)
            rc,raw,timed_out,too_big=_run_bounded(cmd,name,timeout)
            log_path=folder/(mode+".log")
            with log_path.open("x") as f:
                f.write(raw)
            outcome["gpu_executed"]=True
            outcome[mode+"_log_sha256"]=sha(raw.encode())
            if timed_out or too_big:
                outcome["failure_subtype"]=(
                    "timeout" if timed_out else "output_limit")
                break
            try:
                worker=parse_worker(raw,meta,mode)
            except (ValueError,TypeError,KeyError) as exc:
                outcome["failure_subtype"]="invalid_worker_receipt"
                outcome["failure_detail"]=str(exc)[:250]
                break
            outcome[mode+"_worker"]=worker
            if mode=="reference":
                if rc!=0 or worker["status"]!="reference_generated":
                    outcome["failure_subtype"]="reference_generation_failed"
                    break
                # The candidate sees only SHA-recorded independent reference
                # fixtures, mounted read-only in a separate GPU container.
                cases=worker.get("cases",[])
                if len(cases)!=3:
                    outcome["failure_subtype"]="incomplete_reference_fixtures"
                    break
                before={}
                for case in cases:
                    source=result_folder/f"case-{case['case_index']:02d}.pt"
                    if (source.is_symlink() or not source.is_file() or
                            source.stat().st_size>128*1024*1024 or
                            file_hash(source)!=case["fixture_sha256"]):
                        raise ValueError("Reference fixture tampered/oversized")
                    before[source.name]=file_hash(source)
                outcome["reference_fixture_sha256"]=before
            else:
                if {p.name:file_hash(p) for p in result_folder.iterdir()
                    if p.is_file()}!=outcome["reference_fixture_sha256"]:
                    raise ValueError("Reference fixtures changed in candidate run")
                outcome["status"]=worker["status"]
                outcome["actual_triton_execution_verified"]=(
                    worker.get("actual_triton_execution_verified") is True and
                    worker["status"]=="correctness_passed" and
                    len(worker.get("cases",[]))==3)
        # Do not reinterpret reference helper failures as candidate faults.
    outcome["finished_at_utc"]=now()
    with (folder/"result.json").open("x") as f:
        json.dump(outcome,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({"case":index,"status":outcome["status"],
                      "triton_trace":outcome["actual_triton_execution_verified"],
                      "gpu_executed":outcome["gpu_executed"]},indent=2))
    return outcome


def collect(stage_path,release,output):
    m=verify_stage(stage_path)
    if output.exists() or output.is_symlink():
        raise ValueError("Never overwrite an existing GPU audit report")
    if file_hash(release/"manifest.json")!=m["source_release_manifest_sha256"]:
        raise ValueError("Release changed during GPU audit")
    if file_hash(release/"audit_selection.jsonl")!=m["source_audit_selection_sha256"]:
        raise ValueError("Frozen selection changed during GPU audit")
    outcomes=[]
    missing=[]
    counts=Counter()
    for index in range(200):
        folder,meta=case_data(stage_path,index)
        path=folder/"result.json"
        if not path.exists():
            missing.append(index)
            continue
        row=json.loads(checked(path,200_000))
        if (row.get("audit_index")!=index or
                row.get("target_sha256")!=meta["target_sha256"] or
                row.get("reference_sha256")!=meta["reference_sha256"] or
                row.get("worker_sha256")!=m["worker_sha256"]):
            raise ValueError("Source-bound GPU result identity mismatch")
        status=row["status"]
        if row.get("gpu_executed") is True:
            approval=verify_approval(stage_path,index)
            if (row.get("source_review_sha256")!=
                    file_hash(folder/"approval.json")):
                raise ValueError("GPU result source-review receipt is mismatched")
            if not re.fullmatch(r"sha256:[0-9a-f]{64}",
                                row.get("image_id","")):
                raise ValueError("Missing pinned GPU container image identity")
            for mode in ("reference","candidate"):
                log=folder/(mode+".log")
                receipt=row.get(mode+"_worker")
                if receipt is None:
                    if mode=="reference" and not log.exists():
                        raise ValueError("Missing first reference-mode log")
                    if mode=="candidate" and (
                            log.exists() or row.get(mode+"_log_sha256")):
                        raise ValueError("Unexpected incomplete candidate receipt")
                    continue
                raw=checked(log,2_000_000).decode("utf8",errors="replace")
                if (sha(raw.encode())!=row.get(mode+"_log_sha256") or
                        parse_worker(raw,meta,mode)!=receipt):
                    raise ValueError("Raw worker log/receipt mismatch")
            if status=="correctness_passed":
                ref=row.get("reference_worker")
                cand=row.get("candidate_worker")
                if (not isinstance(ref,dict) or
                        ref.get("status")!="reference_generated" or
                        len(ref.get("cases",[]))!=3 or
                        not isinstance(cand,dict) or
                        cand.get("status")!="correctness_passed" or
                        cand.get("actual_triton_execution_verified") is not True or
                        len(cand.get("cases",[]))!=3 or
                        any(x.get("status")!="passed" or
                                x.get("triton_jit_returns",0)<1 or
                                x.get("cuda_profiler_events",0)<1
                            for x in cand["cases"])):
                    raise ValueError("Positive GPU status lacks complete raw evidence")
        else:
            if (status!="static_safety_rejection" or
                    not (meta["reference_risks"] or meta["candidate_risks"]) or
                    (folder/"approval.json").exists() or
                    (folder/"reference.log").exists() or
                    (folder/"candidate.log").exists() or
                    row.get("actual_triton_execution_verified") is not False):
                raise ValueError("Non-executed outcome is not a valid static rejection")
        if status not in {
            "correctness_passed","numerical_mismatch","compile_failure",
            "runtime_failure","static_safety_rejection",
            "infrastructure_failure"}:
            raise ValueError("Unknown audited status")
        if status=="correctness_passed" and not row.get(
                "actual_triton_execution_verified",False):
            raise ValueError("Correctness passed but no verified Triton execution")
        counts[status]+=1
        outcomes.append({
            "audit_index":index,"task_id":row["task_id"],
            "parent_task_id":row["parent_task_id"],
            "target_sha256":row["target_sha256"],
            "reference_sha256":row["reference_sha256"],
            "status":status,
            "actual_triton_execution_verified":
                bool(row["actual_triton_execution_verified"]),
            "source_result_sha256":file_hash(path),
            "worker_sha256":row["worker_sha256"],
            "verification_scope":"upstream_reference_generated_inputs_only",
        })
    report={
        "schema_version":REPORT_VERSION,
        "release_manifest_sha256":file_hash(release/"manifest.json"),
        "audit_selection_sha256":file_hash(release/"audit_selection.jsonl"),
        "batch_status":"complete" if not missing else "partial",
        "results":outcomes,
        "evaluated_count":len(outcomes),
        "remaining_count":len(missing),
        "missing_indices":missing,
        "status_counts":dict(counts),
        "quality_audit_scope":"Makora-supplied reference and get_inputs; NOT independent semantic proof",
        "training_effect_proven":False,
    }
    with output.open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({"report":str(output),"status":report["batch_status"],
                      "outcomes":dict(counts),"missing_count":len(missing)},indent=2))
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    a=sub.add_parser("stage")
    a.add_argument("--handoff",type=Path,required=True)
    a.add_argument("--release",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    i=sub.add_parser("inspect")
    i.add_argument("--stage",type=Path,required=True)
    i.add_argument("--index",type=int,required=True)
    i.add_argument("--show-source",action="store_true")
    a=sub.add_parser("approve")
    a.add_argument("--stage",type=Path,required=True)
    a.add_argument("--index",type=int,required=True)
    a.add_argument("--reference-sha256",required=True)
    a.add_argument("--target-sha256",required=True)
    a.add_argument("--reviewed-exact-sources",action="store_true")
    a=sub.add_parser("reject-static")
    a.add_argument("--stage",type=Path,required=True)
    a.add_argument("--index",type=int,required=True)
    a=sub.add_parser("run")
    a.add_argument("--stage",type=Path,required=True)
    a.add_argument("--index",type=int,required=True)
    a.add_argument("--image-id",required=True)
    a.add_argument("--timeout",type=int,default=180)
    a.add_argument("--acknowledge-gpu-container-risk",action="store_true")
    a=sub.add_parser("collect")
    a.add_argument("--stage",type=Path,required=True)
    a.add_argument("--release",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    args=p.parse_args(argv)
    if args.action=="stage":stage(args.handoff,args.release,args.output)
    elif args.action=="inspect":inspect(args.stage,args.index,args.show_source)
    elif args.action=="approve":
        approve(args.stage,args.index,args.reference_sha256,
                args.target_sha256,args.reviewed_exact_sources)
    elif args.action=="reject-static":
        reject_static(args.stage,args.index)
    elif args.action=="run":
        execute(args.stage,args.index,args.image_id,args.timeout,
                args.acknowledge_gpu_container_risk)
    else:collect(args.stage,args.release,args.output)


if __name__=="__main__":
    main()

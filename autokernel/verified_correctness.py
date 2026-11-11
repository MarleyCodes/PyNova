"""v0.40: fail-closed diagnostic correctness from a reviewed GPU worker run.

This module NEVER imports, compiles, launches or approves generated Python.
It consumes exactly one host-recorded v0.37 GPU evaluation and re-verifies:
  - the exact approved on-disk candidate hash and GENERAL task profile
  - the versioned trusted local workload suite SHA-256 and split
  - the saved host receipt against its ORIGINAL worker stdout receipt
  - numeric per-case identity, result classification and completeness

This is a local-evidence audit, NOT cryptographic attestation: someone with
write access to the host run files can rewrite evidence. GPU-enabled Docker
is not a security VM. Rewards are DIAGNOSTIC and are NEVER directly used
for unattended reinforcement learning.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from .approval import inspect, verify
from .container_runner import IMAGE_ID, MAX_LOG_BYTES
from .general_container_runner import (
    PREFIX, WORKER_VERSION, parse_worker_receipt)
from .general_validation import GENERAL_PROFILE
from .general_workloads import suite_identity

VERSION = "v40_verified_host_correctness_diagnostic_v1"
MAX_LEDGER_BYTES = 4_194_304
LOG_RE = re.compile(r"general_worker_[0-9A-Za-zT:.\-+]+\.log\Z")


class EvidenceError(ValueError):
    """Any mismatch abstains from grading; no partial trust fallback."""


def _lines(path):
    if path.is_symlink() or not path.is_file():
        raise EvidenceError("Expected regular receipt ledger: "+str(path))
    if path.stat().st_size>MAX_LEDGER_BYTES:
        raise EvidenceError("Receipt ledger exceeds bounded maximum")
    records=[]
    with path.open("rb") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            if len(raw)>131072:
                raise EvidenceError("Oversized ledger entry")
            try:
                row=json.loads(raw,parse_constant=lambda _:
                               (_ for _ in ()).throw(ValueError("nonfinite")))
            except (UnicodeError,ValueError,TypeError) as e:
                raise EvidenceError("Malformed JSONL host receipt") from e
            if not isinstance(row,dict):
                raise EvidenceError("Host ledger entry not a JSON object")
            records.append(row)
    return records


def _read_log(run_dir, filename):
    if not isinstance(filename,str) or not LOG_RE.fullmatch(filename):
        raise EvidenceError("Unsafe or malformed worker log filename")
    log=run_dir/filename
    if log.is_symlink() or not log.is_file() or log.stat().st_size>MAX_LOG_BYTES:
        raise EvidenceError("Missing, symlinked or oversized worker log")
    try:
        return log.read_text(encoding="utf8")
    except UnicodeError as exc:
        raise EvidenceError("Worker log not UTF-8") from exc


def _same(host,worker):
    # The worker result has its own independent identity and case report.
    # Compare its exact subtrees, not merely totals or status strings.
    for name in ("status","correctness","cases"):
        if host.get(name)!=worker.get(name):
            raise EvidenceError("Host/worker mismatch: "+name)
    if host.get("failure")!=(worker.get("failure") or worker.get("error")):
        raise EvidenceError("Host/worker failure reason mismatch")


def _grade(receipt, suite):
    status=receipt["status"]
    total=len(suite["cases"])
    rows=receipt["cases"]
    passed=receipt["correctness"]["tests_passed"]
    failed=receipt["correctness"]["tests_failed"]
    if status=="infrastructure_failure" or status=="worker_failed":
        return None,"infrastructure_or_worker_failure",None
    if status=="candidate_load_failed":
        if rows or passed or failed:
            raise EvidenceError("Load failure must precede test cases")
        return 0.0,"candidate_import_failure",0.0
    if status=="correctness_passed":
        if len(rows)!=total or passed!=total or failed:
            raise EvidenceError("Full pass must cover every suite case")
        return 1.0,"all_trusted_cases_passed",1.0
    if status=="correctness_failed":
        if failed<1:
            raise EvidenceError("Failure status without failed cases")
        runtime_errors=[i for i,row in enumerate(rows)
                        if (row["passed"] is False and
                            row["failure_stage"]=="candidate_execution")]
        if runtime_errors:
            if (len(runtime_errors)!=1 or
                    runtime_errors[0]!=len(rows)-1):
                raise EvidenceError("Candidate error must stop case evaluation")
            # This can mean Python exception, failed compilation, or GPU
            # runtime error; do not invent a compile-specific diagnosis.
            return 0.0,"candidate_execution_or_compile_error",passed/total
        if len(rows)!=total:
            raise EvidenceError("Numerical mismatches require full case coverage")
        return round(0.8*passed/total,6),"output_validation_failed",passed/total
    raise EvidenceError("Unrecognized status")


def audit(run_directory):
    """Inspect local exact-source evidence. No user source code is executed."""
    details=inspect(run_directory)
    approval=verify(details["run_dir"])
    if (details["validation_profile"]!=GENERAL_PROFILE or
            approval.get("record_type")!="candidate_review_approval" or
            approval.get("review_status")!="reviewed_exact_snapshot"):
        raise EvidenceError("Require explicit human review of this GENERAL source")
    run_dir=details["run_dir"]
    task=details["request"]["task_id"]
    source_sha=details["sha256"]
    suite,suite_sha=suite_identity(task)
    receipts=_lines(run_dir/"general_correctness_records.jsonl")
    # Do not cherry-pick the best of multiple observed attempts.
    if len(receipts)!=1:
        raise EvidenceError("Expected exactly one GPU evaluation for the reviewed run")
    host=receipts[0]
    expected={
        "record_type":"general_gpu_correctness_receipt",
        "version":WORKER_VERSION,
        "task_id":task,
        "task_split":suite["split"],
        "run_id":run_dir.name,
        "source_sha256":source_sha,
        "suite_sha256":suite_sha,
        "case_total":len(suite["cases"]),
        "benchmark_performed":False,
        "performance":None,
        "source_reviewed":True,
        "gpu_launch_acknowledged":True,
        "isolation":"restricted_docker_gpu_not_security_vm",
        "training_eligible":False,
    }
    for key,value in expected.items():
        if type(host.get(key)) is not type(value) or host.get(key)!=value:
            raise EvidenceError("Host receipt identity/mode mismatch: "+key)
    if not isinstance(host.get("image_id"),str) or not IMAGE_ID.fullmatch(host["image_id"]):
        raise EvidenceError("Docker image was not pinned to a digest")
    # An absent, truncated or altered worker log MUST NOT be converted into
    # a favorable grade. A hardware timeout has no worker evidence and
    # remains explicitly ungraded.
    if host.get("status")=="infrastructure_failure":
        if host["correctness"]!={"passed":False,"tests_total":len(suite["cases"]),
                                "tests_passed":0,"tests_failed":0} or host.get("cases")!=[]:
            raise EvidenceError("Inconsistent infrastructure failure")
        return _record(details,host,None,"infrastructure_failure",None,suite_sha)
    raw=_read_log(run_dir,host.get("log_file"))
    try:
        worker=parse_worker_receipt(raw,source_sha,task,suite_sha)
    except Exception as exc:
        raise EvidenceError("Worker receipt failed independent identity validation") from exc
    _same(host,worker)
    grade,reason,fraction=_grade(host,suite)
    return _record(details,host,grade,reason,fraction,suite_sha)


def _record(details,host,score,reason,fraction,suite_sha):
    return {
        "version":VERSION,
        "audit_type":"host_record_vs_worker_log_and_exact_manual_review",
        "source_sha256":details["sha256"],
        "task_id":details["request"]["task_id"],
        "task_split":host["task_split"],
        "suite_sha256":suite_sha,
        "worker_image_digest":host["image_id"],
        "worker_status":host["status"],
        "tests_total":host["correctness"]["tests_total"],
        "tests_passed":host["correctness"]["tests_passed"],
        "tests_failed":host["correctness"]["tests_failed"],
        "correctness_fraction":fraction,
        "diagnostic_score":score,
        "classification":reason,
        "score_available":score is not None,
        "verification_tier":"host_and_worker_local_evidence_not_external_attestation",
        "training_eligible":False,
        "safe_to_use_as_unattended_rl_reward":False,
        "performance_reward":None,
        "performance_measured":False,
        "generated_source_executed_by_this_audit":False,
        "limitations":[
            "Host files and log are editable by their filesystem owner, not cryptographically tamper-proof.",
            "Human source review and a separate GPU launch authorization are still required.",
            "GPU Docker is not a secure adversarial-code execution boundary.",
        ],
    }


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir",type=Path,
                   help="One manually reviewed exact-source v0.37 GPU evaluation")
    args=p.parse_args(argv)
    try:
        result=audit(args.run_dir)
    except (EvidenceError,ValueError,OSError) as exc:
        p.exit(2,"Refused to score unverified evidence: "+str(exc)+"\n")
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())

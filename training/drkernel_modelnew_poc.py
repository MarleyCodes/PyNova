"""CPU-only audit of first DrKernel-compatible correctness-SFT delivery.

This tool NEVER imports/evals/executes candidate source, changes approvals,
grants GPU execution, or performs speed benchmarks. The narrow v1 curation
policy is separate from historical worker experiment training_eligible flags.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/drkernel-modelnew-poc-v1"
VERSION = "pynova_modelnew_correctness_sft_v1"
SOURCE = ROOT / "training/polynomial_repair_v1/candidate.py"
EVIDENCE = ROOT / "docs/research/polynomial-repair-v1/rtx5080-validation-v1/execution"
POLICY = DATA / "correctness_sft_curation_policy.json"
EXPECTED_SOURCE_SHA = "d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484"
EXPECTED_CONTRACT_SHA = "f92fae84a4335748491ae4939adb4c4b74403c22128ba94b78cd95f94c251707"
EXPECTED_PARENTS = {"train": {"native:polynomial"},
                    "development": {"drkernel:7665"},
                    "final": {"native:stateful_affine","drkernel:5520"}}


def read(path: Path, limit: int=64*1024*1024) -> bytes:
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>limit:
        raise ValueError(f"Missing, symlinked or oversized dataset evidence: {path}")
    return path.read_bytes()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_obj(path):
    obj=json.loads(read(path,250000),
        parse_constant=lambda x: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    if not isinstance(obj,dict):
        raise ValueError("Expected JSON object")
    return obj


def records(path):
    raw=read(path,4*1024*1024)
    if not raw or not raw.endswith(b"\n"):
        raise ValueError(f"Empty/non-terminated dataset: {path}")
    rows=[json.loads(line,parse_constant=lambda x: (_ for _ in ()).throw(
        ValueError("Nonfinite JSON"))) for line in raw.splitlines()]
    if not rows or not all(isinstance(x,dict) for x in rows):
        raise ValueError("Empty or malformed JSONL")
    return rows


def source_interface_check(source):
    if not isinstance(source,str) or not 100<=len(source)<=100000:
        raise ValueError("Incomplete Python source")
    tree=ast.parse(source)
    modules=[n for n in tree.body if isinstance(n,ast.ClassDef)
             and n.name=="ModelNew"]
    if len(modules)!=1:
        raise ValueError("Expected exactly one top-level ModelNew")
    model=modules[0]
    if not any(isinstance(n,ast.FunctionDef) and n.name=="forward"
               and [a.arg for a in n.args.args]==["self","x"]
               for n in model.body):
        raise ValueError("ModelNew.forward(self,x) missing")
    if not any(isinstance(n,ast.FunctionDef) and n.name=="__init__"
               for n in model.body):
        raise ValueError("ModelNew.__init__ missing")
    if not any(isinstance(n,ast.FunctionDef) and any(
            isinstance(d,ast.Attribute) and d.attr=="jit" for d in n.decorator_list)
            for n in tree.body):
        raise ValueError("No Triton JIT kernel found")
    return True


def verify_binary_evidence():
    summary=json_obj(EVIDENCE/"summary.json")
    if (summary.get("version")!="pynova_poly_staged_rounding_repair_validation_v1"
            or summary.get("status")!="correctness_passed"
            or summary.get("cases_completed")!=87
            or summary.get("failed_cases")!=0
            or summary.get("above_tolerance_elements")!=0
            or summary.get("bitwise_different_elements")!=0
            or summary.get("candidate_executed_in_pinned_image") is not True
            or summary.get("benchmark_executed") is not False
            or summary.get("training_eligible") is not False
            or summary.get("contract_sha256")!=EXPECTED_CONTRACT_SHA):
        raise ValueError("Original immutable correctness summary changed")
    a=json_obj(EVIDENCE/"candidate/receipt.json")
    b=json_obj(EVIDENCE/"reference/receipt.json")
    if len(a.get("cases",[]))!=87 or len(b.get("cases",[]))!=87:
        raise ValueError("Incomplete source-bound GPU receipts")
    results={}
    for kind in ("inputs","outputs"):
        candidate=read(EVIDENCE/"candidate"/(kind+".bin"),16*1024*1024)
        reference=read(EVIDENCE/"reference"/(kind+".bin"),16*1024*1024)
        if candidate!=reference:
            raise ValueError("Repaired and reference tensor bytes differ")
        if sha(candidate)!=a.get("entire_"+kind+"_sha256") or sha(reference)!=b.get("entire_"+kind+"_sha256"):
            raise ValueError("Receipts disagree with committed tensor bytes")
        results[kind+"_sha256"]=sha(candidate)
        results[kind+"_bytes"]=len(candidate)
    if (a.get("candidate_sha256")!=EXPECTED_SOURCE_SHA or
            b.get("candidate_sha256") is not None or
            any(x.get("jit_launches",0)<1 for x in a["cases"])):
        raise ValueError("Candidate source/launch provenance failed")
    return results


def audit():
    policy=json_obj(POLICY)
    if (policy.get("version")!="pynova_correctness_only_sft_offline_curation_v1"
            or policy.get("approved_source_sha256")!=EXPECTED_SOURCE_SHA
            or policy.get("may_reinterpret_historical_training_flag") is not False
            or policy.get("benchmark_required_for_sft") is not False
            or policy.get("speed_reward_allowed") is not False):
        raise ValueError("Curated SFT exception policy changed")
    manifest=json_obj(DATA/"manifest.json")
    if (manifest.get("version")!="pynova_modelnew_correctness_sft_delivery_v1"
            or manifest.get("language")!="triton_python"
            or manifest.get("native_cuda_cpp_in_scope") is not False
            or manifest.get("counts",{}).get("verified_training_examples")!=1
            or manifest.get("counts",{}).get("development_task_definitions")!=1
            or manifest.get("counts",{}).get("final_task_definitions")!=2
            or manifest.get("correctness",{}).get("training_source_sha256")!=EXPECTED_SOURCE_SHA
            or manifest.get("correctness",{}).get("correctness_contract_sha256")!=EXPECTED_CONTRACT_SHA):
        raise ValueError("Manifest is missing or changed")
    registered=manifest["file_sha256"]
    checks={"train": DATA/"train.jsonl",
            "first_batch":DATA/"train_verified_batch_001.jsonl",
            "development":DATA/"development_tasks.jsonl",
            "final":DATA/"final_tasks.jsonl"}
    for key,path in checks.items():
        if sha(read(path,4*1024*1024))!=registered.get(key):
            raise ValueError("Manifest SHA mismatch: "+key)
    parents=json_obj(DATA/"parent_splits.json")
    if parents.get("version")!="pynova_modelnew_poc_split_v1":
        raise ValueError("Parent split freeze differs")
    got={}
    for parent, meta in parents["parent_groups"].items():
        name=meta.get("split")
        got.setdefault(name,set()).add(parent)
    if got!=EXPECTED_PARENTS:
        raise ValueError("Split overlap or unreviewed parent reassignment")
    first=read(DATA/"train_verified_batch_001.jsonl",4*1024*1024)
    if first!=read(DATA/"train.jsonl",4*1024*1024):
        raise ValueError("First batch and SFT export are not byte-identical")
    train=records(DATA/"train.jsonl")
    dev=records(DATA/"development_tasks.jsonl")
    final=records(DATA/"final_tasks.jsonl")
    if not (len(train)==1 and len(dev)==1 and len(final)==2):
        raise ValueError("Changed initial verified task budget")
    observed={}
    for entry in train:
        meta=entry.get("metadata",{})
        if (entry.get("schema_version")!=VERSION
                or meta.get("split")!="train"
                or meta.get("task_id")!="elementwise_polynomial_001"
                or meta.get("task_group_id")!="native:polynomial"
                or meta.get("language")!="triton_python"
                or meta.get("source_sha256")!=EXPECTED_SOURCE_SHA
                or meta.get("source_kind")!="handwritten_semantics_repair"
                or meta.get("training_eligible") is not True
                or meta.get("performance_claim") is not False
                or [m.get("role") for m in entry.get("messages",[])]!=["user","assistant"]):
            raise ValueError("Training schema/lineage/split identity changed")
        prompt,target=(m["content"] for m in entry["messages"])
        if "ModelNew" not in prompt or "class Model(" not in prompt or "Triton" not in prompt:
            raise ValueError("Wrong source-to-target prompt interface")
        source_interface_check(target)
        if target.encode()!=read(SOURCE,100000) or sha(target.encode())!=EXPECTED_SOURCE_SHA:
            raise ValueError("Target bytes not identical to verified source")
        info=meta["correctness_evidence"]
        if (info.get("cases")!=87 or info.get("elements")!=1888867
                or info.get("bitwise_mismatches")!=0
                or info.get("above_tolerance_mismatches")!=0
                or info.get("contract_sha256")!=EXPECTED_CONTRACT_SHA):
            raise ValueError("Target correctness provenance differs")
        observed.setdefault("train",set()).add(meta["task_group_id"])
    for split,entries in (("development",dev),("final",final)):
        for row in entries:
            parent=row.get("task_group_id")
            if (row.get("schema_version")!="pynova_modelnew_task_definition_v1"
                    or row.get("split")!=split
                    or row.get("language")!="triton_python"
                    or row.get("target_source") is not None
                    or row.get("gpu_candidate_correctness_status")!="not_evaluated"
                    or "ModelNew" not in row.get("prompt","")):
                raise ValueError("Heldout task definition is malformed or contains a target")
            original=ast.parse(row["reference_python_text"])
            if not any(isinstance(x,ast.ClassDef) and x.name=="Model"
                       for x in original.body):
                raise ValueError("No actual source Model definition in heldout prompt")
            from autokernel.native_contracts import TASKS, contract
            task=row["correctness_contract"]["task_id"]
            if task not in TASKS or task!=row["task_id"] or not contract(task)["cases"]:
                raise ValueError("No existing trusted ModelNew correctness contract")
            observed.setdefault(split,set()).add(parent)
    if observed!=EXPECTED_PARENTS:
        raise ValueError("Parent leakage or missing task from export")
    binary=verify_binary_evidence()
    return dict(version=VERSION,status="verified_read_only",
        train_examples=len(train),distinct_train_parents=1,
        development_tasks=len(dev),final_tasks=len(final),
        language="triton_python",interface="ModelNew",
        source_sha256=EXPECTED_SOURCE_SHA,train_sha256=sha(first),
        development_sha256=sha(read(DATA/"development_tasks.jsonl")),
        final_sha256=sha(read(DATA/"final_tasks.jsonl")),
        binary_evidence=binary,benchmark_executed_now=False,
        training_performed_now=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("audit",))
    args=p.parse_args()
    print(json.dumps(audit(),indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()

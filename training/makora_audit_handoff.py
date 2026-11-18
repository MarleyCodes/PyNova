"""Create a source-bound, non-executing Makora quality-audit handoff.

Consumes the *existing immutable Training release*. Does not import or
execute any candidate, load the model, contact Hugging Face or modify Dataset's
importer. Dataset retains GPU-execution ownership.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from training.makora_release import reference_identity

VERSION = "pynova_makora_quality_audit_handoff_v1"
RELEASE_VERSION = "pynova_makora_training_release_v1"
FILES = ("sft_train.jsonl", "rl_train_tasks.jsonl", "audit_selection.jsonl")


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def read(path: Path, max_bytes: int = 512*1024*1024) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError(f"Missing, symlinked, or oversized frozen file: {path}")
    return path.read_bytes()


def json_lines(path: Path):
    data = read(path)
    if not data.endswith(b"\n") or not data.strip():
        raise ValueError(f"Source JSONL invalid or empty: {path}")
    for idx, line in enumerate(data.splitlines(), 1):
        try:
            val=json.loads(line)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Malformed JSONL at {path}:{idx}") from exc
        if not isinstance(val, dict):
            raise ValueError(f"Non-object JSONL at {path}:{idx}")
        yield val


def verified_inputs(root: Path):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Release root missing or symlinked")
    manifest_bytes=read(root/"manifest.json", 2_000_000)
    manifest=json.loads(manifest_bytes)
    if (manifest.get("schema_version")!=RELEASE_VERSION
            or manifest.get("upstream_dataset")!="makora-ai/triton-gpu-latency"
            or manifest.get("gpu_execution_count")!=0
            or manifest.get("stratified_audit_frozen_before_execution") is not True):
        raise ValueError("Expected frozen, unexecuted Makora-only release manifest")
    for name in FILES:
        expected=manifest.get("files",{}).get(name)
        blob=read(root/name)
        if (not isinstance(expected,dict)
                or sha256(blob)!=expected.get("sha256")
                or len([l for l in blob.splitlines() if l.strip()])!=expected.get("rows")):
            raise ValueError(f"Release file failed frozen manifest check: {name}")
    if manifest.get("accepted_train_pairs")!=manifest["files"]["sft_train.jsonl"]["rows"]:
        raise ValueError("Accepted pair count does not match manifest")
    return manifest, sha256(manifest_bytes)


def handoff(root: Path, output: Path):
    manifest, release_sha = verified_inputs(root)
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Only a new handoff directory may be created")
    candidates={}
    for row in json_lines(root/"sft_train.jsonl"):
        key=(row.get("task_id"),row.get("target_sha256"))
        if not all(isinstance(x,str) and x for x in key) or key in candidates:
            raise ValueError("Duplicate or invalid SFT task/candidate identity")
        if (row.get("split")!="train"
                or row.get("evidence_status")!="upstream_latency_unverified"
                or row.get("local_gpu_verified") is not False
                or not isinstance(row.get("reference_python_text"),str)
                or not isinstance(row.get("target_source"),str)
                or sha256(row["target_source"].encode())!=key[1]
                or sha256(row["reference_python_text"].encode())
                !=row.get("reference_sha256")
                or row.get("parent_task_id")!=row.get("task_id")):
            raise ValueError("SFT source identity or evidence status drift")
        try:
            task_ast_id=reference_identity(row["reference_python_text"])
        except (ValueError,SyntaxError,RecursionError,MemoryError) as exc:
            raise ValueError("SFT source reference task is not parseable") from exc
        if row["task_id"]!="makora:"+task_ast_id:
            raise ValueError("SFT task ID differs from its Model/input-helper AST")
        candidates[key]=row
    task_contract={}
    for row in json_lines(root/"rl_train_tasks.jsonl"):
        tid=row.get("task_id")
        if not isinstance(tid,str) or tid in task_contract:
            raise ValueError("Duplicate RL task ID")
        if (row.get("split")!="train"
                or row.get("parent_task_id")!=tid
                or not isinstance(row.get("reference_python_text"),str)
                or sha256(row["reference_python_text"].encode())!=
                row.get("reference_sha256")
                or row.get("correctness_contract",{}).get("verification_status")
                !="not_yet_instantiated"):
            raise ValueError("RL task must still require trusted Dataset contract")
        try:
            task_ast_id=reference_identity(row["reference_python_text"])
        except (ValueError,SyntaxError,RecursionError,MemoryError) as exc:
            raise ValueError("RL reference task is not parseable") from exc
        if tid!="makora:"+task_ast_id:
            raise ValueError("RL task ID differs from its Model/input-helper AST")
        task_contract[tid]=row
    frozen=list(json_lines(root/"audit_selection.jsonl"))
    if len(frozen)!=manifest.get("stratified_audit_candidates"):
        raise ValueError("Audit queue count mismatches manifest")
    linked=[]
    parents=set()
    selected=set()
    for idx, choice in enumerate(frozen):
        key=(choice.get("task_id"),choice.get("target_sha256"))
        if key in selected or key not in candidates:
            raise ValueError(f"Audit selection duplicate/unknown candidate at {idx}")
        selected.add(key)
        row=candidates[key]
        task=task_contract.get(row["task_id"])
        if task is None:
            raise ValueError("Missing original RL reference task")
        # Release groups by Model + get_inputs + get_init_inputs AST, *not*
        # the full emitted reference text: per-solution extra imports may
        # legitimately change the full SHA without changing those definitions.
        # Both full sources and SHA-256 are validated above. The handoff
        # executes neither and retains the exact candidate-paired reference.
        if (row["task_group_id"]!=task.get("task_group_id")
                or reference_identity(task["reference_python_text"])!=
                   reference_identity(row["reference_python_text"])):
            raise ValueError("RL Model/input-helper ancestry mismatch")
        for field in ("parent_task_id","family"):
            if row.get(field)!=choice.get(field):
                raise ValueError(f"Audit source mismatch: {field}")
        if choice.get("source_hash")!=row["reference_sha256"]:
            raise ValueError("Frozen audit reference SHA mismatch")
        if choice.get("local_gpu_audit_status")!="not_executed":
            raise ValueError("Audit selection has already been executed/edited")
        parents.add(row["parent_task_id"])
        linked.append({
            "schema_version":VERSION,
            "audit_index":idx,
            "task_id":row["task_id"],
            "parent_task_id":row["parent_task_id"],
            "task_group_id":row["task_group_id"],
            "split":"train",
            "operation_family":row["family"],
            "reference_python_text":row["reference_python_text"],
            "reference_sha256":row["reference_sha256"],
            "rl_task_reference_sha256":task["reference_sha256"],
            "reference_variant_status":(
                "exact_source_match" if
                task["reference_sha256"]==row["reference_sha256"] else
                "same_model_helpers_ast_different_reference_text"),
            "target_source":row["target_source"],
            "target_sha256":row["target_sha256"],
            "initialization_input_helpers_from_reference":True,
            "task_evaluator_requirements":task["correctness_contract"],
            "source_revision":row["source_revision"],
            "upstream_latency":row["upstream_latency"],
            "upstream_latency_evidence_status":"historical_unverified",
            "source_review_status":"pending",
            "source_execution_authorized":False,
            "candidate_executed":False,
            "local_gpu_correctness_verified":False,
        })
    if not linked:
        raise ValueError("No candidates in the locked queue")
    # Every selection must use its original parent; no split mixing.
    output.mkdir()
    source_path=output/"audit_inputs.jsonl"
    with source_path.open("x",encoding="utf-8") as f:
        for row in linked:
            f.write(json.dumps(row,sort_keys=True,ensure_ascii=False,
                               allow_nan=False)+"\n")
    families=dict(Counter(x["operation_family"] for x in linked))
    reference_variants=dict(Counter(x["reference_variant_status"]
                                    for x in linked))
    handoff_manifest={
        "schema_version":VERSION,
        "source_release_manifest_sha256":release_sha,
        "source_release_path":str(root.resolve()),
        "upstream_dataset":"makora-ai/triton-gpu-latency",
        "upstream_revision":manifest["source_revision"],
        "audit_selection_sha256":sha256(read(root/"audit_selection.jsonl")),
        "audit_inputs_sha256":sha256(read(source_path)),
        "candidate_count":len(linked),
        "distinct_parent_count":len(parents),
        "operation_family_counts":families,
        "reference_variant_counts":reference_variants,
        "all_references_match_original_Model_and_helper_AST":True,
        "upstream_latency_is_not_local_correctness":True,
        "dataset_native_execution_contract_status":"pending",
        "source_review_required_before_execution":True,
        "candidate_code_executed":False,
        "gpu_execution_audit_completed":False,
        "execution_owner":"Dataset",
        "requested_independent_results":(
            "per-source approval, isolated GPU kernel launch evidence, "
            "compilation/runtime/numerical correctness, infrastructure "
            "failures, complete worker and contract hashes"
        ),
        "training_code_updated":False,
    }
    out=output/"audit_handoff_manifest.json"
    with out.open("x",encoding="utf-8") as f:
        json.dump(handoff_manifest,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")
    print(json.dumps({
        "status":"source_bound_audit_handoff_ready_NO_EXECUTION",
        "candidates":len(linked),
        "unique_parents":len(parents),
        "families":families,
        "reference_variants":reference_variants,
        "audit_inputs":str(source_path),
        "audit_inputs_sha256":handoff_manifest["audit_inputs_sha256"],
        "manifest":str(out),
        "candidate_code_executed":False,
    },indent=2))
    return handoff_manifest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--release",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args(argv)
    handoff(args.release.expanduser(),args.output.expanduser())


if __name__=="__main__":
    main()

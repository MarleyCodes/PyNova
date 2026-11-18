"""Read Dataset PR #53's already frozen delivery; do not create a new manifest.

Dataset owns the binary-evidence audit. This adapter revalidates exact file
identities, reference/target bytes, frozen family splits and the native
correctness checker source identity; it never executes original/candidate code.
"""
from __future__ import annotations

import json
from pathlib import Path
import re

from training.drkernel_poc_contract import (
    MAX_BYTES, TARGET, build_prompt, check_target, json_object, regular, sha
)
from training.v47_generation_ab import MODEL, REVISION

TARGET_SHA = "d0a0467fd8bf4bcc11bc8c73ce3f77aae94fd63c9f1ed6f7cb065ce53c0e6484"
EXPECTED_GROUPS = {
    "native:polynomial": "train",
    "drkernel:7665": "development",
    "native:stateful_affine": "final",
    "drkernel:5520": "final",
}


def load_dataset53(root: Path, *, require_budget: bool = False):
    root = Path(root)
    repo = root.parent.parent
    manifest_raw = regular(root / "manifest.json", 250000)
    m = json_object(manifest_raw)
    if (m.get("version") != "pynova_modelnew_correctness_sft_delivery_v1"
            or m.get("source_model") != MODEL or m.get("model_revision") != REVISION
            or m.get("language") != "triton_python"
            or m.get("native_cuda_cpp_in_scope") is not False
            or m.get("counts", {}).get("verified_training_examples") != 1
            or m.get("counts", {}).get("development_task_definitions") != 1
            or m.get("counts", {}).get("final_task_definitions") != 2
            or m.get("correctness", {}).get("training_source_sha256") != TARGET_SHA
            or m.get("correctness", {}).get("gpu_cases") != 87
            or m.get("correctness", {}).get("bitwise_differences") != 0):
        raise ValueError("Dataset PR53 manifest identity changed")
    if require_budget:
        raise ValueError("PR53 has 1 train / 1 dev / 2 final; not 100/20/50. "
                         "Use the explicit --feasibility diagnostic only.")

    raw = {}
    original = {}
    names = {"train": ("train", "train.jsonl"),
             "dev": ("development", "development_tasks.jsonl"),
             "final": ("final", "final_tasks.jsonl")}
    for split, (label, filename) in names.items():
        blob = regular(root / filename, 4_000_000)
        if sha(blob) != m.get("file_sha256", {}).get(label):
            raise ValueError(f"PR53 {split} SHA does not match Dataset manifest")
        raw[split] = blob
        original[split] = [json_object(line) for line in blob.splitlines()]
    first = regular(root / "train_verified_batch_001.jsonl", 4_000_000)
    if (first != raw["train"]
            or sha(first) != m["file_sha256"].get("first_batch")
            or [len(original[k]) for k in names] != [1, 1, 2]):
        raise ValueError("Dataset PR53 split file counts/batch changed")
    parent = json_object(regular(root / "parent_splits.json", 250000))
    declared_groups = {k: v.get("split")
                       for k, v in parent.get("parent_groups", {}).items()}
    if declared_groups != EXPECTED_GROUPS:
        raise ValueError("PR53 parent split identity drift")
    policy = json_object(regular(root / "correctness_sft_curation_policy.json",
                                 250000))
    if (policy.get("approved_source_sha256") != TARGET_SHA
            or policy.get("new_dataset_only_sft_eligible") is not True
            or policy.get("may_reinterpret_historical_training_flag") is not False):
        raise ValueError("PR53 strict source-promotion policy mismatch")
    train = original["train"][0]
    meta = train.get("metadata", {})
    msgs = train.get("messages", [])
    if (len(msgs) != 2 or [m.get("role") for m in msgs] != ["user", "assistant"]
            or meta.get("task_id") != "elementwise_polynomial_001"
            or meta.get("task_group_id") != "native:polynomial"
            or meta.get("training_eligible") is not True
            or meta.get("performance_claim") is not False
            or meta.get("source_sha256") != TARGET_SHA
            or meta.get("correctness_evidence", {}).get("cases") != 87
            or meta.get("correctness_evidence", {}).get("bitwise_mismatches") != 0):
        raise ValueError("PR53 train lineage/evidence mismatch")
    target = msgs[1]["content"]
    check_target(target)
    if (sha(target.encode()) != TARGET_SHA
            or target.encode() != regular(
                repo / "training/polynomial_repair_v1/candidate.py", 100000)):
        raise ValueError("PR53 one verified source changed")
    refs = re.findall(r"(?s)\x60{3}python\n(.*?)\n\x60{3}",
                      msgs[0]["content"])
    if len(refs) != 1:
        raise ValueError("PR53 original PyTorch reference block missing")
    reference = refs[0]
    prompt = build_prompt(reference)
    rows = {"train": [{
        "task_id": meta["task_id"],
        "parent_task_id": meta["parent_task_id"],
        "template_group_id": meta["task_group_id"],
        "reference_source": reference,
        "reference_sha256": sha(reference.encode()),
        "target_source": target,
        "target_sha256": TARGET_SHA,
        "prompt": prompt, "prompt_sha256": sha(prompt.encode()),
    }]}

    # Same exact existing native checker file identities bind both eval arms.
    module = regular(repo / "autokernel/native_contracts.py", 500000)
    worker = regular(repo / "autokernel/_native_worker.py", 500000)
    used = {"native:polynomial"}
    for split, dataset_split in (("dev", "development"), ("final", "final")):
        rows[split] = []
        for record in original[split]:
            uid = record.get("task_id")
            family = record.get("task_group_id")
            definition = record.get("correctness_contract", {})
            if (not isinstance(uid, str)
                    or not re.fullmatch(r"[A-Za-z0-9_:-]+", uid)
                    or family in used or EXPECTED_GROUPS.get(family) != dataset_split
                    or record.get("split") != dataset_split
                    or record.get("target_source") is not None
                    or record.get("holdout_from_poc_sft") is not True
                    or record.get("gpu_candidate_correctness_status") != "not_evaluated"
                    or definition.get("task_id") != uid
                    or definition.get("implementation") !=
                    "autokernel.native_contracts.contract"
                    or definition.get("source") != "autokernel/_native_worker.py"
                    or definition.get("benchmark_required") is not False):
                raise ValueError("PR53 frozen held-out/contract identity changed")
            used.add(family)
            ref = record["reference_python_text"]
            p = build_prompt(ref)
            lock = {
                "named_native_contract": definition,
                "native_contracts_py_sha256": sha(module),
                "native_worker_py_sha256": sha(worker),
            }
            rows[split].append({
                "task_id": uid,
                "parent_task_id": record["parent_task_id"],
                "template_group_id": family,
                "reference_source": ref,
                "reference_sha256": sha(ref.encode()),
                "prompt": p,
                "prompt_sha256": sha(p.encode()),
                "evaluation_contract_sha256": sha(
                    json.dumps(lock, sort_keys=True).encode()),
            })
    if len(used) != 4:
        raise ValueError("PR53 expected four independent parents")
    counts = {k: len(rows[k]) for k in names}
    return {
        "schema_version": "pynova_modelnew_correctness_sft_delivery_v1",
        "manifest_sha256": sha(manifest_raw),
        "split_counts": counts,
        "split_sha256": {k: sha(raw[k]) for k in names},
        "verified_train_receipts_recorded": 1,
        "training_evidence_is_dataset_attested_not_reexecuted": True,
        "group_split_disjoint": True,
        "target_language_interface": TARGET,
        "checkpoint": {"model": MODEL, "revision": REVISION},
        "prompt_policy": "v47_prompt_B",
        "budget_target": {"train": 100, "dev": 20, "final": 50},
        "budget_met": False,
        "feasibility_only": True,
        "dataset_gpu_binary_provenance_must_be_audited_separately": True,
    }, rows

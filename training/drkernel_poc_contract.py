"""Strict Dataset-owned v1 manifest for a DrKernel-8B Triton SFT proof of concept.

CPU-only and read-only. Never loads, imports or executes upstream reference,
assistant target or generated code. Dataset owns correctness evidence and
case-by-case GPU evaluation; Training owns tokenization/model comparison.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from training.v47_generation_ab import ADVICE, MARKER, MODEL, REVISION, variant
from training.v47_sft_dataset import PROMPT

VERSION = "pynova_drkernel_sft_poc_dataset_v1"
TARGET = "triton_python_ModelNew"
SPLITS = ("train", "dev", "final")
MAX_BYTES = 128 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}\Z")
ID = re.compile(r"drkernel:[0-9]+(?::turn[0-9]+)?\Z")
GROUP = re.compile(r"[A-Za-z0-9][A-Za-z0-9_:.\-/]{0,150}\Z")
BUDGETS = {"train": (80, 120), "dev": (15, 25), "final": (40, 60)}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def regular(path: Path, maximum=MAX_BYTES) -> bytes:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError(f"Missing/symlinked/oversize dataset file: {path}")
    return path.read_bytes()


def relative_path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("Dataset file path not a safe POSIX relative path")
    pure = PurePosixPath(name)
    if pure.is_absolute() or any(p in (".", "..") for p in pure.parts):
        raise ValueError("Dataset path escape")
    root = root.resolve(strict=True)
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError("Dataset symlink/path escape")
    return path


def json_object(blob: bytes) -> dict:
    value = json.loads(blob, parse_constant=lambda value: (_ for _ in ()).throw(
        ValueError("Nonfinite JSON literal")))
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return value


def check_target(target: str) -> None:
    if not isinstance(target, str) or not 64 <= len(target) <= 120000:
        raise ValueError("Incomplete or invalid target source")
    # Exact Python source only: no Markdown fences, prose, or CUDA C++.
    tree = ast.parse(target)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "ModelNew"]
    if len(classes) != 1 or not any(
            isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            and m.name == "forward" for m in classes[0].body):
        raise ValueError("Target must define a unique ModelNew.forward")
    if "triton" not in target or not any(
            isinstance(node, ast.Attribute) and node.attr == "jit"
            for node in ast.walk(tree)):
        raise ValueError("Target must contain Triton JIT kernel Python")
    if "<<<" in target or "cuda_runtime.h" in target:
        raise ValueError("Native CUDA C++ is outside this experiment")


def build_prompt(reference: str) -> str:
    if not isinstance(reference, str) or not 100 <= len(reference) <= 65000:
        raise ValueError("Missing/oversize PyTorch reference")
    tree = ast.parse(reference)
    if not any(isinstance(node, ast.ClassDef) and node.name == "Model"
               and any(isinstance(fn, ast.FunctionDef) and fn.name == "forward"
                       for fn in node.body) for node in tree.body):
        raise ValueError("Expected PyTorch Model.forward reference")
    prompt = variant(PROMPT + reference, "B")
    if prompt.count(MARKER) != 1:
        raise ValueError("Reference prompt marker drift")
    return prompt


def load(root: Path, *, require_budget=False) -> tuple[dict, dict]:
    """Verify all three split identities, group separation and train evidence.

    This validates Dataset's receipt hashes and status fields, *not* raw GPU
    numerical evidence. Training cannot certify Dataset's correctness claims.
    """
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Dataset root is absent or symlinked")
    manifest_blob = regular(root / "manifest.json", 200_000)
    manifest = json_object(manifest_blob)
    if manifest.get("version") == "pynova_modelnew_correctness_sft_delivery_v1":
        from training.drkernel_poc_dataset53 import load_dataset53
        return load_dataset53(root, require_budget=require_budget)
    if (manifest.get("schema_version") != VERSION
            or manifest.get("owner") != "Dataset"
            or manifest.get("checkpoint") != {"model": MODEL, "revision": REVISION}
            or manifest.get("target_language_interface") != TARGET
            or manifest.get("prompt_policy") != "v47_prompt_B"
            or manifest.get("split_policy") != "parent_and_template_group_disjoint"
            or manifest.get("correctness_evidence_policy") != "dataset_verified_gpu_only"
            or set(manifest.get("splits", {})) != set(SPLITS)):
        raise ValueError("Unapproved Dataset manifest schema/provenance")

    rows = {}
    global_ids, parents, templates, source_hashes = set(), {}, {}, {}
    evidence_count = 0
    for split in SPLITS:
        entry = manifest["splits"][split]
        if (not isinstance(entry, dict)
                or set(entry) != {"file", "sha256", "count"}
                or entry["file"] != f"{split}.jsonl"
                or not isinstance(entry["sha256"], str)
                or not HEX.fullmatch(entry["sha256"])
                or type(entry["count"]) is not int or entry["count"] < 0):
            raise ValueError(f"Malformed split entry: {split}")
        blob = regular(relative_path(root, entry["file"]))
        if sha(blob) != entry["sha256"]:
            raise ValueError(f"Dataset split SHA changed: {split}")
        split_rows = []
        for line in blob.splitlines():
            rec = json_object(line)
            uid = rec.get("task_id")
            parent = rec.get("parent_task_id")
            template = rec.get("template_group_id")
            source = rec.get("reference_source")
            hash_source = rec.get("reference_sha256")
            if (not isinstance(uid, str) or not ID.fullmatch(uid)
                    or uid in global_ids
                    or not isinstance(parent, str) or not GROUP.fullmatch(parent)
                    or not isinstance(template, str) or not GROUP.fullmatch(template)
                    or type(source) is not str
                    or not isinstance(hash_source, str)
                    or sha(source.encode("utf-8")) != hash_source):
                raise ValueError(f"Malformed/duplicated reference identity: {uid!r}")
            global_ids.add(uid)
            for name, store, key in (
                    ("parent", parents, parent),
                    ("template", templates, template),
                    ("reference bytes", source_hashes, hash_source)):
                if key in store and store[key] != split:
                    raise ValueError(f"{name} leakage across Dataset splits: {key}")
                store[key] = split
            rec["prompt"] = build_prompt(source)
            rec["prompt_sha256"] = sha(rec["prompt"].encode("utf-8"))
            if split == "train":
                target = rec.get("target_source")
                if not isinstance(target, str) or sha(target.encode("utf-8")) != rec.get(
                        "target_sha256"):
                    raise ValueError("Training target SHA missing/mismatched")
                check_target(target)
                proof = rec.get("verification")
                if (not isinstance(proof, dict)
                        or proof.get("status") != "gpu_correctness_passed"
                        or proof.get("candidate_sha256") != rec["target_sha256"]
                        or proof.get("receipt_sha256") is None
                        or not isinstance(proof.get("receipt_sha256"), str)
                        or not HEX.fullmatch(proof["receipt_sha256"])):
                    raise ValueError("Missing Dataset GPU correctness evidence")
                receipt = json_object(regular(
                    relative_path(root, proof.get("receipt_file")), 2_000_000))
                if (sha(regular(relative_path(root, proof["receipt_file"]), 2_000_000))
                        != proof["receipt_sha256"]
                        or receipt.get("schema_version") != "pynova_dataset_gpu_target_receipt_v1"
                        or receipt.get("task_id") != uid
                        or receipt.get("candidate_sha256") != rec["target_sha256"]
                        or receipt.get("reference_sha256") != hash_source
                        or receipt.get("status") != "correctness_passed"
                        or type(receipt.get("tested_cases")) is not int
                        or receipt["tested_cases"] < 1
                        or receipt.get("failed_cases") != 0
                        or not all(isinstance(receipt.get(k), str)
                                   and HEX.fullmatch(receipt[k]) for k in
                                   ("trusted_contract_sha256", "approved_source_sha256",
                                    "worker_receipt_sha256"))):
                    raise ValueError("Dataset receipt not hash-bound or inconsistent")
                evidence_count += 1
            else:
                if ("target_source" in rec or "target_sha256" in rec
                        or "verification" in rec):
                    raise ValueError("Held-out task must contain no assistant target or training evidence")
                # Dataset owns the exact GPU test contract. Both model arms
                # must be evaluated against this same byte-pinned contract.
                name = rec.get("evaluation_contract_file")
                expected_sha = rec.get("evaluation_contract_sha256")
                if (not isinstance(expected_sha, str)
                        or not HEX.fullmatch(expected_sha)):
                    raise ValueError("Missing frozen held-out GPU contract SHA")
                raw_contract = regular(relative_path(root, name), 2_000_000)
                if sha(raw_contract) != expected_sha:
                    raise ValueError("Held-out GPU contract bytes changed")
                contract = json_object(raw_contract)
                if (contract.get("task_id") != uid
                        or contract.get("schema_version") !=
                        "pynova_dataset_gpu_eval_contract_v1"
                        or contract.get("reference_sha256") != hash_source
                        or contract.get("training_eligible") is not False):
                    raise ValueError("Wrong held-out task/correctness contract")
            split_rows.append(rec)
        if len(split_rows) != entry["count"]:
            raise ValueError(f"Manifest count mismatch: {split}")
        rows[split] = split_rows

    if require_budget and any(
            not lo <= len(rows[k]) <= hi for k, (lo, hi) in BUDGETS.items()):
        raise ValueError(
            "Missing planned ~100/~20/~50 Dataset cohort: " +
            ", ".join(f"{k}={len(rows[k])}" for k in SPLITS))
    return {
        "schema_version": VERSION, "manifest_sha256": sha(manifest_blob),
        "split_counts": {s: len(rows[s]) for s in SPLITS},
        "split_sha256": {s: manifest["splits"][s]["sha256"] for s in SPLITS},
        "verified_train_receipts_recorded": evidence_count,
        "training_evidence_is_dataset_attested_not_reexecuted": True,
        "group_split_disjoint": True,
        "target_language_interface": TARGET,
        "checkpoint": manifest["checkpoint"],
        "prompt_policy": manifest["prompt_policy"],
        "budget_target": {"train": 100, "dev": 20, "final": 50},
        "budget_met": all(lo <= len(rows[k]) <= hi
                          for k, (lo, hi) in BUDGETS.items()),
    }, rows


def tokenize_target(tokenizer, row: dict, max_tokens: int) -> dict:
    """No truncation, no padding, strictly assistant-only supervised labels."""
    prompt = [{"role": "user", "content": row["prompt"]}]
    full = prompt + [{"role": "assistant", "content": row["target_source"]}]
    prefix = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True)
    ids = tokenizer.apply_chat_template(
        full, tokenize=True, add_generation_prompt=False)
    if (not isinstance(prefix, list) or not isinstance(ids, list)
            or ids[:len(prefix)] != prefix):
        raise ValueError("Actual DrKernel chat template assistant boundary mismatch")
    n_target = len(ids) - len(prefix)
    if n_target < 16:
        raise ValueError("Incomplete target after chat template")
    if len(ids) > max_tokens:
        raise ValueError(
            f"Complete SFT sample {row['task_id']} needs {len(ids)} tokens "
            f"(prefix={len(prefix)}, target={n_target}); max={max_tokens}. "
            "No examples were silently truncated or dropped.")
    labels = [-100] * len(prefix) + ids[len(prefix):]
    if not (len(ids) == len(labels)
            and all(x == -100 for x in labels[:len(prefix)])
            and labels[len(prefix):] == ids[len(prefix):]
            and ids == prefix + labels[len(prefix):]):
        raise ValueError("Assistant-only masking invariant failed")
    return {
        "input_ids": ids, "labels": labels, "target_tokens": n_target,
        "prefix_tokens": len(prefix), "total_tokens": len(ids),
        "task_id": row["task_id"],
    }

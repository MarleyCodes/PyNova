"""Read-only verification for the Dataset-owned bulk Triton ModelNew SFT corpus.

No model download and no Python/Triton source import or execution.
Manifest and split files are immutable, hash-checked, task-ancestry-disjoint.
Upstream-reported solutions are valid *labeled provenance*, not local GPU proof.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from training.v47_generation_ab import MODEL, REVISION

SCHEMA = "pynova_triton_direct_sft_corpus_v2"
SPLITS = ("train", "dev", "final")
SOURCE_QUALITY = ("upstream_reported", "locally_gpu_verified")
INTERFACE = "triton_python_ModelNew"
HEX = re.compile(r"^[0-9a-f]{64}$")
MAX_LINE_BYTES = 500_000
MAX_SPLIT_BYTES = 2_000_000_000


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require_sha(s, label):
    if not isinstance(s, str) or HEX.fullmatch(s) is None:
        raise ValueError(f"{label}: invalid SHA256")
    return s


def plain(path: Path, max_bytes=MAX_SPLIT_BYTES):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > max_bytes:
        raise ValueError(f"Missing/symlink/oversize corpus: {path}")
    return path


def source_file(root: Path, filename: str) -> Path:
    if not isinstance(filename, str) or not filename or "\\" in filename:
        raise ValueError("Unsafe dataset filename")
    p = PurePosixPath(filename)
    if p.is_absolute() or any(part in (".", "..") for part in p.parts):
        raise ValueError("Corpus file escapes Dataset directory")
    base = Path(root).resolve(strict=True)
    path = base / filename
    if not path.resolve().is_relative_to(base):
        raise ValueError("Corpus symlink/path escape")
    return plain(path)


def file_sha(path):
    h = hashlib.sha256()
    with plain(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_manifest(root: Path):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Missing actual Dataset-owned corpus directory")
    path = source_file(root, "manifest.json")
    raw = plain(path, 250_000).read_bytes()
    m = json.loads(raw, parse_constant=lambda n: (_ for _ in ()).throw(
        ValueError("Nonfinite manifest JSON")))
    if not isinstance(m, dict):
        raise ValueError("Manifest must be a JSON object")
    if (m.get("schema_version") != SCHEMA or m.get("owner") != "Dataset"
            or m.get("objective") != "complete_direct_solution"
            or m.get("interface") != INTERFACE
            or m.get("split_policy") != "task_ancestry_disjoint"
            or m.get("checkpoint") != {"model": MODEL, "revision": REVISION}
            or set(m.get("splits", {})) != set(SPLITS)):
        raise ValueError("Wrong pinned Dataset bulk schema/model/interface")
    paths = {}
    for split in SPLITS:
        entry = m["splits"][split]
        if (not isinstance(entry, dict) or
                set(entry) != {"file", "sha256", "count"}
                or type(entry["count"]) is not int or entry["count"] < 1):
            raise ValueError(f"Malformed {split} source manifest")
        require_sha(entry["sha256"], f"{split} file")
        path = source_file(root, entry["file"])
        if file_sha(path) != entry["sha256"]:
            raise ValueError(f"{split} source file checksum mismatch")
        paths[split] = path
    return m, sha(raw), paths


def rows(path: Path):
    with plain(path).open("rb") as f:
        for line_number, line in enumerate(f, 1):
            if len(line) > MAX_LINE_BYTES:
                raise ValueError(f"Oversize corpus record {path}:{line_number}")
            if not line.endswith(b"\n"):
                raise ValueError(f"Missing JSONL newline {path}:{line_number}")
            try:
                item = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid JSONL {path}:{line_number}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected object {path}:{line_number}")
            yield item


def as_id(value, label):
    if not isinstance(value, str) or not 1 <= len(value) <= 250:
        raise ValueError(f"Missing/oversized {label}")
    return value


def validate_target(source: str) -> str:
    if not isinstance(source, str) or not 64 <= len(source) <= 200_000:
        raise ValueError("Missing/full Triton source too short/long")
    tree = ast.parse(source)
    models = [n for n in tree.body
              if isinstance(n, ast.ClassDef) and n.name == "ModelNew"]
    if len(models) != 1 or not any(
        isinstance(n, ast.FunctionDef) and n.name == "forward"
        for n in models[0].body
    ):
        raise ValueError("Full solution must define one ModelNew.forward")
    jit = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute)
           and n.attr == "jit"]
    if "triton" not in source or not jit:
        raise ValueError("Full target requires Triton JIT, not raw C++")
    return sha(source.encode("utf-8"))


def check_record(row: dict, split: str):
    task = as_id(row.get("task_id"), "task_id")
    parent = as_id(row.get("task_ancestry_id"), "task_ancestry_id")
    groups = row.get("ancestry_groups")
    if not isinstance(groups, list) or not groups or len(groups) > 100:
        raise ValueError(f"Missing ancestry_groups: {task}")
    groups = [as_id(s, "ancestry group") for s in groups]
    if len(set(groups)) != len(groups) or parent not in groups:
        raise ValueError(f"Ancestry must include parent ID exactly once: {task}")
    source = as_id(row.get("source_dataset"), "source_dataset")
    source_rev = as_id(row.get("source_revision"), "source_revision")
    if split == "train":
        pair = as_id(row.get("pair_id"), "pair_id")
        quality = row.get("label_quality")
        if quality not in SOURCE_QUALITY:
            raise ValueError(f"Unknown label quality: {task}")
        if quality == "locally_gpu_verified":
            require_sha(row.get("evidence_sha256"), "local GPU evidence")
        messages = row.get("messages")
        if (not isinstance(messages, list) or len(messages) != 2
                or [m.get("role") for m in messages if isinstance(m, dict)]
                != ["user", "assistant"]):
            raise ValueError(f"Expected one complete user/assistant pair: {task}")
        prompt, target = [m["content"] for m in messages]
        if (not isinstance(prompt, str) or len(prompt) < 20
                or not isinstance(target, str)):
            raise ValueError(f"Empty prompt or target: {task}")
        digest = validate_target(target)
        if digest != require_sha(row.get("target_sha256"), "target"):
            raise ValueError(f"Full target SHA changed: {task}")
        return dict(task_id=task, pair_id=pair, ancestry=groups,
                    source=source, quality=quality, target_sha=digest)
    if row.get("messages") is not None or row.get("target_sha256") is not None:
        raise ValueError(f"Heldout contains target text: {task}")
    if not isinstance(row.get("prompt"), str) or len(row["prompt"]) < 20:
        raise ValueError(f"Heldout prompt missing: {task}")
    if (row.get("evaluation_overlap_checked") is not True
            or "makora" in source.lower() or "kernelbench" in source.lower()):
        raise ValueError("Heldout overlap not certified; Makora/KernelBench is not unseen evaluation")
    return dict(task_id=task, ancestry=groups, source=source)


def audit(root: Path):
    manifest, manifest_sha, paths = load_manifest(root)
    group_owners = {}
    pair_ids = set()
    task_parents = {s: set() for s in SPLITS}
    split_counts = {}
    source_breakdown = {s: Counter() for s in SPLITS}
    quality = Counter()
    targets = set()
    duplicate_targets = 0
    for split in SPLITS:
        count = 0
        for row in rows(paths[split]):
            info = check_record(row, split)
            for g in info["ancestry"]:
                other = group_owners.setdefault(g, split)
                if other != split:
                    raise ValueError(f"TRAIN/DEV/FINAL task ancestry leakage: {g}")
            task_parents[split].add(row["task_ancestry_id"])
            source_breakdown[split][info["source"]] += 1
            if split == "train":
                pair_id = info["pair_id"]
                if pair_id in pair_ids:
                    raise ValueError(f"Duplicated train pair_id: {pair_id}")
                pair_ids.add(pair_id)
                quality[info["quality"]] += 1
                if info["target_sha"] in targets:
                    duplicate_targets += 1
                else:
                    targets.add(info["target_sha"])
            count += 1
        if count != manifest["splits"][split]["count"]:
            raise ValueError(f"Manifest row count changed for {split}")
        split_counts[split] = count
    return {
        "schema_version": "pynova_triton_bulk_trainer_audit_v1",
        "dataset_manifest_sha256": manifest_sha,
        "dataset_schema_version": SCHEMA,
        "split_file_sha256": {s: manifest["splits"][s]["sha256"] for s in SPLITS},
        "split_rows": split_counts,
        "split_unique_task_ancestors": {s: len(task_parents[s]) for s in SPLITS},
        "train_unique_pairs": len(pair_ids),
        "train_unique_target_sources": len(targets),
        "train_duplicate_target_source_rows": duplicate_targets,
        "source_counts_by_split": {s: dict(source_breakdown[s]) for s in SPLITS},
        "train_label_quality": dict(quality),
        "upstream_reported_is_not_locally_gpu_verified": True,
        "coldstart_model_prior_exposure_possible": True,
        "no_generated_kernel_executed": True,
        "train_file": str(paths["train"]),
        "dev_file": str(paths["dev"]),
        "final_file": str(paths["final"]),
    }

"""Read-only consistency audit of v52 trusted-only RTX 5080 preflight receipts.

Verifies pinned source-contract identity and all declared fixture IDs against
manifest/events/summary digests and structural fields. Does not run torch,
reference sources, candidates, or any GPU benchmark. This is *not* independent
numerical oracle reproduction and cannot authorize candidate execution.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from .v52_trusted_oracle_preflight import (
    DRAFT_CONTRACT_SHA, PACKET_SHA, SELECTION_SHA, load_contract,
    strict_read,
)

HEX64 = re.compile(r"^[0-9a-f]{64}$")
SUMMARY_VERSION = "pynova_v52_oracle_preflight_draft_summary_v1"
MANIFEST_VERSION = "pynova_v52_oracle_preflight_draft_v1"


def digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit(spec_path: Path, evidence_dir: Path,
          expected_summary_sha256: str | None = None) -> dict:
    spec, contract_sha = load_contract(spec_path)
    require(contract_sha == DRAFT_CONTRACT_SHA, "Contract differs from pinned v52 draft")
    directory = Path(evidence_dir)
    require(directory.is_dir() and not directory.is_symlink(), "Invalid evidence directory")
    raw_manifest = strict_read(directory / "manifest.json")
    raw_events = strict_read(directory / "events.jsonl")
    raw_summary = strict_read(directory / "summary.json")
    manifest = json.loads(raw_manifest)
    summary = json.loads(raw_summary)
    if expected_summary_sha256 is not None:
        require(bool(HEX64.fullmatch(expected_summary_sha256))
                and digest(raw_summary) == expected_summary_sha256,
                "Operator-reported summary SHA-256 differs from evidence")
    require(isinstance(manifest, dict) and isinstance(summary, dict),
            "Manifest or summary is not a JSON object")
    require(manifest.get("schema_version") == MANIFEST_VERSION, "Unexpected manifest schema")
    require(summary.get("schema_version") == SUMMARY_VERSION, "Unexpected summary schema")
    require(manifest.get("contract_sha256") == contract_sha,
            "Manifest contract SHA mismatch")
    require(manifest.get("selection_sha256") == SELECTION_SHA,
            "Manifest selection SHA mismatch")
    require(manifest.get("source_packet_sha256") == PACKET_SHA,
            "Manifest source-packet SHA mismatch")
    require(manifest.get("device") == "cuda", "Not a CUDA preflight")
    require(manifest.get("gpu_compute_capability") == [12, 0]
            and "RTX 5080" in str(manifest.get("gpu_name")),
            "Unexpected GPU/compute capability")
    require(isinstance(manifest.get("torch_version"), str)
            and manifest["torch_version"].startswith("2.7.1+cu128"),
            "Unexpected trusted-oracle PyTorch build")
    require(manifest.get("total_cases") == 64 and summary.get("total_cases") == 64,
            "Case count not 64")
    for k in ("candidate_executed", "benchmark_executed", "training_eligible"):
        require(manifest.get(k) is False and summary.get(k) is False,
                f"Unsafe execution or training flag: {k}")
    require(manifest.get("source_code_executed") is False
            and summary.get("source_executed") is False,
            "Original reference source was not marked inert")
    require(summary.get("contract_frozen") is False
            and summary.get("status") == "review_required_not_authorized_for_candidate_execution",
            "Contract prematurely frozen or wrong status")
    require(summary.get("manifest_sha256") == digest(raw_manifest)
            and summary.get("events_sha256") == digest(raw_events)
            and summary.get("contract_sha256") == contract_sha,
            "Stored SHA digest chain mismatch")
    require(summary.get("trusted_oracle_passed") == 64
            and summary.get("trusted_oracle_failed") == 0,
            "Trusted preflight failed or summary claims mismatch")

    expected = {case["case_id"]: (task, case)
                for task in spec["tasks"] for case in task["cases"]}
    require(len(expected) == 64, "Duplicate case IDs in contract")
    actual = {}
    for n, line in enumerate(raw_events.splitlines(), 1):
        require(bool(line.strip()), f"Blank event line {n}")
        event = json.loads(line)
        require(isinstance(event, dict), f"Invalid event object on line {n}")
        cid = event.get("case_id")
        require(isinstance(cid, str) and cid in expected and cid not in actual,
                f"Missing, duplicate or unknown event ID: {cid!r}")
        task, case = expected[cid]
        uid = task["task_id"]
        require(event.get("task_id") == uid
                and event.get("status") == "trusted_oracle_passed"
                and event.get("dtype") == case["dtype"]
                and event.get("layout") == case["layout"]
                and event.get("shape") == case["shape"],
                f"Event fixture identity changed: {cid}")
        require(event.get("output_shape") == case["shape"]
                and event.get("output_dtype") == (
                    "torch.bool" if uid == "drkernel:7968"
                    else "torch." + case["dtype"]),
                f"Unexpected output type or shape: {cid}")
        stride = event.get("input_stride")
        require(isinstance(stride, list) and len(stride) == len(case["shape"])
                and all(type(v) is int and v >= 0 for v in stride),
                f"Invalid input stride: {cid}")
        if case["layout"] == "last_stride2":
            require(stride[-1] == 2, f"Declared last_stride2 not materialized: {cid}")
        for field in ("input_sha256", "output_sha256"):
            require(isinstance(event.get(field), str)
                    and bool(HEX64.fullmatch(event[field])),
                    f"Missing/invalid {field}: {cid}")
        counts = []
        for key in ("output_nan_count", "output_posinf_count", "output_neginf_count"):
            count = event.get(key)
            require(type(count) is int and count >= 0,
                    f"Invalid output nonfinite count: {cid}")
            counts.append(count)
        numel = math.prod(case["shape"])
        require(sum(counts) <= numel, f"More nonfinites than tensor elements: {cid}")
        if uid == "drkernel:7968":
            require(sum(counts) == 0, "Boolean tensor has nonfinite output")
        require(event.get("input_mutated") is False
                and event.get("candidate_executed") is False
                and event.get("benchmark_executed") is False
                and event.get("training_eligible") is False,
                f"Invalid safety flag: {cid}")
        actual[cid] = event

    require(set(actual) == set(expected), "Incomplete fixture evidence")
    counts = Counter(e["task_id"] for e in actual.values())
    require(set(counts) == {t["task_id"] for t in spec["tasks"]}
            and all(v == 16 for v in counts.values()),
            "Wrong per-task case count")
    return {
        "status": "trusted_only_receipt_consistent_not_numerically_reproduced",
        "contract_sha256": contract_sha,
        "manifest_sha256": digest(raw_manifest),
        "events_sha256": digest(raw_events),
        "summary_sha256": digest(raw_summary),
        "device": manifest["device"],
        "torch_version": manifest["torch_version"],
        "gpu": manifest["gpu_name"],
        "gpu_compute_capability": manifest["gpu_compute_capability"],
        "n_events": len(actual),
        "passed_by_task": dict(sorted(counts.items())),
        "candidate_executed": False,
        "benchmark_executed": False,
        "training_eligible": False,
        "contract_frozen": False,
        "numerical_independent_replication": False,
        "candidate_execution_authorized": False,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contracts", required=True, type=Path)
    p.add_argument("--evidence", required=True, type=Path)
    p.add_argument("--expected-summary-sha256", default=None)
    args = p.parse_args(argv)
    print(json.dumps(audit(args.contracts, args.evidence,
                           args.expected_summary_sha256), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

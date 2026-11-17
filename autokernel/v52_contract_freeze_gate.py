"""Versioned v52 CUDA source-fixture freeze gate, never a candidate executor.

Only handwritten trusted PyTorch oracles are re-executed. Original Dr. Kernel
source and generated code remain inert data. A freeze receipt authorizes
generation of inert text, not the execution, benchmarking or SFT labeling
of any generated implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from .v52_preflight_receipt_audit import audit
from .v52_trusted_oracle_preflight import (
    DRAFT_CONTRACT_SHA, make_input, run_one, strict_read,
    trusted_forward, load_contract, verify_packet,
)

EXPECTED_SENSITIVITY_SHA = (
    "7edd6f317859e7a91b7d14b6314f3ed8169ded68632d4bcf5f6845eea4d93d6d"
)
EXPECTED_SUMMARY_SHA = (
    "a1294ed93fc8fac5d1c3827cd1b1311380df95bf6547619491f800799ecdcc80"
)
EXPECTED_MANIFEST_SHA = (
    "a9c1e9f5a77820c0ae57acc7a7023f10db6dd438d297a4ed4f882f15fac84aeb"
)
EXPECTED_EVENTS_SHA = (
    "86001445c634bb5f3f297aabe844ce6306aae7c5ef1ce0a23e0ce1ab77fa0683"
)
EXPECTED_MUTANT_REJECTIONS = {
    "drkernel:6016": {"single_tanh": 13},
    "drkernel:8430": {"subtraction_omitted": 10},
    "drkernel:7968": {"inclusive_thresholds": 8},
    "drkernel:270": {"gelu_omitted": 10, "approximate_tanh_gelu": 4},
}
EXPECTED_CASES = 64


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def validate_sensitivity(spec: dict, report: dict) -> dict:
    """Pure, fail-closed check of pinned operator-reported sensitivity findings."""
    require(isinstance(report, dict)
            and report.get("schema_version") == "v52_numerical_sensitivity_review_v1",
            "Unexpected sensitivity schema")
    for key in ("reference_source_executed", "generated_candidate_executed",
                "benchmark_executed", "training_eligible", "contract_frozen"):
        require(report.get(key) is False, f"Unexpected execution/status flag {key}")
    require(report.get("contract_sha256") == DRAFT_CONTRACT_SHA,
            "Sensitivity contract identity drift")
    require(report.get("torch_version") == "2.7.1+cu128"
            and "RTX 5080" in str(report.get("gpu")),
            "Sensitivity platform identity drift")
    require(isinstance(report.get("cases"), list)
            and len(report["cases"]) == EXPECTED_CASES,
            "Sensitivity must contain all 64 cases")
    lookup = {case["case_id"]: (t, case)
              for t in spec["tasks"] for case in t["cases"]}
    require(len(lookup) == EXPECTED_CASES, "Contract case identities not unique")
    observed = set()
    failures = []
    mutant_rejections = {
        uid: {name: 0 for name in mutations}
        for uid, mutations in EXPECTED_MUTANT_REJECTIONS.items()
    }
    for row in report["cases"]:
        require(isinstance(row, dict), "Sensitivity row must be object")
        cid = row.get("case_id")
        require(isinstance(cid, str) and cid in lookup and cid not in observed,
                f"Unknown or duplicate sensitivity case: {cid!r}")
        observed.add(cid)
        task, case = lookup[cid]
        uid = task["task_id"]
        require(row.get("task_id") == uid and row.get("dtype") == case["dtype"],
                f"Modified sensitivity case identity: {cid}")
        agreement = row.get("cpu_cuda_agreement")
        require(isinstance(agreement, dict), f"Missing CPU/CUDA agreement: {cid}")
        nm = agreement.get("nonfinite_mismatches")
        mm = agreement.get("mismatches")
        require(type(mm) is int and mm >= 0 and type(nm) is int and 0 <= nm <= mm,
                f"Invalid comparison counts: {cid}")
        if mm:
            failures.append((cid, mm, nm, agreement.get("max_abs_error")))
        mutants = row.get("negative_controls")
        require(isinstance(mutants, dict)
                and set(mutants) == set(EXPECTED_MUTANT_REJECTIONS[uid]),
                f"Unexpected mutant set: {cid}")
        for name, outcome in mutants.items():
            value = outcome.get("mismatches") if isinstance(outcome, dict) else None
            require(type(value) is int and value >= 0,
                    f"Invalid mutant result: {cid}/{name}")
            mutant_rejections[uid][name] += bool(value)
    require(observed == set(lookup), "Missing sensitivity case")
    require(failures == [("270-07", 1, 1, 0.0)],
            f"Unreviewed CPU/CUDA difference: {failures}")
    require(mutant_rejections == EXPECTED_MUTANT_REJECTIONS,
            "Negative-control detection counts diverged")
    # No claim that these five controls prove completeness.
    return {"cpu_cuda_disagreements": failures,
            "mutant_rejections_by_task": mutant_rejections}


def freeze(contracts: Path, packet: Path, evidence: Path,
           sensitivity: Path, output: Path) -> dict:
    spec, contract_sha = load_contract(contracts)
    require(contract_sha == DRAFT_CONTRACT_SHA, "Draft SHA drift")
    packet_sha = verify_packet(packet, spec)
    receipt = audit(contracts, evidence, EXPECTED_SUMMARY_SHA)
    require(receipt["manifest_sha256"] == EXPECTED_MANIFEST_SHA
            and receipt["events_sha256"] == EXPECTED_EVENTS_SHA
            and receipt["summary_sha256"] == EXPECTED_SUMMARY_SHA,
            "Operator receipt identity drift")
    raw = strict_read(sensitivity)
    require(sha(raw) == EXPECTED_SENSITIVITY_SHA, "Sensitivity report SHA drift")
    review = validate_sensitivity(spec, json.loads(raw))

    # Independently re-run *the same handwritten trusted CUDA oracle* to
    # reconcile all 64 stored per-case input/output hashes. This is not an
    # independent semantic implementation or candidate evaluation.
    import torch
    require(torch.__version__ == "2.7.1+cu128", "PyTorch build not pinned")
    require(torch.cuda.is_available()
            and torch.cuda.get_device_capability(0) == (12, 0)
            and "RTX 5080" in torch.cuda.get_device_name(0),
            "Unexpected CUDA platform")

    stored = {}
    for line in strict_read(evidence / "events.jsonl").splitlines():
        event = json.loads(line)
        stored[event["case_id"]] = event
    require(len(stored) == EXPECTED_CASES, "GPU event IDs incomplete")
    for task in spec["tasks"]:
        for case in task["cases"]:
            cid = case["case_id"]
            replay = run_one(torch, task, case, "cuda")
            original = stored[cid]
            for field in ("task_id", "case_id", "dtype", "layout", "shape",
                          "input_stride", "input_sha256", "output_dtype",
                          "output_shape", "output_sha256", "output_nan_count",
                          "output_posinf_count", "output_neginf_count"):
                require(replay.get(field) == original.get(field),
                        f"CUDA trusted-oracle receipt changed: {cid}/{field}")

    # Nail down the platform-specific exception with an explicit repro.
    task270 = next(t for t in spec["tasks"]
                   if t["task_id"] == "drkernel:270")
    case270 = next(c for c in task270["cases"]
                   if c["case_id"] == "270-07")
    with torch.inference_mode():
        cpu_x = make_input(torch, case270, "cpu")
        gpu_x = make_input(torch, case270, "cuda")
        require(math.isinf(cpu_x[1].item()) and cpu_x[1].item() > 0,
                "GELU exceptional fixture input drift")
        cpu_y = trusted_forward(torch, "drkernel:270", cpu_x)[1].item()
        gpu_y = trusted_forward(torch, "drkernel:270", gpu_x)[1].item()
        torch.cuda.synchronize()
    require(math.isnan(cpu_y)
            and math.isinf(gpu_y) and gpu_y > 0,
            "Pinned GELU CPU/CUDA exceptional-value behavior not reproduced")

    record = {
        "schema_version": "pynova_v52_frozen_cuda_source_fixture_contract_v1",
        "status": "source_fixture_and_comparator_policy_frozen",
        "selection_origin": "train_only_v52_twelve_task_cohort",
        "task_ids": [t["task_id"] for t in spec["tasks"]],
        "source_sha256_by_task": {
            t["task_id"]: t["source_reference_sha256"] for t in spec["tasks"]
        },
        "constructor_args_by_task": {
            t["task_id"]: t["constructor_args"] for t in spec["tasks"]
        },
        "original_draft_contract_sha256": contract_sha,
        "source_packet_sha256": packet_sha,
        "trusted_oracle_gpu_manifest_sha256": receipt["manifest_sha256"],
        "trusted_oracle_gpu_events_sha256": receipt["events_sha256"],
        "trusted_oracle_gpu_summary_sha256": receipt["summary_sha256"],
        "numerical_sensitivity_report_sha256": EXPECTED_SENSITIVITY_SHA,
        "fixed_case_ids": [c["case_id"] for t in spec["tasks"]
                           for c in t["cases"]],
        "n_fixed_cases": EXPECTED_CASES,
        "cases_per_task": 16,
        "oracle": {
            "authoritative_device": "cuda",
            "framework": "torch",
            "torch_build": torch.__version__,
            "gpu": torch.cuda.get_device_name(0),
            "compute_capability": [12, 0],
            "implementation": "trusted handwritten PyTorch operations only",
            "source_code_imported_or_executed": False,
            "exception_case": {
                "case_id": "270-07",
                "input": "positive_inf_float32",
                "expected_cuda_output": "+inf",
                "diagnostic_cpu_output": "nan",
                "cpu_cuda_divergence_is_not_candidate_failure": True,
            },
        },
        "comparison_policy": {
            "reference": "same-device CUDA trusted PyTorch output",
            "require_exact_output_structure_dtype_shape_device": True,
            "require_no_input_mutation": True,
            "bool": "exact logical equality",
            "floating": "finite abs(actual-reference) <= atol + rtol*abs(reference)",
            "floating_atol_rtol": {
                t["task_id"]: t["comparison_atol_rtol"] for t in spec["tasks"]
            },
            "nan_mask": "exact equality",
            "positive_inf_mask": "exact equality",
            "negative_inf_mask": "exact equality",
            "signed_zero": "sign bit not constrained by this v1 comparator",
            "nonfinite_checks_not_relaxed_by_tolerance": True,
        },
        "negative_control_evidence": review["mutant_rejections_by_task"],
        "negative_controls_are_not_completeness_proof": True,
        "trusted_gpu_replay_events_reconciled": EXPECTED_CASES,
        "draft_spec_unchanged": True,
        "contract_frozen": True,
        "reference_source_executed": False,
        "candidate_generated": False,
        "candidate_executed": False,
        "candidate_execution_authorized": False,
        "benchmark_executed": False,
        "sft_training_eligible": False,
        "evaluator_implementation_and_isolated_approval_separate": True,
    }
    output = Path(output)
    require(not output.exists() and not output.is_symlink(),
            "Freeze receipt already exists; immutable output required")
    require(output.parent.is_dir(), "Freeze receipt parent directory missing")
    serialized = (json.dumps(record, indent=2, sort_keys=True,
                             allow_nan=False) + "\n").encode("utf-8")
    with output.open("xb") as handle:
        handle.write(serialized)
    return {
        "status": "frozen_source_fixtures_only_not_candidate_evaluator",
        "receipt": str(output), "receipt_sha256": sha(serialized),
        "contract_sha256": contract_sha,
        "gpu_trusted_events_reproduced": EXPECTED_CASES,
        "cpu_cuda_exception": "270-07: +inf -> CPU NaN / CUDA +inf",
        "negative_controls": review["mutant_rejections_by_task"],
        "candidate_execution_authorized": False,
        "sft_training_eligible": False,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contracts", type=Path, required=True)
    p.add_argument("--packet", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--sensitivity", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(freeze(args.contracts, args.packet, args.evidence,
                            args.sensitivity, args.output),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

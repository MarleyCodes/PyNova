"""Pure fixture-freeze validation tests; no source or candidate code execution."""
import copy
from pathlib import Path

import pytest

from autokernel.v52_contract_freeze_gate import (
    EXPECTED_MUTANT_REJECTIONS, validate_sensitivity,
)
from autokernel.v52_trusted_oracle_preflight import load_contract

CONTRACT = Path("docs/research/v52/trusted-contracts-draft-v1.json")


def fake_sensitivity():
    spec, digest = load_contract(CONTRACT)
    result = {
        "schema_version": "v52_numerical_sensitivity_review_v1",
        "contract_sha256": digest,
        "torch_version": "2.7.1+cu128",
        "gpu": "NVIDIA GeForce RTX 5080",
        "reference_source_executed": False,
        "generated_candidate_executed": False,
        "benchmark_executed": False, "training_eligible": False,
        "contract_frozen": False,
        "cases": [],
    }
    for task in spec["tasks"]:
        uid = task["task_id"]
        for idx, case in enumerate(task["cases"]):
            cid = case["case_id"]
            bad = cid == "270-07"
            row = {
                "task_id": uid, "case_id": cid, "dtype": case["dtype"],
                "cpu_cuda_agreement": {
                    "mismatches": int(bad),
                    "nonfinite_mismatches": int(bad),
                    "max_abs_error": 0.0 if bad else None,
                },
                "negative_controls": {
                    name: {"mismatches": int(idx < n)}
                    for name, n in EXPECTED_MUTANT_REJECTIONS[uid].items()
                },
            }
            result["cases"].append(row)
    return spec, result


def test_valid_structural_sensitivity():
    spec, report = fake_sensitivity()
    checked = validate_sensitivity(spec, report)
    assert checked["cpu_cuda_disagreements"] == [("270-07", 1, 1, 0.0)]
    assert checked["mutant_rejections_by_task"] == EXPECTED_MUTANT_REJECTIONS


def test_additional_cpu_cuda_disagreement_rejected():
    spec, report = fake_sensitivity()
    report["cases"][0]["cpu_cuda_agreement"]["mismatches"] = 1
    with pytest.raises(ValueError, match="Unreviewed CPU/CUDA difference"):
        validate_sensitivity(spec, report)


def test_missing_mutant_detection_rejected():
    spec, report = fake_sensitivity()
    row = next(r for r in report["cases"] if r["task_id"] == "drkernel:270")
    row["negative_controls"]["approximate_tanh_gelu"]["mismatches"] = 0
    with pytest.raises(ValueError, match="Negative-control detection"):
        validate_sensitivity(spec, report)


def test_duplicate_case_rejected():
    spec, report = fake_sensitivity()
    report["cases"][1]["case_id"] = report["cases"][0]["case_id"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_sensitivity(spec, report)


def test_candidate_execution_claim_rejected():
    spec, report = fake_sensitivity()
    report["generated_candidate_executed"] = True
    with pytest.raises(ValueError, match="execution/status"):
        validate_sensitivity(spec, report)

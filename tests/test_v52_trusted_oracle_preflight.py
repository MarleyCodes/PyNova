"""Draft v52 contract tests: handwritten trusted operators only; no source imports."""
import copy
import json
from pathlib import Path

import pytest

from autokernel.v52_trusted_oracle_preflight import (
    ARGS, TRUSTED_SOURCES, load_contract, make_input, preflight,
    run_one, trusted_forward, verify_packet,
)

CONTRACT = Path(__file__).resolve().parents[1] / "docs/research/v52/trusted-contracts-draft-v1.json"


def test_contract_has_exact_pinned_train_sources_and_64_distinct_cases():
    spec, digest = load_contract(CONTRACT)
    assert len(digest) == 64
    assert set(t["task_id"] for t in spec["tasks"]) == set(TRUSTED_SOURCES)
    assert len({c["case_id"] for t in spec["tasks"] for c in t["cases"]}) == 64
    assert not spec["training_eligible"]
    assert not spec["source_execution"]
    assert not spec["candidate_execution"]
    assert not spec["performance_benchmark"]


def test_invalid_reference_sha_rejected(tmp_path):
    spec = json.loads(CONTRACT.read_text())
    spec["tasks"][0]["source_reference_sha256"] = "0"*64
    target = tmp_path / "bad.json"
    target.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Task contract"):
        load_contract(target)


def test_duplicate_case_or_reseed_rejected(tmp_path):
    spec = json.loads(CONTRACT.read_text())
    spec["tasks"][0]["cases"][1]["case_id"] = spec["tasks"][0]["cases"][0]["case_id"]
    target = tmp_path / "duplicate.json"
    target.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Malformed or reseeded"):
        load_contract(target)
    spec = json.loads(CONTRACT.read_text())
    spec["tasks"][0]["cases"][0]["seed"] += 1
    target.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Malformed or reseeded"):
        load_contract(target)


def test_cannot_promote_draft_to_frozen_without_new_protocol(tmp_path):
    spec = json.loads(CONTRACT.read_text())
    spec["review_state"] = "frozen"
    target = tmp_path / "bad_status.json"
    target.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="provenance"):
        load_contract(target)


def test_packet_must_match_pinned_archive(tmp_path):
    spec, _ = load_contract(CONTRACT)
    target = tmp_path / "fake.zip"
    target.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="archive SHA-256"):
        verify_packet(target, spec)


def test_source_packet_is_not_needed_for_synthetic_cpu_oracle_cases():
    torch = pytest.importorskip("torch")
    spec, _ = load_contract(CONTRACT)
    for task in spec["tasks"]:
        for case in task["cases"]:
            result = run_one(torch, task, case, "cpu")
            assert result["status"] == "trusted_oracle_passed"
            assert not result["candidate_executed"]
            assert not result["input_mutated"]


def test_boolean_output_and_false_branch_and_nan():
    torch = pytest.importorskip("torch")
    x = torch.tensor([0.5, 0.7, 0.8, -1.0, float("nan"), float("inf")])
    y = trusted_forward(torch, "drkernel:7968", x)
    assert y.dtype == torch.bool and y.tolist() == [False, True, False, False, False, False]
    z = trusted_forward(torch, "drkernel:8430", x)
    assert z[0] == 0 and z[1] == pytest.approx(0.2)
    assert z[2] == pytest.approx(0.3)
    assert z[3] == 0 and z[4] == 0 and torch.isinf(z[5])


def test_strided_and_scalar_inputs_preserved():
    torch = pytest.importorskip("torch")
    spec, _ = load_contract(CONTRACT)
    sample = spec["tasks"][0]["cases"][3]
    x = make_input(torch, sample, "cpu")
    assert x.stride(-1) == 2
    scalar = spec["tasks"][0]["cases"][10]
    assert make_input(torch, scalar, "cpu").shape == torch.Size([])


def test_no_output_overwrite_even_when_inputs_valid(tmp_path):
    spec, _ = load_contract(CONTRACT)
    with pytest.raises(ValueError, match="Missing, symlinked or oversized"):
        preflight(CONTRACT, tmp_path / "absent.zip", tmp_path / "result", "cpu")
    assert not (tmp_path / "result").exists()

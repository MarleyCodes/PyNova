"""Versioned paired profiles and offline policy: no GPU or generated-code execution."""

import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autokernel.__main__ import run
from autokernel.approval import approve, inspect
from autokernel.paired_runner import _paired_command, _parse_paired_result, RunnerError
from autokernel.records import append_jsonl
from autokernel.paired_stats import ROUNDS
from autokernel.shape_policy import PolicyError, fit, validate_held_out, width_bucket
from autokernel.task_catalog import (
    SUM_TASK, EVALUATIONS, EVALUATION_VERSION, PAIRED_PROFILE_VERSION,
    REDUCTION_TRAIN_PROFILE, REDUCTION_VALIDATION_PROFILE, paired_benchmark_profile,
)
from autokernel.warp_sweep import generate_sweep

SOURCE = """import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x, stride0, stride1, y, n_rows, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    values = tl.load(x + row * stride0 + cols * stride1,
                     mask=cols < n_cols, other=0.0)
    total = tl.sum(values, axis=0)
    tl.store(y + row, total, mask=row < n_rows)

def candidate(x):
    n_rows, n_cols = x.shape
    if n_rows == 0:
        return torch.empty((0,), dtype=torch.float32, device=x.device)
    y = torch.empty(n_rows, dtype=torch.float32, device=x.device)
    block = triton.next_power_of_2(n_cols)
    kernel[(n_rows,)](x, x.stride(0), x.stride(1), y, n_rows, n_cols,
                      block, num_warps=8)
    return y
"""
IMAGE = "sha256:" + "b" * 64


def make_rounds(speedup=1.05):
    rows = []
    for i in range(ROUNDS):
        order = (["parent", "child", "child", "parent"] if i % 2 == 0 else
                 ["child", "parent", "parent", "child"])
        rows.append({"order": order,
                     "timings_us": [10.0 if label == "parent" else 10.0 / speedup
                                    for label in order]})
    return rows


def worker_result(left_hash, right_hash, profile, ratio=1.05):
    shapes, version = paired_benchmark_profile(SUM_TASK, profile)
    return {
        "task_id": SUM_TASK,
        "parent_sha256": left_hash,
        "child_sha256": right_hash,
        "status": "evaluated",
        "evaluation_version": EVALUATION_VERSION,
        "benchmark_profile": profile,
        "benchmark_profile_version": version,
        "correctness": {"passed": True, "tests_passed": {"parent": 40, "child": 40}},
        "benchmarks": [
            {"input_size": shape[0] * shape[1],
             "input_shape": list(shape), "dtype": "float32",
             "paired_rounds": make_rounds(ratio)}
            for shape in shapes
        ],
    }


def make_approved_siblings(root):
    args = SimpleNamespace(task=SUM_TASK, runs_dir=root / "runs", model="mock",
                           timeout=1, seed=None, max_attempts=1,
                           benchmark_trusted_fixture=False)
    with contextlib.redirect_stdout(io.StringIO()):
        assert run(args, request=Mock(return_value=SOURCE)) == 0
    original, = args.runs_dir.iterdir()
    detail = inspect(original)
    approve(original, expected_sha256=detail["sha256"], reviewed=True)
    # Only the test fixture claims GPU evaluation. The tests never execute kernels.
    shapes = EVALUATIONS[SUM_TASK].benchmark_shapes
    append_jsonl(original / "experiment_records.jsonl", {
        "record_type": "reviewed_container_candidate_evaluation",
        "run_id": original.name, "task_id": SUM_TASK,
        "source_kind": "model_generated", "source_sha256": detail["sha256"],
        "candidate_evaluated": True, "status": "evaluated",
        "evaluation_version": EVALUATION_VERSION,
        "correctness": {"passed": True, "tests_passed": 20},
        "benchmarks": [
            {"input_shape": list(shape), "input_size": shape[0]*shape[1],
             "dtype": "float32",
             "raw_timings_us": {"compiled": [10.0]*5, "candidate": [9.0]*5},
             "median_us": {"compiled": 10.0, "candidate": 9.0},
             "speedup_vs_compiled": 10/9}
            for shape in shapes
        ],
    })
    with contextlib.redirect_stdout(io.StringIO()):
        manifest = generate_sweep(
            original, runs_dir=root / "runs", sweeps_dir=root / "sweeps",
            warps=(2, 4))
    proposed = {r["warps"]: Path(r["run_dir"]) for r in manifest["proposals"]}
    for folder in proposed.values():
        d = inspect(folder)
        approve(folder, expected_sha256=d["sha256"], reviewed=True)
    return original, proposed[4], proposed[2]


def append_session(reference, candidate, profile, i, *, ratio_for_shape):
    ref = inspect(reference)
    child = inspect(candidate)
    shapes, version = paired_benchmark_profile(SUM_TASK, profile)
    record = {
        "record_type": "paired_container_candidate_evaluation",
        "comparison_mode": "shared_parent_siblings",
        "benchmark_profile": profile, "benchmark_profile_version": version,
        "timestamp": f"2026-11-08T17:31:{i:02d}+00:00",
        "evaluation_version": EVALUATION_VERSION,
        "task_id": SUM_TASK,
        "parent_run_id": ref["run_dir"].name, "parent_sha256": ref["sha256"],
        "child_run_id": child["run_dir"].name, "child_sha256": child["sha256"],
        "status": "evaluated",
        "correctness": {"passed": True, "tests_passed": {"parent": 40, "child": 40}},
        "training_eligible": False, "optimization_verified": False,
        "worker_metadata": {"gpu": "Mock RTX 5080"},
        "image_id": IMAGE,
        "benchmarks": [
            {"input_size": shape[0]*shape[1], "input_shape": list(shape),
             "dtype": "float32", "paired_rounds": make_rounds(ratio_for_shape(shape))}
            for shape in shapes
        ],
    }
    append_jsonl(candidate / "experiment_records.jsonl", record)


def test_profiles_are_versioned_disjoint_and_default_unchanged():
    default, version = paired_benchmark_profile(SUM_TASK)
    assert default == EVALUATIONS[SUM_TASK].benchmark_shapes
    assert version == 1
    train, train_version = paired_benchmark_profile(SUM_TASK, REDUCTION_TRAIN_PROFILE)
    heldout, holdout_version = paired_benchmark_profile(SUM_TASK, REDUCTION_VALIDATION_PROFILE)
    assert train_version == holdout_version == PAIRED_PROFILE_VERSION == 2
    assert len(train) >= 10
    assert len(heldout) >= 5
    assert not set(train) & set(heldout)
    assert width_bucket((128, 257)) == 512
    assert width_bucket((128, 2049)) == 4096
    with pytest.raises(ValueError):
        paired_benchmark_profile("elementwise_polynomial_001", REDUCTION_TRAIN_PROFILE)
    with pytest.raises(ValueError):
        paired_benchmark_profile(SUM_TASK, "made-up-profile")


def test_profile_command_passes_explicit_profile_into_container():
    cmd = _paired_command(
        Path("/tmp/parent.py"), Path("/tmp/child.py"), Path("/tmp/worker.py"),
        IMAGE, "ak-pair-" + "a"*16, "a"*64, "b"*64,
        SUM_TASK, REDUCTION_TRAIN_PROFILE)
    assert f"AUTOKERNEL_PAIRED_PROFILE={REDUCTION_TRAIN_PROFILE}" in cmd
    with pytest.raises(RunnerError):
        _paired_command(
            Path("/tmp/parent.py"), Path("/tmp/child.py"), Path("/tmp/worker.py"),
            IMAGE, "ak-pair-" + "a"*16, "a"*64, "b"*64,
            SUM_TASK, "unknown-profile")


def test_result_parser_rejects_profile_or_shape_mismatch():
    result = worker_result("a"*64, "b"*64, REDUCTION_TRAIN_PROFILE)
    payload = lambda: "AUTOKERNEL_PAIR_JSON=" + json.dumps(result)
    got = _parse_paired_result(payload(), "a"*64, "b"*64,
                               SUM_TASK, REDUCTION_TRAIN_PROFILE)
    assert len(got["benchmarks"]) == len(paired_benchmark_profile(
        SUM_TASK, REDUCTION_TRAIN_PROFILE)[0])
    with pytest.raises(RunnerError, match="profile"):
        _parse_paired_result(payload(), "a"*64, "b"*64,
                             SUM_TASK, REDUCTION_VALIDATION_PROFILE)
    result["benchmarks"][0]["input_shape"] = [999, 999]
    with pytest.raises(RunnerError, match="benchmark size"):
        _parse_paired_result(payload(), "a"*64, "b"*64,
                             SUM_TASK, REDUCTION_TRAIN_PROFILE)


def test_fit_training_only_then_audit_disjoint_validation():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, reference, candidate = make_approved_siblings(root)
        # At block=512, the 2-warp variant improves by 6%; elsewhere it regresses.
        gain = lambda shape: 1.06 if width_bucket(shape) == 512 else 0.98
        for i in (1, 2):
            append_session(reference, candidate, REDUCTION_TRAIN_PROFILE, i,
                           ratio_for_shape=gain)
        output = root / "policy.json"
        model = fit(reference, [candidate], output, 2)
        assert model["width_bucket_warps"]["512"] == 2
        assert model["width_bucket_warps"]["4096"] == 4
        assert model["reference"]["warps"] == 4
        assert model["training_eligible"] is False
        assert model["policy_deployed"] is False
        assert model["held_out_validation_completed"] is False
        # Validation is not consulted by fit. Only now add its paired records.
        for i in (3, 4):
            append_session(reference, candidate, REDUCTION_VALIDATION_PROFILE, i,
                           ratio_for_shape=lambda shape: 1.08)
        audited = validate_held_out(output, reference, [candidate],
                                    root / "holdout.json")
        heldout = {tuple(r["shape"]): r for r in audited["shapes"]}
        assert heldout[(384, 500)]["selected_warps"] == 2
        assert heldout[(384, 500)]["status"] == "measured_provisional"
        assert heldout[(640, 2050)]["selected_warps"] == 4
        assert audited["geomean_speedup_vs_reference"] > 1
        assert audited["training_eligible"] is False
        assert audited["policy_deployed"] is False


def test_only_one_session_stays_at_reference():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, reference, candidate = make_approved_siblings(root)
        append_session(reference, candidate, REDUCTION_TRAIN_PROFILE, 1,
                       ratio_for_shape=lambda shape: 1.2)
        fitted = fit(reference, [candidate], root / "policy.json", 2)
        assert set(fitted["width_bucket_warps"].values()) == {4}


def test_frozen_policy_rejects_wrong_run_identity_and_missing_measurements():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, reference, candidate = make_approved_siblings(root)
        for i in (1, 2):
            append_session(reference, candidate, REDUCTION_TRAIN_PROFILE, i,
                           ratio_for_shape=lambda shape: 1.06)
        fitted = fit(reference, [candidate], root / "policy.json", 2)
        assert 2 in fitted["width_bucket_warps"].values()
        audited = validate_held_out(root / "policy.json", reference, [candidate],
                                    root / "incomplete.json")
        assert audited["verdict"] == "insufficient_validation"
        assert audited["geomean_speedup_vs_reference"] is None
        with pytest.raises(PolicyError, match="candidate identities"):
            validate_held_out(root / "policy.json", reference, [],
                              root / "other.json")

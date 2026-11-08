"""Offline warp sweep and sibling comparisons. All GPU calls are mocked."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autokernel.__main__ import run
from autokernel.approval import approve, inspect, revoke
from autokernel.container_runner import RunnerError
from autokernel.paired_runner import execute_pair
from autokernel.paired_stats import ROUNDS
from autokernel.records import append_jsonl
from autokernel.warp_sweep import (
    WarpSweepError, generate_sweep, variant_source,
)

SOURCE = """import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, mask=i < n, other=0.)
    tl.store(y + i, v*v + 2*v + 1, mask=i < n)

def candidate(x):
    y = torch.empty_like(x)
    kernel[(triton.cdiv(x.numel(), 1024),)](x, y, x.numel(), 1024, num_warps=8)
    return y
"""
IMAGE = "sha256:" + "e" * 64


def parent_fixture(root, *, approved=True, successful=True):
    args = SimpleNamespace(task="elementwise_polynomial_001", runs_dir=root / "runs",
                           model="mock", timeout=1, seed=None, max_attempts=1,
                           benchmark_trusted_fixture=False)
    with contextlib.redirect_stdout(io.StringIO()):
        assert run(args, request=Mock(return_value=SOURCE)) == 0
    parent, = args.runs_dir.iterdir()
    details = inspect(parent)
    if approved:
        approve(parent, expected_sha256=details["sha256"], reviewed=True)
    if successful:
        append_jsonl(parent / "experiment_records.jsonl", {
            "record_type": "reviewed_container_candidate_evaluation",
            "run_id": parent.name,
            "task_id": "elementwise_polynomial_001",
            "source_kind": "model_generated",
            "source_sha256": details["sha256"],
            "candidate_evaluated": True,
            "status": "evaluated",
            "correctness": {"passed": True, "tests_passed": 10},
            "benchmarks": [
                {"input_size": n, "median_us": {"compiled": 2.0, "candidate": 4.0},
                 "speedup_vs_compiled": 0.5}
                for n in (100_000, 1_000_000, 4_000_000, 16_000_000)
            ],
        })
    return parent, details


def mock_pair_result(left_sha, right_sha):
    rounds = []
    for i in range(ROUNDS):
        order = (["parent", "child", "child", "parent"] if i % 2 == 0 else
                 ["child", "parent", "parent", "child"])
        rounds.append({"order": order,
                       "timings_us": [10.0 if who == "parent" else 9.0 for who in order]})
    return {
        "task_id": "elementwise_polynomial_001",
        "parent_sha256": left_sha,
        "child_sha256": right_sha,
        "status": "evaluated",
        "correctness": {"passed": True, "tests_passed": {"parent": 10, "child": 10}},
        "benchmarks": [{"input_size": n, "paired_rounds": rounds}
                       for n in (100_000, 1_000_000, 4_000_000, 16_000_000)],
    }


def make_pair(root):
    original, _ = parent_fixture(root)
    with contextlib.redirect_stdout(io.StringIO()):
        data = generate_sweep(original, runs_dir=root / "runs",
                              sweeps_dir=root / "sweeps", warps=(2, 4))
    children = {r["warps"]: Path(r["run_dir"]) for r in data["proposals"]}
    assert set(children) == {2, 4}
    return original, children


def test_minimal_warp_replacement_only_changes_literal():
    child, prior = variant_source(SOURCE, 2)
    assert prior == 8
    assert child == SOURCE.replace("num_warps=8", "num_warps=2")
    assert variant_source(SOURCE, 8)[0] == SOURCE


@pytest.mark.parametrize("source", [
    SOURCE.replace("num_warps=8", "num_warps=dynamic"),
    SOURCE.replace("num_warps=8", "num_warps=8+0"),
    SOURCE.replace("num_warps=8", ""),
    SOURCE + "\n# num_warps=8\n",
])
def test_ambiguous_launch_variations_fail_closed(source):
    with pytest.raises(WarpSweepError):
        variant_source(source, 2)


@pytest.mark.parametrize("warps", [0, 3, 32, True])
def test_unsupported_warp_values_refused(warps):
    with pytest.raises(WarpSweepError):
        variant_source(SOURCE, warps)


def test_sweep_creates_separate_blocked_review_requests():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        parent, details = parent_fixture(root)
        with contextlib.redirect_stdout(io.StringIO()):
            manifest = generate_sweep(parent, runs_dir=root / "runs",
                                      sweeps_dir=root / "sweeps",
                                      warps=(1, 2, 4, 8, 16))
        assert [p["warps"] for p in manifest["proposals"]] == [1, 2, 4, 16]
        assert manifest["skipped"] == [{"warps": 8, "reason": "identical_parent"}]
        assert manifest["performance_ranked"] is False
        assert manifest["training_eligible"] is False
        for p in manifest["proposals"]:
            folder = Path(p["run_dir"])
            checked = inspect(folder)
            assert checked["sha256"] == p["source_sha256"]
            assert f"num_warps={p['warps']}" in checked["source"]
            assert checked["record"]["source_kind"] == "deterministic_variant"
            assert not (folder / "review_approval.json").exists()
            assert not (folder / "experiment_records.jsonl").exists()
            assert checked["request"]["candidate_executed"] is False
            metadata = json.loads((folder / "lineage.json").read_text())
            assert metadata["parent_sha256"] == details["sha256"]
            assert metadata["proposed_warps"] == p["warps"]


def test_already_approved_variant_not_reproposed():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        parent, _ = parent_fixture(root)
        with contextlib.redirect_stdout(io.StringIO()):
            first = generate_sweep(parent, runs_dir=root / "runs",
                                   sweeps_dir=root / "sweeps", warps=(2,))
        older = Path(first["proposals"][0]["run_dir"])
        approval = inspect(older)
        approve(older, expected_sha256=approval["sha256"], reviewed=True)
        with contextlib.redirect_stdout(io.StringIO()):
            second = generate_sweep(parent, runs_dir=root / "runs",
                                    sweeps_dir=root / "sweeps", warps=(2,))
        assert second["proposals"] == []
        assert second["skipped"] == [{"warps": 2, "reason": "already_approved"}]


def test_sweep_requires_parent_approval_and_gpu_evaluation():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        parent, _ = parent_fixture(root, approved=False)
        with pytest.raises(ValueError):
            generate_sweep(parent, runs_dir=root / "runs",
                           sweeps_dir=root / "sweeps", warps=(2,))
        assert not (root / "sweeps").exists()


def test_siblings_require_opt_in_even_when_both_approved():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        original, children = make_pair(root)
        left, right = children[2], children[4]
        lh, rh = inspect(left)["sha256"], inspect(right)["sha256"]
        approve(left, expected_sha256=lh, reviewed=True)
        approve(right, expected_sha256=rh, reviewed=True)
        runner = Mock(return_value=(
            0, "AUTOKERNEL_PAIR_JSON=" + json.dumps(mock_pair_result(lh, rh)), False, False))
        common = dict(parent_sha256=lh, child_sha256=rh, acknowledged=True,
                      timeout=30, image_lookup=lambda: IMAGE, runner=runner)
        with pytest.raises(RunnerError, match="lineage"):
            execute_pair(left, right, **common)
        runner.assert_not_called()
        record = execute_pair(left, right, compare_siblings=True, **common)
        assert record["comparison_mode"] == "shared_parent_siblings"
        assert record["status"] == "evaluated"
        assert record["optimization_verified"] is False
        assert record["training_eligible"] is False
        assert runner.call_count == 1
        assert original.name == json.loads((left / "lineage.json").read_text())["parent_run_id"]


def test_siblings_refuse_mismatching_or_revoked_ancestors():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        original, children = make_pair(root)
        left, right = children[2], children[4]
        lh, rh = inspect(left)["sha256"], inspect(right)["sha256"]
        approve(left, expected_sha256=lh, reviewed=True)
        approve(right, expected_sha256=rh, reviewed=True)
        runner = Mock()
        opts = dict(parent_sha256=lh, child_sha256=rh, acknowledged=True,
                    timeout=30, compare_siblings=True,
                    image_lookup=lambda: IMAGE, runner=runner)
        lineage_file = right / "lineage.json"
        lineage = json.loads(lineage_file.read_text())
        lineage["parent_sha256"] = "0" * 64
        lineage_file.write_text(json.dumps(lineage))
        with pytest.raises(RunnerError, match="same original parent"):
            execute_pair(left, right, **opts)
        runner.assert_not_called()
        lineage["parent_sha256"] = json.loads((left / "lineage.json").read_text())["parent_sha256"]
        lineage_file.write_text(json.dumps(lineage))
        revoke(original)
        with pytest.raises(ValueError, match="revoked"):
            execute_pair(left, right, **opts)
        runner.assert_not_called()


def test_sibling_pair_needs_both_exact_source_approvals():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _, children = make_pair(root)
        left, right = children[2], children[4]
        lh, rh = inspect(left)["sha256"], inspect(right)["sha256"]
        approve(left, expected_sha256=lh, reviewed=True)
        runner = Mock()
        with pytest.raises(ValueError, match="review_approval"):
            execute_pair(left, right, parent_sha256=lh, child_sha256=rh,
                         acknowledged=True, timeout=30, compare_siblings=True,
                         image_lookup=lambda: IMAGE, runner=runner)
        runner.assert_not_called()

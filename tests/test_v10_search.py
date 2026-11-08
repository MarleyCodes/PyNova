"""Proposal generation tests. Never import or execute generated candidate source."""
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
from autokernel.records import append_jsonl
from autokernel.search import search, main, _previously_approved_hashes


BASE = """import torch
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
ALT1 = BASE.replace("num_warps=8", "num_warps=4")
ALT2 = BASE.replace("num_warps=8", "num_warps=2")


def make_parent(root, *, approved=True):
    args = SimpleNamespace(task="elementwise_polynomial_001", runs_dir=root / "runs",
                           model="mock", timeout=1, seed=None, max_attempts=1,
                           benchmark_trusted_fixture=False)
    with contextlib.redirect_stdout(io.StringIO()):
        assert run(args, request=Mock(return_value=BASE)) == 0
    parent, = args.runs_dir.iterdir()
    detail = inspect(parent)
    if approved:
        approve(parent, expected_sha256=detail["sha256"], reviewed=True)
        append_jsonl(parent / "experiment_records.jsonl", {
            "record_type": "reviewed_container_candidate_evaluation",
            "run_id": parent.name,
            "task_id": "elementwise_polynomial_001",
            "source_kind": "model_generated",
            "source_sha256": detail["sha256"],
            "candidate_evaluated": True, "status": "evaluated",
            "correctness": {"passed": True, "tests_passed": 10},
            "benchmarks": [
                {"input_size": n, "median_us": {"compiled": 2.0, "candidate": 4.0},
                 "speedup_vs_compiled": 0.5}
                for n in (100_000, 1_000_000, 4_000_000, 16_000_000)
            ],
        })
    return parent, detail


def test_search_generates_separate_unapproved_runs_and_retries_duplicates():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        parent, detail = make_parent(root)
        response = Mock(side_effect=[BASE, ALT1, ALT1, ALT2])
        argv = [str(parent), "--candidates", "2", "--max-attempts", "3",
                "--runs-dir", str(root / "runs"),
                "--searches-dir", str(root / "searches")]
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(argv, request=response) == 0
        assert response.call_count == 4
        assert "MULTI-CANDIDATE SEARCH: proposal 1 of 2" in response.call_args_list[0].args[0]
        assert "byte-for-byte identical" in response.call_args_list[3].args[0]
        folder, = (root / "searches").iterdir()
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["status"] == "generated_unapproved"
        assert manifest["parent_sha256"] == detail["sha256"]
        assert len(manifest["candidates"]) == 2
        children = [Path(r["run_dir"]) for r in manifest["candidates"]]
        assert len(set(children)) == 2
        assert len({r["source_sha256"] for r in manifest["candidates"]}) == 2
        for row, child in zip(manifest["candidates"], children):
            assert inspect(child)["sha256"] == row["source_sha256"]
            assert not (child / "review_approval.json").exists()
            assert not (child / "experiment_records.jsonl").exists()
            assert row["review_approval"] == "not_granted"
            assert row["gpu_evaluation"] == "not_run"
            child_lineage = json.loads((child / "lineage.json").read_text())
            assert child_lineage["parent_sha256"] == detail["sha256"]
            assert child_lineage["search_id"] == folder.name
        events = [json.loads(line) for line in (children[1] / "events.jsonl").read_text().splitlines()]
        assert any(e["event"] == "optimization_rejected" and
                   e["reason"] == "duplicate_sibling" for e in events)


def test_repeated_parent_duplicate_exhausts_without_request():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        parent, _ = make_parent(root)
        response = Mock(return_value=BASE)
        with contextlib.redirect_stdout(io.StringIO()):
            status = search(parent, count=2, max_attempts=2, model="mock",
                            timeout=1, runs_dir=root / "runs", searches_dir=root / "searches",
                            extract_single_code_block=False, request=response)
        assert status == 1
        assert response.call_count == 4  # Exhausted slots do not prevent subsequent focuses.
        folder, = (root / "searches").iterdir()
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["status"] == "incomplete"
        assert manifest["candidates"] == []
        assert len(manifest["failed_slots"]) == 2
        assert all(x["reason"] == "attempts_exhausted"
                   for x in manifest["failed_slots"])
        for failure in manifest["failed_slots"]:
            child = Path(failure["run_dir"])
            assert not (child / "evaluation_request.json").exists()
            assert not (child / "review_approval.json").exists()


def test_approved_prior_candidate_is_rejected_then_new_candidate_accepted():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        parent, _ = make_parent(root)
        args = SimpleNamespace(task="elementwise_polynomial_001", runs_dir=root / "runs",
                               model="mock", timeout=1, seed=None, max_attempts=1,
                               benchmark_trusted_fixture=False)
        with contextlib.redirect_stdout(io.StringIO()):
            assert run(args, request=Mock(return_value=ALT1)) == 0
        other = next(p for p in args.runs_dir.iterdir() if p != parent)
        known = inspect(other)
        approve(other, expected_sha256=known["sha256"], reviewed=True)
        assert known["sha256"] in _previously_approved_hashes(root / "runs",
                                                               "elementwise_polynomial_001")
        request = Mock(side_effect=[ALT1, ALT2])
        with contextlib.redirect_stdout(io.StringIO()):
            status = search(parent, count=1, max_attempts=3, model="mock",
                            timeout=1, runs_dir=root / "runs",
                            searches_dir=root / "searches",
                            extract_single_code_block=False, request=request)
        assert status == 0
        assert request.call_count == 2
        assert "RETRY 2 OF 3" in request.call_args_list[1].args[0]
        assert "num_warps" in request.call_args_list[1].args[0]
        folder, = (root / "searches").iterdir()
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["previously_approved_hash_count"] == 2
        assert len(manifest["candidates"]) == 1
        child = Path(manifest["candidates"][0]["run_dir"])
        assert inspect(child)["source"] == ALT2
        assert not (child / "review_approval.json").exists()
        events = [json.loads(line) for line in (child / "events.jsonl").read_text().splitlines()]
        assert any(e["event"] == "optimization_rejected" and
                   e["reason"] == "duplicate_known" for e in events)


def test_second_slot_exhaustion_does_not_skip_third_focus():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        parent, _ = make_parent(root)
        response = Mock(side_effect=[ALT1, BASE, BASE, ALT2])
        with contextlib.redirect_stdout(io.StringIO()):
            status = search(parent, count=3, max_attempts=2, model="mock", timeout=1,
                            runs_dir=root / "runs", searches_dir=root / "searches",
                            extract_single_code_block=False, request=response)
        assert status == 1  # Partial search is not a complete success.
        folder, = (root / "searches").iterdir()
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["status"] == "incomplete"
        assert [row["slot"] for row in manifest["candidates"]] == [1, 3]
        assert [row["slot"] for row in manifest["failed_slots"]] == [2]
        assert len({row["source_sha256"] for row in manifest["candidates"]}) == 2
        for row in manifest["candidates"]:
            assert not (Path(row["run_dir"]) / "review_approval.json").exists()


def test_unapproved_parent_refused_before_creating_search():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        parent, _ = make_parent(root, approved=False)
        request = Mock(side_effect=AssertionError("Ollama unexpectedly called"))
        with pytest.raises(Exception, match="review_approval"):
            search(parent, count=2, max_attempts=2, model="mock", timeout=1,
                   runs_dir=root / "runs", searches_dir=root / "searches",
                   extract_single_code_block=False, request=request)
        request.assert_not_called()
        assert not (root / "searches").exists()


@pytest.mark.parametrize("count,attempts,timeout", [
    (0, 2, 5), (9, 2, 5), (2, 0, 5), (2, 21, 5),
    (2, 2, 0), (2, 2, float("nan")),
])
def test_budget_validation_does_not_make_calls(count, attempts, timeout):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        request = Mock(side_effect=AssertionError("Ollama unexpectedly called"))
        with pytest.raises(ValueError):
            search(root / "missing", count=count, max_attempts=attempts,
                   model="mock", timeout=timeout, runs_dir=root / "runs",
                   searches_dir=root / "searches",
                   extract_single_code_block=False, request=request)
        request.assert_not_called()
        assert not (root / "searches").exists()

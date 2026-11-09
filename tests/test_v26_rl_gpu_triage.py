"""RL training GPU triage v0.26 — CPU-only, no candidate imports or GPU runs."""
import json
from pathlib import Path

import pytest

from autokernel.approval import ApprovalError, approve, inspect, verify
from autokernel.task_catalog import RESERVED_RL_HOLDOUT
from training import rl_gpu_triage as triage
from training.multitask_rl_static import (
    _scored_rows, plan, sha256, static_reward,
)

SOURCE = """import torch
import triton
import triton.language as tl

@triton.jit
def kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, mask=i < n)
    tl.store(y + i, v * v + 2 * v + 1, mask=i < n)

def candidate(x):
    y = torch.empty_like(x)
    kernel[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), 256)
    return y
"""
TASKS = ("elementwise_sin_023", "reduction_min_009", "tensor_roll_columns_004")


def fixture_rollout(tmp_path):
    root = tmp_path / "rollout"
    (root / "snapshots").mkdir(parents=True)
    rows = []
    for tid in TASKS:
        for index in (1, 2):
            raw = (SOURCE + f"# {tid}\n") if index == 1 else "def candidate(:\n"
            relative = f"snapshots/{tid}-{index:02d}.py"
            path = root / relative
            path.write_bytes(raw.encode())
            grade = static_reward(raw)
            rows.append({
                "task_id": tid, "sample_index": index,
                "source_file": relative, "source_sha256": sha256(path),
                "tokens": [10, 11, 12],
                "static_pass_at_rollout": grade["static_pass"],
                "issue_codes_at_rollout": grade["issue_codes"],
                "old_nll": 42.,
            })
    meta = plan(tasks=TASKS, samples=2, seed=20261109, max_new_tokens=1024)
    meta.update({
        "checkpoint": {"model": "Qwen/test"},
        "prompts": {tid: {"prompt": f"Write {tid}", "prompt_ids": [10, 11]}
                    for tid in TASKS},
        "samples": rows,
    })
    (root / "rollout.json").write_text(json.dumps(meta))
    scores = {
        "policy": triage.POLICY, "rollout_sha256": sha256(root / "rollout.json"),
        "rows": _scored_rows(root, meta),
    }
    (root / "scores.json").write_text(json.dumps(scores))
    return root


def test_selection_diversifies_and_never_uses_frozen_holdouts(tmp_path):
    root = fixture_rollout(tmp_path)
    selected = triage.selection(root, limit=3)
    assert len(selected["samples"]) == 3
    assert [x["family"] for x in selected["samples"]] == [
        "elementwise", "reduction", "tensor"]
    assert all(x["sample_index"] == 1 for x in selected["samples"])
    assert not {x["task_id"] for x in selected["samples"]} & RESERVED_RL_HOLDOUT
    assert selected["available_static_passes"] == 3
    assert selected["training_eligible"] is False


def test_export_creates_reviewable_but_never_approved_runs(tmp_path):
    root = fixture_rollout(tmp_path)
    runs = tmp_path / "runs"
    result = triage.export(root, tmp_path / "out", runs_dir=runs, limit=3)
    assert len(result["candidates"]) == 3
    assert not result["generated_source_executed"]
    assert not result["automatic_gpu_execution"]
    for item in result["candidates"]:
        path = Path(item["run_dir"])
        assert inspect(path)["sha256"] == item["source_sha256"]
        assert not (path / "review_approval.json").exists()
        assert not (path / "experiment_records.jsonl").exists()
        with pytest.raises(ApprovalError):
            verify(path)
        assert (path / "evaluation_request.json").is_file()
    summary = triage.report(tmp_path / "out", rollout_dir=root)
    assert summary["status_counts"] == {"awaiting_manual_review": 3}
    assert summary["training_eligible"] is False


def test_report_tracks_review_and_correctness_failure_without_auto_labels(tmp_path):
    root = fixture_rollout(tmp_path)
    result = triage.export(root, tmp_path / "out", runs_dir=tmp_path / "runs",
                           limit=1, explicit_tasks=(TASKS[0],))
    item, = result["candidates"]
    path = Path(item["run_dir"])
    summary = triage.report(tmp_path / "out", rollout_dir=root)
    assert summary["status_counts"] == {"awaiting_manual_review": 1}
    approve(path, expected_sha256=item["source_sha256"], reviewed=True)
    assert triage.report(tmp_path / "out", rollout_dir=root)[
        "status_counts"] == {"reviewed_not_evaluated": 1}
    failed = {
        "record_type": "reviewed_container_candidate_evaluation",
        "run_id": item["run_id"],
        "task_id": item["task_id"],
        "source_sha256": item["source_sha256"],
        "status": "correctness_failed", "correctness": {"passed": False},
        "benchmarks": [],
    }
    (path / "experiment_records.jsonl").write_text(json.dumps(failed) + "\n")
    s = triage.report(tmp_path / "out", rollout_dir=root)
    assert s["status_counts"] == {"correctness_failed": 1}
    assert s["performance_superiority_proven"] is False
    assert s["candidates"][0]["speedup_geomean_vs_torch_compile_provisional"] is None


def test_export_requires_original_scores_to_match_rollout(tmp_path):
    root = fixture_rollout(tmp_path)
    scores_path = root / "scores.json"
    scores = json.loads(scores_path.read_text())
    scores["rows"][0]["reward"]["static_pass"] = False
    scores_path.write_text(json.dumps(scores))
    with pytest.raises(ValueError, match="evidence changed"):
        triage.selection(root)
    assert not (tmp_path / "out").exists()


def test_candidate_tampering_refused_for_exported_evidence(tmp_path):
    root = fixture_rollout(tmp_path)
    result = triage.export(root, tmp_path / "out", runs_dir=tmp_path / "runs",
                           limit=1)
    path = Path(result["candidates"][0]["run_dir"])
    with (path / "attempt-001.py").open("a") as f:
        f.write("# tampered\n")
    with pytest.raises(ApprovalError):
        triage.report(tmp_path / "out", rollout_dir=root)


def test_explicit_task_selection_is_retained_in_manifest(tmp_path):
    root = fixture_rollout(tmp_path)
    result = triage.export(root, tmp_path / "out", runs_dir=tmp_path / "runs",
                           limit=1, explicit_tasks=(TASKS[1],))
    assert result["explicit_tasks"] == [TASKS[1]]
    assert result["candidates"][0]["task_id"] == TASKS[1]
    assert triage.report(tmp_path / "out", rollout_dir=root)["total_selected"] == 1


def test_disallows_holdouts_unavailable_tasks_and_duplicate_ids(tmp_path):
    root = fixture_rollout(tmp_path)
    for tasks in ((TASKS[0], TASKS[0]),
                  ("reduction_max_003",), ("unknown_task",)):
        with pytest.raises(ValueError):
            triage.selection(root, explicit_tasks=tasks)


def test_cli_plan_is_pure_and_outputs_no_candidate_runs(tmp_path, capsys):
    root = fixture_rollout(tmp_path)
    triage.main(["plan", "--rollout", str(root), "--limit", "2"])
    assert json.loads(capsys.readouterr().out)["requested_limit"] == 2
    assert len(list(tmp_path.iterdir())) == 1

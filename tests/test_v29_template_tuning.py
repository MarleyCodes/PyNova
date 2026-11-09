"""v0.29 reproducible parameter study: stdlib/CPU mocks only.

No generated candidate source import, no CUDA, no Docker execution.
"""
from datetime import datetime, timedelta
import json
from pathlib import Path

import pytest

from autokernel.approval import approve, inspect
from autokernel.correctness_first import build_candidate
from autokernel.paired_stats import ROUNDS
from autokernel.task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION
from autokernel import template_tuning as tuning


TASK = "elementwise_abs_015"
IMAGE = "sha256:" + "a" * 64


def _write_rows(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records))


def _base(tmp_path, capsys):
    """Synthetic already-approved single-GPU evidence; never runs a candidate."""
    record = build_candidate(
        task_id=TASK, proposal_text='{"block_size":256,"num_warps":4}',
        runs_dir=tmp_path / "runs", origin="test",
    )
    capsys.readouterr()
    path = Path(record["run_dir"])
    approve(path, expected_sha256=record["source_sha256"], reviewed=True)
    evalspec = EVALUATIONS[TASK]
    rows = [
        {"input_size": shape[0], "input_shape": list(shape), "dtype": "float32",
         "raw_timings_us": {"compiled": [2.0] * 5, "candidate": [2.0] * 5},
         "median_us": {"compiled": 2.0, "candidate": 2.0},
         "speedup_vs_compiled": 1.0}
        for shape in evalspec.benchmark_shapes
    ]
    evaluated = {
        "record_type": "reviewed_container_candidate_evaluation",
        "run_id": path.name, "source_sha256": record["source_sha256"],
        "task_id": TASK, "source_kind": "trusted_template_parameter_proposal",
        "timestamp": "2026-11-09T20:01:00+00:00",
        "status": "evaluated", "process_returncode": 0,
        "candidate_evaluated": True, "evaluation_version": EVALUATION_VERSION,
        "correctness": {"passed": True,
                        "tests_passed": len(evalspec.correctness_cases(BY_ID[TASK]))},
        "benchmarks": rows, "image_id": IMAGE,
    }
    _write_rows(path / "experiment_records.jsonl", [evaluated])
    return path, record["source_sha256"]


def _study(tmp_path, capsys, count=1):
    path, sha = _base(tmp_path, capsys)
    configs = ["128:4", "512:4", "1024:4"][:count]
    manifest = tuning.prepare(path, tmp_path / "study", runs_dir=tmp_path / "runs",
                              config_values=configs)
    capsys.readouterr()
    return manifest, path


def _rounds(parent_us, child_us, *, noisy=False):
    arr = []
    for i in range(ROUNDS):
        order = (["parent", "child", "child", "parent"] if i % 2 == 0
                 else ["child", "parent", "parent", "child"])
        p = parent_us * (1 + .002*i)
        c = child_us * (1 + .002*i)
        if noisy and i == 5:
            p *= 2.0
        arr.append({"order": order,
                    "timings_us": [p if x == "parent" else c for x in order]})
    return arr


def _paired(manifest, parent, child, *, when, speedup=1.1, status="evaluated",
            noisy=False, failed_candidate=None, task=None):
    iscontrol = parent["source_sha256"] == child["source_sha256"]
    n = len(EVALUATIONS[manifest["task_id"]].correctness_cases(
        BY_ID[manifest["task_id"]])) + len(manifest["benchmark_shapes"])
    correct = {"passed": True, "tests_passed": {"parent": n, "child": n}}
    if status == "correctness_failed":
        correct = {"passed": False, "tests_passed": {"parent": n, "child": n-1},
                   "failed_candidate": failed_candidate or "child",
                   "failed_case": "random", "error": "wrong answer"}
    return {
        "schema_version": 1,
        "record_type": "paired_container_candidate_evaluation",
        "comparison_mode": "ordinary_reviewed_pair",
        "timestamp": when, "task_id": task or manifest["task_id"],
        "parent_run_id": parent["run_id"], "parent_sha256": parent["source_sha256"],
        "child_run_id": child["run_id"], "child_sha256": child["source_sha256"],
        "parent_source_kind": "trusted_template_parameter_proposal",
        "child_source_kind": "trusted_template_parameter_proposal",
        "status": status, "image_id": IMAGE, "process_returncode": 0,
        "benchmark_profile": "default",
        "benchmark_profile_version": manifest["benchmark_profile_version"],
        "evaluation_version": EVALUATION_VERSION,
        "correctness": correct,
        "benchmarks": [] if status != "evaluated" else [
            {"input_shape": shape, "input_size": shape[0], "dtype": "float32",
             "paired_rounds": _rounds(10.0, 10.0 / speedup, noisy=noisy)}
            for shape in manifest["benchmark_shapes"]
        ],
        "worker_metadata": {"gpu": "GeForce RTX 5080"},
        "training_eligible": False, "optimization_verified": False,
    }


def _record_runs(manifest, root, *, control_gain=1.0, candidate_gain=1.1,
                 control_count=2, candidate_count=3,
                 candidate_status="evaluated", noisy=False,
                 failure_source="child"):
    base = {"run_id": manifest["baseline_run_id"],
            "source_sha256": manifest["baseline_source_sha256"]}
    start = datetime.fromisoformat(manifest["created_at"])
    control = [
        _paired(manifest, base, base, when=(start+timedelta(seconds=100+i)).isoformat(),
                speedup=control_gain)
        for i in range(control_count)
    ]
    base_path = Path(manifest["baseline_run_dir"])
    with (base_path / "experiment_records.jsonl").open("a") as f:
        for rec in control:
            f.write(json.dumps(rec) + "\n")
    candidates = manifest["candidates"]
    for c in candidates:
        approve(Path(c["run_dir"]), expected_sha256=c["source_sha256"], reviewed=True)
        session_rows = [
            _paired(manifest, base, c, when=(start+timedelta(seconds=200+i)).isoformat(),
                    speedup=candidate_gain, status=candidate_status,
                    failed_candidate=failure_source, noisy=noisy)
            for i in range(candidate_count)
        ]
        _write_rows(Path(c["run_dir"]) / "experiment_records.jsonl", session_rows)


def test_plan_requires_exact_reviewed_and_gpu_correct_baseline(tmp_path, capsys):
    baseline, _ = _base(tmp_path, capsys)
    result = tuning.study_plan(baseline)
    assert result["baseline_run_dir"] == str(baseline.resolve())
    assert result["required_candidate_sessions"] == 3
    assert result["required_control_sessions"] == 2
    assert result["training_eligible"] is False
    assert len(result["candidates"]) == 3
    assert result["gpu_executed_by_planner"] is False


def test_prepare_produces_only_unapproved_exact_template_runs(tmp_path, capsys):
    manifest, baseline = _study(tmp_path, capsys, count=3)
    assert len(manifest["candidates"]) == 3
    assert (tmp_path / "study" / "manifest.json").is_file()
    assert (tmp_path / "study" / "manifest.sha256").is_file()
    for row in manifest["candidates"]:
        child = Path(row["run_dir"])
        detail = inspect(child)
        assert detail["sha256"] == row["source_sha256"]
        assert not (child / "review_approval.json").exists()
        assert not (child / "experiment_records.jsonl").exists()
    status = tuning.report(tmp_path / "study")
    assert status["negative_control"]["status"] == "awaiting_control_sessions"
    assert all(row["status"] == "not_measured" for row in status["candidates"])
    assert status["training_eligible"] is False


def test_commands_print_commands_but_never_run_them(tmp_path, capsys):
    _study(tmp_path, capsys)
    script = tuning.commands(tmp_path / "study")
    assert script.count("paired_runner") == 5   # 2 control + 3 candidate sessions
    assert script.count("autokernel.approval inspect") == 1
    assert script.count("autokernel.approval approve") == 1
    assert "--acknowledge-gpu-container-risk" in script
    assert "--parent-sha256" in script and "--child-sha256" in script
    assert "--compare-siblings" not in script


def test_passed_control_and_three_sessions_yield_provisional_not_verified(tmp_path, capsys):
    manifest, parent = _study(tmp_path, capsys)
    _record_runs(manifest, tmp_path)
    result = tuning.report(tmp_path / "study")
    assert result["negative_control"]["status"] == "control_passed"
    assert result["candidates"][0]["status"] == "provisionally_promising"
    assert result["candidates"][0]["median_session_geomean_speedup"] == pytest.approx(1.1, rel=1e-4)
    assert len(result["provisional_order_only"]) == 1
    assert result["independent_validation_still_required"] is True
    assert result["optimization_verified"] is False
    assert result["training_eligible"] is False


def test_one_session_cannot_be_rated_as_optimization(tmp_path, capsys):
    manifest, _ = _study(tmp_path, capsys)
    _record_runs(manifest, tmp_path, candidate_count=1)
    result = tuning.report(tmp_path / "study")
    assert result["candidates"][0]["status"] == "needs_independent_sessions"
    assert result["provisional_order_only"] == []


def test_control_bias_blocks_ranking_even_if_candidate_fast(tmp_path, capsys):
    manifest, _ = _study(tmp_path, capsys)
    _record_runs(manifest, tmp_path, control_gain=1.1)
    result = tuning.report(tmp_path / "study")
    assert result["negative_control"]["status"] == "control_bias_or_drift"
    assert result["candidates"][0]["status"] == "awaiting_valid_negative_control"
    assert result["provisional_order_only"] == []


def test_noise_rejects_provisional_speedups(tmp_path, capsys):
    manifest, _ = _study(tmp_path, capsys)
    _record_runs(manifest, tmp_path, noisy=True)
    result = tuning.report(tmp_path / "study")
    assert result["candidates"][0]["status"] == "noisy_inconclusive"
    assert result["provisional_order_only"] == []


def test_candidate_correctness_failure_blocks_benchmark_ranking(tmp_path, capsys):
    manifest, _ = _study(tmp_path, capsys)
    _record_runs(manifest, tmp_path, candidate_status="correctness_failed")
    result = tuning.report(tmp_path / "study")
    assert result["candidates"][0]["status"] == "correctness_failed"
    assert result["provisional_order_only"] == []


def test_parent_correctness_failure_is_not_attributed_to_child(tmp_path, capsys):
    manifest, _ = _study(tmp_path, capsys)
    _record_runs(manifest, tmp_path, candidate_status="correctness_failed",
                 failure_source="parent")
    result = tuning.report(tmp_path / "study")
    assert result["candidates"][0]["status"] == "baseline_correctness_failed"


@pytest.mark.parametrize("values", [
    ["128:4", "128:4"], ["256:4"], ["500:4"], ["1:1"],
    ["256:32"], ["bad"], ["128:1"]*7, ["128:8"],
])
def test_bad_study_config_rejected(tmp_path, capsys, values):
    path, _ = _base(tmp_path, capsys)
    with pytest.raises(ValueError):
        tuning.study_plan(path, values)


def test_exported_source_tampering_is_detected(tmp_path, capsys):
    manifest, _ = _study(tmp_path, capsys)
    file = Path(manifest["candidates"][0]["run_dir"]) / "attempt-001.py"
    file.write_text(file.read_text() + "\n# malicious change\n")
    with pytest.raises(ValueError):
        tuning.report(tmp_path / "study")


def test_study_provenance_identity_mismatch_is_rejected(tmp_path, capsys):
    manifest, _ = _study(tmp_path, capsys)
    manifest_path = tmp_path / "study" / "manifest.json"
    saved = json.loads(manifest_path.read_text())
    saved["baseline_source_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(saved))
    with pytest.raises(ValueError):
        tuning.report(tmp_path / "study")


def test_paired_evidence_profile_mismatch_aborts_report(tmp_path, capsys):
    manifest, _ = _study(tmp_path, capsys)
    _record_runs(manifest, tmp_path)
    file = Path(manifest["candidates"][0]["run_dir"]) / "experiment_records.jsonl"
    records = [json.loads(x) for x in file.read_text().splitlines()]
    records[0]["benchmark_profile_version"] = 99
    _write_rows(file, records)
    with pytest.raises(ValueError):
        tuning.report(tmp_path / "study")

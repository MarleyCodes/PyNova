"""v0.31 batch workflow tests — all CPU mocks, never run GPU or Docker."""
from datetime import datetime, timedelta
import json
from pathlib import Path

import pytest

from autokernel import batch_workflow as batch
from autokernel.approval import approve, inspect
from autokernel.correctness_templates import SUPPORTED
from autokernel.task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION
from autokernel.paired_stats import ROUNDS


TASK = "elementwise_square_016"
IMAGE = "sha256:" + "a" * 64


def _seed(tmp_path, capsys):
    out = batch.seed(tmp_path / "seed", tmp_path / "runs", [TASK])
    capsys.readouterr()
    item = out["baselines"][0]
    return tmp_path / "seed", item


def _gpu_baseline_evidence(item):
    task = item["task_id"]
    evalspec = EVALUATIONS[task]
    return {
        "record_type": "reviewed_container_candidate_evaluation",
        "run_id": item["run_id"], "source_sha256": item["source_sha256"],
        "task_id": task, "source_kind": "trusted_template_parameter_proposal",
        "timestamp": "2026-11-09T20:01:00+00:00",
        "status": "evaluated", "process_returncode": 0,
        "candidate_evaluated": True, "evaluation_version": EVALUATION_VERSION,
        "correctness": {
            "passed": True,
            "tests_passed": len(evalspec.correctness_cases(BY_ID[task])),
        },
        "benchmarks": [
            {
                "input_size": shape[0], "input_shape": list(shape), "dtype": "float32",
                "raw_timings_us": {"compiled": [2.0] * 5, "candidate": [2.0] * 5},
                "median_us": {"compiled": 2.0, "candidate": 2.0},
                "speedup_vs_compiled": 1.0,
            }
            for shape in evalspec.benchmark_shapes
        ], "image_id": IMAGE,
    }


def _append_record(run, row):
    with (Path(run) / "experiment_records.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _evaluated_seed(tmp_path, capsys):
    workspace, item = _seed(tmp_path, capsys)
    approve(item["run_dir"], expected_sha256=item["source_sha256"], reviewed=True)
    _append_record(item["run_dir"], _gpu_baseline_evidence(item))
    return workspace, item


def _study(tmp_path, capsys):
    workspace, _ = _evaluated_seed(tmp_path, capsys)
    root = tmp_path / "studies"
    batch.prepare_studies(workspace, root, tmp_path / "runs", ["512:4"])
    return root


def _rounds(speedup):
    rows = []
    for i in range(ROUNDS):
        order = ["parent", "child", "child", "parent"] if i % 2 == 0 else [
            "child", "parent", "parent", "child"]
        factor = 1.0 + 0.002 * i
        rows.append({
            "order": order,
            "timings_us": [
                10.0 * factor if who == "parent"
                else 10.0 * factor / speedup
                for who in order
            ],
        })
    return rows


def _paired_evidence(study, parent, child, when, speedup):
    task = study["task_id"]
    count = len(EVALUATIONS[task].correctness_cases(BY_ID[task])) + len(study["benchmark_shapes"])
    return {
        "schema_version": 1, "record_type": "paired_container_candidate_evaluation",
        "comparison_mode": "ordinary_reviewed_pair",
        "timestamp": when, "task_id": task,
        "parent_run_id": parent["run_dir"].name,
        "parent_sha256": parent["sha256"],
        "child_run_id": child["run_dir"].name,
        "child_sha256": child["sha256"],
        "parent_source_kind": "trusted_template_parameter_proposal",
        "child_source_kind": "trusted_template_parameter_proposal",
        "status": "evaluated", "image_id": IMAGE,
        "process_returncode": 0,
        "benchmark_profile": "default",
        "benchmark_profile_version": study["benchmark_profile_version"],
        "evaluation_version": EVALUATION_VERSION,
        "correctness": {
            "passed": True, "tests_passed": {"parent": count, "child": count}
        },
        "benchmarks": [
            {
                "input_shape": shape, "input_size": shape[0],
                "dtype": "float32", "paired_rounds": _rounds(speedup)
            }
            for shape in study["benchmark_shapes"]
        ],
        "worker_metadata": {"gpu": "NVIDIA GeForce RTX 5080"},
        "training_eligible": False, "optimization_verified": False,
    }


def test_seed_creates_multiple_unreviewed_but_valid_templates(tmp_path, capsys):
    tasks = ("elementwise_square_016", "elementwise_cube_017")
    manifest = batch.seed(tmp_path / "seed", tmp_path / "runs", tasks)
    assert [x["task_id"] for x in manifest["baselines"]] == list(tasks)
    assert all(not (Path(item["run_dir"]) / "review_approval.json").exists()
               for item in manifest["baselines"])
    assert all(not (Path(item["run_dir"]) / "experiment_records.jsonl").exists()
               for item in manifest["baselines"])
    assert not manifest["gpu_executed_by_seed"]
    assert not manifest["training_eligible"]
    assert len(batch._read_seed(tmp_path / "seed")["baselines"]) == 2
    capsys.readouterr()


def test_seed_default_is_other_five_training_tasks():
    assert len(batch.DEFAULT_TASKS) == 5
    assert set(batch.DEFAULT_TASKS) == SUPPORTED - {"elementwise_abs_015"}


def test_seed_refuses_existing_output_and_untrusted_task(tmp_path):
    (tmp_path / "seed").mkdir()
    with pytest.raises(ValueError):
        batch.seed(tmp_path / "seed", tmp_path / "runs", [TASK])
    with pytest.raises(ValueError):
        batch.seed(tmp_path / "new", tmp_path / "runs", ["elementwise_polynomial_001"])


def test_seed_tampering_or_manifest_changes_detected(tmp_path, capsys):
    workspace, item = _seed(tmp_path, capsys)
    (workspace / "manifest.json").write_text("{}")
    with pytest.raises(ValueError):
        batch._read_seed(workspace)


def test_source_snapshot_tampering_detected(tmp_path, capsys):
    workspace, item = _seed(tmp_path, capsys)
    path = Path(item["run_dir"]) / "attempt-001.py"
    path.write_text(path.read_text() + "# altered")
    with pytest.raises(Exception):
        batch._read_seed(workspace)


def test_baseline_plan_and_gpu_run_require_review_and_exact_opt_in(tmp_path, capsys, monkeypatch):
    workspace, item = _seed(tmp_path, capsys)
    plan = batch.baseline_plan(workspace)
    assert len(plan["operations"]) == 1
    assert plan["blocked"] == [f"Unapproved baseline: {TASK}"]
    called = []
    monkeypatch.setattr(batch, "execute_reviewed", lambda *a, **kw: called.append(kw))
    with pytest.raises(ValueError):
        batch.run_baselines(workspace, expected_hash=plan["plan_sha256"],
                            execute=True, ack=True)
    assert not called
    approve(item["run_dir"], expected_sha256=item["source_sha256"], reviewed=True)
    plan = batch.baseline_plan(workspace)
    assert not plan["blocked"]
    with pytest.raises(ValueError):
        batch.run_baselines(workspace, expected_hash="not-the-plan",
                            execute=True, ack=True)
    with pytest.raises(ValueError):
        batch.run_baselines(workspace, expected_hash=plan["plan_sha256"],
                            execute=False, ack=True)
    with pytest.raises(ValueError):
        batch.run_baselines(workspace, expected_hash=plan["plan_sha256"],
                            execute=True, ack=False)
    with pytest.raises(ValueError):
        batch.run_baselines(workspace, expected_hash=plan["plan_sha256"],
                            execute=True, ack=True, max_runs=25)
    assert not called


def test_baseline_batch_resume_and_no_duplicate_gpu_execution(tmp_path, capsys, monkeypatch):
    workspace, item = _seed(tmp_path, capsys)
    approve(item["run_dir"], expected_sha256=item["source_sha256"], reviewed=True)
    calls = []
    def fake_execute(path, *, sha256, timeout, acknowledged):
        assert acknowledged is True and sha256 == item["source_sha256"]
        calls.append(path)
        record = _gpu_baseline_evidence(item)
        _append_record(path, record)
        return record
    monkeypatch.setattr(batch, "execute_reviewed", fake_execute)
    initial = batch.baseline_plan(workspace)
    outcome = batch.run_baselines(
        workspace, expected_hash=initial["plan_sha256"], execute=True, ack=True)
    assert len(outcome["executed"]) == 1
    after = batch.baseline_plan(workspace)
    assert after["planned_gpu_runs"] == 0
    batch.run_baselines(workspace, expected_hash=after["plan_sha256"],
                        execute=True, ack=True)
    assert len(calls) == 1


def test_prepare_studies_preserves_v29_approval_and_no_gpu(tmp_path, capsys):
    root = _study(tmp_path, capsys)
    study, manifest, baseline, candidates = batch._studies(root)[0]
    assert manifest["task_id"] == TASK
    assert manifest["required_candidate_sessions"] == 3
    assert manifest["required_control_sessions"] == 2
    assert len(candidates) == 1
    candidate = candidates[0][1]
    assert inspect(candidate)["sha256"] == candidates[0][0]["source_sha256"]
    assert not (candidate / "review_approval.json").exists()
    assert batch.study_plan(root)["blocked"]


def test_study_batch_requires_all_candidate_reviews(tmp_path, capsys, monkeypatch):
    root = _study(tmp_path, capsys)
    plan = batch.study_plan(root)
    assert plan["planned_gpu_runs"] == 5
    assert any("Unapproved candidate" in s for s in plan["blocked"])
    calls = []
    monkeypatch.setattr(batch, "execute_pair", lambda *a, **kw: calls.append(kw))
    with pytest.raises(ValueError):
        batch.run_studies(root, expected_hash=plan["plan_sha256"], execute=True,
                          ack=True)
    assert not calls


def test_study_batch_auto_resume_keeps_controls_and_rewards_gated(tmp_path, capsys, monkeypatch):
    root = _study(tmp_path, capsys)
    path, manifest, base, candidates = batch._studies(root)[0]
    candidate_item, candidate_path = candidates[0]
    approve(candidate_path, expected_sha256=candidate_item["source_sha256"], reviewed=True)
    calls = []
    def fake_pair(parent, child, *, parent_sha256, child_sha256,
                  acknowledged, timeout, benchmark_profile):
        assert acknowledged is True and benchmark_profile == "default"
        parent_data, child_data = inspect(parent), inspect(child)
        assert parent_data["sha256"] == parent_sha256
        assert child_data["sha256"] == child_sha256
        count = len(calls)
        calls.append((str(parent), str(child)))
        row = _paired_evidence(
            manifest, parent_data, child_data,
            (datetime.fromisoformat(manifest["created_at"])
             + timedelta(seconds=100 + count)).isoformat(),
            speedup=1.0 if str(parent) == str(child) else 1.08)
        _append_record(child, row)
        return row
    monkeypatch.setattr(batch, "execute_pair", fake_pair)

    plan = batch.study_plan(root)
    assert plan["planned_gpu_runs"] == 5
    assert not plan["blocked"]
    assert [x["kind"] for x in plan["operations"]] == [
        "control", "control", "candidate", "candidate", "candidate"]
    part = batch.run_studies(
        root, expected_hash=plan["plan_sha256"],
        execute=True, ack=True, max_runs=2)
    assert len(part["executed"]) == 2
    assert batch.study_plan(root)["studies"][0]["control"] == "control_passed"
    resumed = batch.study_plan(root)
    assert resumed["planned_gpu_runs"] == 3
    batch.run_studies(root, expected_hash=resumed["plan_sha256"],
                      execute=True, ack=True, max_runs=3)
    assert len(calls) == 5
    final = batch.report_studies(root)
    assert final["gpu_executed_by_report"] is False
    result = final["studies"][0]["result"]
    assert result["negative_control"]["status"] == "control_passed"
    assert result["candidates"][0]["sessions"] == 3
    assert result["candidates"][0]["status"] == "provisionally_promising"
    assert result["training_eligible"] is False
    assert result["optimization_verified"] is False
    assert batch.study_plan(root)["planned_gpu_runs"] == 0


def test_failed_baseline_never_automatically_retried(tmp_path, capsys):
    workspace, item = _seed(tmp_path, capsys)
    approve(item["run_dir"], expected_sha256=item["source_sha256"], reviewed=True)
    record = _gpu_baseline_evidence(item)
    record["status"] = "correctness_failed"
    record["correctness"] = {"passed": False}
    _append_record(item["run_dir"], record)
    plan = batch.baseline_plan(workspace)
    assert plan["operations"] == []
    assert any("unsuccessfully" in x for x in plan["blocked"])


def test_plan_hash_changes_when_workspace_manifest_changes(tmp_path, capsys):
    workspace, item = _seed(tmp_path, capsys)
    approve(item["run_dir"], expected_sha256=item["source_sha256"], reviewed=True)
    original = batch.baseline_plan(workspace)["plan_sha256"]
    manifest_path = workspace / "manifest.json"
    contents = json.loads(manifest_path.read_text())
    contents["created_at"] = "2026-11-10T00:00:00+00:00"
    batch._write_manifest(workspace, contents)
    changed = batch.baseline_plan(workspace)["plan_sha256"]
    assert changed != original
    with pytest.raises(ValueError):
        batch.run_baselines(workspace, expected_hash=original,
                            execute=True, ack=True)


def test_failed_control_stops_batch_without_running_candidates(tmp_path, capsys, monkeypatch):
    root = _study(tmp_path, capsys)
    _, manifest, _, candidates = batch._studies(root)[0]
    item, path = candidates[0]
    approve(path, expected_sha256=item["source_sha256"], reviewed=True)
    calls = []
    def fake_pair(parent, child, *, parent_sha256, child_sha256,
                  acknowledged, timeout, benchmark_profile):
        calls.append((parent, child))
        record = _paired_evidence(
            manifest, inspect(parent), inspect(child),
            (datetime.fromisoformat(manifest["created_at"])
             + timedelta(seconds=200 + len(calls))).isoformat(),
            speedup=1.0,
        )
        if len(calls) == 1:
            # A real runner would persist the failed evidence before returning.
            record["status"] = "correctness_failed"
            record["correctness"] = {
                "passed": False, "failed_candidate": "child",
                "failed_case": "random", "error": "simulated"
            }
            record["benchmarks"] = []
        _append_record(child, record)
        return record
    monkeypatch.setattr(batch, "execute_pair", fake_pair)
    plan = batch.study_plan(root)
    assert len(plan["operations"]) == 5
    with pytest.raises(RuntimeError, match="non-evaluated"):
        batch.run_studies(root, expected_hash=plan["plan_sha256"],
                          execute=True, ack=True, max_runs=5)
    assert len(calls) == 1


def test_review_requires_typed_full_sha_before_approval(tmp_path, capsys, monkeypatch):
    workspace, item = _seed(tmp_path, capsys)
    # Force the interactive review path with mocked terminal IO only.
    monkeypatch.setattr(batch.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(batch.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "wrong")
    with pytest.raises(ValueError, match="Typed digest differs"):
        batch.review_seeds(workspace, interactive=True)
    assert not (Path(item["run_dir"]) / "review_approval.json").exists()
    monkeypatch.setattr("builtins.input", lambda prompt: item["source_sha256"])
    assert batch.review_seeds(workspace, interactive=True) == 1
    assert (Path(item["run_dir"]) / "review_approval.json").exists()



def _make_two_candidate_study(tmp_path, capsys):
    workspace, _ = _evaluated_seed(tmp_path, capsys)
    root = tmp_path / "studies"
    batch.prepare_studies(workspace, root, tmp_path / "runs",
                          ["512:4", "1024:4"])
    _, manifest, baseline, candidates = batch._studies(root)[0]
    for item, path in candidates:
        approve(path, expected_sha256=item["source_sha256"], reviewed=True)
    return root, manifest, baseline, candidates


def _make_noisy(row):
    """Force the pre-registered relative timing range to fail for one shape."""
    row["benchmarks"][0]["paired_rounds"][4]["timings_us"][0] *= 3.0
    return row


def test_candidate_noise_excludes_only_affected_variant_then_continues(
        tmp_path, capsys, monkeypatch):
    root, manifest, base, candidates = _make_two_candidate_study(tmp_path, capsys)
    bad = candidates[0][1]
    good = candidates[1][1]
    calls = []

    def fake_pair(parent, child, *, parent_sha256, child_sha256,
                  acknowledged, timeout, benchmark_profile):
        assert acknowledged is True
        assert benchmark_profile == "default"
        index = len(calls)
        calls.append(str(child))
        parent_data, child_data = inspect(parent), inspect(child)
        row = _paired_evidence(
            manifest, parent_data, child_data,
            (datetime.fromisoformat(manifest["created_at"])
             + timedelta(seconds=100 + index)).isoformat(),
            speedup=1.0 if str(parent) == str(child) else 1.08)
        if str(child) == str(bad):
            _make_noisy(row)
        _append_record(child, row)
        return row

    monkeypatch.setattr(batch, "execute_pair", fake_pair)
    initial = batch.study_plan(root)
    assert initial["planned_gpu_runs"] == 8  # 2 controls + 3 per candidate
    assert initial["blocked"] == []

    outcome = batch.run_studies(
        root, expected_hash=initial["plan_sha256"],
        execute=True, ack=True, max_runs=8,
    )
    assert len(calls) == 6
    assert calls.count(str(bad)) == 1  # no repeated noisy source
    assert calls.count(str(good)) == 3
    assert len(outcome["skipped_noisy_repetitions"]) == 2
    assert outcome["excluded_noisy_run_ids"] == [bad.name]
    assert outcome["training_eligible"] is False
    assert outcome["optimization_verified"] is False

    after = batch.study_plan(root)
    assert after["planned_gpu_runs"] == 0
    assert after["blocked"] == []
    assert len(after["excluded_noisy_candidates"]) == 1
    assert after["excluded_noisy_candidates"][0]["run_id"] == bad.name

    report = batch.report_studies(root)["studies"][0]["result"]
    outcomes = {
        tuple(sorted(c["config"].items())): c
        for c in report["candidates"]
    }
    assert outcomes[tuple(sorted({"block_size": 512, "num_warps": 4}.items()))]["status"] == "noisy_inconclusive"
    assert outcomes[tuple(sorted({"block_size": 1024, "num_warps": 4}.items()))]["sessions"] == 3
    assert report["training_eligible"] is False


def test_previous_noisy_candidate_does_not_block_other_candidates_on_resume(
        tmp_path, capsys):
    root, manifest, base, candidates = _make_two_candidate_study(tmp_path, capsys)
    base_data = inspect(base["run_dir"])
    bad_item, bad_path = candidates[0]
    bad_data = inspect(bad_path)
    started = datetime.fromisoformat(manifest["created_at"])

    for i in range(2):
        control = _paired_evidence(
            manifest, base_data, base_data,
            (started + timedelta(seconds=100 + i)).isoformat(),
            speedup=1.0)
        _append_record(base["run_dir"], control)

    noisy = _make_noisy(_paired_evidence(
        manifest, base_data, bad_data,
        (started + timedelta(seconds=200)).isoformat(),
        speedup=1.08))
    _append_record(bad_path, noisy)

    resumed = batch.study_plan(root)
    assert not resumed["blocked"]
    assert len(resumed["excluded_noisy_candidates"]) == 1
    assert resumed["planned_gpu_runs"] == 3
    assert all(x["child_run"] == str(candidates[1][1].resolve())
               for x in resumed["operations"])
    assert bad_item["source_sha256"] == resumed["excluded_noisy_candidates"][0]["source_sha256"]


def test_one_noisy_negative_control_blocks_future_overnight_runs(
        tmp_path, capsys):
    root, manifest, base, candidates = _make_two_candidate_study(tmp_path, capsys)
    base_data = inspect(base["run_dir"])
    started = datetime.fromisoformat(manifest["created_at"])
    control = _make_noisy(_paired_evidence(
        manifest, base_data, base_data,
        (started + timedelta(seconds=100)).isoformat(),
        speedup=1.0))
    _append_record(base["run_dir"], control)
    plan = batch.study_plan(root)
    assert any("Noisy prior negative control" in reason
               for reason in plan["blocked"])
    with pytest.raises(ValueError, match="Batch blocked"):
        batch.run_studies(root, expected_hash=plan["plan_sha256"],
                          execute=True, ack=True)


def test_a_completed_three_session_candidate_with_one_bad_session_is_excluded(
        tmp_path, capsys):
    root, manifest, base, candidates = _make_two_candidate_study(tmp_path, capsys)
    base_data = inspect(base["run_dir"])
    bad_item, bad_path = candidates[0]
    bad_data = inspect(bad_path)
    started = datetime.fromisoformat(manifest["created_at"])
    for i in range(2):
        _append_record(base["run_dir"], _paired_evidence(
            manifest, base_data, base_data,
            (started + timedelta(seconds=100 + i)).isoformat(), speedup=1))
    for i in range(3):
        row = _paired_evidence(
            manifest, base_data, bad_data,
            (started + timedelta(seconds=200 + i)).isoformat(), speedup=1.08)
        if i == 2:
            _make_noisy(row)
        _append_record(bad_path, row)
    plan = batch.study_plan(root)
    assert not plan["blocked"]
    assert len(plan["excluded_noisy_candidates"]) == 1
    assert plan["excluded_noisy_candidates"][0]["recorded_sessions"] == 3
    assert plan["planned_gpu_runs"] == 3

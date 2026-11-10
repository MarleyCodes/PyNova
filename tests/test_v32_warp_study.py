"""CPU-only v0.32 experiment integrity, boundedness and resume tests."""
from datetime import datetime, timedelta
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import pytest

from autokernel import batch_workflow as batch
from autokernel import v32_warp_study as v32
from autokernel.approval import verify
from autokernel.task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION
from test_v31_batch_workflow import _append_record, _make_noisy, _paired_evidence


def _evaluated_five_task_workspace(tmp_path, capsys):
    from autokernel import v32_warp_study as v32

    workspace = tmp_path / "seed"
    made = batch.seed(workspace, tmp_path / "runs", v32.TASKS)
    capsys.readouterr()
    batch.authorize_seeds(workspace)
    for item in made["baselines"]:
        task = item["task_id"]
        spec = EVALUATIONS[task]
        record = {
            "record_type": "reviewed_container_candidate_evaluation",
            "run_id": item["run_id"],
            "source_sha256": item["source_sha256"], "task_id": task,
            "source_kind": "trusted_template_parameter_proposal",
            "timestamp": "2026-11-09T20:01:00+00:00",
            "status": "evaluated", "process_returncode": 0,
            "candidate_evaluated": True, "evaluation_version": EVALUATION_VERSION,
            "correctness": {
                "passed": True,
                "tests_passed": len(spec.correctness_cases(BY_ID[task])),
            },
            "benchmarks": [
                {
                    "input_size": math.prod(shape),
                    "input_shape": list(shape),
                    "dtype": BY_ID[task].dtype,
                    "raw_timings_us": {
                        "compiled": [2.0] * 5, "candidate": [2.0] * 5,
                    },
                    "median_us": {"compiled": 2.0, "candidate": 2.0},
                    "speedup_vs_compiled": 1.0,
                }
                for shape in spec.benchmark_shapes
            ],
            "image_id": "sha256:" + "a" * 64,
        }
        with (Path(item["run_dir"]) / "experiment_records.jsonl").open(
                "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
    return workspace


@pytest.fixture
def created(tmp_path, capsys):
    workspace = _evaluated_five_task_workspace(tmp_path, capsys)
    root = tmp_path / "v32-studies"
    scope = v32.prepare(workspace, root, tmp_path / "runs")
    return workspace, root, scope


def test_prepare_preregisters_six_new_variants_for_all_five_tasks(created):
    workspace, root, scope = created
    assert scope["max_paired_gpu_sessions"] == 100
    assert scope["planned_paired_gpu_sessions"] == 100
    assert scope["recorded_paired_sessions"] == 0
    assert not scope["blocked"]
    assert not scope["excluded_noisy_candidates"]
    assert len(scope["studies"]) == 5
    assert len(scope["configs"]) == 6
    for _, manifest, baseline, candidates in batch._studies(root):
        assert len(candidates) == 6
        assert manifest["required_control_sessions"] == 2
        assert manifest["required_candidate_sessions"] == 3
        assert {(c["config"]["block_size"], c["config"]["num_warps"])
                for c, _ in candidates} == set(v32.CONFIGS)
        for candidate, directory in candidates:
            record = verify(directory)
            assert record["record_type"] == "candidate_trusted_template_verification"
            assert record["human_source_reviewed"] is False
            assert record["training_eligible"] is False
            assert not (directory / "review_approval.json").exists()


def test_v32_prepare_is_idempotent_and_does_not_duplicate_candidates(created):
    workspace, root, first = created
    manifest_before = sorted(
        (p.name, (p / "manifest.sha256").read_text()) for p in root.iterdir() if p.is_dir())
    second = v32.prepare(workspace, root, root.parent / "runs")
    manifest_after = sorted(
        (p.name, (p / "manifest.sha256").read_text()) for p in root.iterdir() if p.is_dir())
    assert first["planned_paired_gpu_sessions"] == second["planned_paired_gpu_sessions"]
    assert manifest_after == manifest_before


def test_v32_run_requires_explicit_gpu_risk_acknowledgement(created):
    workspace, root, _ = created
    with pytest.raises(ValueError, match="acknowledge-gpu"):
        v32.execute(workspace, root, acknowledged=False)


def test_v32_rejects_modified_preregistration_even_if_manifest_rehashed(created):
    workspace, root, _ = created
    task = v32.TASKS[0]
    study = root / task
    p = study / "manifest.json"
    content = json.loads(p.read_text())
    content["candidates"][0]["config"] = {"block_size": 2048, "num_warps": 8}
    data = json.dumps(content, indent=2) + "\n"
    p.write_text(data)
    import hashlib
    (study / "manifest.sha256").write_text(
        hashlib.sha256(data.encode()).hexdigest() + "\n")
    with pytest.raises(ValueError):
        v32.validate(workspace, root)


def test_v32_rejects_incomplete_task_roster(tmp_path, capsys):
    workspace = tmp_path / "seed"
    batch.seed(workspace, tmp_path / "runs", [v32.TASKS[0]])
    capsys.readouterr()
    with pytest.raises(ValueError, match="exact five"):
        v32._baseline_roster(workspace)


def test_v32_report_is_observational_and_does_not_run_gpu(created, tmp_path):
    workspace, root, _ = created
    output = root / "report-v32.json"
    summary = v32.report(workspace, root, output)
    assert summary["status"] == "partial_or_blocked_observation"
    body = json.loads(output.read_text())
    markdown = output.with_suffix(".md")
    assert markdown.is_file()
    assert "not reliable" in markdown.read_text()
    assert "Training reward eligibility: **false**" in markdown.read_text()
    assert body["training_eligible"] is False
    assert body["optimization_verified"] is False
    assert body["independent_holdout_validation"] is False
    assert body["multiple_comparisons_adjusted"] is False
    assert len(body["results"]) == 5
    assert body["scope"]["planned_paired_gpu_sessions"] == 100
    assert all(len(study["result"]["candidates"]) == 6
               for study in body["results"])


@pytest.mark.parametrize("script", (
    "v32_start_overnight.sh", "v32_warp_overnight.sh",
))
def test_v32_shell_syntax(script):
    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        ["bash", "-n", str(repo / "scripts" / script)],
        capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("command", (
    ["bash", "scripts/v32_start_overnight.sh"],
    ["bash", "scripts/v32_warp_overnight.sh"],
))
def test_v32_unacknowledged_overnight_invocations_fail_closed(command):
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(command, cwd=repo, capture_output=True,
                            text=True, timeout=10)
    assert result.returncode == 2
    assert "Usage" in result.stderr


def test_v32_preserves_noisy_control_and_isolates_explicit_new_attempt(
        created, tmp_path, monkeypatch):
    workspace, root, _ = created
    _, manifest, baseline, _ = batch._studies(root)[0]
    calls = []

    def noisy_pair(parent, child, *, paired_study_id, **kwargs):
        calls.append(child)
        assert parent == child
        assert paired_study_id == manifest["paired_study_id"]
        timestamp = (datetime.fromisoformat(manifest["created_at"])
                     + timedelta(seconds=10)).isoformat()
        row = _make_noisy(_paired_evidence(manifest, baseline, baseline, timestamp, 1.0))
        row["paired_study_id"] = paired_study_id
        _append_record(Path(child), row)
        return row

    monkeypatch.setattr(batch, "execute_pair", noisy_pair)
    with pytest.raises(RuntimeError, match="noisy SAME-SOURCE"):
        v32.execute(workspace, root, acknowledged=True)
    with pytest.raises(ValueError, match="Noisy prior negative control"):
        v32.execute(workspace, root, acknowledged=True)
    assert len(calls) == 1

    # Preregister while the previous attempt's recorded timestamp is still
    # in-window. Timestamp filtering alone would inherit the failed control.
    fresh = v32.prepare(workspace, tmp_path / "another-attempt", tmp_path / "runs")
    assert fresh["recorded_paired_sessions"] == 0
    assert fresh["planned_paired_gpu_sessions"] == 100
    assert not fresh["blocked"]

    output = root / "report-v32-partial.json"
    v32.report(workspace, root, output)
    report = json.loads(output.read_text())
    assert report["scope"]["recorded_paired_sessions"] == 1
    assert report["scope"]["studies"][0]["control_evidence"][0]["shapes"]
    assert "control_noisy" in output.with_suffix(".md").read_text()


def test_v32_stops_on_biased_second_control_before_other_tasks(created, monkeypatch):
    workspace, root, _ = created
    _, manifest, baseline, _ = batch._studies(root)[0]
    calls = []

    def biased_pair(parent, child, *, paired_study_id, **kwargs):
        calls.append(child)
        assert parent == child == str(baseline["run_dir"])
        timestamp = (datetime.fromisoformat(manifest["created_at"])
                     + timedelta(seconds=len(calls))).isoformat()
        row = _paired_evidence(manifest, baseline, baseline, timestamp, 1.06)
        row["paired_study_id"] = paired_study_id
        _append_record(Path(child), row)
        return row

    monkeypatch.setattr(batch, "execute_pair", biased_pair)
    with pytest.raises(RuntimeError, match="control_bias_or_drift"):
        v32.execute(workspace, root, acknowledged=True)
    assert len(calls) == 2


def test_v32_detached_launcher_keeps_lock_through_worker(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for name in ("v32_start_overnight.sh", "v32_warp_overnight.sh"):
        shutil.copy(repo / "scripts" / name, scripts)
    (tmp_path / "training/v31-baseline-seeds").mkdir(parents=True)
    (tmp_path / ".venv/bin").mkdir(parents=True)
    (tmp_path / "bin").mkdir()
    docker = tmp_path / "bin/docker"
    docker.write_text(
        "#!/usr/bin/env bash\n"
        "[[ $1 == image && $2 == inspect ]] || exit 2\n"
        "echo sha256:" + "a" * 64 + "\n")
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", str(docker.parent), prepend=":")
    monkeypatch.setenv("PYTHONPATH", str(repo), prepend=":")
    python = tmp_path / ".venv/bin/python"
    python.write_text('''#!/usr/bin/env bash
set -eu
case "$1" in
  -c) exec python3 "$@" ;;
  -m)
    case "$2 $3" in
      "pytest -q") [[ "$4" == tests ]]; echo tests >> order ;;
      "autokernel.v32_warp_study prepare")
        [[ "$7" == training/v32-warp-studies-lock-test ]]
        echo prepare >> order
        echo '{"blocked":[],"max_paired_gpu_sessions":100,"task_ids":[1,2,3,4,5],"configs":[1,2,3,4,5,6],"planned_paired_gpu_sessions":100}'
        ;;
      "autokernel.v32_warp_study run")
        if flock -n training/.v31_runner.lock true; then exit 1; fi
        echo locked-worker >> order ;;
      "autokernel.v32_warp_study report") echo report >> order ;;
      *) exit 2 ;;
    esac ;;
  *) exit 2 ;;
esac
''')
    python.chmod(0o755)

    command = ["bash", "scripts/v32_start_overnight.sh",
               "--acknowledge-gpu-container-risk", "--attempt", "lock-test"]
    result = subprocess.run(["flock", "training/.v31_runner.lock", *command],
                            cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 3
    order = tmp_path / "order"
    assert not order.exists()

    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    log = next((tmp_path / "training").glob("v32-overnight-*.log"))
    deadline = time.monotonic() + 5
    while "V32 STATUS:" not in log.read_text() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "V32 STATUS: COMPLETED" in log.read_text()
    assert order.read_text().splitlines() == ["tests", "prepare", "prepare", "locked-worker", "report"]

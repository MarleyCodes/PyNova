"""CPU-only checks of the unattended mode's narrow scope and entry points."""
from pathlib import Path
import subprocess

import pytest

from autokernel import overnight_guard as guard


def _fixture_roster(monkeypatch):
    tasks = sorted(guard.DEFAULT_TASKS)
    rows = [
        {
            "task_id": task, "run_dir": str(Path("/tmp") / f"run-base-{i}"),
            "run_id": f"run-base-{i}", "source_sha256": str(i) * 64,
            "config": dict(guard.BASE_PARAMS),
        }
        for i, task in enumerate(tasks)
    ]
    monkeypatch.setattr(guard, "_read_seed", lambda workspace: {
        "baselines": rows,
    })
    verified = []
    monkeypatch.setattr(guard, "_canonical",
                        lambda run, digest: verified.append((str(run), digest)))
    studies = []
    for row in rows:
        manifest = {
            "task_id": row["task_id"], "baseline_parameters": guard.BASE_PARAMS,
            "required_candidate_sessions": 3, "required_control_sessions": 2,
        }
        baseline = {
            "run_dir": Path(row["run_dir"]).resolve(),
            "sha256": row["source_sha256"],
        }
        candidates = [
            (
                {
                    "config": {"block_size": block, "num_warps": warps},
                    "source_sha256": str(block) * 16,
                },
                Path("/tmp") / f"run-candidate-{row['task_id']}-{block}",
            )
            for block, warps in sorted(guard.EXPECTED_CONFIGS)
        ]
        studies.append((Path("/tmp") / row["task_id"], manifest, baseline, candidates))
    monkeypatch.setattr(guard, "_studies", lambda root: studies)
    return rows, studies, verified


def test_overnight_scope_matches_only_five_predefined_tasks(monkeypatch):
    rows, studies, verified = _fixture_roster(monkeypatch)
    result = guard.check_baselines("seed")
    assert len(result["task_ids"]) == 5
    assert result["max_total_baseline_evaluations"] == 5
    assert result["gpu_executed_by_check"] is False
    result = guard.check_studies("seed", "studies")
    assert result["max_total_paired_evaluations"] == 55
    assert result["training_eligible"] is False
    assert len(verified) == 2 * 5 + 3 * 5


def test_overnight_rejects_incomplete_baseline_roster(monkeypatch):
    rows, studies, verified = _fixture_roster(monkeypatch)
    rows.pop()
    with pytest.raises(ValueError, match="five predefined"):
        guard.check_baselines("seed")


def test_overnight_rejects_changes_to_study_launch_grid(monkeypatch):
    rows, studies, verified = _fixture_roster(monkeypatch)
    _, _, _, candidates = studies[0]
    candidates[0][0]["config"]["block_size"] = 2048
    with pytest.raises(ValueError, match="preregistered grid"):
        guard.check_studies("seed", "studies")


def test_overnight_rejects_extra_studies(monkeypatch):
    rows, studies, verified = _fixture_roster(monkeypatch)
    studies.append(studies[0])
    with pytest.raises(ValueError, match="study roster"):
        guard.check_studies("seed", "studies")


def test_overnight_accepts_canonical_template_verification(
        tmp_path, capsys):
    from autokernel.batch_workflow import seed, authorize_seeds

    manifest = seed(tmp_path / "seed", tmp_path / "runs",
                    ["elementwise_relu_006"])
    capsys.readouterr()
    item = manifest["baselines"][0]
    authorize_seeds(tmp_path / "seed")
    authorized = guard._canonical(item["run_dir"], item["source_sha256"])
    assert authorized["record_type"] == "candidate_trusted_template_verification"
    assert authorized["human_source_reviewed"] is False


def test_overnight_accepts_existing_manual_review_only_for_exact_fixed_template(
        tmp_path, capsys):
    from autokernel.approval import approve
    from autokernel.batch_workflow import seed

    manifest = seed(tmp_path / "seed", tmp_path / "runs",
                    ["elementwise_square_016"])
    capsys.readouterr()
    item = manifest["baselines"][0]
    manual = approve(item["run_dir"], expected_sha256=item["source_sha256"],
                     reviewed=True)
    assert manual["record_type"] == "candidate_review_approval"

    authorized = guard._canonical(item["run_dir"], item["source_sha256"])
    assert authorized["record_type"] == "candidate_review_approval"
    assert not (Path(item["run_dir"]) / "trusted_template_verification.json").exists()


def test_overnight_rejects_manually_approved_but_unallowlisted_origin(
        tmp_path, capsys):
    from autokernel.approval import approve
    from autokernel.correctness_first import build_candidate

    item = build_candidate(
        task_id="elementwise_square_016",
        proposal_text='{"block_size":256,"num_warps":4}',
        runs_dir=tmp_path / "runs", origin="manual_parameters",
    )
    capsys.readouterr()
    approve(item["run_dir"], expected_sha256=item["source_sha256"], reviewed=True)
    with pytest.raises(ValueError, match="not allowlisted"):
        guard._canonical(item["run_dir"], item["source_sha256"])


def test_overnight_rejects_tampered_provenance_after_manual_review(
        tmp_path, capsys):
    from autokernel.approval import approve
    from autokernel.batch_workflow import seed
    import json

    manifest = seed(tmp_path / "seed", tmp_path / "runs",
                    ["elementwise_cube_017"])
    capsys.readouterr()
    item = manifest["baselines"][0]
    approve(item["run_dir"], expected_sha256=item["source_sha256"], reviewed=True)
    metadata_path = Path(item["run_dir"]) / "constrained_provenance.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["renderer_sha256"] = "f" * 64
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="not allowlisted"):
        guard._canonical(item["run_dir"], item["source_sha256"])


@pytest.mark.parametrize("filename", (
    "v31_trusted_batch.sh", "v31_start_overnight.sh",
))
def test_shell_scripts_parse_without_execution(filename):
    root = Path(__file__).resolve().parents[1]
    outcome = subprocess.run(
        ["bash", "-n", str(root / "scripts" / filename)],
        capture_output=True, text=True, check=False, timeout=5,
    )
    assert outcome.returncode == 0, outcome.stderr


def test_launchers_reject_unacknowledged_unattended_mode():
    root = Path(__file__).resolve().parents[1]
    for command in (
        ["bash", "scripts/v31_start_overnight.sh"],
        ["bash", "scripts/v31_trusted_batch.sh", "--overnight"],
    ):
        outcome = subprocess.run(
            command, cwd=root, capture_output=True, text=True, timeout=5,
            check=False,
        )
        assert outcome.returncode == 2
        assert "Usage" in outcome.stderr

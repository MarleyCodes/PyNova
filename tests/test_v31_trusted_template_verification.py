"""v0.31 delegated trusted-template verification, CPU-only (no GPU/Docker)."""
import json
from pathlib import Path

import pytest

from autokernel import batch_workflow as batch
from autokernel.approval import (
    ApprovalError, approve, inspect, revoke, verify, verify_trusted_template,
)
from autokernel.correctness_first import build_candidate


def _seed(tmp_path, capsys, tasks=("elementwise_square_016",)):
    result = batch.seed(tmp_path / "seed", tmp_path / "runs", tasks)
    capsys.readouterr()
    return tmp_path / "seed", result["baselines"]


def test_auto_verify_creates_truthful_nonhuman_record_and_is_resumable(tmp_path, capsys):
    work, rows = _seed(tmp_path, capsys)
    pre = batch.baseline_plan(work)
    assert pre["blocked"]
    result = batch.authorize_seeds(work)
    assert result == {
        "canonical_templates_verified": 1,
        "human_source_review_claimed": False,
        "gpu_executed": False,
        "training_eligible": False,
    }
    item = rows[0]
    path = Path(item["run_dir"])
    assert not (path / "review_approval.json").exists()
    assert not (path / "experiment_records.jsonl").exists()
    attestation = verify(path)
    assert attestation["record_type"] == "candidate_trusted_template_verification"
    assert attestation["human_source_reviewed"] is False
    assert attestation["operator_attestation"] is None
    assert attestation["source_sha256"] == item["source_sha256"]
    assert attestation["training_eligible"] is False
    assert attestation["execution_authorized"] is False
    assert batch.baseline_plan(work)["blocked"] == []
    assert batch.authorize_seeds(work)["canonical_templates_verified"] == 0


def test_multiple_templates_authorized_in_one_cpu_only_command(tmp_path, capsys):
    work, rows = _seed(tmp_path, capsys, (
        "elementwise_square_016", "elementwise_cube_017", "elementwise_relu_006"))
    assert batch.authorize_seeds(work)["canonical_templates_verified"] == 3
    assert all(verify(x["run_dir"])["human_source_reviewed"] is False for x in rows)


def test_wrong_hash_rejected_before_verification(tmp_path, capsys):
    work, items = _seed(tmp_path, capsys)
    with pytest.raises(ApprovalError, match="source SHA-256"):
        verify_trusted_template(items[0]["run_dir"], expected_sha256="f" * 64)
    assert not (Path(items[0]["run_dir"]) / "trusted_template_verification.json").exists()


def test_nonallowlisted_origin_does_not_get_canonical_verification(tmp_path, capsys):
    record = build_candidate(
        task_id="elementwise_square_016",
        proposal_text='{"block_size":256,"num_warps":4}',
        runs_dir=tmp_path / "runs", origin="manual_parameters",
    )
    capsys.readouterr()
    with pytest.raises(ApprovalError, match="not allowlisted"):
        verify_trusted_template(record["run_dir"],
                                expected_sha256=record["source_sha256"])
    assert not (Path(record["run_dir"]) / "trusted_template_verification.json").exists()


@pytest.mark.parametrize("key,value", [
    ("renderer_sha256", "f" * 64),
    ("source_origin", "model_generated_python"),
    ("template_version", "unrecognized"),
    ("origin", "hf_model_unrestricted"),
])
def test_tampered_provenance_is_rejected(tmp_path, capsys, key, value):
    work, items = _seed(tmp_path, capsys)
    path = Path(items[0]["run_dir"]) / "constrained_provenance.json"
    provenance = json.loads(path.read_text())
    provenance[key] = value
    path.write_text(json.dumps(provenance))
    # Also assert the deeper canonical verifier rejects the same corruption.
    with pytest.raises(ApprovalError):
        verify_trusted_template(items[0]["run_dir"],
                                expected_sha256=items[0]["source_sha256"])
    # Workspace validation may reject tampering first (ValueError); the
    # template verifier also rejects it (ApprovalError, a ValueError subclass).
    with pytest.raises(ValueError):
        batch.authorize_seeds(work)
    assert not (Path(items[0]["run_dir"]) / "trusted_template_verification.json").exists()


def test_tampering_after_auto_verification_invalidates_runner_gate(tmp_path, capsys):
    work, items = _seed(tmp_path, capsys)
    batch.authorize_seeds(work)
    path = Path(items[0]["run_dir"]) / "constrained_provenance.json"
    contents = json.loads(path.read_text())
    contents["renderer_sha256"] = "a" * 64
    path.write_text(json.dumps(contents))
    with pytest.raises(ApprovalError):
        verify(items[0]["run_dir"])


def test_revocation_blocks_canonical_verification(tmp_path, capsys):
    work, items = _seed(tmp_path, capsys)
    batch.authorize_seeds(work)
    record = revoke(items[0]["run_dir"])
    assert record["execution_authorized"] is False
    with pytest.raises(ApprovalError, match="revoked"):
        verify(items[0]["run_dir"])
    with pytest.raises(ApprovalError, match="revoked"):
        verify_trusted_template(
            items[0]["run_dir"], expected_sha256=items[0]["source_sha256"])


def test_manual_and_canonical_records_cannot_coexist(tmp_path, capsys):
    work, items = _seed(tmp_path, capsys)
    batch.authorize_seeds(work)
    with pytest.raises(ApprovalError, match="cannot mix"):
        approve(items[0]["run_dir"],
                expected_sha256=items[0]["source_sha256"], reviewed=True)


def test_auto_verification_preflights_all_before_writing_any(tmp_path, capsys):
    work, rows = _seed(tmp_path, capsys, (
        "elementwise_square_016", "elementwise_cube_017"))
    second = Path(rows[1]["run_dir"]) / "constrained_provenance.json"
    contents = json.loads(second.read_text())
    contents["origin"] = "non_allowlisted_source"
    second.write_text(json.dumps(contents))
    # Both rejection paths are valid. The key invariant is fail-closed
    # preflight: no verification record is written for any candidate.
    with pytest.raises(ValueError):
        batch.authorize_seeds(work)
    assert all(not (Path(item["run_dir"]) / "trusted_template_verification.json").exists()
               for item in rows)


def test_auto_verified_source_is_accepted_by_exact_hash_staging(tmp_path, capsys):
    from autokernel.container_runner import _verify_and_stage, RunnerError
    work, items = _seed(tmp_path, capsys)
    batch.authorize_seeds(work)
    stagedir = tmp_path / "staged"
    stagedir.mkdir()
    details, staged = _verify_and_stage(
        Path(items[0]["run_dir"]), items[0]["source_sha256"], stagedir)
    assert staged.read_text() == details["source"]
    with pytest.raises(RunnerError):
        _verify_and_stage(
            Path(items[0]["run_dir"]), "f" * 64, stagedir)



def test_guided_gpu_command_does_not_run_without_explicit_prompt_confirmation(
        tmp_path, capsys, monkeypatch):
    work, items = _seed(tmp_path, capsys)
    batch.authorize_seeds(work)
    monkeypatch.setattr(batch.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(batch.sys.stdout, "isatty", lambda: True)
    launched = []
    monkeypatch.setattr(batch, "execute_reviewed",
                        lambda *args, **kw: launched.append((args, kw)))
    monkeypatch.setattr("builtins.input", lambda prompt: "no")
    with pytest.raises(ValueError, match="acknowledgement"):
        batch.guided_baselines(work, max_runs=1)
    assert launched == []


def test_guided_gpu_command_requires_real_tty(tmp_path, capsys, monkeypatch):
    work, items = _seed(tmp_path, capsys)
    batch.authorize_seeds(work)
    monkeypatch.setattr(batch.sys.stdin, "isatty", lambda: False)
    with pytest.raises(ValueError, match="interactive terminal"):
        batch.guided_baselines(work, max_runs=1)


def test_bootstrap_creates_and_verifies_without_gpu(tmp_path, capsys):
    out = batch.bootstrap(tmp_path / "seed", tmp_path / "runs",
                          ["elementwise_square_016"])
    assert out["created_baselines"] == 1
    assert out["canonical_templates_verified"] == 1
    assert out["baseline_plan"]["planned_gpu_runs"] == 1
    assert out["baseline_plan"]["blocked"] == []
    assert out["human_source_review_claimed"] is False
    assert out["gpu_executed"] is False
    capsys.readouterr()

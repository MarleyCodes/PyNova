"""CPU-only fail-closed tests for audited repair context and generator gating."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autokernel import drkernel, native_repair, native_runner
from autokernel.native_contracts import digest


SOURCE = b"class ModelNew:\n    def forward(self, x):\n        return x\n"


@pytest.fixture
def audited_run(tmp_path, monkeypatch):
    run = tmp_path / "reviewed"
    run.mkdir()
    (run / "candidate.py").write_bytes(SOURCE)
    approval = {
        "task": "polynomial", "source_sha256": digest(SOURCE),
        "contract_sha256": "a" * 64, "harness_sha256": "b" * 64,
        "image_id": "sha256:" + "c" * 64,
    }
    receipt = {
        "approval": approval, "status": "correctness_failed",
        "correctness": False, "performance": None,
        "rounds": [{"candidate": {"status": "ok"},
                    "reference": {"status": "ok"}}],
        "training_eligible": False,
    }
    (run / "native_result.json").write_text(json.dumps(receipt))
    monkeypatch.setattr(native_runner, "verify", lambda parent: approval)
    monkeypatch.setattr(native_runner, "audit",
                        lambda parent, require_success=False: receipt)
    return run, approval, receipt


def test_audited_failure_creates_bounded_repair_context(audited_run):
    run, approval, receipt = audited_run
    context = native_repair.prepare_repair(run, "polynomial")
    assert context["status"] == "correctness_failed"
    assert context["messages"][1]["content"] == SOURCE.decode()
    assert "correctness_failed" in context["messages"][2]["content"]
    assert context["lineage"]["parent_sha256"] == approval["source_sha256"]
    assert context["lineage"]["feedback_sha256"] == digest(
        (run / "native_result.json").read_bytes())
    assert context["candidate_executed"] is False
    assert context["training_eligible"] is False
    assert context["approved_for_execution"] is False


def test_task_mismatch_and_unsupported_prompt_rejected(audited_run):
    run, _, _ = audited_run
    with pytest.raises(native_repair.RepairContextError, match="task"):
        native_repair.prepare_repair(run, "stateful_affine")
    with pytest.raises(native_repair.RepairContextError, match="prompt"):
        native_repair.prepare_repair(run, "drkernel_5520_topk_softplus")


def test_changed_candidate_bytes_rejected(audited_run):
    run, _, _ = audited_run
    (run / "candidate.py").write_bytes(SOURCE + b"# altered\n")
    with pytest.raises(native_repair.RepairContextError, match="SHA-256"):
        native_repair.prepare_repair(run, "polynomial")


def test_changed_receipt_bytes_rejected(audited_run):
    run, _, _ = audited_run
    (run / "native_result.json").write_text(json.dumps({"status": "forged"}))
    with pytest.raises(native_repair.RepairContextError, match="Feedback bytes"):
        native_repair.prepare_repair(run, "polynomial")


def test_infrastructure_abstains(audited_run):
    run, _, receipt = audited_run
    receipt["status"] = "infrastructure_failure"
    (run / "native_result.json").write_text(json.dumps(receipt))
    with pytest.raises(native_repair.RepairContextError, match="candidate-attributable"):
        native_repair.prepare_repair(run, "polynomial")


def test_revoked_or_unaudited_parent_rejected(audited_run, monkeypatch):
    run, _, _ = audited_run
    def deny(*args, **kwargs):
        raise ValueError("Approval revoked or evidence tampered")
    monkeypatch.setattr(native_runner, "audit", deny)
    with pytest.raises(native_repair.RepairContextError, match="Parent verification"):
        native_repair.prepare_repair(run, "polynomial")


def test_repair_preflight_happens_before_any_gpu_or_model_load(audited_run, monkeypatch):
    run, _, _ = audited_run
    def deny(*args, **kwargs):
        raise ValueError("Unverified source")
    monkeypatch.setattr(native_runner, "audit", deny)
    monkeypatch.setattr(drkernel, "download_snapshot",
                        lambda *args, **kwargs: pytest.fail("Loaded model before verification"))
    args = SimpleNamespace(parent_run=run, task="polynomial")
    with pytest.raises(native_repair.RepairContextError):
        drkernel.generate_response(args, {}, {})


def test_dry_run_cli_does_not_show_candidate_source(audited_run, capsys):
    run, _, _ = audited_run
    assert native_repair.main([str(run), "--task", "polynomial"]) == 0
    output = capsys.readouterr().out
    assert "parent-run" in output
    assert "class ModelNew" not in output
    assert json.loads(output)["training_eligible"] is False

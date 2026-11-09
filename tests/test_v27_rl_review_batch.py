"""Batch audit v0.27 — no model, source import, Docker or GPU."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from training import rl_review_batch as batch


def test_detects_dangling_pointer_input_return_and_malformed_grid():
    source = """
import torch
import triton
def candidate(x):
    p = torch.empty_like(x).data_ptr()
    kernel[(lambda n: n)(x.numel()), 256](x.data_ptr(), p)
    return x.to(device='cuda')
"""
    codes = {w["code"] for w in batch.audit_source(source)}
    assert "temporary_allocation_pointer" in codes
    assert "raw_tensor_pointer" in codes
    assert "returns_input" in codes
    assert "suspicious_launch_grid" in codes
    assert "check_noncontiguous_input" in codes


def test_flags_suspect_math_as_advisory_not_proof():
    source = """
def candidate(x):
    return x
def gelu_kernel(x):
    erf = x / (1 + x*x)
    return erf
"""
    codes = {w["code"] for w in batch.audit_source(source)}
    assert "review_handwritten_gelu" in codes
    assert "returns_input" in codes


def test_harmless_source_can_have_no_critical_warnings():
    source = """
def candidate(x):
    y = torch.empty_like(x)
    y.stride(0)
    return y
"""
    assert batch.audit_source(source) == []


def test_bundle_archives_verified_complete_source_without_execution(tmp_path):
    run_dir = tmp_path / "run-123"
    run_dir.mkdir()
    raw = b"raise RuntimeError('NEVER EXECUTE ME')\r\n"
    snap = run_dir / "attempt-001.py"
    snap.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    manifest_dir = tmp_path / "manifest"
    manifest_dir.mkdir()
    (manifest_dir / "manifest.json").write_text(
        json.dumps({"rollout_sha256": "rollout-digest"}))
    candidate = {
        "task_id": "elementwise_abs_015",
        "sample_index": 1, "source_sha256": digest,
    }
    result_path = tmp_path / "bundle.zip"
    with (patch.object(batch, "_checked_manifest", return_value=(
              {"rollout_sha256": "rollout-digest"}, [(candidate, run_dir)])),
          patch.object(batch, "inspect", return_value={
              "sha256": digest, "snapshot": "attempt-001.py",
          })):
        summary = batch.bundle(rollout="unused", manifest_dir=manifest_dir,
                               output=result_path)
    assert summary["candidate_count"] == 1
    assert summary["generated_source_executed"] is False
    assert summary["source_review_completed"] is False
    with ZipFile(result_path) as f:
        names = f.namelist()
        assert "review.md" in names
        assert "summary.json" in names
        assert "export_manifest.json" in names
        assert f.read(summary["records"][0]["file"]) == raw
        assert "NEVER EXECUTE ME" in f.read("review.md").decode()
    with pytest.raises(ValueError, match="already exists"):
        batch.bundle(rollout="unused", manifest_dir=manifest_dir,
                     output=result_path)


def test_refuses_mismatched_source_hash(tmp_path):
    run_dir = tmp_path / "run-123"
    run_dir.mkdir()
    (run_dir / "attempt-001.py").write_text("print('not executed')\n")
    manifest_dir = tmp_path / "manifest"
    manifest_dir.mkdir()
    (manifest_dir / "manifest.json").write_text("{}")
    candidate = {"task_id": "elementwise_abs_015", "sample_index": 1,
                 "source_sha256": "0" * 64}
    with (patch.object(batch, "_checked_manifest",
                       return_value=({"rollout_sha256": "sha"}, [(candidate, run_dir)])),
          patch.object(batch, "inspect",
                       return_value={"sha256": candidate["source_sha256"],
                                     "snapshot": "attempt-001.py"})):
        with pytest.raises(ValueError, match="changed"):
            batch.bundle(rollout="unused", manifest_dir=manifest_dir,
                         output=tmp_path / "bundle.zip")
    assert not (tmp_path / "bundle.zip").exists()

"""CPU-only tests: independent general Triton review preflight.

No import of candidate modules, no GPU execution and no network access.
"""
import json
from pathlib import Path
import subprocess

import pytest

from autokernel.general_validation import (
    GENERAL_PROFILE, expected_parameters, validate_general)
from autokernel.approval import ApprovalError, approve, inspect, verify, verify_trusted_template
from training.v36_revalidate import audit

# Valid noncanonical GPU code: unusual imports, no arange/mask (one scalar per
# program), module-level assignments and an extra helper kernel. The legacy
# checker rejects it, but the general review preflight should not.
NONCANONICAL = """import torch
import triton as tr
import triton.language as lang

MAGIC = 64

@tr.jit
def _scalar_copy(X, Y, N: lang.constexpr):
    offset = lang.program_id(0)
    if offset < N:
        value = lang.load(X + offset)
        lang.store(Y + offset, value)

def candidate(x):
    output = torch.empty_like(x)
    _scalar_copy[(x.numel(),)](x, output, x.numel())
    return output
"""

JIT_ALIAS = """import torch
from triton import jit as compiler
import triton.language as tl

@compiler
def kernel(X, Y, N: tl.constexpr):
    idx = tl.program_id(0)
    if idx < N:
        tl.store(Y + idx, tl.load(X + idx))

def candidate(x):
    out = torch.empty_like(x)
    kernel[(x.numel(),)](x, out, x.numel())
    return out
"""

MATMUL_STUB = """import triton
import triton.language as tl

@triton.jit
def matmul_kernel(A, B, C):
    pass

def candidate(a, b):
    return a @ b
"""


def test_accepts_noncanonical_valid_triton_structure():
    from autokernel.static import validate
    assert validate(NONCANONICAL), "Legacy checker should reject alternative structure"
    result = validate_general(NONCANONICAL, "normalization_softmax_001")
    assert result["profile"] == GENERAL_PROFILE
    assert result["python_syntax"]
    assert result["candidate_signature"]
    assert result["triton_evidence"]
    assert result["review_eligible"]
    assert result["gpu_correctness"] == "not_tested"
    assert result["performance"] == "not_measured"
    assert not result["blocking_issues"]


def test_detects_jit_alias_and_supports_multiargument_entrypoint():
    x = validate_general(JIT_ALIAS, "normalization_softmax_001")
    assert x["triton_evidence"] and x["review_eligible"]
    m = validate_general(MATMUL_STUB, "matmul_basic_001")
    assert m["expected_parameters"] == ["a", "b"]
    assert m["review_eligible"] and m["triton_evidence"]
    assert expected_parameters("matmul_bias_relu_004") == ["a", "b", "bias"]


@pytest.mark.parametrize("source, expected", [
    ("def candidate(x)\n    return x", "syntax"),
    ("def missing(x):\n    return x", "entrypoint"),
    ("def candidate(y):\n    return y", "signature"),
    ("async def candidate(x):\n    return x", "signature"),
    ("def candidate(x, *args):\n    return x", "signature"),
    ("def candidate(x):\n    return x\ndef candidate(x):\n    return x", "entrypoint"),
])
def test_blocks_only_unusable_python_entrypoints(source, expected):
    res = validate_general(source, "normalization_softmax_001")
    assert not res["review_eligible"]
    assert expected in {i["code"] for i in res["blocking_issues"]}


def test_suspicious_api_warnings_not_fake_correctness():
    src = """import torch
import triton
import triton.language as tl
@triton.jit
def kernel(X, Y):
    i = triton.tid(0)
    v = torch.exp(tl.load(X+i))
    tl.store(Y+i,v)
def candidate(x):
    return x
"""
    got = validate_general(src, "normalization_softmax_001")
    assert got["review_eligible"] is True
    codes = {x["code"] for x in got["advisories"]}
    assert "suspicious_triton_api" in codes
    assert "torch_inside_triton_kernel" in codes
    assert got["gpu_correctness"] == "not_tested"


def test_missing_jit_is_advisory_not_automatic_rejection():
    result = validate_general("def candidate(x):\n    return x\n",
                              "normalization_softmax_001")
    assert result["review_eligible"]
    assert not result["triton_evidence"]
    assert "triton_kernel_not_detected" in {
        d["code"] for d in result["advisories"]}


def test_unknown_task_and_source_size_fail_closed():
    with pytest.raises(ValueError, match="Unknown"):
        validate_general("def candidate(x): pass", "not_a_catalog_task")
    bad = validate_general(" " * 1_048_577,"normalization_softmax_001")
    assert not bad["review_eligible"]


def _create_frozen_v35(tmp_path, code=NONCANONICAL):
    source = tmp_path / "v35" / "experiment"
    source.mkdir(parents=True)
    (source / "manifest.json").write_text(json.dumps({
        "version":"v35_base_adapter_generation_v1",
        "task_ids":["normalization_softmax_001", "matmul_basic_001"]}))
    from hashlib import sha256
    for task in ("normalization_softmax_001", "matmul_basic_001"):
        text = code if task == "normalization_softmax_001" else MATMUL_STUB
        for model in ("base", "adapted"):
            path = source / "outputs" / task / model
            path.mkdir(parents=True)
            (path / "candidate.py").write_text(text)
            (path / "result.json").write_text(json.dumps({
                "task":task, "model":model,
                "source_sha256":sha256(text.encode()).hexdigest(),
                "finished_before_token_budget":True,
                "static":{"auto_kernel_static":False}}))
    return source


def test_frozen_v35_audit_and_distinct_manual_review_request(tmp_path):
    source = _create_frozen_v35(tmp_path)
    dest = tmp_path / "v36-review"
    report = audit(source, dest, prepare_review=True)
    assert report["source_experiment_preserved"]
    assert report["generated_code_executed"] is False
    assert report["model_counts"]["base"]["general_review_eligible"] == 2
    assert report["model_counts"]["adapted"]["general_review_eligible"] == 2
    assert report["model_counts"]["base"]["gpu_reviewable"] == 2
    assert report["model_counts"]["adapted"]["gpu_reviewable"] == 2
    review = [x for x in report["outputs"]
              if x["model"] == "base" and x["task"] == "normalization_softmax_001"][0]
    run_dir = Path(review["review_request"])
    assert inspect(run_dir)["validation_profile"] == GENERAL_PROFILE
    with pytest.raises(ApprovalError):
        verify(run_dir)  # No automatic human approval
    with pytest.raises(ApprovalError):
        verify_trusted_template(run_dir, expected_sha256=review["sha256"])
    # Explicit operator attestation is still mandatory.
    with pytest.raises(ApprovalError):
        approve(run_dir, expected_sha256=review["sha256"], reviewed=False)
    approval = approve(run_dir, expected_sha256=review["sha256"], reviewed=True)
    assert approval["validation_profile"] == GENERAL_PROFILE
    assert verify(run_dir)["source_sha256"] == review["sha256"]
    # Retrospective replay did not modify v35.
    assert (source / "outputs" / "normalization_softmax_001" /
            "base" / "candidate.py").read_text() == NONCANONICAL
    # v0.37 adds reviewed multi-input matmul support in its separate GPU worker.
    # Creating a review request still does NOT approve or execute the source.
    assert all(x["review_request"] is not None for x in report["outputs"]
               if x["task"] == "matmul_basic_001")


def test_manual_approval_binds_general_profile_and_exact_hash(tmp_path):
    source = _create_frozen_v35(tmp_path)
    report = audit(source, tmp_path / "new", prepare_review=True)
    one = next(r for r in report["outputs"]
               if r["task"] == "normalization_softmax_001"
               and r["model"] == "base")
    run = Path(one["review_request"])
    approve(run, expected_sha256=one["sha256"], reviewed=True)
    request_path = run / "evaluation_request.json"
    record = json.loads(request_path.read_text())
    record["validation_profile"] = "legacy_template_v1"
    request_path.write_text(json.dumps(record))
    with pytest.raises(ApprovalError):
        verify(run)


def test_replay_detects_snapshot_tampering(tmp_path):
    source = _create_frozen_v35(tmp_path)
    path = source / "outputs" / "normalization_softmax_001" / "adapted" / "candidate.py"
    path.write_text("def candidate(x): pass")
    with pytest.raises(ValueError, match="identity changed"):
        audit(source, tmp_path / "reject")


def test_shell_launcher_is_valid_bash():
    script = Path(__file__).resolve().parents[1] / "scripts/v36_revalidate_v35.sh"
    proc = subprocess.run(["bash", "-n", str(script)], capture_output=True,
                          text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr


def test_core_generator_general_profile_vs_unchanged_legacy(tmp_path):
    from argparse import Namespace
    from autokernel.__main__ import run

    def args(profile, dirname):
        return Namespace(
            task="normalization_softmax_001",
            model="test-stub", timeout=1.0, max_attempts=1,
            seed=None, benchmark_trusted_fixture=False,
            runs_dir=tmp_path / dirname,
            extract_single_code_block=False,
            validation_profile=profile,
        )

    def stub_request(prompt, model, timeout):
        # No model connection, candidate import or generated-code execution.
        assert "candidate" in prompt and "Triton" in prompt
        return NONCANONICAL

    general = args(GENERAL_PROFILE, "general")
    assert run(general, request=stub_request) == 0
    general_run = next(general.runs_dir.glob("run-*"))
    assert inspect(general_run)["validation_profile"] == GENERAL_PROFILE
    with pytest.raises(ApprovalError):
        verify(general_run)

    legacy = args("legacy_template_v1", "legacy")
    assert run(legacy, request=stub_request) == 1
    legacy_run = next(legacy.runs_dir.glob("run-*"))
    assert not (legacy_run / "evaluation_request.json").exists()


def test_generator_general_rejects_non_triton_pytorch_fallback(tmp_path):
    from argparse import Namespace
    from autokernel.__main__ import run
    a = Namespace(
        task="normalization_softmax_001",
        model="stub", timeout=1.0, max_attempts=1,
        seed=None, benchmark_trusted_fixture=False,
        runs_dir=tmp_path / "fallback",
        extract_single_code_block=False,
        validation_profile=GENERAL_PROFILE,
    )
    def request(*_):
        return "import torch\n\ndef candidate(x):\n    return torch.softmax(x, dim=-1)\n"
    assert run(a, request=request) == 1
    root = next(a.runs_dir.glob("run-*"))
    assert not (root / "evaluation_request.json").exists()

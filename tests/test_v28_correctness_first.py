"""v0.28 correctness-first generation: CPU-only regression tests.

Never import, compile or execute any rendered candidate source.
"""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from autokernel.approval import ApprovalError, inspect, verify
from autokernel.correctness_templates import SUPPORTED, check_parameters, render
from autokernel.correctness_first import (
    build_candidate, parse_proposal, proposal_prompt, main,
)
from autokernel.static import validate
from autokernel.static_v2 import inspect_v2
from autokernel.task_catalog import RESERVED_RL_HOLDOUT


@pytest.mark.parametrize("task_id", sorted(SUPPORTED))
@pytest.mark.parametrize("block_size,num_warps", ((128, 1), (256, 4), (512, 8)))
def test_trusted_templates_pass_both_static_gates(task_id, block_size, num_warps):
    source = render(task_id, block_size=block_size, num_warps=num_warps)
    assert validate(source) == []
    assert inspect_v2(source, task_id=task_id) == []
    assert source.startswith("import torch\n")
    assert ".data_ptr(" not in source
    assert "return x.to(" not in source
    assert "tl.load(" in source and "tl.store(" in source
    assert "mask=" in source
    assert "return output" in source


def test_renderer_retains_task_math_stride_mask_and_excludes_gelu():
    assert not SUPPORTED & RESERVED_RL_HOLDOUT
    assert "fusion_affine_gelu_005" not in SUPPORTED
    unary = render("elementwise_abs_015", block_size=256, num_warps=4)
    assert "result = tl.abs(value)" in unary
    assert "x.stride(0)" in unary
    assert "torch.empty(x.shape" in unary
    assert "if x.numel() == 0:" in unary
    reduction = render("reduction_max_abs_010", block_size=256, num_warps=4)
    assert "triton.next_power_of_2(cols)" in reduction
    assert "x.stride(1)" in reduction
    assert "tl.max(magnitude, axis=0)" in reduction
    assert "mask=row < N_ROWS" in reduction
    flip = render("tensor_flip_columns_003", block_size=256, num_warps=4)
    assert "source_col = COLS - 1 - col" in flip
    assert "row * ROW_STRIDE + source_col * COL_STRIDE" in flip
    assert "tl.store(Y + idx, value, mask=valid)" in flip


@pytest.mark.parametrize("block,warps", [
    (True, 4), (256, True), (257, 4), (64, 1), (256, 16),
    (128, 8), (0, 1), (2048, -1), (256., 4),
])
def test_invalid_parameter_choices_rejected(block, warps):
    with pytest.raises(ValueError):
        check_parameters("elementwise_abs_015", block, warps)


@pytest.mark.parametrize("task_id", [
    "elementwise_clamp_004", "reduction_max_003",
    "reduction_variance_004", "fusion_affine_gelu_005",
    "not_real", None, ["elementwise_abs_015"],
])
def test_unsupported_tasks_rejected(task_id):
    with pytest.raises(ValueError):
        render(task_id, block_size=256, num_warps=4)


def test_json_proposals_are_strict_and_inert():
    correct = {"block_size": 512, "num_warps": 4}
    assert parse_proposal(json.dumps(correct), "elementwise_abs_015") == correct
    for invalid in (
        '{"block_size": 256, "num_warps": 4, "source": "import os"}',
        '{"block_size": 256, "num_warps": 4, "block_size": 512}',
        '{"block_size": 256, "num_warps": true}',
        '{"block_size": 256, "num_warps": 4.0}',
        '{"block_size": 256, "num_warps": NaN}',
        '{"block_size": "256", "num_warps": 4}',
        'I suggest {"block_size": 256, "num_warps": 4}',
        "import os; os.system('rm -rf /')",
        "[]",
    ):
        with pytest.raises(ValueError):
            parse_proposal(invalid, "elementwise_abs_015")


def test_generation_produces_hash_registered_unapproved_run(tmp_path):
    record = build_candidate(
        task_id="elementwise_abs_015",
        proposal_text='{"block_size": 256, "num_warps": 4}',
        runs_dir=tmp_path / "runs", origin="unit_test",
    )
    run = Path(record["run_dir"])
    details = inspect(run)
    assert details["sha256"] == record["source_sha256"]
    assert details["record"]["source_kind"] == "trusted_template_parameter_proposal"
    assert details["record"]["training_eligible"] is False
    assert details["request"]["candidate_executed"] is False
    assert (run / "constrained_provenance.json").is_file()
    assert not (run / "review_approval.json").exists()
    assert not (run / "experiment_records.jsonl").exists()
    with pytest.raises(ApprovalError):
        verify(run)
    assert hashlib.sha256((run / "attempt-001.py").read_bytes()).hexdigest() == record["source_sha256"]


def test_invalid_proposal_does_not_create_run(tmp_path):
    root = tmp_path / "runs"
    with pytest.raises(ValueError):
        build_candidate(task_id="elementwise_abs_015",
                        proposal_text='{"block_size":0,"num_warps":4}',
                        runs_dir=root, origin="unit_test")
    assert not root.exists()


def test_prompt_does_not_authorize_arbitrary_source():
    text = proposal_prompt("elementwise_abs_015")
    assert "NOT writing Python" in text
    assert "EXACTLY one JSON object" in text


def test_manual_generation_never_loads_model(tmp_path, capsys):
    root = tmp_path / "runs"
    with patch("autokernel.correctness_first.hf_proposal",
               side_effect=AssertionError("Unexpected GPU load")):
        main(["generate", "--task", "tensor_flip_columns_003",
              "--block-size", "256", "--num-warps", "4",
              "--runs-dir", str(root)])
    record = json.loads(capsys.readouterr().out)
    assert record["task_id"] == "tensor_flip_columns_003"
    assert record["gpu_execution"] == "not_run"


def test_hf_14b_adapter_can_choose_knobs_not_python(tmp_path, capsys):
    with patch("autokernel.correctness_first.hf_proposal",
               return_value=('{"block_size": 128, "num_warps": 2}',
                             {"model": "Qwen/Qwen2.5-Coder-14B-Instruct"})):
        main(["generate", "--task", "elementwise_abs_015",
              "--hf-adapter", str(tmp_path / "updated_adapter"),
              "--hf-checkpoint", str(tmp_path / "checkpoint.json"),
              "--runs-dir", str(tmp_path / "runs")])
    record = json.loads(capsys.readouterr().out)
    source = (Path(record["run_dir"]) / "attempt-001.py").read_text()
    assert "result = tl.abs(value)" in source
    assert "return output" in source
    assert '"block_size"' not in source
    assert "Qwen2.5" not in source


def test_v2_flags_raw_pointers_wrong_return_and_grid():
    source = """
import torch
import triton
import triton.language as tl
@triton.jit
def foo(X, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X+i, mask=i<N)
    tl.store(Y+i, a, mask=i<N)
def candidate(x):
    p = torch.empty_like(x).data_ptr()
    foo[(1,), 256](x.data_ptr(), p, x.numel(), 256)
    return x.to(device='cuda')
"""
    codes = {i.code for i in inspect_v2(source, task_id="elementwise_abs_015")}
    assert {"raw_data_ptr", "temporary_output_pointer",
            "returns_input", "invalid_grid_subscript"} <= codes



@pytest.mark.parametrize("expression,expected", [
    ("x.data_ptr()", {"raw_data_ptr"}),
    ("torch.empty_like(x).data_ptr()",
     {"raw_data_ptr", "temporary_output_pointer"}),
    ("torch.zeros_like(x).data_ptr()",
     {"raw_data_ptr", "temporary_output_pointer"}),
])
def test_v2_detects_pointer_methods_on_named_and_temporary_receivers(
        expression, expected):
    source = "import torch\ndef candidate(x):\n    return " + expression + "\n"
    codes = {issue.code for issue in inspect_v2(source)}
    assert expected <= codes


def test_v2_does_not_flag_tensor_arguments_as_raw_pointers():
    source = "import torch\ndef candidate(x):\n    output = torch.empty_like(x)\n    return output\n"
    assert "raw_data_ptr" not in {issue.code for issue in inspect_v2(source)}
    assert "temporary_output_pointer" not in {
        issue.code for issue in inspect_v2(source)}


def test_v2_flags_dynamic_reduction_arange():
    source = """
import triton
import triton.language as tl
@triton.jit
def kernel(X, M, BLOCK: tl.constexpr):
    i = tl.arange(0, M)
    j = tl.arange(0, BLOCK)
"""
    assert "nonconstexpr_arange" in {
        i.code for i in inspect_v2(source, task_id="reduction_max_abs_010")}


def test_v2_flags_identity_mapping_on_flip():
    source = """
import triton
import triton.language as tl
@triton.jit
def bad_flip(input_ptr, output_ptr, M, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    j = N - tl.arange(0, BLOCK) - 1
    v = tl.load(input_ptr + i[:, None] * N + j[None, :], mask=i[:, None]<M)
    tl.store(output_ptr + i[:, None] * N + j[None, :], v, mask=i[:, None]<M)
"""
    assert "flip_identity_mapping" in {
        i.code for i in inspect_v2(source, task_id="tensor_flip_columns_003")}


def test_v2_refuses_unreviewed_gelu_formula():
    source = """
import triton
import triton.language as tl
@triton.jit
def guessed_gelu(X, BLOCK: tl.constexpr):
    x = tl.arange(0, BLOCK)
    erf = x * tl.sqrt(1.0 + x*x)
"""
    assert "unverified_exact_gelu" in {
        i.code for i in inspect_v2(source, task_id="fusion_affine_gelu_005")}


def test_historical_reward_policy_is_unchanged():
    from training.multitask_rl_static import static_reward
    result = static_reward("def candidate(x):\n    return x\n")
    assert result["version"] == "multitask_static_structure_v1"
    assert result["static_pass"] is False

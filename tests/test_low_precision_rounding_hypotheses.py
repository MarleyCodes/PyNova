"""These CPU tests establish scalar arithmetic feasibility, not GPU behavior."""
import math
import pytest

from training.low_precision_rounding_hypotheses import (
    compare_arithmetic_paths, quantize_bf16, quantize_fp16,
)


def test_fp16_staged_intermediate_overflows_while_fused_result_is_finite():
    result = compare_arithmetic_paths(-256.0, "float16")
    assert math.isinf(result["rounded_square"])
    assert math.isinf(result["staged_result"])
    assert result["fused_result"] == 65024.0
    assert result["finite_status_disagrees"] is True


def test_bf16_staged_and_one_round_arithmetic_differ_by_four():
    result = compare_arithmetic_paths(-31.5625, "bfloat16")
    assert result["rounded_input"] == -31.5
    assert result["rounded_square"] == 992.0
    assert result["rounded_twice"] == -63.0
    assert result["staged_result"] == 928.0
    assert result["fused_result"] == 932.0
    assert result["finite_status_disagrees"] is False


def test_scalar_quantizers_and_invalid_inputs():
    assert quantize_fp16(0.0) == 0
    assert quantize_bf16(0.0) == 0
    assert quantize_fp16(65520) == math.inf
    with pytest.raises(ValueError):
        compare_arithmetic_paths(0.0, "float32")
    with pytest.raises(ValueError):
        compare_arithmetic_paths(math.nan, "bfloat16")
    with pytest.raises(ValueError):
        quantize_bf16(math.inf)

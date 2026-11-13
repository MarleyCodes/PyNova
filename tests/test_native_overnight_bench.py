"""Pure CPU tests for unattended GPU benchmark planning and summaries.

Never import torch, Triton, generated Python, or access the user's GPU.
"""
import math
import pytest
from training.native_overnight_bench import (
    PROFILES, VERSION, repetitions, quantiles, fuzz_profiles,
)


def test_profiles_bounded_and_representative():
    assert VERSION == "pynova_poly_cudagraph_timeseries_v1"
    assert 10 <= len(PROFILES) <= 20
    assert len(set(PROFILES)) == len(PROFILES)
    assert (257, 1, "float32") in PROFILES
    assert (1048576, 2, "float32") in PROFILES
    assert (16777216, 1, "float32") in PROFILES
    assert (257, 1, "float16") in PROFILES
    assert all(n > 0 and stride in (1, 2) and dtype in ("float16", "float32")
               for n, stride, dtype in PROFILES)


def test_bounded_cuda_graph_capture_repetitions():
    assert repetitions(257) == 128
    assert repetitions(4096) == 128
    assert repetitions(65536) == 32
    assert repetitions(1048576) == 8
    assert repetitions(4194304) == 4
    assert repetitions(16777216) == 2


def test_quantiles_are_conservative_raw_samples():
    stats = quantiles([10.0, 2.0, 7.0, 3.0, 5.0])
    assert stats["median_us"] == 5.0
    assert stats["minimum_us"] == 2.0
    assert stats["maximum_us"] == 10.0
    assert stats["p10_us"] == 2.0
    assert stats["p90_us"] == 7.0


@pytest.mark.parametrize("items", [
    [], [float("nan")], [float("inf")], [-1.0, 1.0],
])
def test_reject_invalid_timings(items):
    with pytest.raises(ValueError):
        quantiles(items)

def test_fuzzer_is_deterministic_and_bounded():
    first = fuzz_profiles(0, 9173)
    assert len(first) == 24
    assert first == fuzz_profiles(0, 9173)
    assert first != fuzz_profiles(1, 9173)
    assert all(0 <= c["n"] <= 1_000_000 for c in first)
    assert any(c["n"] == 0 for c in first)
    assert any(c["dtype"] == "bfloat16" for c in first)
    assert any(c["stride"] == 3 for c in first)
    assert any(c["pattern"] == "nan_inf" for c in first)

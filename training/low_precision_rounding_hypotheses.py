"""Demonstrate possible FP16/BF16 polynomial evaluation-order differences.

Pure scalar IEEE-754 simulation; no torch, generated code or CUDA execution.
Illustrative counterexamples are NOT observations of the actual Triton kernel,
nor attestations of PyTorch kernel behavior on the operator's GPU.

For the expression x*x + 2*x + 1, compare:
  staged: round(round(round(round(x*x)+round(2*x))+1))
  fused:  round(x*x + 2*x + 1) computed from rounded input x

The staged path models one possible per-PyTorch-op precision contract.
This helps propose exact test values for the independent GPU verification chat.
"""
from __future__ import annotations

import argparse
import json
import math
import struct


def quantize_fp16(x):
    try:
        return struct.unpack("<e", struct.pack("<e", float(x)))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def quantize_bf16(x):
    """IEEE-like BF16 round-to-nearest-even via rounded binary32 bits.

    For finite test inputs; do not use for general NaN payload testing.
    """
    if not math.isfinite(x):
        raise ValueError("BF16 demonstration only supports finite inputs")
    try:
        u32 = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    except OverflowError:
        return math.copysign(math.inf, x)
    rounded = u32 + 0x7FFF + ((u32 >> 16) & 1)
    return struct.unpack("<f", struct.pack("<I", rounded & 0xFFFF0000))[0]


def compare_arithmetic_paths(x, dtype):
    if not math.isfinite(x):
        raise ValueError("Example must be finite")
    if dtype == "float16":
        q = quantize_fp16
    elif dtype == "bfloat16":
        q = quantize_bf16
    else:
        raise ValueError("Only float16 and bfloat16 are supported")
    value = q(x)
    square = q(value * value)
    twice = q(2 * value)
    subtotal = q(square + twice)
    staged = q(subtotal + 1)
    fused = q(value * value + 2 * value + 1)
    return dict(dtype=dtype, requested_input=x, rounded_input=value,
                rounded_square=square, rounded_twice=twice,
                rounded_subtotal=subtotal, staged_result=staged,
                fused_result=fused,
                finite_status_disagrees=(math.isfinite(staged) != math.isfinite(fused)),
                limitation="Hypothetical scalar arithmetic, NOT candidate GPU verification")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dtype", choices=("float16", "bfloat16"), required=True)
    p.add_argument("--x", type=float, required=True)
    a = p.parse_args(argv)
    print(json.dumps(compare_arithmetic_paths(a.x, a.dtype), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

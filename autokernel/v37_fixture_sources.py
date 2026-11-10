"""Hand-authored, deterministic v0.37 correctness-calibration fixtures.

These are inert *source strings*, never imported/evaluated on the host. The
known-good examples are independent scalar-lane Triton implementations, not
optimized baselines. Known-bad examples target output errors, invalid APIs
and input mutation. Ground truth is a hypothesis until GPU-tested.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Fixture:
    name: str
    task_id: str
    source: str
    expected: str  # expected observed status, checked by manual GPU calibration


_MATMUL_KERNEL = '''import torch
import triton
import triton.language as tl


@triton.jit
def _general_matmul(A, B, Bias, Out, M, N, K,
                    A_S0, A_S1, A_SB, B_S0, B_S1, B_SB, BiasStride,
                    BATCHED: tl.constexpr, USE_BIAS: tl.constexpr,
                    USE_RELU: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = M * N
    if BATCHED:
        batch = idx // total
    else:
        batch = tl.full((BLOCK,), 0, tl.int32)
    row = (idx // N) % M
    col = idx % N
    valid = idx < tl.num_programs(1) * total if False else idx < tl.load
    # The line above is replaced below with an explicit total-output count.
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in range(0, K):
        av = tl.load(A + batch * A_SB + row * A_S0 + k * A_S1,
                     mask=valid, other=0)
        bv = tl.load(B + batch * B_SB + k * B_S0 + col * B_S1,
                     mask=valid, other=0)
        acc = acc + av * bv
    if USE_BIAS:
        bias_val = tl.load(Bias + col * BiasStride, mask=valid, other=0)
        acc = acc + bias_val
    if USE_RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(Out + idx, acc, mask=valid)
'''
# Review note: use OUTPUT_ELEMENTS rather than inference from grid or runtime.
_MATMUL_KERNEL = _MATMUL_KERNEL.replace(
    "Out, M, N, K,", "Out, M, N, K, OUTPUT_ELEMENTS,").replace(
    "    valid = idx < tl.num_programs(1) * total if False else idx < tl.load\n"
    "    # The line above is replaced below with an explicit total-output count.\n",
    "    valid = idx < OUTPUT_ELEMENTS\n")


def _matmul_wrapper(*, batched=False, bias=False, relu=False):
    signature = "def candidate(a, b, bias):" if bias else "def candidate(a, b):"
    bias_ptr = "bias" if bias else "b"
    bias_stride = "bias.stride(0)" if bias else "0"
    return _MATMUL_KERNEL + "\n\n" + signature + '''
    m, k, n = a.shape[-2], a.shape[-1], b.shape[-1]
    batches = a.shape[0] if a.ndim == 3 else 1
    shape = (batches, m, n) if a.ndim == 3 else (m, n)
    result = torch.empty(shape, device=a.device, dtype=a.dtype)
    if result.numel() == 0:
        return result
    _general_matmul[(triton.cdiv(result.numel(), 32),)](
        a, b, ''' + bias_ptr + ''', result, m, n, k, result.numel(),
        a.stride(-2), a.stride(-1),
        a.stride(0) if a.ndim == 3 else 0,
        b.stride(-2), b.stride(-1),
        b.stride(0) if b.ndim == 3 else 0,
        ''' + bias_stride + ''',
        BATCHED=''' + repr(batched) + ''',
        USE_BIAS=''' + repr(bias) + ''',
        USE_RELU=''' + repr(relu) + ''',
        BLOCK=32)
    return result
'''


_SOFTMAX = '''import torch
import triton
import triton.language as tl


@triton.jit
def _softmax(X, Y, N: tl.constexpr, SX0: tl.constexpr, SX1: tl.constexpr,
             BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * SX0 + cols * SX1, mask=cols < N, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    tl.store(Y + row * N + cols, y, mask=cols < N)


def candidate(x):
    m, n = x.shape
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if m == 0:
        return y
    _softmax[(m,)](x, y, n, x.stride(0), x.stride(1),
                   BLOCK=triton.next_power_of_2(n))
    return y
'''

_BAD_WRONG_OUTPUT = '''import torch
import triton
import triton.language as tl


@triton.jit
def _never_launched(A, B, C):
    idx = tl.program_id(0)
    tl.store(C + idx, 0.0)


def candidate(a, b):
    # Deliberately wrong: zeros are not the matrix product.
    return torch.zeros((a.shape[0], b.shape[1]),
                       dtype=a.dtype, device=a.device)
'''

_BAD_INVALID_API = '''import torch
import triton
import triton.language as tl


@triton.jit
def _wrong_api(A, B, C):
    idx = triton.tid(0)
    tl.store(C + idx, 0.0)


def candidate(a, b):
    out = torch.empty((a.shape[0], b.shape[1]),
                      dtype=a.dtype, device=a.device)
    if out.numel():
        _wrong_api[(1,)](a, b, out)
    return out
'''

_BAD_INPUT_MUTATION = '''import torch
import triton
import triton.language as tl


@triton.jit
def _unused(A, B, C):
    idx = tl.program_id(0)
    tl.store(C + idx, 0.0)


def candidate(a, b):
    # Deliberately corrupt the input, which the evaluator must detect.
    output = a @ b
    a.fill_(0)
    return output
'''


FIXTURES = (
    Fixture("good_matmul", "matmul_basic_001", _matmul_wrapper(),
            "correctness_passed"),
    Fixture("good_batched", "matmul_batched_002",
            _matmul_wrapper(batched=True), "correctness_passed"),
    Fixture("good_relu", "matmul_relu_003", _matmul_wrapper(relu=True),
            "correctness_passed"),
    Fixture("good_bias_relu", "matmul_bias_relu_004",
            _matmul_wrapper(bias=True, relu=True), "correctness_passed"),
    Fixture("good_softmax", "normalization_softmax_001", _SOFTMAX,
            "correctness_passed"),
    Fixture("bad_wrong_output", "matmul_basic_001", _BAD_WRONG_OUTPUT,
            "correctness_failed"),
    Fixture("bad_invalid_triton_api", "matmul_basic_001", _BAD_INVALID_API,
            "correctness_failed"),
    Fixture("bad_mutates_input", "matmul_basic_001", _BAD_INPUT_MUTATION,
            "correctness_failed"),
)


def get_fixture(name: str) -> Fixture:
    matches = [f for f in FIXTURES if f.name == name]
    if len(matches) != 1:
        raise ValueError(f"Unknown calibration fixture {name}")
    return matches[0]

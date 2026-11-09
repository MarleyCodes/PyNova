"""v0.28 trusted-skeleton Triton kernel renderer.

Models may choose only bounded launch parameters. Task shape, masking,
strides, output ownership, output indexing, and the operation itself are
hand-written constants below. No model text is inserted into generated Python.

Generated kernels are still UNTESTED and must pass independent GPU
correctness and manual exact-hash review before they can be trusted.
"""
from .static import validate
from .static_v2 import inspect_v2
from .task_catalog import BY_ID, EVALUATIONS, RESERVED_RL_HOLDOUT

VERSION = "correctness_first_templates_v1"
BLOCK_SIZES = (128, 256, 512, 1024, 2048)
WARP_COUNTS = (1, 2, 4, 8)

# These expressions are trusted code, NEVER copied from a language model.
# The exact-GELU fusion task is intentionally absent until reference checks.
UNARY_EXPRESSIONS = {
    "elementwise_abs_015": "tl.abs(value)",
    "elementwise_square_016": "value * value",
    "elementwise_cube_017": "value * value * value",
    "elementwise_relu_006": "tl.maximum(value, 0.0)",
}
SPECIAL_TASKS = frozenset({
    "reduction_max_abs_010",
    "tensor_flip_columns_003",
})
SUPPORTED = frozenset(UNARY_EXPRESSIONS) | SPECIAL_TASKS


def _check_task(task_id):
    if not isinstance(task_id, str):
        raise ValueError("Task identity must be a string")
    spec = BY_ID.get(task_id)
    if (task_id not in SUPPORTED
            or spec is None or spec.split != "train"
            or task_id in RESERVED_RL_HOLDOUT
            or not spec.runner_supported or task_id not in EVALUATIONS):
        raise ValueError("Task is not supported by the constrained training renderer")
    return spec


def check_parameters(task_id, block_size, num_warps):
    _check_task(task_id)
    if type(block_size) is not int or block_size not in BLOCK_SIZES:
        raise ValueError(f"block_size must be one of {BLOCK_SIZES}")
    if type(num_warps) is not int or num_warps not in WARP_COUNTS:
        raise ValueError(f"num_warps must be one of {WARP_COUNTS}")
    if 32 * num_warps > block_size:
        raise ValueError("num_warps exceeds the selected block's number of lanes")
    return {"block_size": block_size, "num_warps": num_warps}


def _unary_body(expression, block_size, num_warps):
    return f'''import torch
import triton
import triton.language as tl

@triton.jit
def _autokernel_unary(X, Y, N, INPUT_STRIDE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = idx < N
    value = tl.load(X + idx * INPUT_STRIDE, mask=valid, other=0.0)
    result = {expression}
    tl.store(Y + idx, result, mask=valid)

def candidate(x):
    if x.ndim != 1 or x.dtype != torch.float32 or not x.is_cuda:
        raise ValueError("Expected a 1D float32 CUDA input")
    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if x.numel() == 0:
        return output
    grid = (triton.cdiv(x.numel(), {block_size}),)
    _autokernel_unary[grid](
        x, output, x.numel(), x.stride(0),
        BLOCK_SIZE={block_size}, num_warps={num_warps},
    )
    return output
'''


def _max_abs_body(block_size, num_warps):
    return f'''import torch
import triton
import triton.language as tl

@triton.jit
def _autokernel_max_abs(X, Y, ROW_STRIDE, COL_STRIDE, N_ROWS, N_COLS, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_SIZE)
    valid = col < N_COLS
    value = tl.load(
        X + row * ROW_STRIDE + col * COL_STRIDE, mask=valid, other=0.0
    )
    magnitude = tl.abs(value)
    maximum = tl.max(magnitude, axis=0)
    tl.store(Y + row, maximum, mask=row < N_ROWS)

def candidate(x):
    if x.ndim != 2 or x.dtype != torch.float32 or not x.is_cuda:
        raise ValueError("Expected a 2D float32 CUDA input")
    rows, cols = x.shape
    if cols == 0:
        raise ValueError("Cannot reduce an empty last dimension")
    if cols > 8192:
        raise ValueError("Constrained pilot supports up to 8192 columns")
    output = torch.empty((rows,), device=x.device, dtype=x.dtype)
    if rows == 0:
        return output
    block = max({block_size}, triton.next_power_of_2(cols))
    grid = (rows,)
    _autokernel_max_abs[grid](
        x, output, x.stride(0), x.stride(1), rows, cols,
        BLOCK_SIZE=block, num_warps={num_warps},
    )
    return output
'''


def _flip_columns_body(block_size, num_warps):
    return f'''import torch
import triton
import triton.language as tl

@triton.jit
def _autokernel_flip_cols(X, Y, N, COLS, ROW_STRIDE, COL_STRIDE,
                          BLOCK_SIZE: tl.constexpr):
    idx = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = idx < N
    row = idx // COLS
    col = idx % COLS
    source_col = COLS - 1 - col
    value = tl.load(
        X + row * ROW_STRIDE + source_col * COL_STRIDE,
        mask=valid, other=0.0,
    )
    tl.store(Y + idx, value, mask=valid)

def candidate(x):
    if x.ndim != 2 or x.dtype != torch.float32 or not x.is_cuda:
        raise ValueError("Expected a 2D float32 CUDA input")
    rows, cols = x.shape
    output = torch.empty((rows, cols), device=x.device, dtype=x.dtype)
    if x.numel() == 0:
        return output
    grid = (triton.cdiv(x.numel(), {block_size}),)
    _autokernel_flip_cols[grid](
        x, output, x.numel(), cols, x.stride(0), x.stride(1),
        BLOCK_SIZE={block_size}, num_warps={num_warps},
    )
    return output
'''


def render(task_id, *, block_size, num_warps):
    """Return fully deterministic inert source: no user/LLM code interpolation."""
    config = check_parameters(task_id, block_size, num_warps)
    if task_id in UNARY_EXPRESSIONS:
        source = _unary_body(UNARY_EXPRESSIONS[task_id], **config)
    elif task_id == "reduction_max_abs_010":
        source = _max_abs_body(**config)
    elif task_id == "tensor_flip_columns_003":
        source = _flip_columns_body(**config)
    else:
        raise ValueError("No trusted skeleton for task")
    errors = validate(source)
    errors += inspect_v2(source, task_id=task_id)
    if errors:
        raise ValueError(f"Trusted template failed static review: {errors!r}")
    return source

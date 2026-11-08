
import torch
import triton
import triton.language as tl


@triton.jit
def polynomial_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = (
        tl.program_id(0) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE)
    )

    mask = offsets < n_elements

    x = tl.load(
        x_ptr + offsets,
        mask=mask,
        other=0.0,
    )

    result = x * x + 2.0 * x + 1.0

    tl.store(
        output_ptr + offsets,
        result,
        mask=mask,
    )


def candidate(x):
    # Current evaluation task: contiguous CUDA tensors
    output = torch.empty_like(x)
    n_elements = x.numel()

    if n_elements == 0:
        return output

    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)

    polynomial_kernel[grid](
        x,
        output,
        n_elements,
        BLOCK_SIZE=block_size,
    )

    return output

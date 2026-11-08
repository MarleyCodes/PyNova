import torch
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements, BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = tl.arange(0, BLOCK_SIZE)
    global_indices = block_start + offsets
    mask = global_indices < n_elements
    x = tl.load(x_ptr + global_indices, mask=mask)
    output = x * x + 2 * x + 1
    tl.store(output_ptr + global_indices, output, mask=mask)

def candidate(x):
    x = x.cuda()
    output = torch.zeros_like(x)
    n_elements = x.numel()
    grid = (triton.cdiv(n_elements, 256),)
    matmul_kernel[grid](x, x, output, n_elements, BLOCK_SIZE=256)
    return output

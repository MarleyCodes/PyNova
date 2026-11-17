"""Handwritten diagnostic Triton repair, v1 — NOT generated training data.

Do not run this source outside the separately reviewed, pinned-image
repair-correctness harness. No timing claims have been established.
"""
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _polynomial_staged_rounding(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < n
    x = tl.load(x_ptr + index, mask=mask, other=0)
    fp32 = x.to(tl.float32)

    # Match eager torch's (x*x) target-dtype intermediate tensor.
    squared = (fp32 * fp32).to(x.dtype).to(tl.float32)

    # Match eager torch's (2*x) target-dtype intermediate tensor.
    doubled = (2.0 * fp32).to(x.dtype).to(tl.float32)

    # Match each eager addition and its target-dtype output.
    subtotal = (squared + doubled).to(x.dtype).to(tl.float32)
    result = (subtotal + 1.0).to(x.dtype)
    tl.store(y_ptr + index, result, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.ndim != 1:
            raise ValueError("This experimental repair supports 1-D inputs only")
        if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("Unsupported experimental dtype")
        if not x.is_cuda:
            # CPU-only path is never used to establish repaired GPU correctness.
            return x*x + 2*x + 1
        if x.numel() == 0:
            return x*x + 2*x + 1
        logical_x = x.contiguous()
        out = torch.empty_like(logical_x)
        triton_grid = (triton.cdiv(logical_x.numel(), 1024),)
        _polynomial_staged_rounding[triton_grid](
            logical_x, out, logical_x.numel(), BLOCK=1024,
            num_warps=4, num_stages=2,
            enable_fp_fusion=False,
        )
        return out

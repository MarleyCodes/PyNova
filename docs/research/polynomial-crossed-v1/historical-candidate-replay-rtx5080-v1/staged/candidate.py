import torch
import torch.nn as nn

# Try to import Triton; if not available, we will fall back to PyTorch ops.
try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False


# Triton forward kernel: y = x^2 + 2*x + 1
if TRITON_AVAILABLE:
    @triton.jit
    def _square_plus_two_forward(x_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = x * x + 2 * x + 1
        tl.store(y_ptr + offs, y, mask=mask)


class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        # No parameters or buffers; matches the original Model

    def forward(self, x):
        # If Triton not available or input not on CUDA, fall back to PyTorch
        if (not TRITON_AVAILABLE) or (x.device.type != 'cuda'):
            return x * x + 2 * x + 1

        # Handle empty tensors without launching a zero-sized grid
        if x.numel() == 0:
            return x * x + 2 * x + 1

        # Work on a contiguous flattened view for Triton, then reshape back
        x_contig = x.contiguous()
        n = x_contig.numel()
        y_contig = torch.empty_like(x_contig)

        # Launch 1D grid over elements
        BLOCK = 1024
        grid = (triton.cdiv(n, BLOCK),)
        _square_plus_two_forward[grid](x_contig, y_contig, n, BLOCK=BLOCK, num_warps=4, num_stages=2)

        # Reshape to match original shape; output is non-contiguous if input was non-contiguous
        y = y_contig.view_as(x_contig)
        # If the original input was non-contiguous, returning a contiguous result is acceptable
        # for this operation. If you need to preserve strides exactly, you could do:
        # y = y_contig.view(x.shape)  # already done
        return y


# Helpers mirroring the original script
def get_inputs():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return [torch.randn(257, device=device)]

def get_init_inputs():
    return []

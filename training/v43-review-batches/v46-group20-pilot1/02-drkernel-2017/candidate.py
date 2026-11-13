import torch
import triton
import triton.language as tl

@triton.jit
def cos_kernel(X, Y, N: tl.constexpr, B: tl.constexpr):
    offset = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + offset, mask=offset < N, other=0)
    cos_x = tl.cos(x)
    tl.store(Y + offset, cos_x, mask=offset < N)

class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        n = x.numel()
        cos_kernel[(triton.cdiv(n, 256),)](x, y, n, 256)
        return y

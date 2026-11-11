import torch
import triton
import triton.language as tl

@triton.jit
def _cos_kernel(X, Y, N: tl.constexpr):
    i = tl.program_id(0)
    x = tl.load(X + i, mask=i < N, other=0)
    y = tl.cos(x)
    tl.store(Y + i, y, mask=i < N)

class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        n = x.numel()
        y = torch.empty_like(x)
        _cos_kernel[(n // 256,)](x, y, n)
        return y

def get_inputs():
    x = torch.randn(64, 128).float()
    return [x]

def get_init_inputs():
    return []

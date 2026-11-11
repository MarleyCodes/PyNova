import torch
import triton
import triton.language as tl

@triton.jit
def _squared_kernel(X, Y, N: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * B + tl.arange(0, B)
    x = tl.load(X + i, mask=i < N)
    y = x * x
    tl.store(Y + i, y, mask=i < N)

class ModelNew(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.input_size = input_size

    @triton.jit
    def _forward_kernel(X, Y, N: tl.constexpr, B: tl.constexpr):
        pid = tl.program_id(0)
        i = pid * B + tl.arange(0, B)
        x = tl.load(X + i, mask=i < N, other=torch.zeros((B,), dtype=X.dtype))
        attn_mask = tl.tensor([[1. if j == k else 0. for k in range(i, i+B)] for j in range(i, i+B)], dtype=X.dtype)
        x_attn = x * attn_mask
        y = tl.dot(x_attn.T, x_attn)
        tl.store(Y + i, y, mask=i < N)

    def forward(self, x):
        n = x.shape[0]
        b = 256
        y = torch.empty_like(x)
        grid = (n // b,) if n % b == 0 else (n // b + 1,)
        _squared_kernel[(grid,)](x, y, n, b)
        _forward_kernel[(grid,)](y, y, n, b)
        return y

input_size = 8

def get_inputs():
    return [torch.randn(input_size, input_size, input_size)]

def get_init_inputs():
    return [input_size]

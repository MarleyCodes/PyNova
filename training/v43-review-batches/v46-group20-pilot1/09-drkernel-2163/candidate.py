import torch
import triton
import triton.language as tl

@triton.jit
def _forward_kernel(X, Y, M: tl.constexpr, N: tl.constexpr, P: tl.constexpr):
    idx = tl.program_id(0)
    mask = idx < M * N
    x = tl.load(X + idx)
    mean = tl.sum(x, axis=0)
    eq_mask = tl.eq(x, mean)
    bernoulli_input = eq_mask.to(torch.float32) * P
    y = tl.bernoulli(bernoulli_input)
    tl.store(Y + idx, y, mask=mask)

class ModelNew(torch.nn.Module):
    def __init__(self, prob: float):
        super().__init__()
        self.prob = prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.empty_like(x)
        m, n = x.shape
        grid_size = (triton.cdiv(m * n, 256),)
        _forward_kernel[grid_size](x, y, m, n, self.prob)
        return y

import torch
import triton
import triton.language as tl

@triton.jit
def _cos_reverse_kernel(Z, X, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    z = tl.load(Z + i, mask=i < N, other=0)
    w = torch.acos(z) if isinstance(z, torch.Tensor) else tl.acos(z.item())
    tl.store(X + i, w, mask=i < N)

class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.zeros_like(x)
        n = x.numel()
        _cos_reverse_kernel[(triton.cdiv(n, 256),)](y, x, n, 256)
        return y

def get_inputs():
    x = torch.randint(0, 360, (64, 128)).to(torch.float32).to(device='cuda')
    return [x]

def get_init_inputs():
    return []

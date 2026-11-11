import torch
import triton
import triton.language as tl

@triton.jit
def cos_kernel(X, Y, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(N, BLOCK_SIZE)
    offsets = pid % num_blocks * BLOCK_SIZE
    idxs = offsets + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + idxs, mask=idxs < N, other=0)
    cos_x = tl.cos(x)
    tl.store(Y + idxs, cos_x, mask=idxs < N)

class ModelNew(torch.nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        cos_kernel[(tl.cdiv(n, 256),)](x, y, n, 256)
        return y

def get_inputs():
    x = torch.randn(64, 128)
    return [x]

def get_init_inputs():
    return []

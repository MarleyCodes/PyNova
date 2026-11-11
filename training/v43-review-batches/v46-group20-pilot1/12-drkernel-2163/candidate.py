import torch
import triton
import triton.language as tl

@triton.jit
def _bernoulli_kernel(Z, X, Prob, N: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * B
    block_end = min(block_start + B, N)
    offsets = tl.arange(0, block_end - block_start, dtype=tl.int32)
    means = tl.load(X + block_start + offsets, mask=offsets < (block_end - block_start), other=float('nan'))
    eq_tensors = tl.broadcasted_compare(means,Means[pid],eq=True) 
    bernoullibits = tl.convert_to_int32(eq_tensors * Prob[pid])
    sgnbits = BernoulliBitsToSgnBit(bernoullibits) # replace with actual function if needed
    output = SgnBitsToFloat(sgnbits) # replace with actual function if needed
    tl.store(Z + block_start + offsets, output, mask=offsets < (block_end - block_start))

class ModelNew(torch.nn.Module):
    def __init__(self, prob: float):
        super().__init__()
        self.prob = torch.tensor([prob * 256], dtype=torch.int32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.zeros_like(x, dtype=torch.float32)
        z = torch.zeros_like(x, dtype=torch.half)
        grid = (triton.cdiv(x.size(0), 128),)
        _bernoulli_kernel[grid](z, x, self.prob, x.size(0), 128)
        y.copy_(z.to(0))
        return y

import torch
import triton
import triton.language as tl

@triton.jit
def logical_and_pow_kernel(x, y, out, features: tl.constexpr, n: tl.constexpr, b: tl.constexpr):
    i = tl.program_id(0) * b + tl.arange(0, b)
    valid_mask = i < n
    x_valid = tl.load(x + i, mask=valid_mask, other=0)
    y_valid = tl.load(y + i, mask=valid_mask, other=0)
    result_and = tl.where(valid_mask, x_valid > 0, False) & tl.where(valid_mask, y_valid < float(features), False)
    result_pow = tl.square(x_valid) + tl.square(y_valid)
    tl.store(out + i, result_and.to(torch.float32), mask=valid_mask)
    tl.store(out + i + n, result_pow, mask=valid_mask)

class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.features = in_features

    def forward(self, x, y):
        n = x.size(0) * x.size(1)
        out = torch.empty(n * 2, dtype=torch.float32, device=x.device)
        b = tl.next_power_of_two(max(256, ((n // 256))))
        threads_per_block = 256
        blocks_per_grid = (n + threads_per_block - 1) // threads_per_block
        logical_and_pow_kernel[(blocks_per_grid, 1, 1)](
            x.contiguous(),
            y.contiguous(),
            out,
            self.features,
            n,
            threads_per_block,
        )
        return out[:n], out[n:]

def get_inputs():
    x = torch.randn(16, 10)
    y = torch.randn(16, 10)
    return [x, y]

def get_init_inputs():
    return [10]

import torch
import triton
import triton.language as tl

@triton.jit
def _example_kernel(x_in, y_in, x_out, y_out, n: tl.constexpr, b: tl.constexpr):
    pid = tl.program_id(0) * b + tl.arange(0, b)
    valid_mask = pid < n
    x_load = tl.load(x_in + pid, mask=valid_mask, other=torch.tensor(0.0))
    y_load = tl.load(y_in + pid, mask=valid_mask, other=torch.tensor(0.0))
    logical_and_result = (x_load > 0.) & (y_load < n)
    x_squared_plus_y_squared = torch.pow(x_load, 2) + torch.pow(y_load, 2)
    tl.atomic_add(x_out + pid, logical_and_result.to(torch.float32) * 1.0)
    tl.atomic_add(y_out + pid, x_squared_plus_y_squared)

class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out_x = torch.zeros_like(x)
        out_y = torch.zeros_like(y)
        n = x.numel()
        _example_kernel[(triton.cdiv(n, 256),)](x, y, out_x, out_y, n, 256)
        return out_x, out_y

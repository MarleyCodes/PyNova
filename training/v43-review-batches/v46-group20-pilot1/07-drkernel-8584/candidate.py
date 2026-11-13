import torch
import triton
import triton.language as tl

@triton.jit
def _and_kernel(x_ptr, y_ptr, out_ptr, features: tl.constexpr):
    idxs = tl.arange(0, 16 * 10)
    x = tl.load(x_ptr + idxs, mask=(idxs // 10 * 10 + idxs % 10) < features, other=0)
    y = tl.load(y_ptr + idxs, mask=(idxs // 10 * 10 + idxs % 10) < features, other=0)
    result = tl.where(x > 0, tl.where(y < features, 1.0, 0.0), 0.0)
    tl.Store[out_ptr + idxs](result)

@triton.jit
def _pow_kernel(x_ptr, out_ptr):
    idxs = tl.arange(0, 16 * 10)
    x = tl.load(x_ptr + idxs)
    result = x ** 2
    tl.Store[out_ptr + idxs](result)

class ModelNew(torch.nn.Module):
    def forward(self, x, y):
        and_out = torch.zeros_like(x)
        pow_out = torch.zeros_like(x)
        _and_kernel[(triton.cdiv(16 * 10, 256),)](x, y, and_out.contiguous().view(-1), 10)
        _pow_kernel[(triton.cdiv(16 * 10, 256),)](x, pow_out.contiguous().view(-1))
        return and_out, pow_out

# 03-drkernel-6848

Original task: drkernel:6848. Family: matrix_attention. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        x = torch.matmul(x, self.weight.t())
        x = x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + 1e-5)
        return x


batch_size = 128
in_features = 512
out_features = 768
height, width = 1, 1


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        x = self.matmul_with_triton(x, self.weight.t())
        x = self.normalize_with_triton(x)
        return x

    @staticmethod
    @triton.jit
    def matmul_kernel(x_ptr, w_ptr, out_ptr, M, N, K, stride_xm, stride_xk, stride_ym, stride_yk, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        rk = tl.arange(0, BLOCK_SIZE_K)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk, mask=rm[:, None] < M & rk[None, :] < K, other=0.0)
        w = tl.load(w_ptr + rk[:, None] * stride_ym + rn[None, :] * stride_yk, mask=rk[:, None] < K & rn[None, :] < N, other=0.0)
        acc = tl.dot(x, w)
        tl.store(out_ptr + rm[:, None] * stride_ym + rn[None, :] * stride_yk, acc, mask=rm[:, None] < M & rn[None, :] < N)

    @staticmethod
    @triton.jit
    def normalize_kernel(x_ptr, out_ptr, M, N, stride_xm, stride_xn, stride_ym, stride_yn, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        rn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rn[None, :] * stride_xn, mask=rm[:, None] < M & rn[None, :] < N, other=0.0)
        norm = tl.sum(x * x, axis=1)
        norm = tl.rsqrt(norm + 1e-5)
        norm = norm[:, None]
        out = x * norm
        tl.store(out_ptr + rm[:, None] * stride_ym + rn[None, :] * stride_yn, out, mask=rm[:, None] < M & rn[None, :] < N)

    def matmul_with_triton(self, x, w):
        M, K = x.shape
        N, _ = w.shape
        out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        BLOCK_SIZE_M = 128
        BLOCK_SIZE_N = 128
        BLOCK_SIZE_K = 128
        grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']), triton.cdiv(N, META['BLOCK_SIZE_N']))
        self.matmul_kernel[grid](x, w, out, M, N, K, x.stride(0), x.stride(1), out.stride(0), out.stride(1), BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K)
        return out

    def normalize_with_triton(self, x):
        M, N = x.shape
        out = torch.empty_like(x)
        BLOCK_SIZE_M = 128
        BLOCK_SIZE_N = 128
        grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']), triton.cdiv(N, META['BLOCK_SIZE_N']))
        self.normalize_kernel[grid](x, out, M, N, x.stride(0), x.stride(1), out.stride(0), out.stride(1), BLOCK_SIZE_M, BLOCK_SIZE_N)
        return out

batch_size = 128
in_features = 512
out_features = 768
height, width = 1, 1

def get_inputs():
    return [torch.randn(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]

~~~

# 02-drkernel-7465

Original task: drkernel:7465. Family: matrix_attention. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_features, hidden_features), nn.ReLU(), nn.Linear(hidden_features, output_features)
        )

    def forward(self, x):
        # Assuming x is a 2D tensor (batch size x input features)
        x = torch.mm(x, self.sequential[0].weight.t())  # Multiply with transposed weight
        x = x + self.sequential[0].bias.unsqueeze(0).expand(x.shape[0], -1)  # Add bias
        x = self.sequential[1](x)  # Apply ReLU
        x = torch.mm(x, self.sequential[2].weight.t())  # Multiply with transposed weight
        x = x + self.sequential[2].bias.unsqueeze(0).expand(x.shape[0], -1)  # Add bias
        return x


input_features = 100
hidden_features = 50
output_features = 20


def get_inputs():
    return [torch.randn(8, input_features)]  # Example batch size of 8


def get_init_inputs():
    return [input_features, hidden_features, output_features]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import triton
import triton.language as tl

# Triton kernel for matrix multiplication
@triton.jit
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_k = tl.program_id(2)

    # Create pointers for A, B, and C
    rm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    rn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    rk = pid_k * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn
    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn

    # Load A and B from memory
    a = tl.load(a_ptrs, mask=rm[:, None] < M & rk[None, :] < K, other=0.0)
    b = tl.load(b_ptrs, mask=rk[:, None] < K & rn[None, :] < N, other=0.0)

    # Accumulate result
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_SIZE_K):
        a = tl.load(a_ptrs, mask=rm[:, None] < M & rk[None, :] < K, other=0.0)
        b = tl.load(b_ptrs, mask=rk[:, None] < K & rn[None, :] < N, other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # Write result to memory
    c = acc.to(tl.float32)
    tl.store(c_ptrs, c, mask=rm[:, None] < M & rn[None, :] < N)


class ModelNew(torch.nn.Module):
    def __init__(self, input_features, hidden_features, output_features):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.Linear(input_features, hidden_features), nn.ReLU(), nn.Linear(hidden_features, output_features)
        )

    def forward(self, x):
        # Assuming x is a 2D tensor (batch size x input features)
        x = self.matmul_triton(x, self.sequential[0].weight.t(), self.sequential[0].bias)
        x = self.sequential[1](x)  # Apply ReLU
        x = self.matmul_triton(x, self.sequential[2].weight.t(), self.sequential[2].bias)
        return x

    def matmul_triton(self, a, b, bias):
        M, K = a.shape
        _, N = b.shape
        out = torch.empty((M, N), device=a.device, dtype=a.dtype)
        BLOCK_SIZE_M = 16
        BLOCK_SIZE_N = 16
        BLOCK_SIZE_K = 32

        grid = lambda META: (
            triton.cdiv(M, BLOCK_SIZE_M),
            triton.cdiv(N, BLOCK_SIZE_N),
            triton.cdiv(K, BLOCK_SIZE_K),
        )

        matmul_kernel[grid](
            a.contiguous().data_ptr(),
            b.contiguous().data_ptr(),
            out.data_ptr(),
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_SIZE_M=BLOCK_SIZE_M,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_K=BLOCK_SIZE_K,
        )

        if bias is not None:
            out = out + bias.unsqueeze(0).expand_as(out)

        return out


input_features = 100
hidden_features = 50
output_features = 20


def get_inputs():
    return [torch.randn(8, input_features)]  # Example batch size of 8


def get_init_inputs():
    return [input_features, hidden_features, output_features]

~~~

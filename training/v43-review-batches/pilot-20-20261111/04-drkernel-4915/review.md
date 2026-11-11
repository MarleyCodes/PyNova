# 04-drkernel-4915

Original task: drkernel:4915. Family: matrix_attention. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.neg(x)
        x = torch.mm(x, torch.t(self.linear1.weight))
        x = x + self.linear1.bias
        x = torch.relu(x)
        x = torch.mm(x, torch.t(self.linear2.weight))
        x = x + self.linear2.bias
        x = torch.relu(x)
        return x


input_size = 100
hidden_size = 50
output_size = 20
batch_size = 64


def get_inputs():
    return [torch.randn(batch_size, input_size)]


def get_init_inputs():
    return [input_size, hidden_size, output_size]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def matmul_kernel(
    A_ptr, B_ptr, C_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_M: tl.constexpr
):
    pid = tl.program_id(axis=0)
    pid_z = tl.program_id(axis=1)
    grid_m = (M + BLOCK_SIZE_M - 1) // BLOCK_SIZE_M
    grid_n = (N + BLOCK_SIZE_N - 1) // BLOCK_SIZE_N
    pid_m = pid % grid_m
    pid_n = pid // grid_m

    rm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    rn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    rk = pid_z * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)

    rm = tl.where(rm < M, rm, 0)
    rn = tl.where(rn < N, rn, 0)
    rk = tl.where(rk < K, rk, 0)

    A = tl.load(A_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak, mask=rm[:, None] < M & rk[None, :] < K)
    B = tl.load(B_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn, mask=rk[:, None] < K & rn[None, :] < N)
    C = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    for k in range(0, K, BLOCK_SIZE_K):
        C += tl.dot(A, B)
        A = tl.load(A_ptr + rm[:, None] * stride_am + (k + BLOCK_SIZE_K)[None, :] * stride_ak, mask=rm[:, None] < M & (k + BLOCK_SIZE_K)[None, :] < K)
        B = tl.load(B_ptr + (k + BLOCK_SIZE_K)[:, None] * stride_bk + rn[None, :] * stride_bn, mask=(k + BLOCK_SIZE_K)[:, None] < K & rn[None, :] < N)

    C = tl.where(rm[:, None] < M & rn[None, :] < N, C, 0.0)
    tl.store(C_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, C, mask=rm[:, None] < M & rn[None, :] < N)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = torch.neg(x)
        x = self.matmul_triton(x, self.linear1.weight.t())
        x = x + self.linear1.bias
        x = torch.relu(x)
        x = self.matmul_triton(x, self.linear2.weight.t())
        x = x + self.linear2.bias
        x = torch.relu(x)
        return x

    def matmul_triton(self, A, B):
        M, K = A.shape
        K, N = B.shape
        C = torch.empty((M, N), device=A.device, dtype=A.dtype)
        BLOCK_SIZE_M = 16
        BLOCK_SIZE_N = 16
        BLOCK_SIZE_K = 32
        GROUP_M = 8

        grid = lambda META: (
            triton.cdiv(M, BLOCK_SIZE_M),
            triton.cdiv(N, BLOCK_SIZE_N),
            triton.cdiv(K, BLOCK_SIZE_K),
        )

        matmul_kernel[grid](
            A.data_ptr(), B.data_ptr(), C.data_ptr(),
            M, N, K,
            A.stride(0), A.stride(1),
            B.stride(0), B.stride(1),
            C.stride(0), C.stride(1),
            BLOCK_SIZE_M=BLOCK_SIZE_M, BLOCK_SIZE_N=BLOCK_SIZE_N, BLOCK_SIZE_K=BLOCK_SIZE_K,
            GROUP_M=GROUP_M,
        )
        return C

input_size = 100
hidden_size = 50
output_size = 20
batch_size = 64

def get_inputs():
    return [torch.randn(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, output_size]

~~~

# 01-drkernel-3579

Original task: drkernel:3579. Family: matrix_attention. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.batch_norm = nn.BatchNorm3d(num_features)

    def forward(self, x):
        x = torch.einsum("bixyz, icxyz -> bixyz", x, self.batch_norm.weight.view(1, -1, 1, 1, 1))
        x = x + self.batch_norm.bias.view(1, -1, 1, 1, 1)
        x = torch.einsum("bixyz, icxyz -> bixyz", x, self.batch_norm.running_mean.view(1, -1, 1, 1, 1))
        x = x / torch.sqrt(self.batch_norm.running_var.view(1, -1, 1, 1, 1) + self.batch_norm.eps)
        x = torch.einsum("bixyz, icxyz -> bixyz", x, self.batch_norm.weight.view(1, -1, 1, 1, 1))
        x = x + self.batch_norm.bias.view(1, -1, 1, 1, 1)
        return x


batch_size = 128
num_features = 32
height, width, depth = 32, 32, 32


def get_inputs():
    return [torch.randn(batch_size, num_features, height, width, depth)]


def get_init_inputs():
    return [num_features]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def batch_norm_kernel(
    x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, eps,
    stride_x, stride_weight, stride_bias, stride_running_mean, stride_running_var,
    N, C, D, H, W, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N * C * D * H * W

    x = tl.load(x_ptr + offsets, mask=mask)
    weight = tl.load(weight_ptr + offsets // (D * H * W), mask=mask)
    bias = tl.load(bias_ptr + offsets // (D * H * W), mask=mask)
    running_mean = tl.load(running_mean_ptr + offsets // (D * H * W), mask=mask)
    running_var = tl.load(running_var_ptr + offsets // (D * H * W), mask=mask)

    x = x * weight + bias
    x = (x - running_mean) / tl.sqrt(running_var + eps)
    x = x * weight + bias

    tl.store(x_ptr + offsets, x, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, num_features, eps=1e-5):
        super().__init__()
        self.batch_norm = nn.BatchNorm3d(num_features)
        self.eps = eps

    def forward(self, x):
        weight = self.batch_norm.weight.view(1, -1, 1, 1, 1)
        bias = self.batch_norm.bias.view(1, -1, 1, 1, 1)
        running_mean = self.batch_norm.running_mean.view(1, -1, 1, 1, 1)
        running_var = self.batch_norm.running_var.view(1, -1, 1, 1, 1)

        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        running_mean = running_mean.contiguous()
        running_var = running_var.contiguous()

        x_ptr = x.data_ptr()
        weight_ptr = weight.data_ptr()
        bias_ptr = bias.data_ptr()
        running_mean_ptr = running_mean.data_ptr()
        running_var_ptr = running_var.data_ptr()

        N, C, D, H, W = x.shape
        BLOCK_SIZE = 1024
        grid = (triton.cdiv(N * C * D * H * W, BLOCK_SIZE),)
        batch_norm_kernel[grid](
            x_ptr, weight_ptr, bias_ptr, running_mean_ptr, running_var_ptr, self.eps,
            x.stride(0), weight.stride(0), bias.stride(0), running_mean.stride(0), running_var.stride(0),
            N, C, D, H, W, BLOCK_SIZE
        )

        return x

batch_size = 128
num_features = 32
height, width, depth = 32, 32, 32

def get_inputs():
    return [torch.randn(batch_size, num_features, height, width, depth)]

def get_init_inputs():
    return [num_features]

~~~

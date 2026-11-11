# 09-drkernel-2713

Original task: drkernel:2713. Family: normalization. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, num_channels, num_groups, eps, bias):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.bias = nn.Parameter(torch.randn(num_channels)) if bias else None

    def forward(self, x, y):
        x = torch.logical_or(x > 0.5, y > 0.5)
        x = x.float()
        x = F.group_norm(x, self.num_groups, eps=self.eps)
        if self.bias is not None:
            x = x + self.bias.view(1, -1, 1, 1)
        return x


batch_size = 128
num_channels = 32
num_groups = 4
height, width = 64, 64
eps = 1e-5
bias = True


def get_inputs():
    x = torch.randn(batch_size, num_channels, height, width)
    y = torch.randn(batch_size, num_channels, height, width)
    return [x, y]


def get_init_inputs():
    return [num_channels, num_groups, eps, bias]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

class ModelNew(nn.Module):
    def __init__(self, num_channels, num_groups, eps, bias):
        super().__init__()
        self.num_channels = num_channels
        self.num_groups = num_groups
        self.eps = eps
        self.bias = nn.Parameter(torch.randn(num_channels)) if bias else None

    def forward(self, x, y):
        x = torch.logical_or(x > 0.5, y > 0.5)
        x = x.float()
        x = self.group_norm_triton(x)
        if self.bias is not None:
            x = x + self.bias.view(1, -1, 1, 1)
        return x

    @staticmethod
    @triton.jit
    def group_norm_kernel(x_ptr, mean_ptr, var_ptr, out_ptr, num_groups, eps, N, C, H, W, stride_x, stride_out):
        pid = tl.program_id(0)
        pgid = tl.program_id(1)
        block_size = 128
        num_warps = 4

        # Compute the mean
        mean = tl.zeros([block_size], dtype=tl.float32)
        for i in range(0, N, block_size):
            idx = pgid * block_size + i + pid
            if idx < N:
                mean += x_ptr[idx * stride_x]
        mean = tl.sum(mean, axis=0) / N
        tl.store(mean_ptr, mean)

        # Compute the variance
        var = tl.zeros([block_size], dtype=tl.float32)
        for i in range(0, N, block_size):
            idx = pgid * block_size + i + pid
            if idx < N:
                var += (x_ptr[idx * stride_x] - mean) ** 2
        var = tl.sum(var, axis=0) / N
        tl.store(var_ptr, var)

        # Normalize
        for i in range(0, N, block_size):
            idx = pgid * block_size + i + pid
            if idx < N:
                out_ptr[idx * stride_out] = (x_ptr[idx * stride_x] - mean) / tl.sqrt(var + eps)

    def group_norm_triton(self, x):
        N, C, H, W = x.shape
        mean = torch.zeros(1, device=x.device)
        var = torch.zeros(1, device=x.device)
        out = torch.empty_like(x)

        grid = lambda META: (triton.cdiv(N, META['BLOCK_SIZE']), C // META['GROUP_SIZE'])
        self.group_norm_kernel[grid](x.contiguous(), mean, var, out, self.num_groups, self.eps, N, C, H, W, x.stride(0), out.stride(0))

        return out

# Example usage
batch_size = 128
num_channels = 32
num_groups = 4
height, width = 64, 64
eps = 1e-5
bias = True

def get_inputs():
    x = torch.randn(batch_size, num_channels, height, width)
    y = torch.randn(batch_size, num_channels, height, width)
    return [x, y]

def get_init_inputs():
    return [num_channels, num_groups, eps, bias]

~~~

# 13-drkernel-3669

Original task: drkernel:3669. Family: reduction. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch


class Model(torch.nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        self.out_channels = out_channels

    def forward(self, x):
        mean = torch.mean(x, dim=(0, 2, 3), keepdim=True)
        std = torch.std(x, dim=(0, 2, 3), keepdim=True)
        x = torch.where(x < mean - 2 * std, mean - 2 * std, x)
        x = torch.where(x > mean + 2 * std, mean + 2 * std, x)
        return x


def get_inputs():
    batch_size = 16
    in_channels = 3
    height = 64
    width = 128
    x = torch.randn(batch_size, in_channels, height, width)
    return [x]


def get_init_inputs():
    return [3]
~~~

## Generated untrusted candidate

~~~python
import torch
import triton
import triton.language as tl

@triton.jit
def mean_std_kernel(x_ptr, mean_ptr, std_ptr, N, C, H, W, stride_x, stride_mean, stride_std, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    bid = tl.program_id(1)
    rows = tl.arange(0, BLOCK_SIZE)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = (rows[:, None] < H) & (cols[None, :] < W)
    x = tl.load(x_ptr + pid * stride_x + rows[:, None] * stride_x + cols[None, :] * stride_x, mask=mask)
    mean = tl.sum(x, axis=1) / (H * W)
    mean = tl.sum(mean, axis=0) / C
    mean = tl.where(mask[0, 0], mean, 0.0)
    tl.store(mean_ptr + bid * stride_mean, mean)
    x = x - mean
    x = x * x
    std = tl.sum(x, axis=1) / (H * W)
    std = tl.sum(std, axis=0) / C
    std = tl.where(mask[0, 0], std, 0.0)
    tl.store(std_ptr + bid * stride_std, std)

class ModelNew(torch.nn.Module):
    def __init__(self, out_channels):
        super().__init__()
        self.out_channels = out_channels

    def forward(self, x):
        batch_size, in_channels, height, width = x.shape
        mean = torch.zeros((batch_size, in_channels, 1, 1), device=x.device)
        std = torch.zeros((batch_size, in_channels, 1, 1), device=x.device)
        mean_std_kernel[triton.next_power_of_2(height), triton.next_power_of_2(width)](
            x.contiguous().data_ptr(), mean.data_ptr(), std.data_ptr(),
            batch_size, in_channels, height, width,
            x.stride(0), mean.stride(0), std.stride(0),
            BLOCK_SIZE=32
        )
        mean = mean.expand_as(x)
        std = std.expand_as(x)
        x = torch.where(x < mean - 2 * std, mean - 2 * std, x)
        x = torch.where(x > mean + 2 * std, mean + 2 * std, x)
        return x

def get_inputs():
    batch_size = 16
    in_channels = 3
    height = 64
    width = 128
    x = torch.randn(batch_size, in_channels, height, width)
    return [x]

def get_init_inputs():
    return [3]

~~~

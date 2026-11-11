# 14-drkernel-330

Original task: drkernel:330. Family: reduction. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = self.softplus(x)
        x = torch.min(x, torch.tensor(1.0))
        x = x * torch.tensor(0.5)
        x = torch.min(x, torch.tensor(1.0))
        x = x * torch.tensor(2.0)
        return x


# Assuming the size of the input tensor is 64x1024
input_size = 1024
expansion_factor = 2.0


def get_inputs():
    return [torch.randn(64, input_size)]


def get_init_inputs():
    return [input_size, expansion_factor]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import triton
import triton.language as tl

class ModelNew(nn.Module):
    def __init__(self, input_size, expansion_factor):
        super().__init__()
        self.softplus = nn.Softplus()

    def forward(self, x):
        x = self.softplus(x)
        x = self.min_max_triton(x, 1.0)
        x = x * 0.5
        x = self.min_max_triton(x, 1.0)
        x = x * 2.0
        return x

    @staticmethod
    @triton.jit
    def min_max_kernel(x_ptr, max_val, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(axis=0)
        block_start = pid * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        x = tl.minimum(x, max_val)
        tl.store(out_ptr + offsets, x, mask=mask)

    def min_max_triton(self, x, max_val):
        n_elements = x.numel()
        out = torch.empty_like(x)
        BLOCK_SIZE = 1024
        grid = lambda META: (triton.cdiv(n_elements, META['BLOCK_SIZE']),)
        self.min_max_kernel[grid](x, max_val, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
        return out

# Assuming the size of the input tensor is 64x1024
input_size = 1024
expansion_factor = 2.0

def get_inputs():
    return [torch.randn(64, input_size)]

def get_init_inputs():
    return [input_size, expansion_factor]

~~~

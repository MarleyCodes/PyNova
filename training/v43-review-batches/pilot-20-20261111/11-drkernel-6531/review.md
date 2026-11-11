# 11-drkernel-6531

Original task: drkernel:6531. Family: normalization. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, input_size, mid_layer_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, mid_layer_size)
        self.linear2 = nn.Linear(mid_layer_size, output_size)

    def forward(self, x):
        x = torch.erf(x)
        x = F.softmax(x, dim=-1)
        x = self.linear1(x)
        x = torch.erf(x)
        x = F.softmax(x, dim=-1)
        x = self.linear2(x)
        return x


def get_init_inputs():
    return [256, 128, 64]


def get_inputs():
    return [torch.randn(16, 256)]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

# Triton kernel for erf computation
@triton.jit
def erf_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.erf(x)
    tl.store(y_ptr + offsets, y, mask=mask)

# Triton kernel for softmax computation
@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    max_x = tl.max(x, axis=0)
    x = x - max_x
    exp_x = tl.exp(x)
    sum_exp_x = tl.sum(exp_x, axis=0)
    y = exp_x / sum_exp_x
    tl.store(y_ptr + offsets, y, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, input_size, mid_layer_size, output_size):
        super().__init__()
        self.linear1 = nn.Linear(input_size, mid_layer_size)
        self.linear2 = nn.Linear(mid_layer_size, output_size)

    def forward(self, x):
        # Allocate output tensors on device
        y_erf = torch.empty_like(x)
        y_softmax = torch.empty_like(x)
        
        # Launch Triton kernel for erf computation
        grid = lambda meta: (triton.cdiv(x.numel(), meta['BLOCK_SIZE']),)
        erf_kernel[grid](x.data_ptr(), y_erf.data_ptr(), x.numel(), BLOCK_SIZE=1024)
        
        # Launch Triton kernel for softmax computation
        softmax_kernel[grid](y_erf.data_ptr(), y_softmax.data_ptr(), x.numel(), BLOCK_SIZE=1024)
        
        # Use PyTorch for linear layers
        x = self.linear1(y_softmax)
        
        # Launch Triton kernel for erf computation
        erf_kernel[grid](x.data_ptr(), y_erf.data_ptr(), x.numel(), BLOCK_SIZE=1024)
        
        # Launch Triton kernel for softmax computation
        softmax_kernel[grid](y_erf.data_ptr(), y_softmax.data_ptr(), x.numel(), BLOCK_SIZE=1024)
        
        # Use PyTorch for linear layers
        x = self.linear2(y_softmax)
        
        return x

def get_init_inputs():
    return [256, 128, 64]

def get_inputs():
    return [torch.randn(16, 256)]

~~~

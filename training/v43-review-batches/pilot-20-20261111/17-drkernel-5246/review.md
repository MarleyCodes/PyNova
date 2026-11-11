# 17-drkernel-5246

Original task: drkernel:5246. Family: transform. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, num_features, multiplier, topk):
        super().__init__()
        self.num_features = num_features
        self.multiplier = multiplier
        self.topk = topk

    def forward(self, x):
        x = torch.mul(x, self.multiplier)
        _, indices = torch.topk(x.view(x.size(0), -1), k=self.topk)
        x_max = torch.gather(x.view(x.size(0), -1), dim=1, index=indices)
        return x_max


batch_size = 128
num_features = 64
topk = 10
multiplier = 0.5


def get_inputs():
    return [torch.randn(batch_size, num_features)]


def get_init_inputs():
    return [num_features, multiplier, topk]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

@triton.jit
def mul_kernel(x_ptr, multiplier, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    out = x * multiplier
    tl.store(out_ptr + offsets, out, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, num_features, multiplier, topk):
        super().__init__()
        self.num_features = num_features
        self.multiplier = multiplier
        self.topk = topk

    def forward(self, x):
        # Allocate output tensor for multiplication
        x_mul = torch.empty_like(x)
        
        # Launch Triton kernel for multiplication
        grid = lambda meta: (triton.cdiv(x.numel(), meta['BLOCK_SIZE']),)
        mul_kernel[grid](x.data_ptr(), self.multiplier, x_mul.data_ptr(), x.numel(), BLOCK_SIZE=1024)
        
        # Flatten the tensor for topk operation
        x_flat = x_mul.view(x_mul.size(0), -1)
        
        # Perform topk operation
        _, indices = torch.topk(x_flat, k=self.topk)
        x_max = torch.gather(x_flat, dim=1, index=indices)
        
        return x_max

batch_size = 128
num_features = 64
topk = 10
multiplier = 0.5

def get_inputs():
    return [torch.randn(batch_size, num_features)]

def get_init_inputs():
    return [num_features, multiplier, topk]

~~~

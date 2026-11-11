# 15-drkernel-5224

Original task: drkernel:5224. Family: transform. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.glu = nn.GLU(dim=-1)
        self.hidden_size = hidden_size

    def forward(self, x, y):
        grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
        grid = torch.cat((grid_x.unsqueeze(0).unsqueeze(-1), grid_y.unsqueeze(0).unsqueeze(-1)), dim=-1).squeeze(-1)
        grid = grid.view(-1, 2 * self.hidden_size)
        return self.glu(grid)


def get_inputs():
    x = torch.randn(128)
    y = torch.randn(256)
    return [x, y]


def get_init_inputs():
    hidden_size = 16
    return [hidden_size]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

class ModelNew(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.glu = nn.GLU(dim=-1)
        self.hidden_size = hidden_size

    def forward(self, x, y):
        grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
        grid = torch.cat((grid_x.unsqueeze(0).unsqueeze(-1), grid_y.unsqueeze(0).unsqueeze(-1)), dim=-1).squeeze(-1)
        grid = grid.view(-1, 2 * self.hidden_size)
        return self.glu(grid)

@triton.jit
def triton_glu_kernel(x_ptr, y_ptr, out_ptr, hidden_size, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    out = x * tl.sigmoid(y)
    tl.store(out_ptr + offsets, out, mask=mask)

def triton_glu(x, y, hidden_size):
    n_elements = x.shape[0]
    out = torch.empty_like(x)
    BLOCK_SIZE = 1024
    grid = lambda meta: (triton.cdiv(n_elements, BLOCK_SIZE),)
    triton_glu_kernel[grid](x, y, out, hidden_size, n_elements, BLOCK_SIZE)
    return out

class ModelTriton(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size

    def forward(self, x, y):
        grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")
        grid = torch.cat((grid_x.unsqueeze(0).unsqueeze(-1), grid_y.unsqueeze(0).unsqueeze(-1)), dim=-1).squeeze(-1)
        grid = grid.view(-1, 2 * self.hidden_size)
        x, y = grid[:, :self.hidden_size], grid[:, self.hidden_size:]
        out = triton_glu(x, y, self.hidden_size)
        return out

def get_inputs():
    x = torch.randn(128)
    y = torch.randn(256)
    return [x, y]

def get_init_inputs():
    hidden_size = 16
    return [hidden_size]

~~~

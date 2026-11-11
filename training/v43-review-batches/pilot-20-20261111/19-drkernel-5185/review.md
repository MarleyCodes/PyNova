# 19-drkernel-5185

Original task: drkernel:5185. Family: fused_stateful. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch


class Model(torch.nn.Module):
    def __init__(self, mask_value, grid_shape, mask_shape):
        super().__init__()
        self.mask_value = mask_value
        self.grid_shape = grid_shape
        self.mask_shape = mask_shape

    def forward(self, x):
        grid_x, grid_y = torch.meshgrid(
            torch.linspace(-1, 1, self.grid_shape[1]), torch.linspace(-1, 1, self.grid_shape[0])
        )
        mask = (grid_x - 0.5) ** 2 + (grid_y - 0.5) ** 2 > 0.2**2
        mask = mask.expand(self.mask_shape).to(x.device)
        return torch.masked_fill(x, mask, self.mask_value)


def get_inputs():
    return [torch.randn(1, 16, 64, 64)]


def get_init_inputs():
    return [0.0, (64, 64), (1, 16, 64, 64)]
~~~

## Generated untrusted candidate

~~~python
import torch
import triton
import triton.language as tl

@triton.jit
def mask_fill_kernel(
    x_ptr, mask_ptr, output_ptr, mask_value, N, M, K, L,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask = tl.load(mask_ptr + pid_m * M * BLOCK_N + pid_n * BLOCK_N + rows[:, None] * M + cols[None, :])
    x = tl.load(x_ptr + pid_m * M * BLOCK_N + pid_n * BLOCK_N + rows[:, None] * M + cols[None, :])
    output = tl.where(mask, mask_value, x)
    tl.store(output_ptr + pid_m * M * BLOCK_N + pid_n * BLOCK_N + rows[:, None] * M + cols[None, :], output)

class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, grid_shape, mask_shape):
        super().__init__()
        self.mask_value = mask_value
        self.grid_shape = grid_shape
        self.mask_shape = mask_shape

    def forward(self, x):
        grid_x, grid_y = torch.meshgrid(
            torch.linspace(-1, 1, self.grid_shape[1]), torch.linspace(-1, 1, self.grid_shape[0])
        )
        mask = (grid_x - 0.5) ** 2 + (grid_y - 0.5) ** 2 > 0.2**2
        mask = mask.expand(self.mask_shape).to(x.device)
        
        output = torch.empty_like(x)
        BLOCK_M = 16
        BLOCK_N = 16
        grid = lambda meta: (triton.cdiv(x.shape[0], BLOCK_M), triton.cdiv(x.shape[1], BLOCK_N))
        mask_fill_kernel[grid](x.contiguous(), mask.contiguous(), output.contiguous(), self.mask_value, x.shape[0], x.shape[1], x.shape[2], x.shape[3], BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N)
        return output

def get_inputs():
    return [torch.randn(1, 16, 64, 64)]

def get_init_inputs():
    return [0.0, (64, 64), (1, 16, 64, 64)]

~~~

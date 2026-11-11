# 20-drkernel-5333

Original task: drkernel:5333. Family: fused_stateful. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch


class Model(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(Model, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        # Generate grid of indices for the first input tensor
        grid1, grid2 = torch.meshgrid(
            torch.arange(input1.size(self.dim1)), torch.arange(input1.size(self.dim2)), indexing="ij"
        )
        grid1 = grid1.to(input1.device).to(input1.dtype)
        grid2 = grid2.to(input1.device).to(input1.dtype)

        # Use the maximum operation on the input tensors along the specified dimensions
        max_values = torch.maximum(input1 + grid1, input2 + grid2)
        return max_values


def get_inputs():
    input1 = torch.randn(2, 3, 4)
    input2 = torch.randn(2, 3, 4)
    return [input1, input2]


def get_init_inputs():
    return [1, 2]  # dim1 and dim2 for the meshgrid operation
~~~

## Generated untrusted candidate

~~~python
import torch
import triton
import triton.language as tl

@triton.jit
def max_kernel(input1_ptr, input2_ptr, grid1_ptr, grid2_ptr, output_ptr, M, N, stride1, stride2, stride3, stride4, stride5, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    grid1_val = tl.load(grid1_ptr + pid)
    grid2_val = tl.load(grid2_ptr + pid)
    
    for i in range(0, M, BLOCK_SIZE):
        for j in range(0, N, BLOCK_SIZE):
            if i + tl.program_id(1) < M and j + tl.program_id(2) < N:
                idx1 = i * stride1 + j * stride2
                idx2 = i * stride3 + j * stride4
                idx3 = i * stride5 + j * stride5
                input1_val = tl.load(input1_ptr + idx1) + grid1_val
                input2_val = tl.load(input2_ptr + idx2) + grid2_val
                tl.store(output_ptr + idx3, tl.maximum(input1_val, input2_val))

class ModelNew(torch.nn.Module):
    def __init__(self, dim1: int, dim2: int):
        super(ModelNew, self).__init__()
        self.dim1 = dim1
        self.dim2 = dim2

    def forward(self, input1: torch.Tensor, input2: torch.Tensor) -> torch.Tensor:
        # Generate grid of indices for the first input tensor
        grid1, grid2 = torch.meshgrid(
            torch.arange(input1.size(self.dim1)), torch.arange(input1.size(self.dim2)), indexing="ij"
        )
        grid1 = grid1.to(input1.device).to(input1.dtype)
        grid2 = grid2.to(input1.device).to(input1.dtype)

        # Allocate output tensor
        output = torch.empty_like(input1)

        # Launch Triton kernel
        BLOCK_SIZE = 16
        grid = (input1.numel(), BLOCK_SIZE, BLOCK_SIZE)
        max_kernel[grid](
            input1.contiguous().data_ptr(),
            input2.contiguous().data_ptr(),
            grid1.contiguous().data_ptr(),
            grid2.contiguous().data_ptr(),
            output.contiguous().data_ptr(),
            input1.size(self.dim1),
            input1.size(self.dim2),
            input1.stride(self.dim1),
            input1.stride(self.dim2),
            input2.stride(self.dim1),
            input2.stride(self.dim2),
            output.stride(self.dim1),
            BLOCK_SIZE=BLOCK_SIZE
        )

        return output

def get_inputs():
    input1 = torch.randn(2, 3, 4)
    input2 = torch.randn(2, 3, 4)
    return [input1, input2]

def get_init_inputs():
    return [1, 2]  # dim1 and dim2 for the meshgrid operation

~~~

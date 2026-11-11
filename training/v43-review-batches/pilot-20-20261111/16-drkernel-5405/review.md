# 16-drkernel-5405

Original task: drkernel:5405. Family: transform. Generation status: syntax_invalid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch


class Model(torch.nn.Module):
    def __init__(self, input_size, batch_size, bias_size):
        super().__init__()
        self.input_size = input_size
        self.batch_size = batch_size
        self.bias_size = bias_size
        self.weight = torch.nn.Parameter(torch.randn(input_size, input_size))
        self.bias = torch.nn.Parameter(torch.randn(bias_size))

    def forward(self, x):
        # Create diagonal matrices of size [batch_size, input_size, input_size]
        diag_matrices = torch.diag_embed(x.view(-1, self.input_size))
        # bmm operation
        y = torch.baddbmm(self.weight, diag_matrices, diag_matrices.transpose(-2, -1))
        # add bias
        y = torch.add(y, self.bias)
        return y


# Init function to get inputs for model initialization
def get_init_inputs():
    return [512, 64, 512]


# Forward function inputs
def get_inputs():
    return [torch.randn(64, 512)]
~~~

## Generated untrusted candidate

~~~python
```python
import torch
import triton
import triton.language as tl

@triton.jit
def diag_embed_kernel(x_ptr, y_ptr, batch_size, input_size, stride_x, stride_y, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= batch_size:
        return
    x_offset = pid * stride_x
    y_offset = pid * stride_y
    for i in range(0, input_size, BLOCK_SIZE):
        for j in range(0, input_size, BLOCK_SIZE):
            if i + tl threadIdx.x < input_size and j + tl threadIdx.y < input_size:
                if i == j:
                    tl.store(y_ptr + y_offset + (i * input_size + j) * stride_y, tl.load(x_ptr + x_offset + i * stride_x))
                else:
                    tl.store(y_ptr + y_offset + (i * input_size + j) * stride_y, 0.0)

@triton.jit
def baddbmm_kernel(a_ptr, b_ptr, c_ptr, d_ptr, batch_size, input_size, stride_a, stride_b, stride_c, stride_d, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    if pid >= batch_size:
        return
    a_offset = pid * stride_a
    b_offset = pid * stride_b
    c_offset = pid * stride_c
    d_offset = pid * stride_d
    for i in range(0, input_size, BLOCK_SIZE):
        for j in range(0, input_size, BLOCK_SIZE):
            for k in range(0, input_size, BLOCK_SIZE):
                if i + tl threadIdx.x < input_size and j + tl threadIdx.y < input_size:
                    acc = 0.0
                    for kk in range(0, input_size, BLOCK_SIZE):
                        if kk + tl threadIdx.z < input_size:
                            a_val = tl.load(a_ptr + a_offset + (i * input_size + kk) * stride_a)
                            b_val = tl.load(b_ptr + b_offset + (kk * input_size + j) * stride_b)
                            acc += a_val * b_val
                    c_val = tl.load(c_ptr + c_offset + (i * input_size + j) * stride_c)
                    d_val = tl.load(d_ptr + d_offset + (i * input_size + j) * stride_d)
                    tl.store(c_ptr + c_offset + (i * input_size + j) * stride_c, acc + c_val + d_val)

class ModelNew(torch.nn.Module):
    def __init__(self, input_size, batch_size, bias_size):
        super().__init__()
        self.input_size = input_size
        self.batch_size = batch_size
        self.bias_size = bias_size
        self.weight = torch.nn.Parameter(torch.randn(input_size, input_size))
        self.bias = torch.nn.Parameter(torch.randn(bias_size))

    def forward(self, x):
        # Create diagonal matrices of size [batch_size, input_size, input_size]
        diag_matrices = torch.zeros((self.batch_size, self.input_size, self.input_size), device=x.device)
        diag_embed_kernel[triton.next_power_of_2(self.input_size), triton.next_power_of_2(self.input_size)](
            x.contiguous().data_ptr(), diag_matrices.data_ptr(), self.batch_size, self.input_size, x.stride(0), diag_matrices.stride(0)
        )
        # bmm operation
        y = torch.zeros((self.batch_size, self.input_size, self.input_size), device=x.device)
        baddbmm_kernel[triton.next_power_of_2(self.input_size), triton.next_power_of_2(self.input_size), triton.next_power_of_2(self.input_size)](
            self.weight.contiguous().data_ptr(), diag_matrices.contiguous().data_ptr(), diag_matrices.contiguous().transpose(-2, -1).data_ptr(), self.bias.contiguous().data_ptr(),
            self.batch_size, self.input_size, self.weight.stride(0), diag_matrices.stride(0), y.stride(0), self.bias.stride(0)
        )
        return y

# Init function to get inputs for model initialization
def get_init_inputs():
    return [512, 64, 512]

# Forward function inputs
def get_inputs():
    return [torch.randn(64, 512)]
```
~~~

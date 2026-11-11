# 10-drkernel-5185

Original task: drkernel:5185. Family: fused_stateful. Generation status: syntax_invalid_not_executed.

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
```python
import triton
import triton.language as tl


@triton.jit
def model_forward_cuda_kernel(x_ptr, grid_shape, mask_shape, mask_value, output_ptr, BLOCK_SIZE: tl.constexpr, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr):
    idx = tl.program_id(2)
    base_idx = idx * BLOCK_SIZE
    block_h_start = base_idx // W
    block_w_start = base_idx % W

    coord_y = block_h_start + tl.arange(0, BLOCK_SIZE)
    coord_x = block_w_start + tl.arange(0, BLOCK_SIZE)

    grid_x = (coord_x / (H - 1)) * 2 - 1
    grid_y = (coord_y / (W - 1)) * 2 - 1
    dist = (grid_x[:, None] - 0.5) * (grid_x[:, None] - 0.5) + (grid_y[None, :] - 0.5) * (grid_y[None, :] - 0.5)

    mask = dist > 0.2**2
    result = tl.where(mask, tl.tensor(mask_value, dtype=x_ptr.dtype), x_ptr[:, coord_y[:, None], coord_x[None, :]])

    output_ptr[:, block_h_start:block_h_start+BLOCK_SIZE, block_w_start:block_w_start+BLOCK_SIZE] = result


class ModelNew(torch.nn.Module):
    def __init__(self, mask_value, grid_shape, mask_shape):
        super().__init__()
        self.mask_value = mask_value
        self.grid_shape = grid_shape
        self.mask_shape = mask_shape

    def forward(self, x):
        if not x.is_cuda:
            raise ValueError("Input to ModelNew.forward must be on CUDA")

        block_size = 32
        h, w, c = x.shape
        output = x.new_zeros((h, w, c))
        grid_shape = self.grid_shape
        mask_shape = self.mask_shape
        mask_value = self.mask_value

        input_cta_configs = [
            triton.make_block祁
```
~~~

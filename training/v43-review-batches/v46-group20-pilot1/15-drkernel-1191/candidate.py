import torch
import triton
import triton.language as tl

@triton.jit
def _instance_norm_kernel(x_ptr, norm_ptr, N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr):
    pid = tl.program_id(0)
    x = tl.load(x_ptr + pid, mask=(pid < N * C * H * W))
    mean = tl.reduce(tl.sum(x, axis=-1), "()*") / (N * C * H * W)
    var = tl.reduce(tl.sum((x - mean[None]) * (x - mean[None]), axis=-1), "()*") / (N * C * H * W)
    epsilon = 1e-5
    inv_var = 1 / (var + epsilon)
    scale = tl.load(norm_ptr + pid % C)
    bias = tl.load(norm_ptr + pid % C + C)
    y = (x - mean[None]) * inv_var * scale[None] + bias[None]
    tl.store(y_ptr + pid, y)

class ModelNew(torch.nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.instance_norm = nn.ModuleList([
            nn.InstanceNorm2d(num_channels, affine=False)
            for _ in range(4)
        ])
    
    def forward(self, x):
        for norm_layer in self.instance_norm:
            x = norm_layer(x)
            x = torch.cat([_x, _x], dim=1)
        return x

batch_size = 16
channels = 1
height = 128
width = 128

model_new = ModelNew(channels * 16)  # Adjusted channels to 16 after multiple concatenations
inputs = torch.randn(batch_size, channels, height, width)

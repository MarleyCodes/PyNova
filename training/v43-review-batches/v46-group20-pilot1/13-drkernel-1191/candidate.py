from typing import List

import torch
import torch.nn as nn


class ModelNumba(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x]*4, dim=1)


# Reference implementation
class ModelReference(nn.Module):
    def __init__(self):
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(1, affine=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.instance_norm(x)
        x = torch.cat([x, x], dim=1)
        x = torch.cat([x, x], dim=1)
        x = torch.cat([x, x], dim=1)
        x = torch.cat([x, x], dim=1)
        return x

batch_size = 16
channels = 1
height = 128
width = 128

def get_inputs() -> List[torch.Tensor]:
    return [torch.randn(batch_size, channels, height, width)]

def get_init_inputs() -> List[torch.Tensor]:
    return []

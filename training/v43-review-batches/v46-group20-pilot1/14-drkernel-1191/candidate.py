import torch

class ModelNew(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.instance_norm = nn.InstanceNorm2d(1, affine=False)

    def forward(self, x):
        x = self.instance_norm(x)
        return x

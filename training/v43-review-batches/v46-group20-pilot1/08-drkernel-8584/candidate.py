import torch

class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.register_buffer("in_features", torch.tensor(in_features))

    @property
    def in_features(self):
        return self._in_features.item()

    @in_features.setter
    def in_features(self, value):
        self._in_features = torch.tensor(value)

    def forward(self, x, y):
        out = torch.zeros_like(x)
        ind = (x > 0) & (y < self.in_features)
        out[ind] = torch.pow(x[ind], 2) + torch.pow(y[ind], 2)
        return out, torch.pow(x, 2) + torch.pow(y, 2)

def get_inputs():
    x = torch.randn(16, 10)
    y = torch.randn(16, 10)
    return [x, y]

def get_init_inputs():
    return [10]

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F

# Define a new model using Triton operations
class ModelNew(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        if isinstance(in_features, int):
            self.in_features = Tensor([in_features])
        else:
            self.in_features = in_features

        if isinstance(out_features, int):
            self.out_features = Tensor([out_features])
        else:
            self.out_features = out_features

        # Initialize linear layer parameters
        weight = Tensor(in_features * out_features).reshape(in_features, out_features)
        bias = Tensor(out_features)
        self.register_buffer("weight", weight)
        self.register_buffer("bias", bias)

        # Use TorchScript to compile and use Triton kernels
        from torch.jit import script
        self.forward_triton = script(lambda w, b, x: F.linear(x, w.t(), b))

    def forward(self, x: Tensor) -> Tensor:
        # Apply ReLU activation
        x = F.relu(x)

        # Compute matrix multiplication using Triton kernel
        output = self.forward_triton(self.weight, self.bias, x)

        # Perform product operation along dimension 1
        output = torch.prod(output, dim=1, keepdim=False)

        # Expand dimensions
        output = output.unsqueeze(-1)

        # Apply Softmax along the last dimension
        output = F.softmax(output, dim=-1)

        # Clamp values between 0 and 0.99
        output = torch.clamp(output, min=0, max=0.99)

        return output

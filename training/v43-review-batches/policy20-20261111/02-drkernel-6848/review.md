# 02-drkernel-6848

Original task: drkernel:6848. Family: matrix_attention. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        x = torch.matmul(x, self.weight.t())
        x = x * torch.rsqrt(torch.sum(x * x, dim=-1, keepdim=True) + 1e-5)
        return x


batch_size = 128
in_features = 512
out_features = 768
height, width = 1, 1


def get_inputs():
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    return [in_features, out_features]
~~~

## Generated untrusted candidate

~~~python
import torch
import torch.nn as nn
import torch.nn.functional as F

class ModelNew(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    @staticmethod
    def forward(ctx, x):
        weight_t = ctx.weight.t()
        x = torch.matmul(x, weight_t)

        squared_norms = (x * x).sum(dim=-1, keepdim=True)
        rsqrt = torch.rsqrt(squared_norms + 1e-5)
        
        normed_x = x * rsqrt
        
        # Store intermediate values for backward pass
        ctx.save_for_backward(weight_t, squared_norms, rsqrt, normed_x)
        return normed_x

    @staticmethod
    def backward(ctx, grad_output):
        weight_t, squared_norms, rsqrt, normed_x = ctx.saved_tensors
        grad_input = None
            
        if ctx.needs_input_grad[0]:
            grad_pre_norm = grad_output / rsqrt
            x = normed_x * rsqrt
            
            grad_weight = None
            if ctx.needs_input_grad[1]:
                raise ValueError("Backward pass for.grad_weight is not implemented.")
            
            grad_unorminated_x = torch.matmul(grad_pre_norm, weight_t)
            grad_squared_norms = grad_pre_norm * x

            grad_norm = (grad_squared_norms * 2 * squared_norms.reciprocal()).sum(dim=0).unsqueeze(0)
            grad_rsqrtnorm = -(grad_norm * squared_norms.reciprocal().square() * rsqrt)

            grad_input = grad_pre_norm - grad_rsqrtnorm * x

        return grad_input, grad_weight

~~~

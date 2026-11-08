"""Trusted, hand-written PyTorch reference functions for the v0.8 task catalog.

The GPU worker uses these references for the tasks enabled in the catalog.
"""


def reference(task_id):
    # Import lazily: catalog/export tools need no GPU or PyTorch.
    import torch
    from .task_catalog import BY_ID

    if task_id not in BY_ID:
        raise KeyError(task_id)

    def polynomial(x): return x*x + 2*x + 1
    def silu(x): return x * torch.sigmoid(x)
    def tanh_affine(x): return torch.tanh(1.5*x + 0.3)
    def clamp(x): return torch.clamp(x, -1.0, 1.0)
    def sum_dim(x): return torch.sum(x, dim=-1)
    def mean_dim(x): return torch.mean(x, dim=-1)
    def max_dim(x): return torch.amax(x, dim=-1)
    def var_dim(x): return torch.var(x, dim=-1, correction=0)
    def softmax(x): return torch.softmax(x, dim=-1)
    def logsoftmax(x): return torch.log_softmax(x, dim=-1)
    def layernorm(x): return torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=1e-5)
    def rmsnorm(x): return x * torch.rsqrt(torch.mean(x*x, dim=-1, keepdim=True) + 1e-5)
    def matmul(a, b): return a @ b
    def bmm(a, b): return torch.bmm(a, b)
    def matmul_relu(a, b): return torch.relu(a @ b)
    def matmul_bias_relu(a, b, bias): return torch.relu(a @ b + bias)
    def residual_relu(x, residual): return torch.relu(x + residual)
    def residual_silu(x, residual):
        z = x + residual
        return z * torch.sigmoid(z)
    def bias_gelu(x, bias): return torch.nn.functional.gelu(x + bias, approximate='none')
    def gated_tanh(x, gate): return torch.tanh(x) * torch.sigmoid(gate)
    implementations = (
        polynomial, silu, tanh_affine, clamp, sum_dim, mean_dim, max_dim, var_dim,
        softmax, logsoftmax, layernorm, rmsnorm, matmul, bmm, matmul_relu,
        matmul_bias_relu, residual_relu, residual_silu, bias_gelu, gated_tanh,
    )
    from .task_catalog import TASKS
    return dict(zip((task.task_id for task in TASKS), implementations))[task_id]

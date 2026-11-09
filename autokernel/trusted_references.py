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
    # Explicit trusted torch implementations, independently reviewed as code.
    # These lambdas run only inside the trusted reference path.
    expanded = {
        "elementwise_sigmoid_005": lambda x: torch.sigmoid(x),
        "elementwise_relu_006": lambda x: torch.relu(x),
        "elementwise_gelu_exact_007": lambda x: torch.nn.functional.gelu(x, approximate='none'),
        "elementwise_gelu_tanh_008": lambda x: torch.nn.functional.gelu(x, approximate='tanh'),
        "elementwise_leaky_relu_009": lambda x: torch.nn.functional.leaky_relu(x, negative_slope=0.1),
        "elementwise_elu_010": lambda x: torch.nn.functional.elu(x, alpha=1.0),
        "elementwise_softplus_011": lambda x: torch.nn.functional.softplus(x),
        "elementwise_mish_012": lambda x: torch.nn.functional.mish(x),
        "elementwise_hardswish_013": lambda x: torch.nn.functional.hardswish(x),
        "elementwise_hardsigmoid_014": lambda x: torch.nn.functional.hardsigmoid(x),
        "elementwise_abs_015": lambda x: torch.abs(x),
        "elementwise_square_016": lambda x: x * x,
        "elementwise_cube_017": lambda x: x * x * x,
        "elementwise_exp_clipped_018": lambda x: torch.exp(torch.clamp(x, -10, 10)),
        "elementwise_log1p_abs_019": lambda x: torch.log1p(torch.abs(x)),
        "elementwise_sqrt_abs_020": lambda x: torch.sqrt(torch.abs(x) + 1e-5),
        "elementwise_reciprocal_safe_021": lambda x: 1.0 / (torch.abs(x) + 1.0),
        "elementwise_rsqrt_safe_022": lambda x: torch.rsqrt(1.0 + x*x),
        "elementwise_sin_023": lambda x: torch.sin(x),
        "elementwise_cos_024": lambda x: torch.cos(x),
        "elementwise_erf_025": lambda x: torch.erf(x),
        "elementwise_relu6_026": lambda x: torch.nn.functional.relu6(x),
        "elementwise_sincos_sum_027": lambda x: torch.sin(x) + torch.cos(x),
        "elementwise_sign_028": lambda x: torch.sign(x),
        "reduction_abs_sum_005": lambda x: torch.abs(x).sum(dim=-1),
        "reduction_l2_epsilon_006": lambda x: torch.sqrt(torch.sum(x*x, dim=-1) + 1e-5),
        "reduction_mean_abs_007": lambda x: torch.mean(torch.abs(x), dim=-1),
        "reduction_mean_square_008": lambda x: torch.mean(x*x, dim=-1),
        "reduction_min_009": lambda x: torch.amin(x, dim=-1),
        "reduction_max_abs_010": lambda x: torch.amax(torch.abs(x), dim=-1),
        "reduction_range_011": lambda x: torch.amax(x, dim=-1) - torch.amin(x, dim=-1),
        "reduction_count_positive_012": lambda x: (x > 0).to(x.dtype).sum(dim=-1),
        "reduction_count_negative_013": lambda x: (x < 0).to(x.dtype).sum(dim=-1),
        "reduction_positive_sum_014": lambda x: torch.relu(x).sum(dim=-1),
        "reduction_negative_sum_015": lambda x: torch.minimum(x, torch.zeros_like(x)).sum(dim=-1),
        "reduction_logsumexp_016": lambda x: torch.logsumexp(x, dim=-1),
        "reduction_max_square_017": lambda x: torch.amax(x*x, dim=-1),
        "tensor_transpose_001": lambda x: x.transpose(0, 1).contiguous(),
        "tensor_flip_rows_002": lambda x: torch.flip(x, dims=(0,)),
        "tensor_flip_columns_003": lambda x: torch.flip(x, dims=(1,)),
        "tensor_roll_columns_004": lambda x: torch.roll(x, shifts=1, dims=-1),
        "tensor_copy_005": lambda x: x.contiguous().clone(),
        "fusion_affine_gelu_005": lambda x: torch.nn.functional.gelu(1.25*x - 0.2, approximate='none'),
        "fusion_sigmoid_polynomial_006": lambda x: torch.sigmoid(x) * (x*x + 1.0),
        "fusion_silu_tanh_007": lambda x: (x * torch.sigmoid(x)) * torch.tanh(x),
    }
    if task_id in expanded:
        return expanded[task_id]
    implementations = (
        polynomial, silu, tanh_affine, clamp, sum_dim, mean_dim, max_dim, var_dim,
        softmax, logsoftmax, layernorm, rmsnorm, matmul, bmm, matmul_relu,
        matmul_bias_relu, residual_relu, residual_silu, bias_gelu, gated_tanh,
    )
    from .task_catalog import TASKS
    return dict(zip((task.task_id for task in TASKS), implementations))[task_id]

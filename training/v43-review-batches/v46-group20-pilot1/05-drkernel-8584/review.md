# 05-drkernel-8584

Original task: drkernel:8584. Family: {'callable_init_arguments_lexical': [], 'classification': 'model_interface_present_unreviewed', 'constructor_count': 1, 'constructor_signature': {'async': False, 'decorators': [], 'keyword_only': [], 'keyword_only_required': [], 'kwarg': None, 'positional_defaults': 0, 'positional_only': [], 'positional_or_keyword': ['self', 'in_features'], 'vararg': None}, 'execution_authorized': False, 'forward_count': 1, 'forward_return_forms_lexical': ['tuple'], 'forward_signature': {'async': False, 'decorators': [], 'keyword_only': [], 'keyword_only_required': [], 'kwarg': None, 'positional_defaults': 0, 'positional_only': [], 'positional_or_keyword': ['self', 'x', 'y'], 'vararg': None}, 'get_init_inputs_count': 1, 'get_inputs_count': 1, 'gpu_correctness_verified': False, 'has_nn_parameter_lexical': False, 'has_register_buffer_lexical': False, 'high_risk_calls_lexical': [], 'human_reviewed': False, 'imports_lexical': ['torch'], 'model_bases_lexical': ['torch.nn.Module'], 'model_count': 1, 'module_level_statements_lexical': [], 'nn_module_inheritance_lexical': True, 'random_calls_lexical': ['torch.randn'], 'reference_executed': False, 'reference_sha256': '507c0938a79d44f61c6dbe84838e7d82e116da1cc81a6ca0696356349139a0ee', 'split': 'train', 'submodule_calls_lexical': [], 'syntax_error': None, 'syntax_valid': True, 'task_group_id': '81cbc19df2d541ae1b235f5859c5db4df1caafb110a7ad60c33dba1e6336bb1e', 'top_level_class_count': 1, 'upstream_id': 'drkernel:8584'}. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch


class Model(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        return torch.logical_and(x > 0, y < self.in_features).float(), torch.pow(x, 2) + torch.pow(y, 2)


def get_inputs():
    x = torch.randn(16, 10)
    y = torch.randn(16, 10)
    return [x, y]


def get_init_inputs():
    return [10]
~~~

## Generated untrusted candidate

~~~python
import torch
import triton
import triton.language as tl

@triton.jit
def logical_and_pow_kernel(x, y, out, features: tl.constexpr, n: tl.constexpr, b: tl.constexpr):
    i = tl.program_id(0) * b + tl.arange(0, b)
    valid_mask = i < n
    x_valid = tl.load(x + i, mask=valid_mask, other=0)
    y_valid = tl.load(y + i, mask=valid_mask, other=0)
    result_and = tl.where(valid_mask, x_valid > 0, False) & tl.where(valid_mask, y_valid < float(features), False)
    result_pow = tl.square(x_valid) + tl.square(y_valid)
    tl.store(out + i, result_and.to(torch.float32), mask=valid_mask)
    tl.store(out + i + n, result_pow, mask=valid_mask)

class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.features = in_features

    def forward(self, x, y):
        n = x.size(0) * x.size(1)
        out = torch.empty(n * 2, dtype=torch.float32, device=x.device)
        b = tl.next_power_of_two(max(256, ((n // 256))))
        threads_per_block = 256
        blocks_per_grid = (n + threads_per_block - 1) // threads_per_block
        logical_and_pow_kernel[(blocks_per_grid, 1, 1)](
            x.contiguous(),
            y.contiguous(),
            out,
            self.features,
            n,
            threads_per_block,
        )
        return out[:n], out[n:]

def get_inputs():
    x = torch.randn(16, 10)
    y = torch.randn(16, 10)
    return [x, y]

def get_init_inputs():
    return [10]

~~~

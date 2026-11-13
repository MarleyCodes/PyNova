# 06-drkernel-8584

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
def _example_kernel(x_in, y_in, x_out, y_out, n: tl.constexpr, b: tl.constexpr):
    pid = tl.program_id(0) * b + tl.arange(0, b)
    valid_mask = pid < n
    x_load = tl.load(x_in + pid, mask=valid_mask, other=torch.tensor(0.0))
    y_load = tl.load(y_in + pid, mask=valid_mask, other=torch.tensor(0.0))
    logical_and_result = (x_load > 0.) & (y_load < n)
    x_squared_plus_y_squared = torch.pow(x_load, 2) + torch.pow(y_load, 2)
    tl.atomic_add(x_out + pid, logical_and_result.to(torch.float32) * 1.0)
    tl.atomic_add(y_out + pid, x_squared_plus_y_squared)

class ModelNew(torch.nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.in_features = in_features

    def forward(self, x, y):
        out_x = torch.zeros_like(x)
        out_y = torch.zeros_like(y)
        n = x.numel()
        _example_kernel[(triton.cdiv(n, 256),)](x, y, out_x, out_y, n, 256)
        return out_x, out_y

~~~

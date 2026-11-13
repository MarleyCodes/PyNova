# 03-drkernel-2017

Original task: drkernel:2017. Family: {'callable_init_arguments_lexical': [], 'classification': 'model_interface_present_unreviewed', 'constructor_count': 1, 'constructor_signature': {'async': False, 'decorators': [], 'keyword_only': [], 'keyword_only_required': [], 'kwarg': None, 'positional_defaults': 0, 'positional_only': [], 'positional_or_keyword': ['self'], 'vararg': None}, 'execution_authorized': False, 'forward_count': 1, 'forward_return_forms_lexical': ['other_expression_unknown_type'], 'forward_signature': {'async': False, 'decorators': [], 'keyword_only': [], 'keyword_only_required': [], 'kwarg': None, 'positional_defaults': 0, 'positional_only': [], 'positional_or_keyword': ['self', 'x'], 'vararg': None}, 'get_init_inputs_count': 1, 'get_inputs_count': 1, 'gpu_correctness_verified': False, 'has_nn_parameter_lexical': False, 'has_register_buffer_lexical': False, 'high_risk_calls_lexical': [], 'human_reviewed': False, 'imports_lexical': ['torch', 'torch.nn'], 'model_bases_lexical': ['nn.Module'], 'model_count': 1, 'module_level_statements_lexical': [], 'nn_module_inheritance_lexical': True, 'random_calls_lexical': ['torch.randn'], 'reference_executed': False, 'reference_sha256': '7d0c2e1087f11228209114064ae63f7cf10043af912277d43040a1fb5daab00d', 'split': 'train', 'submodule_calls_lexical': [], 'syntax_error': None, 'syntax_valid': True, 'task_group_id': 'dc98070292bba48c01f261ab994075ce90f4dc09c4154b0c9fd0c8ff378d3945', 'top_level_class_count': 1, 'upstream_id': 'drkernel:2017'}. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.arange(x.numel(), dtype=torch.float32).reshape(x.shape).to(x.device)
        x = torch.cos(x)
        return x


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return []
~~~

## Generated untrusted candidate

~~~python
import torch
import triton
import triton.language as tl

@triton.jit
def cos_kernel(X, Y, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(N, BLOCK_SIZE)
    offsets = pid % num_blocks * BLOCK_SIZE
    idxs = offsets + tl.arange(0, BLOCK_SIZE)
    x = tl.load(X + idxs, mask=idxs < N, other=0)
    cos_x = tl.cos(x)
    tl.store(Y + idxs, cos_x, mask=idxs < N)

class ModelNew(torch.nn.Module):
    def forward(self, x):
        y = torch.empty_like(x)
        n = x.numel()
        cos_kernel[(tl.cdiv(n, 256),)](x, y, n, 256)
        return y

def get_inputs():
    x = torch.randn(64, 128)
    return [x]

def get_init_inputs():
    return []

~~~

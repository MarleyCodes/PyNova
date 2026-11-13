# 12-drkernel-2163

Original task: drkernel:2163. Family: {'callable_init_arguments_lexical': [], 'classification': 'model_interface_present_unreviewed', 'constructor_count': 1, 'constructor_signature': {'async': False, 'decorators': [], 'keyword_only': [], 'keyword_only_required': [], 'kwarg': None, 'positional_defaults': 0, 'positional_only': [], 'positional_or_keyword': ['self', 'prob'], 'vararg': None}, 'execution_authorized': False, 'forward_count': 1, 'forward_return_forms_lexical': ['other_expression_unknown_type'], 'forward_signature': {'async': False, 'decorators': [], 'keyword_only': [], 'keyword_only_required': [], 'kwarg': None, 'positional_defaults': 0, 'positional_only': [], 'positional_or_keyword': ['self', 'x'], 'vararg': None}, 'get_init_inputs_count': 1, 'get_inputs_count': 1, 'gpu_correctness_verified': False, 'has_nn_parameter_lexical': False, 'has_register_buffer_lexical': False, 'high_risk_calls_lexical': [], 'human_reviewed': False, 'imports_lexical': ['torch'], 'model_bases_lexical': ['torch.nn.Module'], 'model_count': 1, 'module_level_statements_lexical': [], 'nn_module_inheritance_lexical': True, 'random_calls_lexical': ['torch.bernoulli', 'torch.randn'], 'reference_executed': False, 'reference_sha256': '8fc2001f91e296136ed693cf01bbe45035b2b8673081815a50a19778fafa9645', 'split': 'train', 'submodule_calls_lexical': [], 'syntax_error': None, 'syntax_valid': True, 'task_group_id': 'a49c1a9ca2d7e8cca5ebb07772f18a15d62af02f66fe4d7218c08d0c896c6daf', 'top_level_class_count': 1, 'upstream_id': 'drkernel:2163'}. Generation status: syntax_valid_not_executed.

## Original untrusted PyTorch reference

~~~python
import torch


class Model(torch.nn.Module):
    def __init__(self, prob: float):
        super().__init__()
        self.prob = prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        equal_tensor = torch.eq(x, x.mean())
        bernoulli_tensor = torch.bernoulli(equal_tensor.float() * self.prob)
        return bernoulli_tensor


def get_inputs():
    x = torch.randn(64, 128)
    return [x]


def get_init_inputs():
    return [0.5]
~~~

## Generated untrusted candidate

~~~python
import torch
import triton
import triton.language as tl

@triton.jit
def _bernoulli_kernel(Z, X, Prob, N: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * B
    block_end = min(block_start + B, N)
    offsets = tl.arange(0, block_end - block_start, dtype=tl.int32)
    means = tl.load(X + block_start + offsets, mask=offsets < (block_end - block_start), other=float('nan'))
    eq_tensors = tl.broadcasted_compare(means,Means[pid],eq=True) 
    bernoullibits = tl.convert_to_int32(eq_tensors * Prob[pid])
    sgnbits = BernoulliBitsToSgnBit(bernoullibits) # replace with actual function if needed
    output = SgnBitsToFloat(sgnbits) # replace with actual function if needed
    tl.store(Z + block_start + offsets, output, mask=offsets < (block_end - block_start))

class ModelNew(torch.nn.Module):
    def __init__(self, prob: float):
        super().__init__()
        self.prob = torch.tensor([prob * 256], dtype=torch.int32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.zeros_like(x, dtype=torch.float32)
        z = torch.zeros_like(x, dtype=torch.half)
        grid = (triton.cdiv(x.size(0), 128),)
        _bernoulli_kernel[grid](z, x, self.prob, x.size(0), 128)
        y.copy_(z.to(0))
        return y

~~~

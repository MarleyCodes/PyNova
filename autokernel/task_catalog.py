"""Versioned task catalog and trusted GPU evaluation workloads.

Runner support is separate from review approval for any candidate snapshot.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path

CATALOG_VERSION = 2
SPLITS = {"train", "validation", "test"}
POLYNOMIAL_TASK = "elementwise_polynomial_001"
SUM_TASK = "reduction_sum_001"
MAX_TASK = "reduction_max_003"
TANH_TASK = "elementwise_tanh_affine_003"
MEAN_TASK = "reduction_mean_002"
SILU_TASK = "elementwise_silu_002"
SOFTMAX_TASK = "normalization_softmax_001"
EVALUATION_VERSION = 1


@dataclass(frozen=True)
class EvaluationSpec:
    benchmark_shapes: tuple[tuple[int, ...], ...]
    extra_cases: tuple[tuple[str, tuple[int, ...]], ...]
    atol: float
    rtol: float

    def correctness_cases(self, task):
        return tuple(("random", case[0]) for case in task.input_cases) + self.extra_cases


_ROW_BENCHMARKS = ((128, 257), (512, 1024), (1024, 2049), (4096, 1024))
_ROW_CASES = (
    ("random", (1, 1)),
    ("random", (0, 33)),
    ("random", (7, 257)),
    ("random", (9, 1025)),
    ("strided", (5, 65)),
    ("zeros", (3, 129)),
    ("shifted", (5, 513)),
    ("alternating", (7, 513)),
)
EVALUATIONS = {
    POLYNOMIAL_TASK: EvaluationSpec(
        ((100_000,), (1_000_000,), (4_000_000,), (16_000_000,)),
        tuple(("random", (n,)) for n in (1, 255, 256, 257, 9999, 100_000))
        + (("edge_values", (9,)),),
        atol=1e-5, rtol=1e-5,
    ),
    SUM_TASK: EvaluationSpec(_ROW_BENCHMARKS, _ROW_CASES, atol=1e-4, rtol=1e-4),
    SOFTMAX_TASK: EvaluationSpec(_ROW_BENCHMARKS, _ROW_CASES, atol=1e-6, rtol=1e-4),
}

EVALUATIONS[MAX_TASK] = EVALUATIONS[SUM_TASK]
EVALUATIONS[MEAN_TASK] = EVALUATIONS[SUM_TASK]

# Optional paired profiles preserve all v1 trusted evaluation definitions and
# historical records. Distinct train and held-out sets prevent selection on
# the validation measurements. The profile is ONLY for SUM_TASK initially.
PAIRED_PROFILE_VERSION = 2
REDUCTION_TRAIN_PROFILE = "reduction-train-v2"
REDUCTION_VALIDATION_PROFILE = "reduction-validation-v2"
PAIRED_BENCHMARK_PROFILES = {
    REDUCTION_TRAIN_PROFILE: (
        (128, 255), (128, 257), (256, 511), (256, 513),
        (512, 1023), (512, 1024), (512, 1025),
        (512, 2047), (512, 2049), (128, 4095),
        (128, 4097), (4096, 1024),
    ),
    REDUCTION_VALIDATION_PROFILE: (
        (64, 256), (384, 500), (768, 1000), (2048, 1024),
        (384, 1536), (640, 2050), (64, 4000), (96, 4096),
        (128, 4098),
    ),
}
if set(PAIRED_BENCHMARK_PROFILES[REDUCTION_TRAIN_PROFILE]) & set(
        PAIRED_BENCHMARK_PROFILES[REDUCTION_VALIDATION_PROFILE]):
    raise AssertionError("Training and validation shapes must not overlap")


def paired_benchmark_profile(task_id: str, name: str = "default"):
    """Return exact ordered shapes and profile version; fail on unknown profiles."""
    if task_id not in EVALUATIONS:
        raise ValueError("Unsupported paired evaluation task")
    if name == "default":
        return EVALUATIONS[task_id].benchmark_shapes, EVALUATION_VERSION
    if task_id != SUM_TASK or name not in PAIRED_BENCHMARK_PROFILES:
        raise ValueError("Unsupported paired benchmark profile for task")
    return PAIRED_BENCHMARK_PROFILES[name], PAIRED_PROFILE_VERSION
EVALUATIONS[SILU_TASK] = EvaluationSpec(
    EVALUATIONS[POLYNOMIAL_TASK].benchmark_shapes,
    EVALUATIONS[POLYNOMIAL_TASK].extra_cases + (("strided", (513,)), ("zeros", (129,))),
    atol=1e-5, rtol=1e-5,
)

EVALUATIONS[TANH_TASK] = EVALUATIONS[SILU_TASK]

EVALUATIONS["elementwise_clamp_004"] = EVALUATIONS[SILU_TASK]
EVALUATIONS["reduction_variance_004"] = EVALUATIONS[SUM_TASK]
for task_id in ("normalization_logsoftmax_002", "normalization_layernorm_003", "normalization_rmsnorm_004"):
    EVALUATIONS[task_id] = EvaluationSpec(_ROW_BENCHMARKS, _ROW_CASES, atol=1e-4, rtol=1e-4)


# Expansion v2: 45 distinct, unary float32 training operations.
# Existing catalog entries and frozen validation/test workloads are unchanged.
# Each entry's reference implementation is explicitly mapped in
# trusted_references.py; expression text is metadata ONLY (never eval'ed).
RESERVED_RL_HOLDOUT = frozenset({
    "elementwise_clamp_004", "reduction_max_003", "reduction_variance_004"
})
TRAIN_V2_OPERATIONS = (
    ("elementwise_sigmoid_005", "elementwise", "Sigmoid activation", "return torch.sigmoid(x)", "vector"),
    ("elementwise_relu_006", "elementwise", "Rectified linear activation", "return torch.relu(x)", "vector"),
    ("elementwise_gelu_exact_007", "elementwise", "Exact Gaussian error linear unit", "return torch.nn.functional.gelu(x, approximate='none')", "vector"),
    ("elementwise_gelu_tanh_008", "elementwise", "Tanh-approximate Gaussian error linear unit", "return torch.nn.functional.gelu(x, approximate='tanh')", "vector"),
    ("elementwise_leaky_relu_009", "elementwise", "Leaky ReLU with negative slope 0.1", "return torch.nn.functional.leaky_relu(x, negative_slope=0.1)", "vector"),
    ("elementwise_elu_010", "elementwise", "Exponential linear unit with alpha 1.0", "return torch.nn.functional.elu(x, alpha=1.0)", "vector"),
    ("elementwise_softplus_011", "elementwise", "Numerically stable softplus", "return torch.nn.functional.softplus(x)", "vector"),
    ("elementwise_mish_012", "elementwise", "Mish activation", "return torch.nn.functional.mish(x)", "vector"),
    ("elementwise_hardswish_013", "elementwise", "Hard-swish activation", "return torch.nn.functional.hardswish(x)", "vector"),
    ("elementwise_hardsigmoid_014", "elementwise", "Hard-sigmoid activation", "return torch.nn.functional.hardsigmoid(x)", "vector"),
    ("elementwise_abs_015", "elementwise", "Elementwise absolute value", "return torch.abs(x)", "vector"),
    ("elementwise_square_016", "elementwise", "Elementwise square", "return x * x", "vector"),
    ("elementwise_cube_017", "elementwise", "Elementwise cube", "return x * x * x", "vector"),
    ("elementwise_exp_clipped_018", "elementwise", "Exponentiate x clipped to [-10,10]", "return torch.exp(torch.clamp(x, -10, 10))", "vector"),
    ("elementwise_log1p_abs_019", "elementwise", "Log of one plus absolute input", "return torch.log1p(torch.abs(x))", "vector"),
    ("elementwise_sqrt_abs_020", "elementwise", "Square root of absolute input with epsilon", "return torch.sqrt(torch.abs(x) + 1e-5)", "vector"),
    ("elementwise_reciprocal_safe_021", "elementwise", "Reciprocal of one plus absolute input", "return 1.0 / (torch.abs(x) + 1.0)", "vector"),
    ("elementwise_rsqrt_safe_022", "elementwise", "Reciprocal square root of one plus squared input", "return torch.rsqrt(1.0 + x*x)", "vector"),
    ("elementwise_sin_023", "elementwise", "Elementwise sine", "return torch.sin(x)", "vector"),
    ("elementwise_cos_024", "elementwise", "Elementwise cosine", "return torch.cos(x)", "vector"),
    ("elementwise_erf_025", "elementwise", "Elementwise error function", "return torch.erf(x)", "vector"),
    ("elementwise_relu6_026", "elementwise", "ReLU6 clipped activation", "return torch.nn.functional.relu6(x)", "vector"),
    ("elementwise_sincos_sum_027", "elementwise", "Sum of sine and cosine", "return torch.sin(x) + torch.cos(x)", "vector"),
    ("elementwise_sign_028", "elementwise", "Elementwise sign", "return torch.sign(x)", "vector"),
    ("reduction_abs_sum_005", "reduction", "Sum of absolute values over last dimension", "return torch.abs(x).sum(dim=-1)", "matrix"),
    ("reduction_l2_epsilon_006", "reduction", "Square root of sum of squares plus epsilon", "return torch.sqrt(torch.sum(x*x, dim=-1) + 1e-5)", "matrix"),
    ("reduction_mean_abs_007", "reduction", "Mean of absolute values over last dimension", "return torch.mean(torch.abs(x), dim=-1)", "matrix"),
    ("reduction_mean_square_008", "reduction", "Mean of squared values over last dimension", "return torch.mean(x*x, dim=-1)", "matrix"),
    ("reduction_min_009", "reduction", "Minimum over last dimension", "return torch.amin(x, dim=-1)", "matrix"),
    ("reduction_max_abs_010", "reduction", "Maximum absolute value over last dimension", "return torch.amax(torch.abs(x), dim=-1)", "matrix"),
    ("reduction_range_011", "reduction", "Maximum minus minimum over last dimension", "return torch.amax(x, dim=-1) - torch.amin(x, dim=-1)", "matrix"),
    ("reduction_count_positive_012", "reduction", "Float32 count of strictly positive elements per row", "return (x > 0).to(x.dtype).sum(dim=-1)", "matrix"),
    ("reduction_count_negative_013", "reduction", "Float32 count of strictly negative elements per row", "return (x < 0).to(x.dtype).sum(dim=-1)", "matrix"),
    ("reduction_positive_sum_014", "reduction", "Sum of positive elements per row", "return torch.relu(x).sum(dim=-1)", "matrix"),
    ("reduction_negative_sum_015", "reduction", "Sum of negative elements per row", "return torch.minimum(x, torch.zeros_like(x)).sum(dim=-1)", "matrix"),
    ("reduction_logsumexp_016", "reduction", "Numerically stable log-sum-exp per row", "return torch.logsumexp(x, dim=-1)", "matrix"),
    ("reduction_max_square_017", "reduction", "Maximum squared element per row", "return torch.amax(x*x, dim=-1)", "matrix"),
    ("tensor_transpose_001", "tensor", "Contiguous transpose of a two-dimensional tensor", "return x.transpose(0, 1).contiguous()", "matrix"),
    ("tensor_flip_rows_002", "tensor", "Reverse order of matrix rows", "return torch.flip(x, dims=(0,))", "matrix"),
    ("tensor_flip_columns_003", "tensor", "Reverse order of matrix columns", "return torch.flip(x, dims=(1,))", "matrix"),
    ("tensor_roll_columns_004", "tensor", "Cyclically shift columns right by one", "return torch.roll(x, shifts=1, dims=-1)", "matrix"),
    ("tensor_copy_005", "tensor", "Copy tensor to fresh contiguous storage", "return x.contiguous().clone()", "matrix"),
    ("fusion_affine_gelu_005", "fusion", "Fused affine transform followed by exact GELU", "return torch.nn.functional.gelu(1.25*x - 0.2, approximate='none')", "vector"),
    ("fusion_sigmoid_polynomial_006", "fusion", "Multiply sigmoid by squared-plus-one input", "return torch.sigmoid(x) * (x*x + 1.0)", "vector"),
    ("fusion_silu_tanh_007", "fusion", "Multiply SiLU by tanh of the same input", "return (x * torch.sigmoid(x)) * torch.tanh(x)", "vector"),
)
if len(TRAIN_V2_OPERATIONS) != 45:
    raise AssertionError("Expected 45 new training operations")
for _task_id, _family, _description, _expression, _kind in TRAIN_V2_OPERATIONS:
    if _task_id in EVALUATIONS:
        raise AssertionError("Training task duplicates an existing evaluation")
    _template = (EVALUATIONS[SUM_TASK] if _kind == "matrix"
                 else EVALUATIONS[SILU_TASK])
    _atol = 2e-4 if _family in ("reduction", "tensor") or "sin" in _task_id or "cos" in _task_id else 1e-4
    EVALUATIONS[_task_id] = EvaluationSpec(
        _template.benchmark_shapes, _template.extra_cases, atol=_atol, rtol=2e-4)



@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    family: str
    split: str
    description: str
    signature: str
    reference_expression: str
    input_cases: tuple[tuple[tuple[int, ...], ...], ...]
    dtype: str = "float32"
    runner_supported: bool = False

    def to_dict(self) -> dict:
        result = asdict(self)
        result["catalog_version"] = CATALOG_VERSION
        return result


def _spec(task_id, family, split, description, signature, reference_expression, cases):
    return TaskSpec(task_id, family, split, description, signature,
                    reference_expression, tuple(tuple(tuple(shape) for shape in case) for case in cases),
                    runner_supported=task_id in EVALUATIONS)


_VECTOR = [((0,),), ((17,),), ((1025,),)]
_MATRIX = [((2, 13),), ((4, 33),)]
_TWO_VECTOR = [((17,), (17,)), ((1025,), (1025,))]

ORIGINAL_TASKS = (
    _spec(POLYNOMIAL_TASK, "elementwise", "train", "Polynomial x² + 2x + 1", "reference(x)", "return x*x + 2*x + 1", _VECTOR),
    _spec("elementwise_silu_002", "elementwise", "train", "SiLU activation", "reference(x)", "return x * torch.sigmoid(x)", _VECTOR),
    _spec("elementwise_tanh_affine_003", "elementwise", "train", "Affine transformation followed by tanh", "reference(x)", "return torch.tanh(1.5*x + 0.3)", _VECTOR),
    _spec("elementwise_clamp_004", "elementwise", "train", "Clamp inputs between -1 and 1", "reference(x)", "return torch.clamp(x, -1.0, 1.0)", _VECTOR),
    _spec(SUM_TASK, "reduction", "train", "Sum over last dimension", "reference(x)", "return torch.sum(x, dim=-1)", _MATRIX),
    _spec("reduction_mean_002", "reduction", "train", "Mean over last dimension", "reference(x)", "return torch.mean(x, dim=-1)", _MATRIX),
    _spec("reduction_max_003", "reduction", "train", "Maximum over last dimension", "reference(x)", "return torch.amax(x, dim=-1)", _MATRIX),
    _spec("reduction_variance_004", "reduction", "train", "Population variance over last dimension", "reference(x)", "return torch.var(x, dim=-1, correction=0)", _MATRIX),
    _spec(SOFTMAX_TASK, "normalization", "validation", "Softmax over last dimension", "reference(x)", "return torch.softmax(x, dim=-1)", _MATRIX),
    _spec("normalization_logsoftmax_002", "normalization", "validation", "Log softmax over last dimension", "reference(x)", "return torch.log_softmax(x, dim=-1)", _MATRIX),
    _spec("normalization_layernorm_003", "normalization", "validation", "Layer normalization with epsilon 1e-5", "reference(x)", "return torch.nn.functional.layer_norm(x, (x.shape[-1],), eps=1e-5)", _MATRIX),
    _spec("normalization_rmsnorm_004", "normalization", "validation", "RMS normalization with epsilon 1e-5", "reference(x)", "return x * torch.rsqrt(torch.mean(x*x, dim=-1, keepdim=True) + 1e-5)", _MATRIX),
    _spec("matmul_basic_001", "matmul", "test", "Two-dimensional matrix multiplication", "reference(a, b)", "return a @ b", [((4, 8), (8, 5)), ((7, 11), (11, 6))]),
    _spec("matmul_batched_002", "matmul", "test", "Batched matrix multiplication", "reference(a, b)", "return torch.bmm(a, b)", [((2, 4, 8), (2, 8, 5)), ((3, 7, 11), (3, 11, 6))]),
    _spec("matmul_relu_003", "matmul", "test", "Matrix multiplication fused with ReLU", "reference(a, b)", "return torch.relu(a @ b)", [((4, 8), (8, 5)), ((7, 11), (11, 6))]),
    _spec("matmul_bias_relu_004", "matmul", "test", "Matrix multiplication, bias and ReLU", "reference(a, b, bias)", "return torch.relu(a @ b + bias)", [((4, 8), (8, 5), (5,)), ((7, 11), (11, 6), (6,))]),
    _spec("fusion_residual_relu_001", "fusion", "train", "Residual sum followed by ReLU", "reference(x, residual)", "return torch.relu(x + residual)", _TWO_VECTOR),
    _spec("fusion_residual_silu_002", "fusion", "train", "Residual sum followed by SiLU", "reference(x, residual)", "z = x + residual; return z * torch.sigmoid(z)", _TWO_VECTOR),
    _spec("fusion_bias_gelu_003", "fusion", "train", "Broadcasted bias followed by exact GELU", "reference(x, bias)", "return torch.nn.functional.gelu(x + bias, approximate='none')", [((2, 13), (13,)), ((4, 33), (33,))]),
    _spec("fusion_gated_tanh_004", "fusion", "train", "Elementwise gated tanh", "reference(x, gate)", "return torch.tanh(x) * torch.sigmoid(gate)", _TWO_VECTOR),
)


TASKS = ORIGINAL_TASKS + tuple(
    _spec(task_id, family, "train", description, "reference(x)", expression,
          _MATRIX if kind == "matrix" else _VECTOR)
    for task_id, family, description, expression, kind in TRAIN_V2_OPERATIONS
)

BY_ID = {task.task_id: task for task in TASKS}
if len(TASKS) != 65 or len(BY_ID) != len(TASKS):
    raise AssertionError("Task catalog must contain 65 distinct tasks")
if len([task for task in TASKS if task.split == "train" and task.runner_supported
        and task.task_id not in RESERVED_RL_HOLDOUT]) != 50:
    raise AssertionError("Require exactly 50 GPU-runner-supported eligible training tasks")
if any(task.split not in SPLITS or not task.input_cases or not task.description for task in TASKS):
    raise AssertionError("Invalid task specification")
if {x.family for x in TASKS if x.split == 'train'} & {x.family for x in TASKS if x.split == 'test'}:
    raise AssertionError("Holdout test family leaked into training")


def get_task(task_id: str) -> TaskSpec:
    return BY_ID[task_id]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "export"))
    parser.add_argument("--split", choices=sorted(SPLITS))
    parser.add_argument("--output", type=Path, help="JSONL destination for export")
    args = parser.parse_args(argv)
    selected = [task for task in TASKS if not args.split or task.split == args.split]
    if args.command == "list":
        for task in selected:
            print(f"{task.split:10s} {task.family:14s} {task.task_id} "
                  f"[{'runner-ready' if task.runner_supported else 'catalog-only'}]")
    else:
        if args.output is None:
            parser.error("export requires --output")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output:
            for task in selected:
                output.write(json.dumps(task.to_dict(), allow_nan=False) + "\n")
        print(f"Exported {len(selected)} versioned task specifications to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

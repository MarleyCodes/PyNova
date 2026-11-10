"""Versioned, deterministic correctness-only workloads for arbitrary Triton programs.

Pure Python; safe to import on the host. No user-provided code, torch,
CUDA, or benchmark execution. Shapes are authoritative trusted test data.
"""
from dataclasses import dataclass
from hashlib import sha256
import json

from .task_catalog import BY_ID, EVALUATIONS

VERSION = "general_correctness_workloads_v1"
SUPPORTED = frozenset(BY_ID)


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    shapes: tuple[tuple[int, ...], ...]

    def as_record(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "shapes": [list(shape) for shape in self.shapes],
        }


# These are independent cases, not benchmarks. Repeated, irregular and
# strided shapes test different indexing and tensor-layout conditions.
_MATMUL_CASES = {
    "matmul_basic_001": (
        ((1, 1), (1, 1)),
        ((4, 8), (8, 5)),
        ((7, 11), (11, 6)),
        ((16, 32), (32, 17)),
        ((33, 65), (65, 31)),
        ((64, 64), (64, 64)),
        ((1, 128), (128, 7)),
        ((0, 7), (7, 5)),
    ),
    "matmul_batched_002": (
        ((1, 1, 1), (1, 1, 1)),
        ((2, 4, 8), (2, 8, 5)),
        ((3, 7, 11), (3, 11, 6)),
        ((2, 16, 33), (2, 33, 17)),
        ((2, 33, 64), (2, 64, 31)),
        ((0, 4, 8), (0, 8, 5)),
    ),
}


def _matmul_shapes(task_id):
    if task_id == "matmul_batched_002":
        return _MATMUL_CASES[task_id]
    if task_id not in {
        "matmul_basic_001", "matmul_relu_003", "matmul_bias_relu_004"
    }:
        raise ValueError("Unknown matrix multiplication task")
    pair = _MATMUL_CASES["matmul_basic_001"]
    if task_id == "matmul_bias_relu_004":
        return tuple((a, b, (b[-1],)) for a, b in pair)
    return pair


def _shape_kind(case_shapes):
    return "matrix" if len(case_shapes[0]) == 2 else "vector"


def cases_for(task_id: str) -> tuple[Case, ...]:
    """Frozen list of structurally valid input shape tuples and data patterns.

    Does not assert output correctness; trusted references in GPU worker do.
    """
    if task_id not in SUPPORTED:
        raise ValueError(f"Unsupported correctness task: {task_id}")
    task = BY_ID[task_id]
    cases = []
    seen = set()

    def put(kind, shapes):
        shapes = tuple(tuple(int(n) for n in s) for s in shapes)
        if any(n < 0 for s in shapes for n in s):
            raise AssertionError("Negative test dimension")
        key = (kind, shapes)
        if key not in seen:
            seen.add(key)
            name = f"case-{len(cases)+1:02d}-{kind}"
            cases.append(Case(name, kind, shapes))

    # Task catalog samples are hard-coded; not derived from candidate code.
    for group in task.input_cases:
        put("random", group)

    if task.family == "matmul":
        for shapes in _matmul_shapes(task_id):
            put("random", shapes)
        # All arguments can be noncontiguous with their logical shapes intact.
        for shapes in _matmul_shapes(task_id)[1:5]:
            put("strided", shapes)
        for shapes in _matmul_shapes(task_id)[2:5]:
            put("transposed", shapes)
        put("zeros", _matmul_shapes(task_id)[1])
        put("negative", _matmul_shapes(task_id)[2])
        put("large", _matmul_shapes(task_id)[3])
    else:
        if len(task.input_cases[0][0]) == 1:
            # For two-argument fused elementwise functions, the inputs have
            # identical lengths; select both when constructing the shape case.
            params = len(task.input_cases[0])
            def vector(n):
                return ((n,),) * params
            put("random", vector(257))
            put("strided", vector(31))
            put("negative", vector(129))
            put("large", vector(511))
            put("zeros", vector(17))
        elif task.task_id == "fusion_bias_gelu_003":
            for m, n in ((1, 7), (7, 65), (16, 129)):
                for kind in ("random", "strided"):
                    put(kind, ((m, n), (n,)))
            put("zeros", ((4, 33), (33,)))
        else:
            put("random", ((7, 65),))
            put("random", ((3, 257),))
            put("strided", ((9, 129),))
            put("transposed", ((17, 33),))
            put("negative", ((7, 65),))
            put("large", ((5, 97),))
            put("zeros", ((3, 33),))
            put("random", ((0, 33),))
    if len(cases) < 6:
        raise AssertionError("Insufficient independently specified test cases")
    return tuple(cases)


def tolerance(task_id: str) -> tuple[float, float]:
    """atol/rtol, explicit looser bounds for float32 matrix accumulation."""
    if task_id not in SUPPORTED:
        raise ValueError(task_id)
    if BY_ID[task_id].family == "matmul":
        return (3e-3, 2e-3)
    e = EVALUATIONS.get(task_id)
    if e is not None:
        return (e.atol, e.rtol)
    return (2e-4, 2e-4)


def suite_identity(task_id: str):
    """Return a stable SHA-256 binding all reference-case metadata."""
    atol, rtol = tolerance(task_id)
    manifest = {
        "version": VERSION,
        "task_id": task_id,
        "dtype": BY_ID[task_id].dtype,
        "split": BY_ID[task_id].split,
        "reference_signature": BY_ID[task_id].signature,
        "atol": atol,
        "rtol": rtol,
        "cases": [case.as_record() for case in cases_for(task_id)],
    }
    digest = sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                               allow_nan=False).encode("utf8")).hexdigest()
    return manifest, digest

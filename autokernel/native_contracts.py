"""v47 native ModelNew contracts. Pure data; never execute upstream references."""
import ast
import hashlib
import json
import math

VERSION = "native_modelnew_v1"
TASKS = ("polynomial", "stateful_affine", "drkernel_7665_nanmask", "drkernel_5520_topk_softplus")

def digest(data):
    return hashlib.sha256(data).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def contract(task):
    if task not in TASKS:
        raise ValueError("No trusted native contract for task")
    if task == "drkernel_5520_topk_softplus":
        # Independently specified semantics: sorted top-k values across axis 1,
        # followed by PyTorch Softplus(beta=1, threshold=20). No upstream imports.
        # All inputs are finite; nonfinite-output comparisons require an
        # explicit, independently reviewed serialization contract.
        fixtures = (
            (0, 1, "random", [0, 32], "strided", 5),
            (5, 1, "zeros", [1, 5], "strided", 5),
            (32, 1, "random", [1, 32], "strided", 1),
            (64, 2, "negative", [2, 32], "strided", 5),
            (128, 1, "alternating", [4, 32], "strided", 8),
            (119, 1, "random", [7, 17], "transpose", 5),
            (160, 2, "near_ties", [5, 32], "strided", 5),
            (512, 1, "large", [4, 128], "transpose", 16),
            (1024, 1, "random", [8, 128], "strided", 5),
            (2048, 2, "random", [8, 256], "strided", 5),
            (4096, 1, "alternating", [16, 256], "transpose", 5),
            (16384, 1, "random", [64, 256], "strided", 5),
        )
        cases = []
        for dtype in ("float32", "float16", "bfloat16"):
            for n, stride, pattern, shape, layout, k in fixtures:
                atol, rtol = (2e-5, 2e-5) if dtype == "float32" else (
                    (0.02, 0.004) if dtype == "float16" else (0.04, 0.01))
                cases.append(dict(n=n, stride=stride, pattern=pattern,
                    shape=shape, layout=layout, dtype=dtype, seed=552000 + len(cases),
                    k=k, constructor_args=[k],
                    output_shape=[shape[0], k], output_n=shape[0]*k,
                    atol=atol, rtol=rtol))
        return dict(version=VERSION, task=task, task_group="drkernel:5520",
            split="train", cases=cases, constructor_args=[5], constructor_kwargs={},
            input_mutation=False, state_mutation=False,
            output="sorted torch.Softplus(torch.topk(x,k,dim=1).values) CUDA tensor",
            benchmark=dict(warmup=5, repeats=20, rounds=3,
                method="cuda_graph", calls_per_replay=32,
                sizes=[512, 32768, 524288, 4194304],
                matrix_cases=[
                    dict(n=512, shape=[16, 32], k=5, seed=5520512),
                    dict(n=32768, shape=[128, 256], k=5, seed=552032768),
                    dict(n=524288, shape=[512, 1024], k=16, seed=5520524288),
                    dict(n=4194304, shape=[2048, 2048], k=5, seed=55204194304),
                ],
                atol=2e-5, rtol=2e-5,
                scope="float32 finite contiguous 2D top-k + Softplus; CUDA-graph amortized kernel latency, RTX 5080"))
    if task == "drkernel_7665_nanmask":
        # Independent deterministic inputs, never candidate-provided get_inputs().
        cases = []
        cases_shape = (
            (0, 1, "random", [0, 3]),
            (1, 1, "nan_mix", [1]),
            (6, 1, "nan_mix", [2, 3]),
            (12, 2, "nan_mix", [3, 4]),
            (257, 2, "nan_mix", [257]),
            (4097, 1, "nan_mix", [4097]),
        )
        for dtype in ("float32", "float16", "bfloat16"):
            for n, stride, pattern, shape in cases_shape:
                cases.append(dict(n=n, stride=stride, pattern=pattern,
                    shape=shape, dtype=dtype, seed=766500 + len(cases),
                    atol=0.0, rtol=0.0))
        return dict(version=VERSION, task=task, task_group="drkernel:7665",
            split="train", cases=cases, constructor_args=[], constructor_kwargs={},
            input_mutation=False, state_mutation=False,
            output="torch.bool CUDA tensor matching input shape",
            benchmark=dict(warmup=5, repeats=20, rounds=3,
                method="cuda_graph", calls_per_replay=32,
                sizes=[4096, 262144, 4194304],
                scope="float32 contiguous NaN/inf mix; RTX 5080 CUDA-graph amortized kernel latency"))
    cases = []
    for dtype in ("float32", "float16"):
        for n, stride, pattern in ((0, 1, "random"), (1, 1, "negative"),
                (257, 1, "random"), (513, 2, "alternating"),
                (65, 2, "zeros"), (129, 1, "large")):
            cases.append(dict(n=n, stride=stride, pattern=pattern, dtype=dtype,
                              seed=9173 + len(cases), atol=0.02 if dtype == "float16" else 1e-5,
                              rtol=0.002 if dtype == "float16" else 1e-5))
    return dict(version=VERSION, task=task, task_group="native:" + task, split="train",
                cases=cases, constructor_args=[] if task == "polynomial" else [1.25],
                constructor_kwargs={}, input_mutation=False, state_mutation=False,
                output="tensor with input shape, dtype and device",
                benchmark=dict(warmup=5, repeats=20, rounds=3,
                               scope="small fixture latency; not throughput evidence"))

def prompt(task):
    if task == "polynomial":
        init = "def __init__(self):\n        super().__init__()"
        body = "return x*x + 2*x + 1"
        args = "[]"
    elif task == "stateful_affine":
        init = """def __init__(self, scale):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(scale))
        self.register_buffer("bias", torch.tensor(0.3))"""
        body = "return x*self.weight + self.bias"
        args = "[1.25]"
    else:
        raise ValueError("Unknown task")
    ref = f"""import torch
import torch.nn as nn
class Model(nn.Module):
    {init}
    def forward(self, x):
        {body}
def get_inputs():
    return [torch.randn(257, device="cuda")]
def get_init_inputs():
    return {args}
"""
    return ("Implement custom Triton operators for this PyTorch architecture. "
            "Return complete Python in one code block defining ModelNew, preserving "
            "constructor, parameter and buffer names, and forward arguments. Support "
            "float32/float16, empty, irregular and strided inputs without mutation.\n"
            "Reference architecture:\n```python\n" + ref + "\n```")

def validate_source(source):
    tree = ast.parse(source)
    models = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ModelNew"]
    if len(models) != 1:
        raise ValueError("Exactly one top-level ModelNew required")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "forward" for n in models[0].body):
        raise ValueError("ModelNew.forward required")
    return tree  # structural review only; never correctness or execution permission

def repair_feedback(raw):
    """Bound the model context; keep the complete independently audited log on disk."""
    data = json.loads(raw)
    summary = {k: data.get(k) for k in ("status", "correctness", "failure")}
    summary["task"] = data.get("approval", {}).get("task")
    perf = data.get("performance")
    summary["performance"] = {k: perf[k] for k in (
        "median_ms", "speedup_vs_library", "speedup_vs_compile") if k in perf} if isinstance(perf, dict) else None
    summary["round_outcomes"] = [{mode: pair.get(mode, {}).get("status")
        for mode in ("candidate", "reference")} for pair in data.get("rounds", [])[:4]]
    return "Repair or optimize using this evaluation feedback:\n" + json.dumps(summary, sort_keys=True, allow_nan=False)

def compare(candidate, reference, spec):
    """Host-owned numerical comparison; no candidate imports or torch needed."""
    if candidate.get("status") != "ok" or reference.get("status") != "ok":
        return False
    a, b = candidate.get("cases"), reference.get("cases")
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(spec["cases"]) or len(b) != len(a):
        return False
    for actual, expected, case in zip(a, b, spec["cases"]):
        for key in ("shape", "dtype", "stride", "input_unchanged", "state_unchanged"):
            if actual.get(key) != expected.get(key):
                return False
        if actual.get("input_unchanged") is not True or actual.get("state_unchanged") is not True:
            return False
        if spec["task"] == "drkernel_5520_topk_softplus":
            for record in (actual, expected):
                if (record["shape"] != case["output_shape"] or
                        record["dtype"] != "torch." + case["dtype"]):
                    return False
        av, bv = actual.get("values"), expected.get("values")
        n_out = case.get("output_n", case["n"])
        if not isinstance(av, list) or not isinstance(bv, list) or len(av) != n_out or len(bv) != n_out:
            return False
        for x, y in zip(av, bv):
            if type(x) not in (int, float) or type(y) not in (int, float):
                return False
            if not math.isfinite(x) or not math.isfinite(y) or abs(x-y) > case["atol"] + case["rtol"]*abs(y):
                return False
        if spec["task"] == "drkernel_5520_topk_softplus":
            # Softplus is positive and monotone: sorted top-k rows must stay sorted.
            k = case["k"]
            for values in (av, bv):
                for start in range(0, len(values), k):
                    row = values[start:start+k]
                    if any(v < -case["atol"] for v in row):
                        return False
                    if any(row[j+1] > row[j] + case["atol"] + case["rtol"]*abs(row[j])
                           for j in range(len(row)-1)):
                        return False

    # Large benchmark fixtures use compact SHA-256 receipts instead of
    # multi-million-element JSON arrays, computed in separate GPU processes.
    sizes = spec.get("benchmark", {}).get("sizes")
    if sizes:
        left = candidate.get("benchmark_checks")
        right = reference.get("benchmark_checks")
        # Benchmark timings are invalid without both independently recorded
        # large-output receipts. The initial correctness-only round has neither.
        if left is None or right is None:
            if candidate.get("timings") or reference.get("timings") or left is not None or right is not None:
                return False
        if left is not None:
            if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(sizes) or len(right) != len(sizes):
                return False
            for index, (n, c, r) in enumerate(zip(sizes, left, right)):
                if not isinstance(c, dict) or not isinstance(r, dict):
                    return False
                if spec["task"] == "drkernel_5520_topk_softplus":
                    fixture = spec["benchmark"]["matrix_cases"][index]
                    expected_output = [fixture["shape"][0], fixture["k"]]
                    expected_n = expected_output[0] * expected_output[1]
                    for record in (c, r):
                        if (record.get("n") != n
                                or record.get("input_shape") != fixture["shape"]
                                or record.get("shape") != expected_output
                                or record.get("k") != fixture["k"]
                                or record.get("dtype") != "torch.float32"
                                or record.get("input_unchanged") is not True
                                or record.get("state_unchanged") is not True):
                            return False
                    cv, rv = c.get("values"), r.get("values")
                    if (not isinstance(cv, list) or not isinstance(rv, list)
                            or len(cv) != expected_n or len(rv) != expected_n):
                        return False
                    tol = spec["benchmark"]
                    for x, y in zip(cv, rv):
                        if (type(x) not in (int, float) or type(y) not in (int, float)
                                or not math.isfinite(x) or not math.isfinite(y)
                                or abs(x-y) > tol["atol"] + tol["rtol"]*abs(y)):
                            return False
                    # Independent top-k contract: Softplus is positive and ordered.
                    k = fixture["k"]
                    for values in (cv, rv):
                        for start in range(0, expected_n, k):
                            row = values[start:start+k]
                            if (any(v < 0 for v in row)
                                    or any(row[j+1] > row[j] + tol["atol"] + tol["rtol"]*abs(row[j])
                                           for j in range(k-1))):
                                return False
                else:
                    for record in (c, r):
                        if (record.get("n") != n or record.get("shape") != [n]
                                or record.get("dtype") != "torch.bool"
                                or record.get("input_unchanged") is not True
                                or record.get("state_unchanged") is not True):
                            return False
                        h = record.get("output_sha256")
                        if not isinstance(h, str) or len(h) != 64 or any(ch not in "0123456789abcdef" for ch in h):
                            return False
                    if c["output_sha256"] != r["output_sha256"]:
                        return False
    return True

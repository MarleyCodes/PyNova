"""Container-only worker. NEVER import/run on the host.

Imports and executes TWO reviewed Python snapshots in one GPU-enabled Docker
container. It is not a security VM, and model-generated Python can manipulate
its own interpreter/measurements. Outputs are not adversarial attestations.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import math
import sys
import traceback

RESULT_PREFIX = "AUTOKERNEL_PAIR_JSON="
TASK_ID = "elementwise_polynomial_001"
PATHS = {"parent": Path("/work/parent.py"), "child": Path("/work/child.py")}
ROUNDS = 9


def load_candidate(label, expected):
    path = PATHS[label]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{label} source SHA-256 mismatch inside container")
    spec = importlib.util.spec_from_file_location(f"paired_{label}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {label} candidate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # Arbitrary reviewed Python code, GPU Docker only
    fn = getattr(module, "candidate", None)
    if not callable(fn):
        raise ValueError(f"{label} candidate(x) not defined")
    return fn


def main():
    result = {
        "schema_version": 1, "task_id": os.environ.get("AUTOKERNEL_TASK_ID", TASK_ID),
        "parent_sha256": os.environ.get("AUTOKERNEL_PARENT_SHA256"),
        "child_sha256": os.environ.get("AUTOKERNEL_CHILD_SHA256"),
        "status": "worker_failed",
        "correctness": {"passed": False, "tests_passed": {"parent": 0, "child": 0}},
        "benchmarks": [], "benchmark_method": "paired_cuda_graph_abba_v1",
    }
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from autokernel.task_catalog import (
            BY_ID, EVALUATIONS, EVALUATION_VERSION, paired_benchmark_profile,
        )
        from autokernel.trusted_references import reference
        from autokernel._container_worker import _input, _check
        task = BY_ID[result["task_id"]]
        evaluation = EVALUATIONS[task.task_id]
        profile_name = os.environ.get("AUTOKERNEL_PAIRED_PROFILE", "default")
        shapes, profile_version = paired_benchmark_profile(task.task_id, profile_name)
        trusted = reference(task.task_id)
        result["evaluation_version"] = EVALUATION_VERSION
        result["benchmark_profile"] = profile_name
        result["benchmark_profile_version"] = profile_version
        import torch
        import triton
        import triton.testing

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable inside container")
        expected = {"parent": os.environ["AUTOKERNEL_PARENT_SHA256"],
                    "child": os.environ["AUTOKERNEL_CHILD_SHA256"]}
        # Validate BOTH complete input bytes BEFORE importing EITHER source.
        for label, path in PATHS.items():
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected[label]:
                raise RuntimeError(f"{label} input changed before import")
        funcs = {label: load_candidate(label, expected[label]) for label in PATHS}
        result.update({"gpu": torch.cuda.get_device_name(0), "compute_capability":
                       torch.cuda.get_device_capability(0), "pytorch": torch.__version__,
                       "triton": triton.__version__, "cuda_runtime": torch.version.cuda})
        torch.manual_seed(42)
        cases = [(f"{kind}_{shape}", _input(torch, getattr(torch, task.dtype), kind, shape))
                 for kind, shape in evaluation.correctness_cases(task)]
        for shape in shapes:
            cases.append((f"benchmark_{shape}", _input(torch, getattr(torch, task.dtype), "random", shape)))
        for label in ("parent", "child"):
            for case_name, x in cases:
                try:
                    _check(torch, funcs[label], trusted(x), x, evaluation)
                    result["correctness"]["tests_passed"][label] += 1
                except Exception as exc:
                    result["correctness"].update({
                        "failed_candidate": label, "failed_case": case_name,
                        "error": f"{type(exc).__name__}: {str(exc)[:1000]}"})
                    result["status"] = "correctness_failed"
                    return 0
        result["correctness"]["passed"] = True
        benchmarks = []
        for shape in shapes:
            n = math.prod(shape)
            torch.manual_seed(100 + n)
            x = _input(torch, getattr(torch, task.dtype), "random", shape)
            for label in ("parent", "child"):
                _check(torch, funcs[label], trusted(x), x, evaluation)  # benchmark-input correctness
            timings = []
            # Warm and compile before starting the counterbalanced measurements.
            for label in ("parent", "child"):
                funcs[label](x)
            torch.cuda.synchronize()
            for i in range(ROUNDS):
                order = (["parent", "child", "child", "parent"] if i % 2 == 0
                         else ["child", "parent", "parent", "child"])
                samples = []
                for label in order:
                    ms = triton.testing.do_bench_cudagraph(
                        lambda f=funcs[label]: f(x), rep=30, return_mode="median")
                    samples.append(ms * 1000)
                timings.append({"order": order, "timings_us": samples})
            benchmarks.append({"input_size": n, "input_shape": list(shape), "dtype": task.dtype,
                               "paired_rounds": timings})
        result["benchmarks"] = benchmarks
        result["status"] = "evaluated"
    except Exception as exc:
        result["correctness"]["passed"] = False
        result["error"] = f"{type(exc).__name__}: {str(exc)[:1200]}"
        result["traceback_tail"] = traceback.format_exc(limit=4)[-2500:]
    finally:
        print(RESULT_PREFIX + json.dumps(result, allow_nan=False, default=str), flush=True)
    return 0 if result["status"] in ("evaluated", "correctness_failed") else 1


if __name__ == "__main__":
    sys.exit(main())

"""Container-only worker for a manually reviewed, hash-approved candidate.

NEVER load candidate code on the host. GPU-enabled Docker is not a security VM.
"""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import traceback

RESULT_PREFIX = "AUTOKERNEL_RESULT_JSON="
SOURCE_PATH = Path("/work/candidate.py")


class CandidateExecutionError(RuntimeError):
    """The candidate raised while compiling, launching, or synchronizing."""




def _load_candidate():
    spec = importlib.util.spec_from_file_location("reviewed_candidate", SOURCE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load candidate")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "candidate", None)
    if not callable(fn):
        raise ValueError("Module does not define callable candidate(x)")
    return fn


def _input(torch, dtype, kind, shape):
    options = {"device": "cuda", "dtype": dtype}
    if kind == "edge_values":
        return torch.tensor([-100.0, -5.0, -1.0, -0.0, 0.0, 1e-8, 1.0, 5.0, 100.0], **options)
    if kind == "zeros":
        return torch.zeros(shape, **options)
    if kind == "strided":
        storage_shape = (*shape[:-1], shape[-1] * 2)
        return torch.randn(storage_shape, **options)[..., 1::2]
    if kind == "alternating":
        values = torch.ones(shape, **options)
        values[:, ::2] = -1
        return values
    x = torch.randn(shape, **options)
    return x + 1000 if kind == "shifted" else x


def _check(torch, fn, expected, x, evaluation):
    original = x.clone()
    try:
        actual = fn(x)
        torch.cuda.synchronize()
    except Exception as exc:
        raise CandidateExecutionError(f"{type(exc).__name__}: {str(exc)[:900]}") from exc
    if not isinstance(actual, torch.Tensor):
        raise AssertionError("candidate did not return a torch.Tensor")
    torch.testing.assert_close(x, original, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(actual, expected, atol=evaluation.atol, rtol=evaluation.rtol,
                               equal_nan=True)


def _check_case(torch, fn, reference, x, label, evaluation, result, passed):
    # Reference failures are infrastructure/task failures, NOT evidence about
    # the model candidate; let the worker record them as worker_failed.
    expected = reference(x)
    try:
        _check(torch, fn, expected, x, evaluation)
    except Exception as exc:
        result["status"] = "correctness_failed"
        result["correctness"] = {
            "passed": False, "tests_passed": passed, "failed_case": label,
            "failure_stage": ("candidate_execution" if isinstance(exc, CandidateExecutionError)
                              else "output_validation"),
            "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
        }
        return False
    return True


def _evaluate(task, evaluation, fn, reference, result):
    import torch
    import triton.testing

    dtype = getattr(torch, task.dtype)
    torch.manual_seed(42)
    cases = evaluation.correctness_cases(task)
    for passed, (kind, shape) in enumerate(cases):
        x = _input(torch, dtype, kind, shape)
        if not _check_case(torch, fn, reference, x, f"{kind}_{shape}", evaluation, result, passed):
            return

    compiled = torch.compile(reference)
    torch.manual_seed(123)
    benchmarks = []
    for shape in evaluation.benchmark_shapes:
        x = _input(torch, dtype, "random", shape)
        if not _check_case(torch, fn, reference, x, f"benchmark_{shape}", evaluation, result, len(cases)):
            return
        compiled(x)
        torch.cuda.synchronize()
        raw = {"compiled": [], "candidate": []}
        methods = {"compiled": lambda: compiled(x), "candidate": lambda: fn(x)}
        for i in range(5):
            for name in (("compiled", "candidate") if i % 2 == 0 else ("candidate", "compiled")):
                ms = triton.testing.do_bench_cudagraph(methods[name], rep=30, return_mode="median")
                raw[name].append(ms * 1000)
        med = {name: statistics.median(values) for name, values in raw.items()}
        benchmarks.append({
            "input_size": x.numel(),
            "input_shape": list(shape),
            "dtype": task.dtype,
            "raw_timings_us": raw,
            "median_us": med,
            "speedup_vs_compiled": med["compiled"] / med["candidate"],
        })
    result.update(status="evaluated", benchmarks=benchmarks,
                  correctness={"passed": True, "tests_passed": len(cases)})


def main():
    result = {
        "schema_version": 1,
        "task_id": os.environ.get("AUTOKERNEL_TASK_ID"),
        "source_sha256": None,
        "status": "worker_failed",
        "correctness": {"passed": False, "tests_passed": 0},
        "benchmarks": [],
        "benchmark_method": "cuda_graph",
    }
    try:
        # -I excludes the script directory. Only the runner's read-only package
        # files are needed for trusted task dispatch.
        sys.path.insert(0, str(Path(__file__).parent))
        from autokernel.task_catalog import BY_ID, EVALUATIONS, EVALUATION_VERSION
        from autokernel.trusted_references import reference

        task_id = result["task_id"]
        evaluation = EVALUATIONS[task_id]
        result["evaluation_version"] = EVALUATION_VERSION
        expected_hash = os.environ["AUTOKERNEL_APPROVED_SHA256"]
        actual_hash = hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest()
        result["source_sha256"] = actual_hash
        if actual_hash != expected_hash:
            raise ValueError("Mounted source does not match the approved SHA-256")

        import torch
        import triton

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available inside container")
        result.update({
            "gpu": torch.cuda.get_device_name(0),
            "pytorch": torch.__version__,
            "triton": triton.__version__,
            "cuda_runtime": torch.version.cuda,
        })
        expected = reference(task_id)
        # Distinguish candidate import errors from GPU/Docker infrastructure errors.
        try:
            candidate = _load_candidate()
        except Exception as exc:
            result.update(
                status="candidate_load_failed",
                correctness={
                    "passed": False, "tests_passed": 0,
                    "failed_case": "candidate_import",
                    "failure_stage": "candidate_import",
                    "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
                },
            )
        else:
            _evaluate(BY_ID[task_id], evaluation, candidate, expected, result)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {str(exc)[:1200]}"
        result["traceback_tail"] = traceback.format_exc(limit=4)[-2500:]
    finally:
        # The candidate shares this interpreter with the worker.
        print(RESULT_PREFIX + json.dumps(result, allow_nan=False, default=str), flush=True)
    return 0 if result["status"] in {"evaluated", "correctness_failed", "candidate_load_failed"} else 1


if __name__ == "__main__":
    sys.exit(main())

"""Container-only v0.37 functional tester for reviewed arbitrary Triton modules.

Never import/run this module's candidate-loading path on the host.
The sole candidate import happens inside restricted GPU Docker after explicit
operator source review and fresh launch acknowledgement. GPU Docker is not
a security VM; malicious candidates can potentially affect their worker.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

PREFIX = "AUTOKERNEL_GENERAL_CORRECTNESS_JSON="
SOURCE = Path("/work/candidate.py")
VERSION = "general_gpu_correctness_v1"


def _load_candidate():
    spec = importlib.util.spec_from_file_location("general_reviewed_candidate", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load candidate module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "candidate", None)
    if not callable(fn):
        raise ValueError("Reviewed candidate does not define callable candidate")
    return fn


def _tensor(torch, shape, kind):
    kwargs = {"device": "cuda", "dtype": torch.float32}
    if kind == "zeros":
        return torch.zeros(shape, **kwargs)
    if kind == "strided":
        storage_shape = (*shape[:-1], shape[-1] * 2)
        return torch.randn(storage_shape, **kwargs)[..., ::2]
    if kind == "transposed" and len(shape) == 2:
        return torch.randn((shape[1], shape[0]), **kwargs).transpose(0, 1)
    if kind == "transposed" and len(shape) == 3:
        return torch.randn((shape[0], shape[2], shape[1]), **kwargs).transpose(1, 2)
    x = torch.randn(shape, **kwargs)
    if kind == "negative":
        return -torch.abs(x) - 0.1
    if kind == "large":
        return x * 30.0
    return x


def _assert_equal(torch, actual, expected, inputs, originals, atol, rtol,
                  task_id):
    if not isinstance(actual, torch.Tensor):
        raise AssertionError("candidate did not return torch.Tensor")
    if actual.device.type != "cuda":
        raise AssertionError("candidate returned a CPU tensor")
    if actual.dtype != expected.dtype:
        raise AssertionError(f"dtype {actual.dtype} != {expected.dtype}")
    if actual.shape != expected.shape:
        raise AssertionError(f"shape {tuple(actual.shape)} != {tuple(expected.shape)}")
    for i, (current, original) in enumerate(zip(inputs, originals)):
        torch.testing.assert_close(
            current, original, rtol=0, atol=0, equal_nan=True,
            msg=f"input {i} was mutated")
    # Enforce explicit copy contract for tensor_copy task.
    if (task_id == "tensor_copy_005" and inputs[0].numel() > 0
            and actual.data_ptr() == inputs[0].data_ptr()):
        raise AssertionError("tensor copy returned the input storage")
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol,
                               equal_nan=True)


def _evaluate(torch, task_id, func, reference, suite, result):
    from autokernel.general_workloads import cases_for

    if suite["dtype"] != "float32":
        raise RuntimeError("Only float32 test workload implemented")
    # Keep PyTorch reference reduction/matmul behavior reproducible.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    for idx, case in enumerate(cases_for(task_id)):
        torch.manual_seed(9173 + idx * 19)
        inputs = tuple(_tensor(torch, shape, case.kind) for shape in case.shapes)
        originals = tuple(x.clone() for x in inputs)
        reference_inputs = tuple(x.clone() for x in inputs)
        # A failure constructing the *trusted* reference is a harness failure,
        # not a model failure or a negative reward.
        expected = reference(*reference_inputs)
        if not isinstance(expected, torch.Tensor):
            raise RuntimeError("Trusted PyTorch reference did not return a tensor")
        torch.cuda.synchronize()

        failure = None
        try:
            actual = func(*inputs)
            torch.cuda.synchronize()
        except Exception as exc:
            failure = {
                "stage": "candidate_execution",
                "error": f"{type(exc).__name__}: {str(exc)[:480]}",
            }
        else:
            try:
                _assert_equal(
                    torch, actual, expected, inputs, originals,
                    suite["atol"], suite["rtol"], task_id)
            except Exception as exc:
                failure = {
                    "stage": "output_validation",
                    "error": f"{type(exc).__name__}: {str(exc)[:480]}",
                }

        record = {
            "name": case.name,
            "kind": case.kind,
            "shapes": [list(shape) for shape in case.shapes],
            "passed": failure is None,
            "failure_stage": None if failure is None else failure["stage"],
            "error": None if failure is None else failure["error"],
        }
        result["cases"].append(record)
        result["correctness"]["tests_passed"] += failure is None
        result["correctness"]["tests_failed"] += failure is not None
        # A broken CUDA context after an illegal kernel is not safe to reuse.
        # Treat skipped cases conservatively in the host reward preview.
        if failure is not None and failure["stage"] == "candidate_execution":
            break

    passed = result["correctness"]["tests_passed"]
    result["correctness"]["passed"] = passed == len(suite["cases"])
    result["status"] = (
        "correctness_passed" if result["correctness"]["passed"]
        else "correctness_failed")


def main():
    result = {
        "version": VERSION,
        "task_id": os.getenv("AUTOKERNEL_TASK_ID"),
        "source_sha256": None,
        "suite_sha256": None,
        "status": "worker_failed",
        "correctness": {
            "passed": False, "tests_total": 0,
            "tests_passed": 0, "tests_failed": 0,
        },
        "cases": [],
        "benchmark_performed": False,
        "performance": None,
    }
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        from autokernel.general_workloads import suite_identity
        from autokernel.trusted_references import reference
        task_id = result["task_id"]
        suite, suite_sha = suite_identity(task_id)
        result["suite_sha256"] = suite_sha
        result["correctness"]["tests_total"] = len(suite["cases"])

        digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        result["source_sha256"] = digest
        if digest != os.environ["AUTOKERNEL_APPROVED_SHA256"]:
            raise ValueError("Mounted source differs from explicitly reviewed hash")
        if suite_sha != os.environ["AUTOKERNEL_SUITE_SHA256"]:
            raise ValueError("Trusted workload suite differs from host")

        import torch
        import triton
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available in bounded GPU container")
        result["worker_info"] = {
            "gpu": torch.cuda.get_device_name(0),
            "torch": str(torch.__version__),
            "triton": str(triton.__version__),
            "cuda_runtime": str(torch.version.cuda),
        }
        # Import reference before candidate; never evaluate a reference string.
        fn = reference(task_id)
        try:
            candidate = _load_candidate()
        except Exception as exc:
            result["status"] = "candidate_load_failed"
            result["failure"] = {
                "stage": "candidate_import",
                "error": f"{type(exc).__name__}: {str(exc)[:480]}",
            }
        else:
            _evaluate(torch, task_id, candidate, fn, suite, result)
    except Exception as exc:
        result["status"] = "worker_failed"
        result["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
        result["traceback_tail"] = traceback.format_exc(limit=3)[-1000:]
    finally:
        print(PREFIX + json.dumps(result, allow_nan=False, default=str), flush=True)
    return 0 if result["status"] in (
        "correctness_passed", "correctness_failed",
        "candidate_load_failed") else 1


if __name__ == "__main__":
    sys.exit(main())

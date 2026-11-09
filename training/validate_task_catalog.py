"""Trusted-reference catalog preflight (CPU or CUDA, never generated code).

Evaluates registered PyTorch functions on fixed correctness workloads, checks
shape/dtype/finite output and optionally checks CUDA against CPU outputs. This
is NOT proof that any future generated Triton candidate is correct.
"""
import argparse
import json

from autokernel.task_catalog import BY_ID, EVALUATIONS, RESERVED_RL_HOLDOUT
from autokernel.trusted_references import reference


def _input(torch, kind, shape, device):
    options = {"dtype": torch.float32, "device": device}
    if kind == "edge_values":
        return torch.tensor([-100., -5., -1., -0., 0., 1e-8, 1., 5., 100.], **options)
    if kind == "zeros":
        return torch.zeros(shape, **options)
    if kind == "strided":
        return torch.randn((*shape[:-1], shape[-1] * 2), **options)[..., 1::2]
    if kind == "alternating":
        x = torch.ones(shape, **options)
        x[:, ::2] = -1.
        return x
    x = torch.randn(shape, **options)
    return x + 1000 if kind == "shifted" else x


def run(*, device="cpu", task_ids=None):
    import torch
    if device not in ("cpu", "cuda"):
        raise ValueError("Only cpu or cuda supported")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if task_ids is None:
        task_ids = [t.task_id for t in BY_ID.values()
                    if t.split == "train" and t.runner_supported
                    and t.task_id not in RESERVED_RL_HOLDOUT]
    if any(t not in EVALUATIONS or t not in BY_ID for t in task_ids):
        raise ValueError("Unknown or unsupported task")
    tested = 0
    for task_id in task_ids:
        task, ev = BY_ID[task_id], EVALUATIONS[task_id]
        if len(task.input_cases[0]) != 1:
            raise ValueError("Only unary CPU/CUDA validation is implemented")
        fn = reference(task_id)
        cases = ev.correctness_cases(task)
        for i, (kind, shape) in enumerate(cases):
            torch.manual_seed(1000 + i)
            cpu_input = _input(torch, kind, shape, "cpu")
            original = cpu_input.clone()
            expected = fn(cpu_input)
            assert torch.equal(cpu_input, original), task_id
            if (not isinstance(expected, torch.Tensor) or
                    expected.dtype != torch.float32 or
                    not bool(torch.isfinite(expected).all())):
                raise AssertionError(f"Invalid trusted CPU output for {task_id}/{kind}/{shape}")
            if device == "cuda":
                gpu_x = cpu_input.to("cuda")
                before = gpu_x.clone()
                output = fn(gpu_x)
                torch.cuda.synchronize()
                if (output.shape != expected.shape or
                        output.dtype != expected.dtype or
                        output.device.type != "cuda"):
                    raise AssertionError(f"GPU reference metadata differs for {task_id}")
                torch.testing.assert_close(output.cpu(), expected,
                                           atol=ev.atol, rtol=ev.rtol, equal_nan=True)
                torch.testing.assert_close(gpu_x, before, atol=0., rtol=0.)
            tested += 1
        print(task_id, len(cases), "cases checked", flush=True)
    return {"status": "trusted_reference_preflight_passed", "device": device,
            "tasks": len(task_ids), "cases": tested,
            "generated_kernels_tested": 0, "new_training_labels": 0}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--task", action="append", default=[],
                   help="Optional one or more known task ids; default all eligible train tasks")
    a = p.parse_args(argv)
    result = run(device=a.device, task_ids=a.task if a.task else None)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

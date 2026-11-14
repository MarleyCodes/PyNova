"""Trusted, reusable pilot reference oracles and deterministic input fixtures.

All functions below are handwritten from the four upstream reference
SPECIFICATIONS; no upstream Python or generated ModelNew source is imported.
GPU execution is NOT authorized by this module. GPU driver, snapshot approval,
state comparison, raw receipt and audit must be implemented/reviewed separately.
"""
from __future__ import annotations

import json
from pathlib import Path

SUPPORTED = frozenset({"drkernel:5026", "drkernel:2605", "drkernel:1202", "drkernel:7202"})


def load_spec(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128*1024:
        raise ValueError("Missing, symlinked or oversized frozen contract")
    spec = json.loads(path.read_text())
    if (spec.get("version") != "pynova_ab_precomparison_contract_v1"
            or len(spec.get("tasks", [])) != 4
            or {t.get("task_id") for t in spec["tasks"]} != SUPPORTED):
        raise ValueError("Unexpected frozen pilot specification")
    return spec


def input_tensor(torch, shape, dtype, pattern, seed, layout, device):
    """Create finite deterministic data on CPU, then preserve requested strides."""
    import math
    dtype_obj = getattr(torch, dtype)
    total = math.prod(shape)
    extended = list(shape)
    if layout == "stride2_last":
        extended[-1] *= 2
    else:
        if layout not in ("contiguous", "stride2", "transpose_first_last",
                          "transpose_last_two"):
            raise ValueError("Unknown frozen layout")
        if layout == "stride2":
            if len(shape) != 1:
                raise ValueError("stride2 only for 1D inputs")
            extended[0] *= 2
    count = math.prod(extended)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    values = torch.randn(count, generator=gen).reshape(extended)
    if pattern == "provided_original":
        if shape != [3]:
            raise ValueError("Original provided vector must have length 3")
        values = torch.tensor([1, 2, 3], dtype=torch.float32)
    elif pattern == "negative":
        values = -values.abs() - 0.125
    elif pattern == "zeros":
        values = torch.zeros_like(values)
    elif pattern == "constant":
        values = torch.ones_like(values) * 2.5
    elif pattern == "large":
        values *= 32
    elif pattern == "alternating":
        values = torch.arange(count, dtype=torch.float32).reshape(extended).remainder(7)-3
    elif pattern == "near_ties":
        values = (torch.arange(count, dtype=torch.float32).reshape(extended)
                  .remainder(7) * 0.0001 + 1)
    elif pattern != "random":
        raise ValueError("Unknown frozen input pattern")
    # Transfer/cast the *contiguous storage* first, then construct the
    # requested view. Casting an already-strided tensor may silently pack it.
    values = values.to(device=device, dtype=dtype_obj)
    if layout == "stride2_last":
        values = values[..., ::2]
    elif layout == "stride2":
        values = values[::2]
    elif layout == "transpose_first_last":
        if len(shape) < 2:
            raise ValueError("Transpose needs rank at least 2")
        values = values.transpose(0, -1).contiguous().transpose(0, -1)
    elif layout == "transpose_last_two":
        if len(shape) < 2:
            raise ValueError("Transpose needs rank at least 2")
        values = values.transpose(-1, -2).contiguous().transpose(-1, -2)
    if list(values.shape) != list(shape):
        raise ValueError("Frozen input shape construction mismatch")
    return values


def make_inputs(torch, task_id, case, device="cpu"):
    """Same fixed input bytes for both arms, regardless of model code."""
    if task_id not in SUPPORTED:
        raise ValueError("Unknown task")
    if task_id == "drkernel:5026":
        if case["pattern"] == "provided_original":
            x = input_tensor(torch, [3], case["dtype"], "provided_original",
                             case["seed"], case["layout"], device)
            y = torch.tensor([4,5,6], device=device, dtype=getattr(torch,case["dtype"]))
            return (x, y)
        return tuple(
            input_tensor(torch, [length], case["dtype"], case["pattern"],
                         case["seed"] + offset*1000003, case["layout"], device)
            for offset, length in enumerate((case["x_length"], case["y_length"]))
        )
    return (input_tensor(torch, case["shape"], case["dtype"], case["pattern"],
                         case["seed"], case["layout"], device),)


def constructor_arguments(task_id, case):
    if task_id == "drkernel:5026":
        return ()
    if task_id == "drkernel:2605":
        return (case["shape"][1],)
    if task_id == "drkernel:1202":
        return (case["shape"][1], case["eps"], case["momentum"],
                case["affine"], case["track_running_stats"])
    if task_id == "drkernel:7202":
        return (case["in_features"], case["out_features"],
                case["divisor"], tuple(case["bias_shape"]))
    raise ValueError("Unknown task")


def trusted_reference_class(torch, task_id):
    """Trusted oracles do not import original Model classes or ModelNew."""
    if task_id == "drkernel:5026":
        class MeshMaximum(torch.nn.Module):
            def forward(self, x, y):
                return torch.maximum(x[:, None], y[None, :])
        return MeshMaximum
    if task_id == "drkernel:2605":
        class TriuTranspose(torch.nn.Module):
            def __init__(self, input_size):
                super().__init__()
                self.input_size = input_size
            def forward(self, x):
                m, n = x.shape[-2:]
                rows = torch.arange(m,device=x.device).view(1,m,1)
                cols = torch.arange(n,device=x.device).view(1,1,n)
                return torch.where(cols >= rows, x, torch.zeros_like(x)).transpose(0,1)
        return TriuTranspose
    if task_id == "drkernel:1202":
        class InstanceMish(torch.nn.Module):
            def __init__(self, num_features, eps=1e-5, momentum=0.1,
                         affine=True, track_running_stats=True):
                super().__init__()
                self.instance_norm = torch.nn.InstanceNorm3d(
                    num_features, eps=eps, momentum=momentum,
                    affine=affine, track_running_stats=track_running_stats)
                self.mish = torch.nn.Mish()
            def forward(self, x):
                return self.mish(self.instance_norm(x))
        return InstanceMish
    if task_id == "drkernel:7202":
        class LinearRemainder(torch.nn.Module):
            def __init__(self, in_features, out_features, divisor, bias_shape):
                super().__init__()
                self.linear = torch.nn.Linear(in_features,out_features)
                self.bias = torch.nn.Parameter(torch.randn(bias_shape))
                self.divisor = divisor
            def forward(self, x):
                y = torch.nn.functional.linear(x,self.linear.weight,self.linear.bias)
                return torch.relu(torch.remainder(y,self.divisor)) + self.bias
        return LinearRemainder
    raise ValueError("Unknown trusted task")


def trusted_instance(torch, task_id, case, device="cpu"):
    """Seed state deterministically without importing any model output."""
    args = constructor_arguments(task_id,case)
    model_cls = trusted_reference_class(torch,task_id)
    # Fork global RNG to avoid contaminating subsequent independent fixtures.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(case.get("state_seed", 501501))
        model = model_cls(*args).to(device=device,dtype=getattr(torch,case["dtype"]))
    if task_id == "drkernel:1202":
        model.train(case["mode"] == "train")
    else:
        model.eval()
    return model

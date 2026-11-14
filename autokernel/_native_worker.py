"""Only launched in reviewed bounded containers. Reference mode never imports candidate."""
import importlib.util
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/work")
from autokernel.native_contracts import contract
from autokernel.native_adapter import instantiate

def reference_class(torch, task):
    class Model(torch.nn.Module):
        def __init__(self, scale=None):
            super().__init__()
            if task == "stateful_affine":
                self.weight = torch.nn.Parameter(torch.tensor(scale))
                self.register_buffer("bias", torch.tensor(0.3))
            if task == "drkernel_5520_topk_softplus":
                self.k_value = scale
        def forward(self, x):
            if task == "drkernel_7665_nanmask":
                return torch.isnan(torch.ceil(x))
            if task == "drkernel_5520_topk_softplus":
                values = torch.topk(x, self.k_value, dim=1, sorted=True).values
                return torch.nn.functional.softplus(values, beta=1, threshold=20)
            return x*x + 2*x + 1 if task == "polynomial" else x*self.weight + self.bias
    return Model

def tensor(torch, case):
    # Build via CPU generator, then transfer; same exact data in separate processes.
    g = torch.Generator().manual_seed(case["seed"])
    storage = torch.randn(case["n"] * case["stride"], generator=g)
    if case["pattern"] == "zeros":
        storage.zero_()
    elif case["pattern"] == "negative":
        storage = -storage.abs()-0.1
    elif case["pattern"] == "large":
        storage *= 30
    elif case["pattern"] == "alternating":
        storage = torch.arange(storage.numel()).float().remainder(7)-3
    elif case["pattern"] == "near_ties":
        storage = 1.0 + torch.arange(storage.numel()).float().remainder(7) * 0.0001
    x = storage.to(device="cuda", dtype=getattr(torch, case["dtype"]))[::case["stride"]]
    if case["pattern"] == "nan_mix" and x.numel():
        x[0] = float("nan")
        if x.numel() > 1:
            x[-1] = float("inf")
        if x.numel() > 2:
            x[1] = -float("inf")
    return reshape_input(x, case)


def reshape_input(x, case):
    """Preserve noncontiguous 2D row/column strides for independent fixtures."""
    if "shape" not in case:
        return x
    shape = case["shape"]
    if case.get("layout") == "transpose":
        if len(shape) != 2:
            raise ValueError("Transpose fixture needs a matrix")
        return x.reshape([shape[1], shape[0]]).transpose(0, 1)
    if case.get("layout", "strided") != "strided":
        raise ValueError("Unknown trusted input layout")
    return x.reshape(shape)

def same_tensor_bits(torch, a, b):
    """Detect input mutation even when unchanged inputs contain NaNs."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(torch.equal(
        a.contiguous().view(torch.uint8),
        b.contiguous().view(torch.uint8),
    ))

def serialize_output(actual):
    """Flatten any tensor shape for the shape-aware host comparison."""
    return actual.detach().float().reshape(-1).cpu().tolist()

def output_digest(torch, actual):
    """Bounded receipt for large exact boolean outputs, without serializing every element."""
    if actual.dtype != torch.bool:
        raise ValueError("Expected boolean benchmark output")
    data = bytes(actual.detach().contiguous().reshape(-1).to(device="cpu", dtype=torch.uint8).tolist())
    return hashlib.sha256(data).hexdigest()


def timing_cuda_graph(torch, fn, x, settings):
    """Amortize host launch time across a fixed-length captured CUDA graph."""
    copies = settings["calls_per_replay"]
    if type(copies) is not int or not 2 <= copies <= 64:
        raise ValueError("Invalid CUDA graph operation count")
    # Compile/initialize the callable on a side stream prior to capture.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(max(3, settings["warmup"])):
            fn(x)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        # Keep references to all captured results; the graph reads/writes fixed addresses.
        outputs = [fn(x) for _ in range(copies)]
    if len(outputs) != copies or not all(isinstance(y, torch.Tensor) for y in outputs):
        raise ValueError("Invalid captured benchmark outputs")
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(settings["repeats"]):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / copies)
    return dict(samples_ms=samples, median_ms=statistics.median(samples),
                method="cuda_graph", calls_per_replay=copies)


def timing(torch, fn, x, settings):
    if settings.get("method") == "cuda_graph":
        return timing_cuda_graph(torch, fn, x, settings)
    for _ in range(settings["warmup"]):
        fn(x)
    torch.cuda.synchronize()
    samples = []
    for _ in range(settings["repeats"]):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); fn(x); end.record(); end.synchronize()
        samples.append(start.elapsed_time(end))
    return dict(samples_ms=samples, median_ms=statistics.median(samples))

def run():
    import torch
    task, mode = os.environ["AK_TASK"], os.environ["AK_MODE"]
    spec = contract(task)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref_class = reference_class(torch, task)
    cls = ref_class
    if mode == "candidate":
        loader = importlib.util.spec_from_file_location("approved_native", "/work/candidate.py")
        mod = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(mod)
        cls = mod.ModelNew
    result = dict(status="ok", cases=[], timings={}, gpu=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__), cuda=torch.version.cuda)
    with torch.inference_mode():
        for case in spec["cases"]:
            dtype = getattr(torch, case["dtype"])
            args = case.get("constructor_args", spec["constructor_args"])
            reference = ref_class(*args, **spec["constructor_kwargs"]).to("cuda", dtype=dtype).eval()
            # Nondefault state ensures constructor-only or dropped-state solutions fail.
            if task == "stateful_affine":
                reference.weight.fill_(-0.75)
                reference.bias.fill_(0.625)
            model = instantiate(cls, reference, args,
                                spec["constructor_kwargs"], "cuda", dtype)
            x = tensor(torch, case)
            original = x.clone()
            before = {k: v.clone() for k, v in model.state_dict().items()}
            actual = model(x)
            torch.cuda.synchronize()
            if not isinstance(actual, torch.Tensor) or actual.device.type != "cuda":
                raise ValueError("Expected CUDA Tensor output")
            result["cases"].append(dict(shape=list(actual.shape), dtype=str(actual.dtype),
                stride=list(x.stride()), values=serialize_output(actual),
                input_unchanged=same_tensor_bits(torch, x, original),
                state_unchanged=(all(torch.equal(v, model.state_dict()[key]) for key,v in before.items())
                    and (task != "drkernel_5520_topk_softplus"
                         or getattr(model, "k_value", None) == case["k"]))))
        if os.environ.get("AK_BENCHMARK") == "1":
            if spec["benchmark"].get("enabled") is False:
                raise ValueError("Benchmark disabled until independently reviewed workload sizes are specified")
            if task == "drkernel_7665_nanmask":
                result["benchmark_checks"] = []
                for n in spec["benchmark"]["sizes"]:
                    reference = ref_class(*spec["constructor_args"], **spec["constructor_kwargs"]).to("cuda").eval()
                    model = instantiate(cls, reference, spec["constructor_args"],
                                        spec["constructor_kwargs"], "cuda", torch.float32)
                    case = dict(n=n, stride=1, pattern="nan_mix", dtype="float32",
                                seed=766600 + n)
                    x = tensor(torch, case)
                    original = x.clone()
                    before = {k: v.clone() for k, v in model.state_dict().items()}
                    actual = model(x)
                    torch.cuda.synchronize()
                    if not isinstance(actual, torch.Tensor) or actual.device.type != "cuda" or list(actual.shape) != [n]:
                        raise ValueError("Benchmark output shape/device mismatch")
                    receipt = output_digest(torch, actual)
                    if mode == "reference":
                        compiled = torch.compile(model)
                        torch.testing.assert_close(compiled(x), actual, rtol=0, atol=0)
                        times = dict(library=timing(torch, model, x, spec["benchmark"]),
                                     torch_compile=timing(torch, compiled, x, spec["benchmark"]))
                    else:
                        times = dict(candidate=timing(torch, model, x, spec["benchmark"]))
                    after = model(x)
                    torch.cuda.synchronize()
                    if output_digest(torch, after) != receipt:
                        raise ValueError("Benchmark output changed after timing")
                    result["benchmark_checks"].append(dict(
                        n=n, shape=[n], dtype=str(actual.dtype), output_sha256=receipt,
                        input_unchanged=same_tensor_bits(torch, x, original),
                        state_unchanged=all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())))
                    result["timings"][str(n)] = times
            elif task == "drkernel_5520_topk_softplus":
                result["benchmark_checks"] = []
                for bench in spec["benchmark"]["matrix_cases"]:
                    n, shape, k = bench["n"], bench["shape"], bench["k"]
                    reference = ref_class(k).to("cuda", dtype=torch.float32).eval()
                    model = instantiate(cls, reference, [k], {},
                                        "cuda", torch.float32)
                    case = dict(n=n, shape=shape, stride=1, pattern="random",
                                dtype="float32", seed=bench["seed"])
                    x = tensor(torch, case)
                    original = x.clone()
                    before = {key: v.clone() for key, v in model.state_dict().items()}
                    actual = model(x)
                    torch.cuda.synchronize()
                    expected_shape = [shape[0], k]
                    if (not isinstance(actual, torch.Tensor)
                            or actual.device.type != "cuda"
                            or actual.dtype != torch.float32
                            or list(actual.shape) != expected_shape):
                        raise ValueError("Top-k benchmark output shape/device/dtype mismatch")
                    values = serialize_output(actual)
                    if not all(math.isfinite(value) for value in values):
                        raise ValueError("Nonfinite top-k benchmark output")
                    if mode == "reference":
                        compiled = torch.compile(model)
                        torch.testing.assert_close(
                            compiled(x), actual, rtol=spec["benchmark"]["rtol"],
                            atol=spec["benchmark"]["atol"])
                        times = dict(library=timing(torch, model, x, spec["benchmark"]),
                                     torch_compile=timing(torch, compiled, x, spec["benchmark"]))
                    else:
                        times = dict(candidate=timing(torch, model, x, spec["benchmark"]))
                    after = model(x)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(after, actual, rtol=0, atol=0)
                    result["benchmark_checks"].append(dict(
                        n=n, input_shape=shape, shape=expected_shape, k=k,
                        dtype=str(actual.dtype), values=values,
                        input_unchanged=same_tensor_bits(torch, x, original),
                        state_unchanged=(all(torch.equal(v, model.state_dict()[key])
                                             for key, v in before.items())
                                         and getattr(model, "k_value", None) == k)))
                    result["timings"][str(n)] = times
            else:
                # Retain existing small-fixture latency for older native tasks.
                case = spec["cases"][2]
                reference = ref_class(*spec["constructor_args"], **spec["constructor_kwargs"]).to("cuda").eval()
                if task == "stateful_affine":
                    reference.weight.fill_(-0.75); reference.bias.fill_(0.625)
                model = instantiate(cls, reference, spec["constructor_args"], spec["constructor_kwargs"], "cuda", torch.float32)
                x = tensor(torch, case)
                if mode == "reference":
                    result["timings"]["library"] = timing(torch, model, x, spec["benchmark"])
                    compiled = torch.compile(model)
                    torch.testing.assert_close(compiled(x), model(x))
                    result["timings"]["torch_compile"] = timing(torch, compiled, x, spec["benchmark"])
                else:
                    result["timings"]["candidate"] = timing(torch, model, x, spec["benchmark"])
    return result

if __name__ == "__main__":
    try:
        answer = run()
    except Exception as exc:
        answer = dict(status="execution_failed", error=type(exc).__name__+": "+str(exc)[:1000], cases=[])
    print("AK_NATIVE_JSON="+json.dumps(answer, allow_nan=False), flush=True)


"""Only launched in reviewed bounded containers. Reference mode never imports candidate."""
import importlib.util
import json
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/work")
from autokernel.native_contracts import contract
from autokernel.native_adapter import instantiate
from autokernel.native_backend_trace import trace_candidate_triton_launches

def reference_class(torch, task):
    class Model(torch.nn.Module):
        def __init__(self, scale=None):
            super().__init__()
            if task == "stateful_affine":
                self.weight = torch.nn.Parameter(torch.tensor(scale))
                self.register_buffer("bias", torch.tensor(0.3))
        def forward(self, x):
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
    return storage.to(device="cuda", dtype=getattr(torch, case["dtype"]))[::case["stride"]]

def timing(torch, fn, x, settings):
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
            reference = ref_class(*spec["constructor_args"], **spec["constructor_kwargs"]).to("cuda", dtype=dtype).eval()
            # Nondefault state ensures constructor-only or dropped-state solutions fail.
            if task == "stateful_affine":
                reference.weight.fill_(-0.75)
                reference.bias.fill_(0.625)
            model = instantiate(cls, reference, spec["constructor_args"],
                                spec["constructor_kwargs"], "cuda", dtype)
            x = tensor(torch, case)
            original = x.clone()
            before = {k: v.clone() for k, v in model.state_dict().items()}
            if mode == "candidate":
                # Require a successful launch of a JIT kernel defined by the
                # approved source, not torch.compile/Inductor's own Triton.
                # Do not trace imports, the reference, or timed samples.
                with trace_candidate_triton_launches() as launched:
                    actual = model(x)
                launched_count = len(launched)
                if case["n"] > 0 and not launched_count:
                    raise ValueError("No successful candidate-defined Triton JIT launch")
            else:
                actual = model(x)
                launched_count = 0
            torch.cuda.synchronize()
            if not isinstance(actual, torch.Tensor) or actual.device.type != "cuda":
                raise ValueError("Expected CUDA Tensor output")
            result["cases"].append(dict(shape=list(actual.shape), dtype=str(actual.dtype),
                input_stride=list(x.stride()), output_stride=list(actual.stride()),
                triton_launches=launched_count,
                values=actual.detach().float().cpu().tolist(),
                input_unchanged=torch.equal(x, original),
                state_unchanged=all(torch.equal(v, model.state_dict()[k]) for k,v in before.items())))
        if os.environ.get("AK_BENCHMARK") == "1":
            # Benchmark only after the host has verified a separate correctness run.
            case = spec["cases"][2]
            reference = ref_class(*spec["constructor_args"], **spec["constructor_kwargs"]).to("cuda").eval()
            if task == "stateful_affine":
                reference.weight.fill_(-0.75); reference.bias.fill_(0.625)
            model = instantiate(cls, reference, spec["constructor_args"], spec["constructor_kwargs"], "cuda", torch.float32)
            x = tensor(torch, case)
            if mode == "reference":
                # Eager PyTorch is the library baseline for these two contracts.
                result["timings"]["library"] = timing(torch, model, x, spec["benchmark"])
                compiled = torch.compile(model)
                torch.testing.assert_close(compiled(x), model(x))
                result["timings"]["torch_compile"] = timing(torch, compiled, x, spec["benchmark"])
            else:
                # Confirm the same candidate entrypoint actually launches
                # Triton at benchmark time. The trace is DISABLED before
                # measuring latency so its Python overhead is excluded.
                with trace_candidate_triton_launches() as launched:
                    model(x)
                if not launched:
                    raise ValueError("Candidate benchmark path did not launch Triton JIT")
                result["timings"]["candidate"] = timing(torch, model, x, spec["benchmark"])
                result["timings"]["candidate"]["preflight_triton_launches"] = len(launched)
    return result

if __name__ == "__main__":
    try:
        answer = run()
    except Exception as exc:
        answer = dict(status="execution_failed", error=type(exc).__name__+": "+str(exc)[:1000], cases=[])
    print("AK_NATIVE_JSON="+json.dumps(answer, allow_nan=False), flush=True)


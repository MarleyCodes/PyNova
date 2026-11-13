"""Unattended, read-only-output research benchmark for an already approved polynomial.

Executes ONLY the exact preapproved ModelNew source in a restricted GPU Docker
container. Raw CSV/JSONL evidence is written incrementally. Not an RL reward
or a hostile-code attestation. CUDAGraph replay removes most Python dispatch
overhead that distorted previous 257-element CUDA-event samples.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import statistics
import time
import traceback

PROFILES = (
    (257, 1, "float32"), (4096, 1, "float32"),
    (65536, 1, "float32"), (1048576, 1, "float32"),
    (4194304, 1, "float32"), (16777216, 1, "float32"),
    (257, 2, "float32"), (1048576, 2, "float32"),
    (257, 1, "float16"), (65536, 1, "float16"),
    (1048576, 1, "float16"), (4194304, 1, "float16"),
)
VERSION = "pynova_poly_cudagraph_timeseries_v1"


def repetitions(n):
    """Bound replay graph size and memory usage as tensor sizes grow."""
    if n <= 4096:
        return 128
    if n <= 65536:
        return 32
    if n <= 1048576:
        return 8
    if n <= 4194304:
        return 4
    return 2


def quantiles(samples):
    values = sorted(samples)
    if not values or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("Invalid GPU event timings")
    return {"median_us": statistics.median(values),
            "minimum_us": values[0],
            "maximum_us": values[-1],
            "p10_us": values[int(0.1 * (len(values) - 1))],
            "p90_us": values[int(0.9 * (len(values) - 1))]}


def write_jsonl(path, item):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(item, allow_nan=False, sort_keys=True) + "\n")
        stream.flush()


def graph_benchmark(torch, fn, x, launches=20):
    """Return independent replay times in microseconds per reference call.

    Each sample is a CUDA event around an entire captured loop, divided by
    its iteration count. Capturing a different graph for each method prevents
    mixing eager, torch.compile and candidate dispatch mechanisms.
    """
    iters = repetitions(x.numel())
    with torch.inference_mode():
        for _ in range(3):
            result = fn(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iters):
                result = fn(x)
        torch.cuda.synchronize()
        samples = []
        for _ in range(launches):
            start = torch.cuda.Event(enable_timing=True)
            finish = torch.cuda.Event(enable_timing=True)
            start.record()
            graph.replay()
            finish.record()
            finish.synchronize()
            samples.append(start.elapsed_time(finish) * 1000.0 / iters)
    del graph, result
    gc.collect()
    torch.cuda.empty_cache()
    return {"method": "cuda_graph_event_per_call", "iters_per_graph": iters,
            "samples_us": samples, **quantiles(samples)}


def build_input(torch, n, stride, dtype, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Construct exactly n visible elements with stride in backing storage.
    values = torch.randn(n * stride, generator=generator)
    return values.to(device="cuda", dtype=getattr(torch, dtype))[::stride]


def relative_error(actual, expected):
    import torch
    mask = torch.isfinite(expected)
    if not torch.equal(torch.isfinite(actual), mask):
        return None
    if not mask.any():
        return 0.0
    return float((actual[mask].float() - expected[mask].float()).abs().max().item())


def evaluate_profile(torch, methods, profile, *, cycle, seed, candidate_module, trace):
    n, stride, dtype = profile
    record = {"version": VERSION, "cycle": cycle, "n": n,
              "stride": stride, "dtype": dtype, "seed": seed,
              "timestamp_utc": __import__("datetime").datetime.now(
                  __import__("datetime").timezone.utc).isoformat(),
              "status": "pending", "methods": {}}
    try:
        x = build_input(torch, n, stride, dtype, seed)
        with torch.inference_mode():
            target = methods["eager"](x)
            expected_shape = tuple(x.shape)
            atol, rtol = ((0.02, 0.002) if dtype == "float16" else (1e-5, 1e-5))
            for label in ("candidate", "torch_compile"):
                try:
                    output = methods[label](x)
                    if output.shape != expected_shape or output.dtype != x.dtype or output.device != x.device:
                        raise AssertionError("Incorrect output shape, dtype or device")
                    torch.testing.assert_close(output, target, atol=atol, rtol=rtol,
                                               check_device=True, check_dtype=True)
                    record["methods"][label] = {"correct": True,
                        "max_abs_error": relative_error(output, target)}
                except Exception as exc:
                    record["methods"][label] = {"correct": False,
                        "error": type(exc).__name__ + ": " + str(exc)[:400]}
        # Preflight: the candidate must execute an observed candidate-defined
        # JIT launch for every new size/dtype/stride, not silently fall back.
        if record["methods"].get("candidate", {}).get("correct"):
            try:
                with trace() as launches:
                    _ = methods["candidate"](x)
                if not launches:
                    raise ValueError("No candidate-defined Triton launch")
                record["methods"]["candidate"]["triton_launches"] = len(launches)
            except Exception as exc:
                record["methods"]["candidate"].update(correct=False,
                    error="triton_preflight: " + type(exc).__name__ + ": " + str(exc)[:300])
        # Alternate order by cycle/profile to avoid fixed order bias.
        names = ["candidate", "eager", "torch_compile"]
        random.Random(seed + cycle).shuffle(names)
        for name in names:
            if name in ("candidate", "torch_compile") and not record["methods"].get(name, {}).get("correct"):
                continue
            try:
                measurement = graph_benchmark(torch, methods[name], x)
                record["methods"].setdefault(name, {})["timing"] = measurement
            except Exception as exc:
                record["methods"].setdefault(name, {})["benchmark_error"] = (
                    type(exc).__name__ + ": " + str(exc)[:300])
            torch.cuda.synchronize()
        candidate = record["methods"].get("candidate", {})
        baseline = record["methods"].get("torch_compile", {})
        if ("timing" in candidate and "timing" in baseline and
                candidate.get("correct") is True and baseline.get("correct") is True):
            record["speedup_vs_compile"] = (baseline["timing"]["median_us"]
                                            / candidate["timing"]["median_us"])
        else:
            record["speedup_vs_compile"] = None
        record["status"] = "measured"
        del x, target
    except Exception as exc:
        record["status"] = "profile_failed"
        record["error"] = type(exc).__name__ + ": " + str(exc)[:500]
    finally:
        try:
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
    return record


def fuzz_profiles(cycle, seed):
    """Deterministic exploratory shape/dtype/stride coverage per time point.

    Includes BF16, NaN and infinity outside the original 12-case contract.
    Failures are annotated as exploratory, never retroactive contract failures.
    """
    rng = random.Random(seed + 913 * cycle)
    lengths = [0, 1, 2, 3, 7, 31, 127, 255, 257, 1023,
               1024, 4097, 65537, 131071]
    lengths += [rng.randrange(1, 1_000_000) for _ in range(10)]
    dtypes = ["float32", "float16", "bfloat16"]
    patterns = ["random", "negative", "zeros", "large", "nan_inf"]
    cases = []
    for i, n in enumerate(lengths):
        cases.append({"n": n, "stride": (1, 2, 3)[(i + cycle) % 3],
                      "dtype": dtypes[(i + cycle) % len(dtypes)],
                      "pattern": patterns[(i + cycle) % len(patterns)],
                      "seed": seed + i})
    return cases


def fuzz_check(torch, candidate, case, trace):
    result = dict(version=VERSION, kind="exploratory_fuzz",
                  exploratory_outside_trusted_contract=True, **case)
    n, stride, dtype, pattern = (case[k] for k in
                                 ("n", "stride", "dtype", "pattern"))
    try:
        x = build_input(torch, n, stride, dtype, case["seed"])
        if pattern == "zeros":
            x.zero_()
        elif pattern == "negative":
            x.copy_(-x.abs()-0.1)
        elif pattern == "large":
            x.mul_(50)
        elif pattern == "nan_inf" and n:
            x[0] = float("nan")
            if n > 1:
                x[1] = float("inf")
        atol, rtol = (0.05, 0.01) if dtype == "bfloat16" else (
            (0.02, 0.002) if dtype == "float16" else (1e-5, 1e-5))
        with torch.inference_mode():
            expected = x*x+2*x+1
            with trace() as launches:
                observed = candidate(x)
            if n and not launches:
                raise ValueError("No successful candidate-defined Triton JIT launch")
            if observed.shape != x.shape or observed.dtype != x.dtype or observed.device != x.device:
                raise ValueError("Wrong output metadata")
            torch.testing.assert_close(observed, expected, atol=atol, rtol=rtol,
                                       equal_nan=True)
        result.update(status="pass", triton_launches=len(launches))
    except Exception as exc:
        result.update(status="failed", error=type(exc).__name__ + ": " + str(exc)[:450])
    finally:
        try:
            del x
            torch.cuda.empty_cache()
        except Exception:
            pass
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/work/candidate.py"))
    parser.add_argument("--output", type=Path, default=Path("/results"))
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--interval-minutes", type=float, default=10)
    parser.add_argument("--max-cycles", type=int, default=48)
    args = parser.parse_args(argv)
    if (not 0 < args.hours <= 10 or not 0 <= args.interval_minutes <= 60
            or not 1 <= args.max_cycles <= 10000):
        parser.error("Invalid duration / cycle bounds")
    data = args.source.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != args.expected_sha or sha != ("11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da"):
        raise ValueError("Candidate SHA does not match the manually reviewed polynomial")
    if args.output.is_symlink() or not args.output.is_dir():
        raise ValueError("Output directory missing or symlinked")
    records = args.output / "measurements.jsonl"
    fuzz_path = args.output / "fuzz.jsonl"
    if any(p.exists() or p.is_symlink() for p in (records, fuzz_path)):
        raise ValueError("Refusing to overwrite an earlier experiment")
    import torch
    import sys
    # -I isolates interpreter paths; only these explicitly staged trusted files
    # are mounted in /work alongside the reviewed candidate.
    sys.path.insert(0, str(args.source.parent))
    from autokernel.native_backend_trace import trace_candidate_triton_launches
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not present")
    loader = importlib.util.spec_from_file_location("approved_native", str(args.source))
    mod = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(mod)
    candidate = mod.ModelNew().cuda().eval()
    def eager(x):
        return x*x + 2*x + 1
    compiled = torch.compile(eager)
    funcs = {"candidate": candidate, "eager": eager, "torch_compile": compiled}
    image = {"version": VERSION, "source_sha256": sha,
             "bench_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "pytorch": torch.__version__, "triton": __import__("triton").__version__,
             "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
             "gpu_capability": torch.cuda.get_device_capability(0),
             "profiles": PROFILES, "fuzz_cases_per_cycle": 24,
             "fuzz_is_exploratory": True, "hours_limit": args.hours,
             "max_cycles": args.max_cycles, "interval_minutes": args.interval_minutes,
             "timing_method": "CUDA graph replay timed with CUDA events; per-operation amortization",
             "limitations": (
                 "Container kernel instrumentation is not hostile-code attestation; "
                 "one approved polynomial task only; small profile set; "
                 "validation compares to eager PyTorch, not independent formal proof. "
                 "Sample latencies have correlated GPU state and cannot be treated "
                 "as independent replications for statistical claims.")}
    (args.output / "manifest.json").write_text(json.dumps(image, indent=2, default=list) + "\n")
    start = time.monotonic()
    deadline = start + args.hours*3600
    count = 0
    errors = 0
    try:
        for cycle in range(args.max_cycles):
            if time.monotonic() >= deadline:
                break
            # Phase-locked schedule, skipping missed windows rather than stacking workloads.
            scheduled = start + cycle*args.interval_minutes*60
            if time.monotonic() < scheduled:
                time.sleep(min(scheduled-time.monotonic(), max(0, deadline-time.monotonic())))
            if time.monotonic() >= deadline:
                break
            seed = 20261113 + 10007*cycle
            order = list(PROFILES)
            random.Random(seed).shuffle(order)
            # Fuzz first, so an interrupted experiment retains correctness
            # coverage even when long compile/graph setup uses the time budget.
            for case in fuzz_profiles(cycle, seed):
                if time.monotonic() >= deadline:
                    break
                outcome = fuzz_check(torch, candidate, case, trace_candidate_triton_launches)
                write_jsonl(fuzz_path, outcome)
                if outcome["status"] != "pass":
                    errors += 1
            for index, profile in enumerate(order):
                if time.monotonic() >= deadline:
                    break
                row = evaluate_profile(torch, funcs, profile, cycle=cycle,
                                       seed=seed + index, candidate_module=mod,
                                       trace=trace_candidate_triton_launches)
                write_jsonl(records, row)
                count += 1
                errors += int(row["status"] != "measured")
                cand = row["methods"].get("candidate", {})
                if cand.get("correct") is False:
                    errors += 1
            print(json.dumps({"cycle": cycle, "records": count, "errors": errors,
                "elapsed_minutes": round((time.monotonic()-start)/60, 2)}), flush=True)
    finally:
        report = {"version": VERSION, "records": count, "errors": errors,
                  "elapsed_minutes": round((time.monotonic()-start)/60, 2),
                  "status": "finished_or_interrupted"}
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

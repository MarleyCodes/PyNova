
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton
import triton.language as tl
import triton.testing


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_FILE = PROJECT_DIR / "runs" / "trusted_evaluations.jsonl"

TEST_SIZES = [1, 17, 255, 256, 257, 1025, 9999]
BENCHMARK_SIZES = [100_000, 1_000_000, 4_000_000, 16_000_000]

REPEATS = 5


# ==========================================
# REFERENCE IMPLEMENTATION
# ==========================================

def reference(x):
    return x * x + 2 * x + 1


# ==========================================
# TRUSTED TRITON KERNEL
# ==========================================

@triton.jit
def trusted_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = (
        tl.program_id(0) * BLOCK_SIZE
        + tl.arange(0, BLOCK_SIZE)
    )

    mask = offsets < n_elements

    x = tl.load(
        x_ptr + offsets,
        mask=mask,
        other=0.0,
    )

    result = x * x + 2.0 * x + 1.0

    tl.store(
        output_ptr + offsets,
        result,
        mask=mask,
    )


def candidate(x):
    output = torch.empty_like(x)
    n = x.numel()

    if n == 0:
        return output

    grid = (triton.cdiv(n, 1024),)

    trusted_kernel[grid](
        x,
        output,
        n,
        BLOCK_SIZE=1024,
    )

    return output


# ==========================================
# NUMERICAL CORRECTNESS
# ==========================================

def check_correctness():
    print("=== CORRECTNESS TESTING ===")

    torch.manual_seed(42)
    tested = 0

    for n in TEST_SIZES:
        x = torch.randn(
            n,
            device="cuda",
            dtype=torch.float32,
        )

        expected = reference(x)
        actual = candidate(x)

        torch.testing.assert_close(
            actual,
            expected,
            rtol=1e-5,
            atol=1e-5,
        )

        print(f"  {n:>8,} elements: PASSED")
        tested += 1

    # Additional numerical edge cases
    x = torch.tensor(
        [-100.0, -5.0, -1.0, 0.0,
         0.0001, 1.0, 5.0, 100.0],
        device="cuda",
        dtype=torch.float32,
    )

    torch.testing.assert_close(
        candidate(x),
        reference(x),
        rtol=1e-5,
        atol=1e-5,
    )

    tested += 1
    print("  Numerical edge cases: PASSED")

    return tested


# ==========================================
# GPU BENCHMARKING
# ==========================================

def measure(fn):
    # Warm up before recording timings
    fn()
    torch.cuda.synchronize()

    measurements_us = []

    for _ in range(REPEATS):
        ms = triton.testing.do_bench_cudagraph(
            fn,
            rep=30,
            return_mode="median",
        )

        measurements_us.append(ms * 1000)

    return statistics.median(measurements_us)


def benchmark():
    print("\n=== PERFORMANCE BENCHMARK ===")

    compiled = torch.compile(reference)

    torch.manual_seed(123)

    results = []

    for n in BENCHMARK_SIZES:
        x = torch.randn(n, device="cuda")

        # Compile and warm up for this input size
        compiled(x)
        candidate(x)
        torch.cuda.synchronize()

        # Verify before measuring
        torch.testing.assert_close(
            candidate(x),
            reference(x),
            rtol=1e-5,
            atol=1e-5,
        )

        timings = {
            "eager_us": measure(lambda: reference(x)),
            "compiled_us": measure(lambda: compiled(x)),
            "candidate_us": measure(lambda: candidate(x)),
        }

        speedup = (
            timings["compiled_us"]
            / timings["candidate_us"]
        )

        result = {
            "input_size": n,
            **timings,
            "speedup_vs_compiled": speedup,
            "correctness_pass": True,
        }

        results.append(result)

        print(f"\nInput size: {n:,}")
        print(f"  Eager:      {timings['eager_us']:.2f} us")
        print(f"  Compiled:   {timings['compiled_us']:.2f} us")
        print(f"  Triton:     {timings['candidate_us']:.2f} us")
        print(f"  Speedup:    {speedup:.2f}x")

    return results


# ==========================================
# SAVE EXPERIMENT DATA
# ==========================================

def save_results(results, tests_passed):
    RESULTS_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_hash = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()

    metadata = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "task_id": "elementwise_polynomial_001",
        "source_kind": "trusted_fixture",
        "model_generated": False,
        "source_sha256": source_hash,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": (
            torch.cuda.get_device_capability(0)
        ),
        "pytorch_version": torch.__version__,
        "triton_version": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "correctness_tests_passed": tests_passed,
        "benchmark_method": "cuda_graph",
        "repeats": REPEATS,
    }

    with RESULTS_FILE.open(
        "a",
        encoding="utf-8",
    ) as file:
        for result in results:
            record = {**metadata, **result}
            file.write(
                json.dumps(record) + "\n"
            )

    print(f"\nResults saved to: {RESULTS_FILE}")


# ==========================================
# MAIN
# ==========================================

def main():
    assert torch.cuda.is_available(), (
        "CUDA GPU not detected"
    )

    print("AutoKernel Evaluation Engine")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Source: trusted fixture\n")

    tests_passed = check_correctness()
    results = benchmark()
    save_results(results, tests_passed)

    print("\nEvaluation completed successfully!")


if __name__ == "__main__":
    main()

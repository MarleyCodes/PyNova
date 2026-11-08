
import torch
import triton
import triton.language as tl
import triton.testing


# VERSION 1: Standard PyTorch implementation
def pytorch_version(x):
    return x * x + 2 * x + 1


# VERSION 2: Our custom GPU kernel
@triton.jit
def gpu_kernel(
    x_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    # Identify which chunk of data this GPU program handles
    block_id = tl.program_id(0)
    offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # Read values from GPU memory
    x = tl.load(x_ptr + offsets, mask=mask, other=0)

    # Perform all mathematical operations in one kernel
    result = x * x + 2 * x + 1

    # Write the results back to GPU memory
    tl.store(output_ptr + offsets, result, mask=mask)


def triton_version(x):
    output = torch.empty_like(x)
    n = x.numel()

    grid = (triton.cdiv(n, 1024),)

    gpu_kernel[grid](
        x,
        output,
        n,
        BLOCK_SIZE=1024,
    )

    return output


# TEST: Generate four million random numbers on the GPU
x = torch.randn(4_000_000, device="cuda", dtype=torch.float32)

# Execute both implementations
result_pytorch = pytorch_version(x)
result_triton = triton_version(x)

# Verify numerical correctness
torch.testing.assert_close(
    result_pytorch,
    result_triton,
    rtol=1e-5,
    atol=1e-5,
)

print("Correctness test: PASSED")

# Benchmark both implementations
torch_ms = triton.testing.do_bench(lambda: pytorch_version(x))
triton_ms = triton.testing.do_bench(lambda: triton_version(x))

print(f"PyTorch: {torch_ms:.4f} ms")
print(f"Triton:  {triton_ms:.4f} ms")
print(f"Speedup: {torch_ms / triton_ms:.2f}x")



# VERSION 3: PyTorch with automatic compilation
print("\nCompiling PyTorch implementation...")

compiled_version = torch.compile(pytorch_version)

# First execution triggers compilation
compiled_result = compiled_version(x)

# Verify correctness
torch.testing.assert_close(
    result_pytorch,
    compiled_result,
    rtol=1e-5,
    atol=1e-5,
)

print("Compiled PyTorch correctness: PASSED")

# Benchmark the compiled implementation
compiled_ms = triton.testing.do_bench(
    lambda: compiled_version(x)
)

print("\n=== BENCHMARK RESULTS ===")
print(f"PyTorch eager:    {torch_ms:.4f} ms")
print(f"PyTorch compiled: {compiled_ms:.4f} ms")
print(f"Custom Triton:    {triton_ms:.4f} ms")

print(
    f"Triton vs compiled PyTorch: "
    f"{compiled_ms / triton_ms:.2f}x"
)



from statistics import median

print("\n=== MORE RIGOROUS GPU BENCHMARK ===")

for n in [100_000, 1_000_000, 4_000_000, 16_000_000]:
    test_x = torch.randn(n, device="cuda")

    implementations = {
        "Eager": lambda: pytorch_version(test_x),
        "Compiled": lambda: compiled_version(test_x),
        "Triton": lambda: triton_version(test_x),
    }

    timings = {}

    for name, fn in implementations.items():
        # Warm up the implementation before measuring
        fn()
        torch.cuda.synchronize()

        # Three independent benchmark measurements
        measurements = [
            triton.testing.do_bench_cudagraph(fn, rep=50)
            for _ in range(3)
        ]

        timings[name] = median(measurements)

    print(f"\nInput size: {n:,}")
    for name, ms in timings.items():
        print(f"  {name}: {ms * 1000:.2f} us")

    speedup = timings["Compiled"] / timings["Triton"]
    print(f"  Triton vs compiled: {speedup:.2f}x")

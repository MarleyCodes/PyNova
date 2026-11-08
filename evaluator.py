
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton.testing


TEST_SIZES = [0, 1, 17, 255, 256, 257, 1025, 9999]
BENCHMARK_SIZES = [100_000, 1_000_000, 4_000_000, 16_000_000]


def evaluate_trusted(
    reference,
    candidate,
    candidate_source_file,
    task_id,
    results_file="runs/evaluations.jsonl",
):
    """
    Evaluate a manually reviewed, trusted implementation.

    WARNING:
    This function executes candidate code.
    Never pass unreviewed AI-generated code to it.
    """

    source_path = Path(candidate_source_file).resolve()
    source_hash = hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task_id": task_id,
        "source_kind": "trusted_fixture",
        "source_sha256": source_hash,
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "triton": triton.__version__,
        "correctness": {},
        "benchmarks": [],
    }

    print("=== CORRECTNESS TESTING ===")

    torch.manual_seed(42)

    try:
        for n in TEST_SIZES:
            x = torch.randn(n, device="cuda")

            expected = reference(x)
            actual = candidate(x)

            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype
            assert actual.device == expected.device

            torch.testing.assert_close(
                actual,
                expected,
                rtol=1e-5,
                atol=1e-5,
                equal_nan=True,
            )

            print(f"{n:,} elements: PASSED")

        # Deterministic numerical edge cases
        x = torch.tensor(
            [-100., -1., -0., 0., 1., 100.],
            device="cuda",
        )

        torch.testing.assert_close(
            candidate(x),
            reference(x),
            rtol=1e-5,
            atol=1e-5,
        )

        record["correctness"] = {
            "passed": True,
            "tests": len(TEST_SIZES) + 1,
        }

    except Exception as error:
        record["correctness"] = {
            "passed": False,
            "error": str(error),
        }

        save_record(record, results_file)
        print("Correctness FAILED:", error)
        return record

    print("\n=== PERFORMANCE BENCHMARKING ===")

    compiled = torch.compile(reference)

    for n in BENCHMARK_SIZES:
        x = torch.randn(n, device="cuda")

        # Compile and warm up each implementation
        compiled(x)
        candidate(x)
        torch.cuda.synchronize()

        # Check this benchmark input before timing
        torch.testing.assert_close(
            candidate(x),
            reference(x),
            rtol=1e-5,
            atol=1e-5,
        )

        methods = {
            "compiled": lambda: compiled(x),
            "candidate": lambda: candidate(x),
        }

        raw_timings = {
            "compiled": [],
            "candidate": [],
        }

        # Alternate measurement order
        for i in range(5):
            names = list(methods)
            if i % 2:
                names.reverse()

            for name in names:
                ms = triton.testing.do_bench_cudagraph(
                    methods[name],
                    rep=30,
                    return_mode="median",
                )

                raw_timings[name].append(ms * 1000)

        medians = {
            name: statistics.median(values)
            for name, values in raw_timings.items()
        }

        speedup = (
            medians["compiled"] /
            medians["candidate"]
        )

        record["benchmarks"].append({
            "input_size": n,
            "raw_timings_us": raw_timings,
            "median_us": medians,
            "speedup": speedup,
        })

        print(f"\n{n:,} elements")
        print(f"Compiled: {medians['compiled']:.2f} us")
        print(f"Candidate: {medians['candidate']:.2f} us")
        print(f"Speedup: {speedup:.3f}x")

    save_record(record, results_file)
    return record


def save_record(record, filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

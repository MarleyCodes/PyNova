"""TRUSTED GPU-CONTAINER WORKER for six pinned historical polynomial inputs.

Run only in the restricted pinned Docker container, and ONLY after a separate
human review/approval of the exact candidate and this worker. Reference mode
does not mount or import candidate source. No compilation/timing benchmarks.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path

SOURCE_SHA = "11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da"
SELECTION_SHA = "669a3fe379db31e0171ecc483442ecd342ee45578b1d03ff38d43b1f65e90223"
ROWS = (
    ("bfloat16", 3, 257, 20261121),
    ("bfloat16", 3, 480181, 20261136),
    ("bfloat16", 3, 255, 20271127),
    ("float16", 2, 508743, 21281843),
    ("float16", 2, 569840, 22722857),
    ("float16", 2, 184412, 23063091),
)
ORIGINAL_LINES = (9, 24, 32, 2465, 5927, 6739)
VERSION = "pynova_historical_candidate_six_case_replay_v1"


def sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def frozen_selection(path: Path):
    raw = path.read_bytes()
    if sha(raw) != SELECTION_SHA:
        raise ValueError("Frozen historical selection SHA mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 6:
        raise ValueError("Expected exactly six original failure rows")
    for i, row in enumerate(rows):
        if ((row["dtype"], row["stride"], row["n"], row["seed"]) != ROWS[i]
                or row["pattern"] != "large" or row["status"] != "failed"):
            raise ValueError("Unrecognized historical row")
    return rows


def trusted_input(torch, record):
    generator = torch.Generator(device="cpu").manual_seed(record["seed"])
    # Original historical code, same order, in historical PyTorch image:
    values = torch.randn(record["n"] * record["stride"], generator=generator)
    x = values.to(device="cuda", dtype=getattr(torch, record["dtype"]))[::record["stride"]]
    x.mul_(50)
    if (x.ndim != 1 or x.numel() != record["n"]
            or x.dtype != getattr(torch, record["dtype"])
            or x.stride() != (record["stride"],)):
        raise ValueError("Input fixture changed layout or dtype")
    return x


def raw_tensor(torch, tensor):
    packed = torch.empty((tensor.numel(),), device="cpu", dtype=tensor.dtype)
    packed.copy_(tensor.detach().reshape(-1), non_blocking=False)
    return packed.view(torch.uint8).numpy().tobytes()


@contextmanager
def trace_candidate():
    # Reproduces the historical non-adversarial JIT-launch instrumentation;
    # launch evidence cannot establish that the observed kernel gave the output.
    from triton.runtime.jit import JITFunction
    original = getattr(JITFunction, "run", None)
    if not callable(original):
        raise ValueError("Triton JITFunction.run is unavailable")
    observed = []

    def monitored(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        fn = getattr(self, "fn", None)
        if (getattr(fn, "__module__", None) == "approved_native"
                and kwargs.get("warmup") is False):
            observed.append(getattr(fn, "__name__", "<anonymous>"))
        return result

    JITFunction.run = monitored
    try:
        yield observed
    finally:
        JITFunction.run = original


def candidate_model(torch, file: Path):
    if sha(file.read_bytes()) != SOURCE_SHA:
        raise ValueError("Reviewed candidate SHA differs")
    spec = importlib.util.spec_from_file_location("approved_native", str(file))
    if spec is None or spec.loader is None:
        raise ValueError("Cannot load reviewed source")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = mod.ModelNew().cuda().eval()
    return model


def execute(mode: str, result_root: Path):
    if mode not in ("reference", "candidate"):
        raise ValueError("Unrecognized worker mode")
    if not result_root.is_dir() or result_root.is_symlink():
        raise ValueError("Missing or symlinked output mount")
    import torch
    if not torch.cuda.is_available():
        raise ValueError("CUDA unavailable inside pinned image")
    selection = frozen_selection(Path("/work/selected-raw.jsonl"))
    model = candidate_model(torch, Path("/work/candidate.py")) if mode == "candidate" else None
    cases = []
    for i, row in enumerate(selection):
        line_no = ORIGINAL_LINES[i]
        x = trusted_input(torch, row)
        input_before = raw_tensor(torch, x)
        with torch.inference_mode():
            if mode == "reference":
                y = x*x + 2*x + 1
                observed_launches = None
            else:
                with trace_candidate() as launches:
                    y = model(x)
                observed_launches = len(launches)
        torch.cuda.synchronize()
        if (not isinstance(y, torch.Tensor) or y.ndim != 1
                or y.shape != x.shape or y.dtype != x.dtype
                or y.device != x.device or input_before != raw_tensor(torch, x)):
            raise ValueError("Output metadata mismatch or input mutation")
        if mode == "candidate" and observed_launches < 1:
            raise ValueError("No observed candidate-defined Triton launch")
        input_raw = raw_tensor(torch, x)
        output_raw = raw_tensor(torch, y)
        input_name = f"input-{line_no}.bin"
        output_name = f"output-{line_no}.bin"
        with (result_root / input_name).open("xb") as f:
            f.write(input_raw)
        with (result_root / output_name).open("xb") as f:
            f.write(output_raw)
        cases.append(dict(
            source_line_number=line_no, dtype=row["dtype"], n=row["n"],
            stride=row["stride"], seed=row["seed"], pattern="large",
            input_name=input_name, output_name=output_name,
            input_sha256=sha(input_raw), output_sha256=sha(output_raw),
            input_byte_length=len(input_raw), output_byte_length=len(output_raw),
            jit_launches=observed_launches,
        ))
    receipt = dict(version=VERSION, mode=mode, cases=cases,
        candidate_source_sha256=SOURCE_SHA if mode == "candidate" else None,
        selection_sha256=SELECTION_SHA,
        torch_version=str(torch.__version__), triton_version=__import__("triton").__version__,
        cuda_runtime=str(torch.version.cuda),
        gpu=torch.cuda.get_device_name(0),
        candidate_executed=mode=="candidate", benchmark_executed=False,
        training_eligible=False)
    with (result_root / "receipt.json").open("x") as f:
        json.dump(receipt, f, indent=2, allow_nan=False)
        f.write("\n")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("reference", "candidate"), required=True)
    args = p.parse_args()
    result = execute(args.mode, Path("/results"))
    print(json.dumps(dict(status="completed", mode=args.mode,
                          source_lines=[x["source_line_number"] for x in result["cases"]],
                          training_eligible=False), sort_keys=True))


if __name__ == "__main__":
    main()

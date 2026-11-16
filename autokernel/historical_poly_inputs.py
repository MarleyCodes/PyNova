"""Trusted-only reconstitution of six frozen historical polynomial inputs.

Selection: operator-verified first-three failed JSONL records per dtype/stride
stratum, already published in PyNova. Historical candidate code is NEVER
imported or executed. This is a new runtime reconstruction, not proof of
byte identity to the older Docker experiment (original input bytes not saved).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from .polynomial_crossed_probe import packed_cpu, tensor_sha, bit_hex, mark

VERSION = "pynova_historical_poly_input_reconstruction_v1"
SOURCE_SHA = "0cbdc0d34cf1212b0515ad2d7eb72885e0298e40d00cf44f926f5fc83dbe7d3e"
SELECTED_RAW_SHA = "669a3fe379db31e0171ecc483442ecd342ee45578b1d03ff38d43b1f65e90223"
CANDIDATE_SHA = "11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da"
ORIGINAL_FUZZ_GIT_BLOB = "7aad1e4dfd7c964d9ef9534690e93c25579a956e"
EXACT_ROWS = [
    (9, "bfloat16", 3, 257, 20261121),
    (24, "bfloat16", 3, 480181, 20261136),
    (32, "bfloat16", 3, 255, 20271127),
    (2465, "float16", 2, 508743, 21281843),
    (5927, "float16", 2, 569840, 22722857),
    (6739, "float16", 2, 184412, 23063091),
]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_bytes(path, maximum):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or symlinked evidence file: " + str(path))
    if path.stat().st_size > maximum:
        raise ValueError("Oversized evidence file: " + str(path))
    return path.read_bytes()


def load_selection(directory):
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError("Selection directory is symlinked")
    raw = file_bytes(directory / "selected-raw.jsonl", 100_000)
    meta = json.loads(file_bytes(directory / "selection.json", 100_000))
    if (meta.get("version") != "pynova_historical_fuzz_selection_v1"
            or meta.get("source_sha256") != SOURCE_SHA
            or meta.get("source_record_count") != 190896
            or meta.get("failure_counts") != {
                "bfloat16_stride3_large": 9556,
                "float16_stride2_large": 37}
            or meta.get("historical_candidate_sha256") != CANDIDATE_SHA
            or meta.get("candidate_executed") is not False
            or meta.get("training_eligible") is not False
            or meta.get("selected_raw_sha256") != SELECTED_RAW_SHA
            or sha(raw) != SELECTED_RAW_SHA):
        raise ValueError("Selection source or frozen identity changed")
    lines = raw.splitlines(keepends=True)
    if len(lines) != 6 or len(meta.get("selected", [])) != 6:
        raise ValueError("Expected exactly six historical failed JSON lines")
    selection = []
    for line, entry, expected in zip(lines, meta["selected"], EXACT_ROWS):
        line_no, dtype, stride, length, seed = expected
        if (entry.get("line_number") != line_no
                or sha(line) != entry.get("raw_line_sha256")
                or line[-1:] != b"\n"):
            raise ValueError("Historical source line hash or position changed")
        record = json.loads(line)
        if (record.get("status") != "failed"
                or record.get("kind") != "exploratory_fuzz"
                or record.get("version") != "pynova_poly_cudagraph_timeseries_v1"
                or record.get("exploratory_outside_trusted_contract") is not True
                or record.get("dtype") != dtype
                or record.get("stride") != stride
                or record.get("n") != length
                or record.get("seed") != seed
                or record.get("pattern") != "large"
                or any(record.get(k) != entry.get(k)
                       for k in ("dtype","stride","pattern","n","seed","error"))):
            raise ValueError("Six selected failure records are not the originals")
        selection.append((line_no, record, sha(line)))
    return selection, meta, raw


def error_anchors(error, n):
    # Indices of *reported maxima*, not the complete set of historical
    # mismatch coordinates (the old JSONL only retained an error summary).
    indices = [int(value) for value in re.findall(
        r"Greatest (?:absolute|relative) difference:[^\n]*?at index \((\d+),\)",
        error)]
    if not indices or any(i >= n or i < 0 for i in indices):
        raise ValueError("Missing or out-of-bounds historical reported error index")
    return list(dict.fromkeys(indices))


def make_input(torch, record, device):
    if record["pattern"] != "large":
        raise ValueError("Only frozen historical large pattern is supported")
    n, stride = record["n"], record["stride"]
    generator = torch.Generator(device="cpu").manual_seed(record["seed"])
    # EXACT operation order from original
    # training/native_overnight_bench.py (Git blob 7aad1e4d...):
    # CPU default float32 draw, conversion to target CUDA dtype, strided view,
    # then in-place multiplication in target dtype.
    storage = torch.randn(n * stride, generator=generator)
    x = storage.to(device=device, dtype=getattr(torch,record["dtype"]))[::stride]
    x.mul_(50)
    if (x.numel() != n or x.stride(0) != stride
            or x.dtype != getattr(torch,record["dtype"])
            or not bool(torch.isfinite(x).all())):
        raise ValueError("Reconstructed input violates historical record")
    return x


def case_run(torch, line_no, row, line_sha, device):
    x = make_input(torch,row,device)
    original_sha = tensor_sha(torch,x)
    indices = error_anchors(row["error"],row["n"])
    with torch.inference_mode():
        square=x*x
        double=2*x
        subtotal=square+double
        expected=subtotal+1
        float_x=x.float()
        proxy=(float_x*float_x+2*float_x+1).to(x.dtype)
        atol,rtol = ((0.05,0.01) if row["dtype"]=="bfloat16"
                      else (0.02,0.002))
        close = torch.isclose(expected,proxy,atol=atol,rtol=rtol,
                              equal_nan=True)
    if (expected.shape!=x.shape or expected.dtype!=x.dtype
            or proxy.dtype!=x.dtype or original_sha!=tensor_sha(torch,x)):
        raise ValueError("Reference input or metadata changed")
    # Capture reported historical greatest-abs and greatest-rel positions.
    # These may NOT correspond to any proxy-vs-reference discrepancies.
    packed={name:packed_cpu(torch, tensor)
            for name,tensor in (
                ("input",x),("square",square),("double",double),
                ("subtotal",subtotal),("eager",expected),("proxy",proxy))}
    anchors=[]
    for idx in indices:
        item={"historical_reported_index":idx,
              "x_bits":bit_hex(torch,packed["input"],idx)}
        for name in ("input","square","double","subtotal","eager","proxy"):
            item[name]=mark(packed[name][idx].item())
        item["trusted_proxy_within_tolerance"]=bool(close[idx].item())
        anchors.append(item)
    return {
        "source_line_number":line_no,"source_raw_line_sha256":line_sha,
        "source_error":row["error"],
        "dtype":row["dtype"],"stride":row["stride"],"n":row["n"],
        "seed":row["seed"],"pattern":row["pattern"],
        "original_historical_result":"failed_reported_candidate_comparison",
        "reconstruction_grade":"algorithm_seed_reconstructed_not_original_input_byte_verified",
        "reconstructed_input_sha256":original_sha,
        "trusted_eager_output_sha256":tensor_sha(torch,expected),
        "trusted_float32_proxy_output_sha256":tensor_sha(torch,proxy),
        "trusted_proxy_above_tolerance_elements":int((~close).sum().item()),
        "trusted_proxy_output_hash_differs":(
            tensor_sha(torch,expected)!=tensor_sha(torch,proxy)),
        "reported_historical_max_error_anchors":anchors,
        "historical_candidate_executed_now":False,
        "historical_candidate_mechanism_verified":False,
        "benchmark_executed":False,"training_eligible":False,
    }


def execute(selection, output, device="cuda"):
    from .polynomial_crossed_probe import read_frozen_spec
    selection=Path(selection)
    output=Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("Output exists; preserve evidence and select new version")
    selected, meta, raw = load_selection(selection)
    import torch
    if device not in ("cuda","cpu") or (device=="cuda" and not torch.cuda.is_available()):
        raise ValueError("GPU unavailable or unknown device")
    module_sha=sha(file_bytes(Path(__file__), 250_000))
    manifest={
        "version":VERSION,
        "original_full_fuzzer_sha256":SOURCE_SHA,
        "source_selected_sha256":SELECTED_RAW_SHA,
        "selected_source_lines":[r[0] for r in selected],
        "selection_sha256":sha(file_bytes(selection/"selection.json",100_000)),
        "historical_fuzzer_source_git_blob":ORIGINAL_FUZZ_GIT_BLOB,
        "historical_candidate_sha256":CANDIDATE_SHA,
        "historical_candidate_executed":False,
        "historical_original_input_bytes_available":False,
        "reconstructed_input_bytes_match_original":None,
        "comparison":"trusted eager versus trusted float32-rounding proxy only",
        "torch_version":str(torch.__version__),
        "torch_cuda_version":str(torch.version.cuda),
        "device":device,
        "gpu_name":torch.cuda.get_device_name(0) if device=="cuda" else None,
        "gpu_compute_capability":list(torch.cuda.get_device_capability(0))
          if device=="cuda" else None,
        "runner_sha256":module_sha,
        "cases":6,
        "training_eligible":False,"benchmarked":False,
    }
    output.mkdir(parents=True,exist_ok=False)
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    events=[]
    errors=[]
    with (output/"events.jsonl").open("x") as handle:
        for line_no, row, line_sha in selected:
            try:
                event=case_run(torch,line_no,row,line_sha,device)
                event["status"]="trusted_input_reconstruction_complete"
            except (RuntimeError,ValueError,TypeError,AssertionError) as exc:
                event={
                    "source_line_number":line_no,
                    "source_raw_line_sha256":line_sha,
                    "status":"trusted_reconstruction_infrastructure_failure",
                    "error_type":type(exc).__name__,
                    "error":str(exc)[:2000],
                    "historical_candidate_executed_now":False,
                    "training_eligible":False,
                }
                errors.append(line_no)
            events.append(event)
            handle.write(json.dumps(event,sort_keys=True,allow_nan=False)+"\n")
            handle.flush()
    summary={
        "version":VERSION,
        "selected_cases":6,
        "trusted_reconstructions_completed":6-len(errors),
        "trusted_reconstruction_infrastructure_failures":len(errors),
        "error_source_lines":errors,
        "trusted_proxy_above_tolerance_elements_total":sum(
            item.get("trusted_proxy_above_tolerance_elements",0)
            for item in events),
        "source_selection_sha256":SELECTED_RAW_SHA,
        "manifest_sha256":sha((output/"manifest.json").read_bytes()),
        "events_sha256":sha((output/"events.jsonl").read_bytes()),
        "status":"trusted_six_input_reconstruction_completed" if not errors
                 else "trusted_reconstruction_needs_review",
        "historical_candidate_executed":False,
        "reproduction_of_historical_candidate_failures":False,
        "training_eligible":False,
    }
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args(argv)
    result=execute(args.selection,args.output,args.device)
    print(json.dumps(result,indent=2))
    return 0 if result["trusted_reconstruction_infrastructure_failures"]==0 else 1


if __name__=="__main__":
    raise SystemExit(main())

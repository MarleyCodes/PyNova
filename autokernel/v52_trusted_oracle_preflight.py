"""V52 trusted-only source-contract draft preflight.

Does not import/exec any original source text or candidate. A handwritten trusted
oracle interprets *only* four pinned task IDs. Input materialization uses only
fixed fixture labels; the zipped source packet is verified as inert bytes.
The preflight does not certify a future generated kernel or authorize training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import stat
import zipfile

SCHEMA = "pynova_v52_trusted_source_contract_draft_v1"
PACKET_SHA = "3be9450d01f10633d38d5b8ddadb0af6e60b2cdc0439476edc829a537352a70e"
MANIFEST_SHA = "e01075ce958740ae517df664e4d7e009a8a756832d773e72d7435d4da10f76d1"
SELECTION_SHA = "1751ab45790a1eed6669011cb403433082c2fc28ce10e145b7f1ad0d0ffb2835"
DRAFT_CONTRACT_SHA = "8921d89088b88b5a17c5d8488febbb1d53f6bae653df08d1bb4b0d5dc04e1ec8"
TRUSTED_SOURCES = {
    "drkernel:6016": "a2bba6d09b34b8f7699a1595b5bd87c7def8113e4f411c5a08d476cabf7b76b9",
    "drkernel:8430": "8264bd9606002b4b86aeea5cba961121a877fdb5ea43ee616f37e73e7d50d793",
    "drkernel:7968": "81e4b52d4eeece4c8616029c5ca6c7512d2e6afcef3824856b1a68ba35f4689f",
    "drkernel:270": "f52f050f2cec2dab7260d1da2119766010f47b3c72b6fd8b75ab79a64d78799f",
}
ARGS = {
    "drkernel:6016": [],
    "drkernel:8430": [0.5, 0.0],
    "drkernel:7968": [128, 0.5, 0.8],
    "drkernel:270": [128],
}
ALLOWED_DTYPES = {"float32", "float16", "bfloat16"}
ALLOWED_LAYOUTS = {"contiguous", "last_stride2"}
ALLOWED_PATTERNS = {"normal", "threshold_edges", "nonfinite", "extreme"}
MAX_FILE_BYTES = 2 * 1024 * 1024


def sha(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def strict_read(path: Path, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > max_bytes:
        raise ValueError(f"Missing, symlinked or oversized file: {path}")
    return path.read_bytes()


def load_contract(path: Path):
    raw = strict_read(path)
    spec = json.loads(raw)
    if (not isinstance(spec, dict) or spec.get("schema_version") != SCHEMA
            or spec.get("review_state") != "draft_before_independent_gpu_preflight"
            or spec.get("task_selection_sha256") != SELECTION_SHA
            or spec.get("source_packet_manifest_sha256") != MANIFEST_SHA
            or spec.get("source_packet_archive_sha256") != PACKET_SHA
            or any(spec.get(k) is not False for k in
                   ("source_execution", "candidate_execution", "performance_benchmark", "training_eligible"))
            or not isinstance(spec.get("tasks"), list)
            or len(spec["tasks"]) != len(TRUSTED_SOURCES)):
        raise ValueError("Trusted source-contract provenance or review status mismatch")
    found = set()
    case_ids = set()
    for task in spec["tasks"]:
        if not isinstance(task, dict):
            raise ValueError("Invalid task record")
        uid = task.get("task_id")
        if (uid not in TRUSTED_SOURCES or uid in found
                or task.get("original_split") != "train"
                or task.get("source_reference_sha256") != TRUSTED_SOURCES[uid]
                or task.get("constructor_args") != ARGS[uid]
                or task.get("output_dtype") != ("bool" if uid == "drkernel:7968" else "input")
                or task.get("output_shape") != "same_as_input"
                or not isinstance(task.get("cases"), list)
                or len(task["cases"]) != 16):
            raise ValueError("Task contract missing, modified or non-unique")
        found.add(uid)
        for n, case in enumerate(task["cases"], 1):
            if not isinstance(case, dict):
                raise ValueError("Malformed case")
            cid = case.get("case_id")
            shape = case.get("shape")
            seed = case.get("seed")
            if (cid != f'{uid.split(":")[1]}-{n:02d}' or cid in case_ids
                    or case.get("dtype") not in ALLOWED_DTYPES
                    or case.get("layout") not in ALLOWED_LAYOUTS
                    or case.get("pattern") not in ALLOWED_PATTERNS
                    or not isinstance(shape, list) or len(shape) > 4
                    or any(type(v) is not int or not (0 <= v <= 2048) for v in shape)
                    or type(seed) is not int or seed != 520260 + (list(TRUSTED_SOURCES).index(uid))*100+n
                    or (case["layout"] == "last_stride2" and not shape)):
                raise ValueError(f"Malformed or reseeded case: {cid}")
            case_ids.add(cid)
    if found != set(TRUSTED_SOURCES) or len(case_ids) != spec.get("num_cases") or len(case_ids) != 64:
        raise ValueError("Missing pinned tasks or case count")
    return spec, sha(raw)


def verify_packet(path: Path, spec: dict):
    raw = strict_read(path, max_bytes=4 * 1024 * 1024)
    if sha(raw) != PACKET_SHA:
        raise ValueError("Source packet archive SHA-256 mismatch")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or len(names) != 15:
            raise ValueError("Source packet contains duplicate or missing members")
        expected = {"v52/manifest.json", "v52/selection.json", "v52/contract-review-notes.md"}
        expected |= {f"v52/reference-drkernel-{uid.split(':')[1]}.txt"
                     for uid in ("drkernel:1317", "drkernel:2285", "drkernel:2440",
                                 "drkernel:270", "drkernel:3048", "drkernel:584",
                                 "drkernel:6016", "drkernel:692", "drkernel:7968",
                                 "drkernel:8150", "drkernel:8430", "drkernel:8806")}
        if set(names) != expected or archive.testzip() is not None:
            raise ValueError("Unexpected packet members or ZIP integrity failure")
        if any(stat.S_ISLNK(info.external_attr >> 16) or info.file_size > MAX_FILE_BYTES
               for info in archive.infolist()):
            raise ValueError("Symlink or oversized ZIP member")
        manifest_raw = archive.read("v52/manifest.json")
        selection_raw = archive.read("v52/selection.json")
        if sha(manifest_raw) != MANIFEST_SHA or sha(selection_raw) != SELECTION_SHA:
            raise ValueError("Source packet manifest or selection changed")
        manifest = json.loads(manifest_raw)
        selection = json.loads(selection_raw)
        if (manifest.get("selection_sha256") != SELECTION_SHA
                or manifest.get("n_tasks") != 12 or selection.get("n_tasks") != 12
                or manifest.get("source_executed") is not False
                or manifest.get("candidate_executed") is not False
                or manifest.get("training_eligible") is not False
                or selection.get("training_eligible") is not False):
            raise ValueError("Source packet metadata not source-only")
        selected = {row["task_id"]: row for row in selection["tasks"]}
        sources = {row["task_id"]: row for row in manifest["tasks"]}
        if len(selected) != 12 or len(sources) != 12 or selected.keys() != sources.keys():
            raise ValueError("Missing source identities in packet")
        for uid, item in sources.items():
            original = selected[uid]
            for field in ("task_id", "task_group_id", "quartile", "prompt_chars", "reference_sha256"):
                if item.get(field) != original.get(field):
                    raise ValueError("Manifest/selection task metadata diverged")
            if (item.get("split") != "train" or item.get("training_eligible") is not False
                    or item.get("source_file") != f"reference-drkernel-{uid.split(':')[1]}.txt"):
                raise ValueError("Unexpected source identity")
            if sha(archive.read("v52/" + item["source_file"])) != item.get("reference_sha256"):
                raise ValueError("Source text digest mismatch")
        if any(sources[uid]["source_sha256"] != TRUSTED_SOURCES[uid] for uid in TRUSTED_SOURCES):
            raise ValueError("Frozen task source differs from trusted spec")
    return sha(raw)


def make_input(torch, case, device):
    dtype = getattr(torch, case["dtype"])
    shape = case["shape"]
    gen = torch.Generator(device="cpu").manual_seed(case["seed"])
    pattern = case["pattern"]
    if pattern == "normal":
        base = torch.randn(shape, generator=gen, dtype=torch.float32)
    else:
        tables = {
            "threshold_edges": [-3.0, -1.0, -0.8, -0.5, -0.499, -0.0, 0.0, 0.499,
                                0.5, 0.50048828125, 0.799, 0.8, 0.80048828125, 1.0, 2.0],
            "nonfinite": [float("nan"), float("inf"), float("-inf"), 0.0, -0.0,
                          0.5, -0.5, 0.8, 0.8001, 0.4999, 0.1, -1.0, 1.0],
            "extreme": [1000.0, -1000.0, 50.0, -50.0, 12.0, -12.0,
                        1e-4, -1e-4, 1.0, -1.0, 0.8, 0.5, -0.0],
        }
        table = torch.tensor(tables[pattern], dtype=torch.float32)
        n = math.prod(shape)
        base = table.repeat((n+table.numel()-1)//table.numel())[:n].reshape(shape)
    base = base.to(dtype=dtype, device=device)
    if case["layout"] == "last_stride2":
        expanded = torch.empty((*shape[:-1], shape[-1]*2), dtype=dtype, device=device)
        x = expanded[..., ::2]
        x.copy_(base)
        if x.stride(-1) != 2:
            raise ValueError("Failed to construct stride2 tensor")
        return x
    return base


def trusted_forward(torch, uid, x):
    """Only handwritten trusted PyTorch operations; never import source packet."""
    if uid == "drkernel:6016":
        intermediate = torch.tanh(x)
        return torch.tanh(intermediate)
    if uid == "drkernel:8430":
        sub_value, threshold = ARGS[uid]
        z = torch.sub(x, sub_value)
        return torch.where(z > threshold, z, torch.zeros_like(z))
    if uid == "drkernel:7968":
        _, lower, upper = ARGS[uid]
        z = torch.clamp_min(x, lower)
        return torch.logical_and(z > lower, z < upper)
    if uid == "drkernel:270":
        z = torch.nn.functional.gelu(x, approximate="none")
        return torch.relu(z)
    raise ValueError("Untrusted or unsupported task ID")


def tensor_sha(torch, t):
    """Hash logical dtype-preserving bytes even for singleton strided FP16."""
    flattened = t.detach().reshape(-1)
    packed = torch.empty((t.numel(),), dtype=t.dtype, device="cpu")
    packed.copy_(flattened)
    return sha(bytes(packed.view(torch.uint8).tolist()))


def run_one(torch, task, case, device):
    uid = task["task_id"]
    x = make_input(torch, case, device)
    before = tensor_sha(torch, x)
    with torch.inference_mode():
        output = trusted_forward(torch, uid, x)
        again = trusted_forward(torch, uid, x)
        if device == "cuda":
            torch.cuda.synchronize()
    if not isinstance(output, torch.Tensor) or output.device.type != device:
        raise ValueError("Unexpected trusted output type/device")
    expected_dtype = torch.bool if uid == "drkernel:7968" else x.dtype
    if output.dtype != expected_dtype or list(output.shape) != list(x.shape):
        raise ValueError("Trusted output dtype or shape mismatch")
    if before != tensor_sha(torch, x):
        raise ValueError("Trusted source mutated input")
    torch.testing.assert_close(output, again, atol=0, rtol=0, equal_nan=True)
    if output.dtype != torch.bool and case["pattern"] == "nonfinite":
        # Numerical/nonfinite behavior is recorded verbatim, not guessed or excluded.
        pass
    return {
        "task_id": uid, "case_id": case["case_id"], "status": "trusted_oracle_passed",
        "dtype": case["dtype"], "layout": case["layout"],
        "shape": case["shape"], "input_stride": list(x.stride()),
        "input_sha256": before, "output_dtype": str(output.dtype),
        "output_shape": list(output.shape), "output_sha256": tensor_sha(torch, output),
        "output_nan_count": int(torch.isnan(output).sum().item()) if output.is_floating_point() else 0,
        "output_posinf_count": int(torch.isposinf(output).sum().item()) if output.is_floating_point() else 0,
        "output_neginf_count": int(torch.isneginf(output).sum().item()) if output.is_floating_point() else 0,
        "input_mutated": False, "candidate_executed": False,
        "benchmark_executed": False, "training_eligible": False,
    }


def preflight(spec_path, packet_path, output_dir, device):
    if device not in ("cpu", "cuda"):
        raise ValueError("Device must be cpu or cuda")
    output_dir = Path(output_dir)
    if output_dir.exists() or output_dir.is_symlink() or not output_dir.parent.is_dir():
        raise ValueError("Choose a new output directory under an existing parent")
    spec, contract_sha = load_contract(spec_path)
    if contract_sha != DRAFT_CONTRACT_SHA:
        raise ValueError("Draft contract SHA-256 drift; create a reviewed version instead")
    packet_sha = verify_packet(packet_path, spec)
    # Import trusted PyTorch only after provenance checks.
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no GPU execution attempted")
    version = torch.__version__
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else None
    cc = list(torch.cuda.get_device_capability(0)) if device == "cuda" else None
    events = []
    for task in spec["tasks"]:
        for case in task["cases"]:
            try:
                events.append(run_one(torch, task, case, device))
            except Exception as exc:
                events.append({
                    "task_id": task["task_id"], "case_id": case["case_id"],
                    "status": "trusted_oracle_failed", "error_type": type(exc).__name__,
                    "error": str(exc)[:500], "candidate_executed": False,
                    "training_eligible": False,
                })
    manifest = {
        "schema_version": "pynova_v52_oracle_preflight_draft_v1",
        "contract_sha256": contract_sha,
        "selection_sha256": SELECTION_SHA,
        "source_packet_sha256": packet_sha,
        "torch_version": version, "device": device,
        "gpu_name": gpu, "gpu_compute_capability": cc,
        "total_cases": len(events), "source_code_executed": False,
        "candidate_executed": False, "benchmark_executed": False,
        "training_eligible": False,
    }
    counts = Counter(e["status"] for e in events)
    if len(events) != 64:
        raise ValueError("Trusted case total unexpectedly changed")
    output_dir.mkdir()
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    events_bytes = "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in events).encode()
    (output_dir / "manifest.json").write_bytes(manifest_bytes)
    (output_dir / "events.jsonl").write_bytes(events_bytes)
    summary = {
        "schema_version": "pynova_v52_oracle_preflight_draft_summary_v1",
        "manifest_sha256": sha(manifest_bytes), "events_sha256": sha(events_bytes),
        "contract_sha256": contract_sha, "total_cases": len(events),
        "trusted_oracle_passed": counts.get("trusted_oracle_passed", 0),
        "trusted_oracle_failed": counts.get("trusted_oracle_failed", 0),
        "source_executed": False, "candidate_executed": False,
        "benchmark_executed": False, "training_eligible": False,
        "contract_frozen": False,
        "status": "review_required_not_authorized_for_candidate_execution",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contracts", type=Path, required=True)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = preflight(args.contracts, args.packet, args.output_dir, args.device)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["trusted_oracle_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

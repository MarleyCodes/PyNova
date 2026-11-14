"""Trusted-only 48-case CUDA preflight for frozen A/B task contracts.

NEVER imports upstream reference or generated ModelNew responses. It exercises
only handwritten trusted reference classes and PyTorch operators, preserving
per-fixture provenance and state. No candidate approval, performance claim,
SFT training label or Docker execution is created.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from .ab_pilot_semantics import (
    load_spec, make_inputs, trusted_instance,
)

def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor_digest(torch, t):
    """Hash logical tensor values as native dtype bytes in row-major order.

    PyTorch treats length-one strided views as contiguous even if their
    element stride is not one; reshape(...).contiguous() may preserve that
    stride. view(uint8) then fails for float16/bfloat16. Copy to new explicitly
    packed 1-D CPU storage BEFORE reinterpreting bytes. No dtype conversion.
    """
    source = t.detach().reshape(-1)
    packed = torch.empty((t.numel(),), dtype=t.dtype, device="cpu")
    packed.copy_(source, non_blocking=False)
    value = packed.view(torch.uint8)
    return sha(bytes(value.tolist()))


def tensor_brief(torch, t):
    return dict(shape=list(t.shape),dtype=str(t.dtype),stride=list(t.stride()),
                sha256=tensor_digest(torch,t),
                values_first_16=t.detach().contiguous().reshape(-1)[:16].float().cpu().tolist())


def run_one(torch, task, case, device):
    task_id = task["task_id"]
    inputs = make_inputs(torch,task_id,case,device)
    originals = [x.clone(memory_format=torch.preserve_format) for x in inputs]
    model = trusted_instance(torch,task_id,case,device)
    state_before = {name: tensor_digest(torch,v)
                    for name,v in model.state_dict().items()}
    with torch.inference_mode():
        result = model(*inputs)
        if device == "cuda":
            torch.cuda.synchronize()
    if not isinstance(result,torch.Tensor) or result.device.type != device:
        raise ValueError("Trusted oracle returned non-tensor or wrong device")
    if result.dtype != getattr(torch,case["dtype"]):
        raise ValueError("Trusted oracle output dtype mismatch")
    if task_id == "drkernel:5026":
        expected_shape=[case["x_length"],case["y_length"]]
    elif task_id == "drkernel:2605":
        b,m,n = case["shape"]
        expected_shape=[m,b,n]
    elif task_id == "drkernel:7202":
        expected_shape=case["shape"][:-1]+[case["out_features"]]
    else:
        expected_shape=case["shape"]
    if list(result.shape) != expected_shape:
        raise ValueError("Trusted oracle output shape mismatch")
    if any(not torch.isfinite(x).all().item() for x in inputs):
        raise ValueError("Nonfinite trusted input")
    if not torch.isfinite(result).all().item():
        raise ValueError("Nonfinite trusted output")
    for current,original in zip(inputs,originals):
        if tensor_digest(torch,current) != tensor_digest(torch,original):
            raise ValueError("Trusted reference mutated input")

    # Cross-check independent oracle formulations for first two tasks.
    # Deliberately do not import the upstream Model object.
    if task_id == "drkernel:5026":
        ref = torch.max(*torch.meshgrid(inputs[0],inputs[1],indexing="ij"))
        if not torch.equal(result,ref):
            raise ValueError("Trusted broadcast oracle differs from PyTorch meshgrid max")
    if task_id == "drkernel:2605":
        ref = torch.triu(inputs[0]).transpose(0,1)
        if not torch.equal(result,ref):
            raise ValueError("Trusted mask oracle differs from torch.triu")

    state_after = {name: tensor_digest(torch,v)
                   for name,v in model.state_dict().items()}
    if task_id != "drkernel:1202" and state_before != state_after:
        raise ValueError("Unexpected state mutation in trusted reference")
    if task_id == "drkernel:1202" and case["mode"] == "eval" and state_before != state_after:
        raise ValueError("Unexpected eval-mode state mutation")
    if task_id == "drkernel:1202":
        expected_names = (
            {"instance_norm.weight","instance_norm.bias"}
            if case["affine"] else set())
        if case["track_running_stats"]:
            expected_names |= {
                "instance_norm.running_mean","instance_norm.running_var",
                "instance_norm.num_batches_tracked"
            }
        if set(state_after) != expected_names:
            raise ValueError("Trusted InstanceNorm state keys differ from specification")

    return dict(task_id=task_id,case_id=case["case_id"],status="trusted_oracle_passed",
        dtype=case["dtype"],mode=case.get("mode","eval"),
        inputs=[tensor_brief(torch,x) for x in inputs],
        output=tensor_brief(torch,result),
        state_before_sha256=state_before,state_after_sha256=state_after,
        candidate_executed=False,benchmark_executed=False,
        original_source_imported=False,training_eligible=False)


def execute(contracts, output, device="cuda"):
    """Run trusted components only. Save all case outcomes, including failures."""
    output=Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("Output directory already exists; refuse overwrite")
    import torch
    if device not in ("cuda","cpu"):
        raise ValueError("Unsupported device")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    spec_path=Path(contracts)
    source=spec_path.read_bytes()
    spec=load_spec(spec_path)
    output.mkdir(parents=True,exist_ok=False)
    manifest=dict(version="pynova_ab_trusted_oracle_preflight_v1",
        contract_sha256=sha(source),selection_sha256=spec["experiment_selection_sha256"],
        torch_version=torch.__version__,device=device,
        gpu_name=torch.cuda.get_device_name(0) if device=="cuda" else None,
        gpu_cc=list(torch.cuda.get_device_capability(0)) if device=="cuda" else None,
        raw_untrusted_candidate_executed=False,model_generation=False,
        benchmark_executed=False,training_eligible=False,
        total_cases=sum(len(t["cases"]) for t in spec["tasks"]))
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    errors=0
    events_path=output/"events.jsonl"
    with events_path.open("x",encoding="utf-8") as f:
        for task in spec["tasks"]:
            for case in task["cases"]:
                try:
                    row=run_one(torch,task,case,device)
                except (RuntimeError,ValueError,TypeError,AssertionError) as error:
                    errors+=1
                    row=dict(task_id=task["task_id"],case_id=case["case_id"],
                        status="trusted_oracle_preflight_failed",
                        error_type=type(error).__name__,error=str(error)[:2000],
                        fixture=case, candidate_executed=False,
                        training_eligible=False)
                f.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
                f.flush()
    final=dict(version=manifest["version"],total_cases=manifest["total_cases"],
        trusted_oracle_passed=manifest["total_cases"]-errors,
        trusted_oracle_failed=errors,
        manifest_sha256=sha((output/"manifest.json").read_bytes()),
        events_sha256=sha(events_path.read_bytes()),
        raw_candidate_executed=False,
        benchmark_executed=False,
        training_eligible=False,
        status="trusted_only_passed" if errors==0 else "trusted_oracle_needs_review")
    (output/"summary.json").write_text(json.dumps(final,indent=2)+"\n")
    return final


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contracts",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=p.parse_args(argv)
    report=execute(args.contracts,args.output,args.device)
    print(json.dumps(report,indent=2))
    return 0 if report["trusted_oracle_failed"]==0 else 1


if __name__=="__main__":
    raise SystemExit(main())

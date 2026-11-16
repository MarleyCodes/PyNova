"""Bounded trusted-only polynomial dtype × stride numerical hypothesis probe.

No untrusted model/candidate code is loaded, imported, JIT compiled or timed.
This compares eager staged PyTorch arithmetic against a trusted one-cast
float32 arithmetic *proxy* on the same exact finite inputs. A proxy mismatch
is NOT an observed candidate correctness failure or causal proof.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


VERSION = "pynova_polynomial_crossed_numeric_probe_v1"
EXPECTED_SELECTION_CANDIDATE_SHA = "11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da"
BOUNDARY = (-258.0, -256.5, -256.25, -256.0, -255.75, -255.5,
            -254.5, -1.0, 0.0, 1.0, 254.5, 255.5, 255.75, 256.0,
            256.25, 256.5, 258.0)


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def check_file(path: Path, limit: int = 100000):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError("Missing, symlinked or oversized input: " + str(path))
    return path.read_bytes()


def read_frozen_spec(path: Path):
    raw = check_file(path)
    data = json.loads(raw)
    if (data.get("version") != VERSION
            or data.get("historical_candidate_sha256") != EXPECTED_SELECTION_CANDIDATE_SHA
            or data.get("source_execution_allowed") is not False
            or data.get("benchmark_enabled") is not False
            or data.get("dtypes") != ["float32", "float16", "bfloat16"]
            or data.get("strides") != [1, 2, 3]
            or data.get("patterns") != ["random", "large50", "overflow_boundary"]
            or data.get("sizes") != [257, 1023, 4097]
            or data.get("expected_case_count") != 81):
        raise ValueError("Unexpected frozen polynomial regression design")
    return data, raw


def cases(spec):
    for di, dtype in enumerate(spec["dtypes"]):
        for si, stride in enumerate(spec["strides"]):
            for pi, pattern in enumerate(spec["patterns"]):
                for ni, n in enumerate(spec["sizes"]):
                    yield dict(id=f"poly-{di}-{si}-{pi}-{ni}", dtype=dtype,
                        stride=stride, pattern=pattern, n=n,
                        seed=spec["seed_base"]+10000*di+1000*si+100*pi+ni,
                        atol=spec["tolerances"][dtype]["atol"],
                        rtol=spec["tolerances"][dtype]["rtol"])


def packed_cpu(torch, tensor):
    """Return packed 1-D tensor of same dtype; no dtype conversions."""
    raw = tensor.detach().reshape(-1)
    target = torch.empty((tensor.numel(),), dtype=tensor.dtype, device="cpu")
    target.copy_(raw, non_blocking=False)
    return target


def tensor_sha(torch, tensor):
    packed = packed_cpu(torch, tensor)
    return digest(bytes(packed.view(torch.uint8).tolist()))


def input_fixture(torch, case, device):
    g = torch.Generator(device="cpu")
    g.manual_seed(case["seed"])
    n, stride = case["n"], case["stride"]
    raw = torch.randn(n*stride, generator=g, dtype=torch.float32)
    # The original fuzzer converted to target dtype BEFORE slicing.
    view = raw.to(device=device, dtype=getattr(torch, case["dtype"]))[::stride]
    if case["pattern"] == "large50":
        view.mul_(50)
    elif case["pattern"] == "overflow_boundary":
        repeated = (list(BOUNDARY) * ((n+len(BOUNDARY)-1)//len(BOUNDARY)))[:n]
        values = torch.tensor(repeated, dtype=torch.float32, device=device)
        view.copy_(values.to(dtype=view.dtype))
    elif case["pattern"] != "random":
        raise ValueError("Unexpected frozen input pattern")
    if view.numel() != n or view.ndim != 1 or view.stride(0) != stride:
        raise ValueError("Incorrect dtype/stride-crossed fixture")
    if not bool(torch.isfinite(view).all()):
        raise ValueError("Nonfinite input outside frozen finite-input design")
    return view


def mark(value):
    """Always serialize numerical values as strings: nonfinite JSON forbidden."""
    value = float(value)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    return repr(value)


def bit_hex(torch, packed, index):
    dtype = packed.dtype
    if dtype in (torch.float16, torch.bfloat16):
        val = int(packed.view(torch.int16)[index].item()) & 0xffff
        return f"{val:04x}"
    if dtype == torch.float32:
        val = int(packed.view(torch.int32)[index].item()) & 0xffffffff
        return f"{val:08x}"
    raise ValueError("Unexpected dtype for raw bits")


def classify(reference, proxy):
    if math.isfinite(reference) and math.isfinite(proxy):
        return "finite_tolerance_difference"
    if math.isnan(reference) or math.isnan(proxy):
        return "nonfinite_nan_difference"
    if math.isinf(reference) and math.isinf(proxy):
        return "nonfinite_infinity_sign_difference"
    return "finite_nonfinite_disagreement"


def evaluate_case(torch, case, device):
    x = input_fixture(torch, case, device)
    before = tensor_sha(torch, x)
    with torch.inference_mode():
        # Original source's eager operator ordering. Each tensor expression
        # creates a target-dtype intermediate. Do not simplify algebraically.
        square = x * x
        twice = 2 * x
        subtotal = square + twice
        eager = subtotal + 1
        # Rounding hypothesis probe only, not actual Triton ModelNew.
        xf = x.float()
        single_round = (xf * xf + 2 * xf + 1).to(x.dtype)
        close = torch.isclose(eager, single_round,
                              atol=case["atol"], rtol=case["rtol"],
                              equal_nan=True)
    if not (eager.shape == x.shape == single_round.shape
            and eager.dtype == x.dtype == single_round.dtype
            and eager.device == x.device == single_round.device
            and before == tensor_sha(torch, x)):
        raise ValueError("Trusted polynomial metadata or input mutation failure")
    indices = (~close).nonzero().reshape(-1).to(device="cpu").tolist()
    if len(indices) > case["n"]:
        raise ValueError("Mismatch count exceeds declared case size")

    # Transfer full logical sequences once; exact mismatching input, all
    # rounded intermediates, result and proxy are saved for every mismatch.
    cpu = {name: packed_cpu(torch, value)
           for name, value in (("x", x), ("square", square),
               ("twice", twice), ("subtotal", subtotal),
               ("eager", eager), ("single_round", single_round))}
    mismatches = []
    for idx in indices:
        exp = float(cpu["eager"][idx].item())
        got = float(cpu["single_round"][idx].item())
        diff = abs(got-exp) if math.isfinite(got) and math.isfinite(exp) else None
        row = dict(case_id=case["id"], index=int(idx),
            category=classify(exp,got),
            x_value=mark(cpu["x"][idx].item()),
            x_bits=bit_hex(torch,cpu["x"],idx),
            x_squared_rounded=mark(cpu["square"][idx].item()),
            doubled_rounded=mark(cpu["twice"][idx].item()),
            subtotal_rounded=mark(cpu["subtotal"][idx].item()),
            eager_result=mark(exp),
            single_round_proxy=mark(got),
            absolute_difference=mark(diff) if diff is not None else None,
            atol=case["atol"],rtol=case["rtol"])
        mismatches.append(row)
    categories = Counter(m["category"] for m in mismatches)
    record = dict(
        **case,status="trusted_probe_compared",
        reference="eager_staged_input_dtype",
        comparison="single_float32_then_cast_proxy",
        input_shape=list(x.shape), input_strides=list(x.stride()),
        input_sha256=before, eager_output_sha256=tensor_sha(torch,eager),
        single_round_output_sha256=tensor_sha(torch,single_round),
        mismatch_count=len(mismatches),
        categories=dict(sorted(categories.items())),
        every_mismatch_saved=True, candidate_executed=False,
        candidate_numerically_failed=False, benchmark_executed=False,
        training_eligible=False)
    return record,mismatches


def execute(spec_path, output, device="cuda"):
    spec_path, output = Path(spec_path), Path(output)
    spec, raw_spec = read_frozen_spec(spec_path)
    if output.exists() or output.is_symlink():
        raise ValueError("Output exists; preserve immutable evidence and use a new version")
    import torch
    if device not in ("cuda","cpu") or (device=="cuda" and not torch.cuda.is_available()):
        raise ValueError("Unsupported/unavailable execution device")
    root = Path(__file__)
    runner_sha = digest(check_file(root, 200000))
    designed = list(cases(spec))
    if len(designed) != spec["expected_case_count"] or len({x["id"] for x in designed})!=81:
        raise ValueError("Incorrect frozen factorial design")
    output.mkdir(parents=True,exist_ok=False)
    (output/"spec.json").write_bytes(raw_spec)
    manifest=dict(version=VERSION,study="trusted_only_numerical_semantics",
        reference_sha256=spec["historical_reference_sha256"],
        historical_candidate_sha256=spec["historical_candidate_sha256"],
        actual_candidate_executed=False,model_changed=False,
        run_module_sha256=runner_sha,spec_sha256=digest(raw_spec),
        device=device, torch_version=str(torch.__version__),
        cuda_runtime_version=str(torch.version.cuda),
        gpu_name=torch.cuda.get_device_name(0) if device=="cuda" else None,
        gpu_cc=list(torch.cuda.get_device_capability(0)) if device=="cuda" else None,
        design_count=len(designed), timing_method=None,
        hidden_input_scope="new post-candidate-selection seeds; frozen in spec",
        inference_claim=False, training_eligible=False,
        comparison_scope="staged eager reference vs trusted one-round proxy; not candidate correctness")
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    n_ok, n_error, n_mismatch=0,0,0
    category_counts=Counter()
    with (output/"events.jsonl").open("x") as events, \
         (output/"mismatches.jsonl").open("x") as raw_mismatches:
        for case in designed:
            try:
                record, bad = evaluate_case(torch,case,device)
                n_ok+=1
                n_mismatch+=len(bad)
                category_counts.update(record["categories"])
                for row in bad:
                    raw_mismatches.write(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
            except (ValueError,RuntimeError,TypeError,AssertionError) as error:
                n_error+=1
                record=dict(**case,status="trusted_probe_infrastructure_failure",
                    error_type=type(error).__name__,error_message=str(error)[:1200],
                    candidate_executed=False,training_eligible=False)
            events.write(json.dumps(record,sort_keys=True,allow_nan=False)+"\n")
            events.flush()
            raw_mismatches.flush()
    summary=dict(version=VERSION,design_cases=81,completed=n_ok,
        infrastructure_failures=n_error, total_proxy_mismatching_elements=n_mismatch,
        categories=dict(sorted(category_counts.items())),
        all_mismatching_values_saved=n_error==0,
        spec_sha256=digest(raw_spec),
        manifest_sha256=digest((output/"manifest.json").read_bytes()),
        events_sha256=digest((output/"events.jsonl").read_bytes()),
        mismatches_sha256=digest((output/"mismatches.jsonl").read_bytes()),
        experiment_status=("trusted_probe_complete" if n_error==0
                           else "trusted_probe_requires_infrastructure_review"),
        historical_candidate_executed=False,
        proof_of_candidate_rounding_mechanism=False,
        benchmark_executed=False,optimization_eligible=False,
        training_eligible=False)
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=p.parse_args(argv)
    result=execute(args.spec,args.output,args.device)
    print(json.dumps(result,indent=2))
    return 0 if result["infrastructure_failures"]==0 else 1


if __name__=="__main__":
    raise SystemExit(main())

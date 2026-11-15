"""CPU-only trusted-operation checks for frozen crossed polynomial numeric probe."""
import json
from pathlib import Path

import pytest
import torch

from autokernel.polynomial_crossed_probe import (
    read_frozen_spec, cases, input_fixture, evaluate_case, execute, digest,
)

SPEC=Path(__file__).resolve().parents[1]/"docs/research/polynomial-crossed-v1/spec.json"


def frozen_cases():
    spec,_=read_frozen_spec(SPEC)
    return list(cases(spec))


def test_full_dtype_stride_pattern_size_cross_and_fixed_seeds():
    rows=frozen_cases()
    assert len(rows)==81
    assert len({(r["dtype"],r["stride"],r["pattern"],r["n"])
                for r in rows})==81
    assert len({r["seed"] for r in rows})==81
    assert {r["dtype"] for r in rows}=={"float32","float16","bfloat16"}
    assert {r["stride"] for r in rows}=={1,2,3}
    assert {r["pattern"] for r in rows}=={
        "random","large50","overflow_boundary"}
    assert {r["n"] for r in rows}=={257,1023,4097}


@pytest.mark.parametrize("dtype",["float32","float16","bfloat16"])
@pytest.mark.parametrize("stride",[1,2,3])
def test_trusted_inputs_preserve_dtype_stride_and_determinism(dtype,stride):
    row=next(r for r in frozen_cases()
             if (r["dtype"],r["stride"],r["pattern"],r["n"])==
             (dtype,stride,"large50",257))
    x=input_fixture(torch,row,"cpu")
    y=input_fixture(torch,row,"cpu")
    assert x.dtype==getattr(torch,dtype)
    assert x.stride()==(stride,)
    assert x.numel()==257
    assert torch.equal(x,y)
    assert torch.isfinite(x).all()


def test_independent_operation_order_produces_expected_half_overflow_disagreement():
    row=next(r for r in frozen_cases()
             if r["dtype"]=="float16" and r["stride"]==2
             and r["pattern"]=="overflow_boundary" and r["n"]==257)
    result,actual=evaluate_case(torch,row,"cpu")
    assert result["status"]=="trusted_probe_compared"
    assert result["candidate_executed"] is False
    assert result["every_mismatch_saved"] is True
    assert result["mismatch_count"]==len(actual)
    # x=-256.0: staged FP16 square overflows to Inf, but the one-round
    # float32 arithmetic gives 65025, representable as a finite FP16 value.
    example=next(m for m in actual if m["x_value"]=="-256.0")
    assert example["x_squared_rounded"]=="+Inf"
    assert example["eager_result"]=="+Inf"
    assert example["single_round_proxy"] not in ("+Inf","-Inf","NaN")
    assert example["category"]=="finite_nonfinite_disagreement"


def test_trusted_probe_never_claims_candidate_failure_for_proxy_mismatches():
    row=next(r for r in frozen_cases()
             if r["dtype"]=="bfloat16" and r["stride"]==3
             and r["pattern"]=="large50" and r["n"]==1023)
    result,bad=evaluate_case(torch,row,"cpu")
    assert result["mismatch_count"]==len(bad)
    assert result["candidate_numerically_failed"] is False
    assert result["candidate_executed"] is False
    assert all(item["case_id"]==row["id"] for item in bad)
    assert all("x_value" in item and "x_bits" in item
               and "subtotal_rounded" in item for item in bad)


def test_output_existing_never_modified(tmp_path):
    target=tmp_path/"already"
    target.mkdir()
    (target/"sentinel").write_text("immutable")
    with pytest.raises(ValueError,match="Output exists"):
        execute(SPEC,target,device="cpu")
    assert (target/"sentinel").read_text()=="immutable"


def test_full_cpu_crossed_probe_writes_raw_values_and_evidence(tmp_path):
    target=tmp_path/"crossed-cpu-smoke"
    summary=execute(SPEC,target,device="cpu")
    assert summary["design_cases"]==81
    assert summary["completed"]==81
    assert summary["infrastructure_failures"]==0
    assert summary["experiment_status"]=="trusted_probe_complete"
    assert summary["historical_candidate_executed"] is False
    assert summary["proof_of_candidate_rounding_mechanism"] is False
    assert summary["training_eligible"] is False
    events=[json.loads(s) for s in (target/"events.jsonl").read_text().splitlines()]
    mismatches=[json.loads(s) for s in (target/"mismatches.jsonl").read_text().splitlines()]
    assert len(events)==81
    assert len(mismatches)==summary["total_proxy_mismatching_elements"]
    assert sum(e["mismatch_count"] for e in events)==len(mismatches)
    assert all(e["candidate_executed"] is False for e in events)
    assert all(len(e["input_sha256"])==64 for e in events)
    assert all("x_bits" in m and "eager_result" in m for m in mismatches)
    assert digest((target/"events.jsonl").read_bytes())==summary["events_sha256"]
    assert digest((target/"mismatches.jsonl").read_bytes())==summary["mismatches_sha256"]
    assert json.loads((target/"manifest.json").read_text())["timing_method"] is None

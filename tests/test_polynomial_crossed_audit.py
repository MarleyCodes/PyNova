"""CPU-only SHA/provenance/replay checks for operator-provided polynomial probe."""
import json
from pathlib import Path
import shutil

import pytest

from autokernel.polynomial_crossed_audit import audit,sha

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/"docs/research/polynomial-crossed-v1/rtx5080-v1"
SPEC=ROOT/"docs/research/polynomial-crossed-v1/spec.json"
RUNNER=ROOT/"autokernel/polynomial_crossed_probe.py"


def test_81_crossed_case_records_and_2853_mismatches():
    report=audit(EVIDENCE,SPEC,RUNNER)
    assert report["evidence_consistent"] is True
    assert report["numerically_reproduced_independently"] is False
    assert report["candidate_executed"] is False
    assert report["candidate_correctness"] is None
    assert report["training_eligible"] is False
    assert report["cases_completed"]==81
    assert report["cases_with_above_tolerance_differences"]==9
    assert report["raw_mismatching_elements"]==2853
    assert report["raw_mismatch_categories"]=={
        "finite_nonfinite_disagreement":2853}
    assert report["distinct_mismatching_x_values"]==[
        "-256.0", "-256.25", "-256.5"]
    assert report["output_hash_different_cases"]==45
    assert report["by_dtype"]["float16"]=={
        "cases":27,"mismatching_cases":9,"elements":48393,
        "above_tolerance_elements":2853,"bitwise_different_cases":27}
    assert report["by_dtype"]["bfloat16"]=={
        "cases":27,"mismatching_cases":0,"elements":48393,
        "above_tolerance_elements":0,"bitwise_different_cases":18}
    assert report["by_dtype"]["float32"]=={
        "cases":27,"mismatching_cases":0,"elements":48393,
        "above_tolerance_elements":0,"bitwise_different_cases":0}
    for stride in (1,2,3):
        row=next(r for r in report["crossed_cells"] if
            r["dtype"]=="float16" and r["stride"]==stride
            and r["pattern"]=="overflow_boundary")
        assert (row["above_tolerance_cases"],
                row["above_tolerance_elements"])==(3,951)
    assert all(row["above_tolerance_elements"]==0 for row in
               report["crossed_cells"] if
               row["pattern"]!="overflow_boundary" or row["dtype"]!="float16")
    assert report["hashes"]["spec_sha256"]==sha(SPEC.read_bytes())


@pytest.mark.parametrize("kind",["event","mismatch","summary","manifest","spec","runner"])
def test_audit_detects_tampering_and_bad_provenance(tmp_path,kind):
    evidence=tmp_path/"copy"
    shutil.copytree(EVIDENCE,evidence)
    spec=tmp_path/"spec.json"
    spec.write_bytes(SPEC.read_bytes())
    runner=tmp_path/"polynomial_crossed_probe.py"
    runner.write_bytes(RUNNER.read_bytes())

    if kind in ("event","mismatch"):
        path=evidence / (kind+"s.jsonl" if kind=="event" else "mismatches.jsonl")
        rows=path.read_text().splitlines()
        if kind=="event":
            item=json.loads(rows[0]);item["mismatch_count"]+=1
        else:
            item=json.loads(rows[0]);item["x_value"]="12345.0"
        rows[0]=json.dumps(item,sort_keys=True)
        path.write_text("\n".join(rows)+"\n")
    elif kind=="summary":
        path=evidence/"summary.json"
        item=json.loads(path.read_text());item["total_proxy_mismatching_elements"]-=1
        path.write_text(json.dumps(item))
    elif kind=="manifest":
        path=evidence/"manifest.json"
        item=json.loads(path.read_text());item["actual_candidate_executed"]=True
        path.write_text(json.dumps(item))
    elif kind=="spec":
        item=json.loads(spec.read_text());item["seed_base"]+=1
        spec.write_text(json.dumps(item))
    else:
        runner.write_bytes(runner.read_bytes()+b"\n# unauthorized edit\n")
    with pytest.raises(ValueError):
        audit(evidence,spec,runner)

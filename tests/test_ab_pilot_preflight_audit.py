"""Read-only v1/v2 RTX 5080 trusted-reference evidence audit tests."""
import json
from pathlib import Path
import shutil

import pytest

from autokernel.ab_pilot_preflight_audit import audit, load_run, sha

ROOT=Path(__file__).resolve().parents[1]/"docs/research/ab-pilot-v1"
CONTRACT=ROOT/"frozen-contracts-v1.json"
SELECTION_SHA="7faddc88ceee7fdb640bcdcea34b1d5bc1ad202d8a699ced1629d9aa78f2aef9"


def test_immutable_preflight_v1_v2_reconcile():
    result=audit(ROOT,CONTRACT)
    assert result["status"]=="local_operator_reported_trusted_preflight_reconciled"
    assert result["level"].endswith("not_third_party_reproduction")
    assert result["unchanged_cases"]==47
    assert result["changed_cases"]==["5026-05"]
    assert (result["v1_passed"],result["v1_failed"])==(47,1)
    assert (result["v2_passed"],result["v2_failed"])==(48,0)
    assert result["candidate_executed"] is False
    assert result["training_eligible"] is False
    assert result["contract_sha256"]==sha(CONTRACT.read_bytes())
    assert result["v1_sha256"]["manifest"] == result["v2_sha256"]["manifest"]
    assert result["v1_sha256"]["events"] != result["v2_sha256"]["events"]


def test_frozen_environment_and_failed_case_reread():
    spec_sha=sha(CONTRACT.read_bytes())
    v1=load_run(ROOT/"oracle-preflight-rtx5080-v1",SELECTION_SHA,spec_sha)
    v2=load_run(ROOT/"oracle-preflight-rtx5080-v2",SELECTION_SHA,spec_sha)
    assert v1["manifest"]==v2["manifest"]
    assert v1["events"]["5026-05"]["fixture"]["layout"]=="stride2"
    assert v1["events"]["5026-05"]["status"]=="trusted_oracle_preflight_failed"
    assert v2["events"]["5026-05"]["status"]=="trusted_oracle_passed"
    assert v2["events"]["5026-05"]["output"]["dtype"]=="torch.float16"
    assert v2["events"]["5026-05"]["inputs"][1]["stride"]==[2]


@pytest.mark.parametrize("what",["change_event","change_summary","drop_case","change_contract"])
def test_provenance_tamper_detected(tmp_path,what):
    isolated=tmp_path/"research"
    isolated.mkdir()
    source_spec=CONTRACT.read_bytes()
    target_spec=isolated/"frozen-contracts-v1.json"
    target_spec.write_bytes(source_spec)
    for d in ("oracle-preflight-rtx5080-v1","oracle-preflight-rtx5080-v2"):
        shutil.copytree(ROOT/d,isolated/d)
    if what=="change_contract":
        source=json.loads(source_spec)
        source["tasks"][0]["cases"][0]["seed"]+=1
        target_spec.write_text(json.dumps(source))
    else:
        run=isolated/"oracle-preflight-rtx5080-v2"
        if what=="change_event":
            p=run/"events.jsonl"
            lines=p.read_text().splitlines()
            lines[0]=lines[0].replace('"trusted_oracle_passed"','"trusted_oracle_preflight_failed"',1)
            p.write_text("\n".join(lines)+"\n")
        elif what=="drop_case":
            p=run/"events.jsonl"
            p.write_text("\n".join(p.read_text().splitlines()[1:])+"\n")
        else:
            p=run/"summary.json"
            data=json.loads(p.read_text())
            data["trusted_oracle_passed"]=47
            p.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        audit(isolated,target_spec)

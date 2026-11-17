"""CPU-only historical candidate replay contract/security tests.

Never imports generated candidate, never launches a container or runs CUDA.
"""
import hashlib
import json
import math
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from autokernel.historical_poly_candidate_replay import (
    VERSION, PINNED_IMAGE, CANDIDATE_SHA, SELECTED_RAW_SHA,
    historical_identity, docker_command, raw_values, number, matches,
    compare_raw, load_staged_selection, confirm_image,
    read_receipt, approve, prepare, verify_plan,
)
from autokernel.historical_poly_inputs import load_selection

ROOT=Path(__file__).resolve().parents[1]
SELECTION=ROOT/"docs/research/polynomial-crossed-v1/historical-fuzz-selection-v1"


def bf16(value):
    return struct.pack("<f",float(value))[2:4]


def fp16(value):
    return struct.pack("<e",float(value))


def test_pinned_historical_image_and_source_not_runtime_defaults():
    assert PINNED_IMAGE=="sha256:924707fa828f821c9a82d987b405675df6369eee5ce368aece6757b025ffcde5"
    assert CANDIDATE_SHA=="11b08710a6928c2330ad9883fa00dd3652414c037f6fac8d5b0865dfdd68f3da"


def test_exact_historical_selected_rows_read_as_inert_bytes():
    orig,_,raw=load_selection(SELECTION)
    from autokernel.historical_poly_candidate_replay import load_staged_selection
    temp=Path(__file__).resolve().parents[1]/"docs/research/polynomial-crossed-v1/historical-fuzz-selection-v1/selected-raw.jsonl"
    current,_,raw_copy=load_staged_selection(temp)
    assert current==orig
    assert raw_copy==raw
    assert hashlib.sha256(raw_copy).hexdigest()==SELECTED_RAW_SHA


def test_decode_fp16_and_bf16_signed_values_and_infinity():
    assert raw_values(fp16(-256.75)+fp16(float("inf")),"float16")==[-256.75,float("inf")]
    assert raw_values(bf16(16.5)+bf16(304.0)+bf16(float("-inf")),"bfloat16")==[
        16.5,304.0,float("-inf")]
    with pytest.raises(ValueError):
        raw_values(b"x","bfloat16")
    with pytest.raises(ValueError):
        raw_values(fp16(1.0),"float32")


def test_report_fp16_single_overflow_at_historical_anchor():
    x=fp16(-256.75)
    ref=fp16(float("inf"))
    got=fp16(65408.0)
    failed,anchor=compare_raw(x,ref,got,"float16",2465,[0])
    assert len(failed)==1
    assert failed[0]["historical_reported_anchor"] is True
    assert failed[0]["eager_value"]=="+Inf"
    assert failed[0]["candidate_value"]=="65408.0"
    assert anchor==[dict(index=0,input="-256.75",eager="+Inf",
                         candidate="65408.0",mismatch=True)]


def test_report_bfloat16_four_unit_difference_outside_fuzzer_tolerance():
    x=bf16(16.5)
    ref=bf16(304.0)
    got=bf16(308.0)
    failed,anchor=compare_raw(x,ref,got,"bfloat16",9,[0])
    assert len(failed)==1
    assert failed[0]["finite_absolute_error"]=="4.0"
    assert anchor[0]["mismatch"] is True
    assert matches(306.0,304.0,0.05,0.01) is True
    assert matches(308.0,304.0,0.05,0.01) is False


def test_equal_nonfinite_vs_bad_nonfinite():
    assert matches(float("inf"),float("inf"),0.02,0.002)
    assert matches(float("nan"),float("nan"),0.02,0.002)
    assert not matches(float("inf"),65408.,0.02,0.002)
    assert not matches(float("-inf"),float("inf"),0.02,0.002)
    assert not matches(float("nan"),0.,0.02,0.002)


@pytest.mark.parametrize("mode",["reference","candidate"])
def test_docker_is_bounded_no_network_no_host_shell_and_separate(mode,tmp_path):
    stage=tmp_path/"stage"
    result=tmp_path/"result"
    stage.mkdir()
    result.mkdir()
    cmd=docker_command(stage,result,mode,"pynova-poly-replay-0123456789abcdef")
    assert cmd[:3]==["docker","run","--rm"]
    assert PINNED_IMAGE in cmd
    assert cmd[cmd.index("--network")+1]=="none"
    assert "--read-only" in cmd
    assert "--cap-drop" in cmd and cmd[cmd.index("--cap-drop")+1]=="ALL"
    assert "--gpus" in cmd
    assert "--pull=never" in cmd
    assert "no-new-privileges:true" in cmd
    assert "sh" not in cmd and "bash" not in cmd
    assert cmd[-2:]==["--mode",mode]
    as_string=" ".join(cmd)
    assert "/work/worker.py" in as_string
    assert "/work/selected-raw.jsonl" in as_string
    assert ("/work/candidate.py" in as_string)==(mode=="candidate")


def test_docker_unknown_mode_fails(tmp_path):
    with pytest.raises(ValueError):
        docker_command(tmp_path,tmp_path,"benchmark","pynova-poly-replay-01234567")
    with pytest.raises(ValueError):
        docker_command(tmp_path,tmp_path,"candidate","invalid-name")


def test_exact_docker_image_confirmation_fails_closed():
    def okay(*args,**kwargs):
        return SimpleNamespace(returncode=0,stdout=PINNED_IMAGE+"\n")
    def wrong(*args,**kwargs):
        return SimpleNamespace(returncode=0,stdout="sha256:"+"0"*64+"\n")
    assert confirm_image(inspect_fn=okay)==PINNED_IMAGE
    with pytest.raises(ValueError):
        confirm_image(inspect_fn=wrong)


def test_unapproved_execution_not_authorized_and_prepare_wrong_source_fails(tmp_path):
    with pytest.raises(ValueError,match="review"):
        approve(tmp_path/"nothing",CANDIDATE_SHA,False,False)
    wrong=tmp_path/"candidate.py"
    wrong.write_text("class ModelNew: pass\n")
    target=tmp_path/"replay"
    with pytest.raises(ValueError,match="Source differs"):
        prepare(wrong,SELECTION,tmp_path,tmp_path/"invalid_approval.json",target)
    assert not target.exists()
    with pytest.raises(ValueError):
        verify_plan(target)


def test_historical_manifest_and_approval_identity_are_enforced(tmp_path):
    experiment=tmp_path/"historical"
    experiment.mkdir()
    manifest=dict(version="pynova_poly_cudagraph_timeseries_v1",
        source_sha256=CANDIDATE_SHA,
        bench_module_sha256="1cce29e0b112fcc4543cf2835efcdb7d15344c68ad0a2294c587a041c15d779b",
        pytorch="2.15.0+cu132",triton="3.9.0",cuda="13.2")
    (experiment/"manifest.json").write_text(json.dumps(manifest))
    (experiment/"docker_image_id.txt").write_text(PINNED_IMAGE+"\n")
    approval=dict(version="native_review_v1",task="polynomial",
        source_sha256=CANDIDATE_SHA,
        contract_sha256="61296ca6e5c8b5ebf1f71d50b001e578b91f148ec5dd58c2689ec508b9d5ba8e",
        harness_sha256="4d5541b871652d8aa9cd649dd108f19372b6ed5afc1d196fb40a4c20e080ac71",
        image_id=PINNED_IMAGE)
    p=experiment/"approval.json"
    p.write_text(json.dumps(approval))
    good=historical_identity(experiment,p)
    assert good["original_pytorch"]=="2.15.0+cu132"
    manifest["triton"]="3.8.0"
    (experiment/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="provenance"):
        historical_identity(experiment,p)

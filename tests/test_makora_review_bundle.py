"""CPU-only, no-execution frozen Makora 200-source batch review exporter tests."""
import hashlib
import json
import pytest

from tools import makora_review_bundle as exporter
from training import makora_gpu_audit as audit
from test_makora_gpu_audit import make_handoff


def test_source_estimate_and_ast_profile_never_execute_python():
    ref=("import torch\n"
         "batch=2\nsize=224\nshape=(batch,3,size,size)\n"
         "def get_inputs():\n    return [torch.rand(shape)]\n")
    p=exporter.source_profile(ref,True)
    assert p["input_estimate"]["total_fp32_mib_estimate"]==pytest.approx(
        2*3*224*224*4/1048576,rel=1e-3)
    assert p["triton_jit_functions"]==0
    # Unrecognized source expressions must not be evaluated.
    hostile=("def get_inputs():\n"
             "    return [torch.rand(__import__('os').system('echo UNSAFE'))]\n")
    assert exporter.source_profile(hostile,True)["input_estimate"] is None


def test_all_200_sources_match_and_are_not_approved(tmp_path):
    release,handoff=make_handoff(tmp_path)
    stage=tmp_path/"stage"
    audit.stage(handoff,release,stage)
    output=tmp_path/"review"
    index=exporter.export(stage,output,handoff)
    assert index["cases"]==200
    assert index["distinct_parents"]==200
    assert index["executed"] is False
    assert index["execution_authorized"] is False
    assert len(index["chunks"])==20
    collected=[]
    for group in index["chunks"]:
        path=output/group["path"]
        assert exporter.file_hash(path)==group["sha256"]
        rows=[json.loads(x) for x in path.read_text().splitlines()]
        assert len(rows)==10
        for r in rows:
            assert exporter.sha(r["reference_source"].encode())==r["reference_sha256"]
            assert exporter.sha(r["candidate_source"].encode())==r["target_sha256"]
            assert r["source_execution_authorized"] is False
            assert r["source_review_status"]=="pending"
        collected.extend(rows)
    assert [r["audit_index"] for r in collected]==list(range(200))
    assert [r["audit_index"] for r in index["case_index"]]==list(range(200))
    assert len(list(output.rglob("*.py")))==0
    assert not list(stage.rglob("approval.json"))
    assert not list(stage.rglob("result.json"))


def test_cannot_export_over_existing_or_changed_case(tmp_path):
    release,handoff=make_handoff(tmp_path)
    stage=tmp_path/"stage"
    audit.stage(handoff,release,stage)
    out=tmp_path/"review"
    out.mkdir()
    with pytest.raises(ValueError,match="fresh directory"):
        exporter.export(stage,out,handoff)
    out.rmdir()
    source=stage/"cases"/"000"/"candidate.py"
    source.write_text(source.read_text()+"\n# tampered\n")
    with pytest.raises(ValueError,match="Staged source changed"):
        exporter.export(stage,out,handoff)
    assert not out.exists()


def test_handoff_mutation_detected_before_export(tmp_path):
    release,handoff=make_handoff(tmp_path)
    stage=tmp_path/"stage"
    audit.stage(handoff,release,stage)
    with (handoff/"audit_inputs.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError,match="Stage does not match"):
        exporter.export(stage,tmp_path/"review",handoff)

"""CPU-only Makora GPU controller: no candidate execution, no docker invocation."""
import hashlib
import json
from pathlib import Path
import pytest

from training import makora_gpu_audit as audit


def dump(path,rows):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row,sort_keys=True)+"\n")


def make_handoff(tmp_path):
    root=tmp_path/"release";root.mkdir()
    hand=tmp_path/"handoff";hand.mkdir()
    source=(
        "import torch\n"
        "class Model(torch.nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "    def forward(self, x): return x * 2\n"
        "def get_inputs(): return [torch.randn(3,device='cuda')]\n"
        "def get_init_inputs(): return []\n")
    target=(
        "import torch\nimport triton\n"
        "class ModelNew(torch.nn.Module):\n"
        "    def forward(self,x): return x * 2\n")
    rows=[]
    for index in range(200):
        rows.append({
            "schema_version":"pynova_makora_quality_audit_handoff_v1",
            "audit_index":index,"task_id":f"makora:{index:064x}",
            "parent_task_id":f"makora:{index:064x}",
            "task_group_id":f"near:{index:064x}",
            "operation_family":"elementwise",
            "source_revision":"a"*40,
            "reference_python_text":source,
            "reference_sha256":audit.sha(source.encode()),
            "target_source":target,
            "target_sha256":audit.sha(target.encode()),
            "candidate_executed":False,
            "source_execution_authorized":False,
            "task_evaluator_requirements":{"verification_status":"not_yet_instantiated"},
        })
    dump(hand/"audit_inputs.jsonl",rows)
    (root/"manifest.json").write_text("{}\n")
    (root/"audit_selection.jsonl").write_text("{}\n")
    m={
        "schema_version":"pynova_makora_quality_audit_handoff_v1",
        "audit_inputs_sha256":audit.file_hash(hand/"audit_inputs.jsonl"),
        "source_release_manifest_sha256":audit.file_hash(root/"manifest.json"),
        "audit_selection_sha256":audit.file_hash(root/"audit_selection.jsonl"),
        "candidate_count":200,
    }
    (hand/"audit_handoff_manifest.json").write_text(json.dumps(m))
    return root,hand


def test_stage_all_200_is_inert_source_sha_frozen(tmp_path):
    root,hand=make_handoff(tmp_path)
    out=tmp_path/"stage"
    record=audit.stage(hand,root,out)
    assert record["candidates"]==200
    assert record["generated_code_executed"] is False
    assert record["source_execution_authorized"] is False
    assert record["static_screen"]=={"review_required":200}
    assert len(list((out/"cases").iterdir()))==200
    folder,meta=audit.case_data(out,17)
    assert meta["audit_index"]==17
    assert audit.sha((folder/"reference.py").read_bytes())==meta["reference_sha256"]
    assert audit.sha((folder/"candidate.py").read_bytes())==meta["target_sha256"]


def test_requires_exact_review_and_two_hashes(tmp_path):
    root,hand=make_handoff(tmp_path)
    stage=tmp_path/"stage"
    audit.stage(hand,root,stage)
    folder,meta=audit.case_data(stage,0)
    with pytest.raises(ValueError,match="review not acknowledged"):
        audit.approve(stage,0,meta["reference_sha256"],meta["target_sha256"],False)
    with pytest.raises(ValueError,match="hashes"):
        audit.approve(stage,0,meta["reference_sha256"],"0"*64,True)
    with pytest.raises(ValueError,match="acknowledgement"):
        audit.execute(stage,0,"sha256:"+"0"*64,180,False)
    assert not (folder/"result.json").exists()
    approval=audit.approve(stage,0,meta["reference_sha256"],meta["target_sha256"],True)
    assert audit.verify_approval(stage,0)==approval
    with pytest.raises(FileExistsError):
        audit.approve(stage,0,meta["reference_sha256"],meta["target_sha256"],True)


def test_review_revoked_when_source_or_worker_changed(tmp_path,monkeypatch):
    root,hand=make_handoff(tmp_path)
    stage=tmp_path/"stage";audit.stage(hand,root,stage)
    folder,meta=audit.case_data(stage,0)
    audit.approve(stage,0,meta["reference_sha256"],meta["target_sha256"],True)
    (folder/"candidate.py").write_text("print('changed')\n")
    with pytest.raises(ValueError,match="Staged source changed"):
        audit.verify_approval(stage,0)


def test_docker_commands_never_mix_candidate_and_reference_sources(tmp_path):
    base=tmp_path
    image_id="sha256:"+"a"*64
    a=audit.docker_cmd(base,"reference",image_id,"pynova-audit-0000000000000000")
    b=audit.docker_cmd(base,"candidate",image_id,"pynova-audit-0000000000000001")
    assert "--network" in a and a[a.index("--network")+1]=="none"
    assert "--read-only" in a
    assert "--gpus" in a
    assert "/work/reference.py" in " ".join(a)
    assert "/work/candidate.py" not in " ".join(a)
    assert "/work/candidate.py" in " ".join(b)
    assert "/work/reference.py" not in " ".join(b)
    assert "dst=/results,readonly" in " ".join(b)
    assert "dst=/results,readonly" not in " ".join(a)


def test_static_risks_block_approval_and_can_be_recorded_without_gpu(tmp_path):
    root,hand=make_handoff(tmp_path)
    # Source guard rejects dynamic execution and network imports.
    assert "unsafe_call:exec" in audit.source_risks("exec('malicious')\n")
    assert "unsafe_import:socket" in audit.source_risks("import socket\n")
    rows=list(json.loads(x) for x in (hand/"audit_inputs.jsonl").read_text().splitlines())
    target=rows[0]["target_source"]+"\nimport socket\n"
    rows[0]["target_source"]=target
    rows[0]["target_sha256"]=audit.sha(target.encode())
    dump(hand/"audit_inputs.jsonl",rows)
    m=json.loads((hand/"audit_handoff_manifest.json").read_text())
    m["audit_inputs_sha256"]=audit.file_hash(hand/"audit_inputs.jsonl")
    (hand/"audit_handoff_manifest.json").write_text(json.dumps(m))
    stage=tmp_path/"stage";audit.stage(hand,root,stage)
    folder,meta=audit.case_data(stage,0)
    with pytest.raises(ValueError,match="statically blocked"):
        audit.approve(stage,0,meta["reference_sha256"],meta["target_sha256"],True)
    report=audit.reject_static(stage,0)
    assert report["status"]=="static_safety_rejection"
    assert report["gpu_executed"] is False
    assert (folder/"result.json").exists()
    with pytest.raises(ValueError,match="Prior approval/result"):
        audit.reject_static(stage,0)


def test_partial_report_is_not_trainer_success(tmp_path):
    root,hand=make_handoff(tmp_path)
    stage=tmp_path/"stage";audit.stage(hand,root,stage)
    report=audit.collect(stage,root,tmp_path/"report.json")
    assert report["batch_status"]=="partial"
    assert report["remaining_count"]==200
    assert len(report["results"])==0
    with pytest.raises(ValueError,match="existing GPU audit"):
        audit.collect(stage,root,tmp_path/"report.json")


def test_worker_receipt_identity_must_match_reviewed_source():
    case={"task_id":"makora:abc","target_sha256":"1"*64,
          "reference_sha256":"2"*64}
    raw=audit.PREFIX+json.dumps({
        "worker_version":"pynova_makora_gpu_worker_v1",
        "mode":"reference","task_id":"makora:abc",
        "target_sha256":"1"*64,"reference_sha256":"2"*64,
        "status":"reference_generated"})+"\n"
    assert audit.parse_worker(raw,case,"reference")["status"]=="reference_generated"
    with pytest.raises(ValueError,match="identity/status mismatch"):
        audit.parse_worker(raw,case,"candidate")



def test_forged_positive_without_review_and_worker_logs_is_rejected(tmp_path):
    root,hand=make_handoff(tmp_path)
    stage=tmp_path/"stage";audit.stage(hand,root,stage)
    folder,meta=audit.case_data(stage,0)
    bogus={
        "schema_version":audit.VERSION,
        "audit_index":0,"task_id":meta["task_id"],
        "parent_task_id":meta["parent_task_id"],
        "target_sha256":meta["target_sha256"],
        "reference_sha256":meta["reference_sha256"],
        "worker_sha256":audit.file_hash(audit.WORKER),
        "status":"correctness_passed",
        "actual_triton_execution_verified":True,
        "gpu_executed":False,
    }
    (folder/"result.json").write_text(json.dumps(bogus))
    with pytest.raises(ValueError,match="Non-executed outcome"):
        audit.collect(stage,root,tmp_path/"forged.json")
    assert not (tmp_path/"forged.json").exists()


def test_static_failure_is_only_accepted_for_real_ast_risks(tmp_path):
    root,hand=make_handoff(tmp_path)
    stage=tmp_path/"stage";audit.stage(hand,root,stage)
    folder,meta=audit.case_data(stage,0)
    bogus={
        "schema_version":audit.VERSION,
        "audit_index":0,"task_id":meta["task_id"],
        "parent_task_id":meta["parent_task_id"],
        "target_sha256":meta["target_sha256"],
        "reference_sha256":meta["reference_sha256"],
        "worker_sha256":audit.file_hash(audit.WORKER),
        "status":"static_safety_rejection",
        "actual_triton_execution_verified":False,
        "gpu_executed":False,
    }
    (folder/"result.json").write_text(json.dumps(bogus))
    with pytest.raises(ValueError,match="not a valid static rejection"):
        audit.collect(stage,root,tmp_path/"forged.json")

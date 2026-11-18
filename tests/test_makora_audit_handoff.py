"""CPU-only source-provenance tests for frozen Makora quality-audit handoff."""
import json
import pytest
from training import makora_audit_handoff as handoff


def put(path, items):
    with path.open("w",encoding="utf8") as f:
        for item in items:
            f.write(json.dumps(item,sort_keys=True)+"\n")


def fixture(tmp_path):
    root=tmp_path/"release"
    root.mkdir()
    rows=[]
    tasks=[]
    queue=[]
    for i in range(2):
        tid=f"makora:{i}"
        reference=f"class Model:\n    def forward(self, x): return x+{i}\n"
        target=("import triton\n"
                "class ModelNew:\n"
                "    def forward(self, x): return x\n")
        sh=handoff.sha256(target.encode())
        rh=handoff.sha256(reference.encode())
        row={
            "task_id":tid,"parent_task_id":tid,"task_group_id":tid,
            "split":"train","reference_python_text":reference,
            "reference_sha256":rh,"target_source":target,
            "target_sha256":sh,"evidence_status":"upstream_latency_unverified",
            "local_gpu_verified":False,"family":"elementwise",
            "source_revision":"a"*40,"upstream_latency":2.0+i,
        }
        rows.append(row)
        tasks.append({
            "task_id":tid,"parent_task_id":tid,"split":"train",
            "reference_sha256":rh,
            "correctness_contract":{
                "task_id":tid,"verification_status":"not_yet_instantiated",
                "backend_requirements":{"must_execute_triton":True},
            },
        })
        queue.append({
            "task_id":tid, "parent_task_id":tid,
            "source_hash":rh,"target_sha256":sh,
            "family":"elementwise",
            "local_gpu_audit_status":"not_executed",
        })
    names=("sft_train.jsonl","rl_train_tasks.jsonl","audit_selection.jsonl")
    files={}
    for name, data in zip(names,(rows,tasks,queue)):
        p=root/name
        put(p,data)
        files[name]={
            "sha256":handoff.sha256(p.read_bytes()),"rows":len(data)}
    manifest={
        "schema_version":handoff.RELEASE_VERSION,
        "upstream_dataset":"makora-ai/triton-gpu-latency",
        "source_revision":"a"*40,
        "gpu_execution_count":0,
        "stratified_audit_frozen_before_execution":True,
        "accepted_train_pairs":len(rows),
        "stratified_audit_candidates":len(queue),
        "files":files,
    }
    (root/"manifest.json").write_text(json.dumps(manifest))
    return root, rows


def test_source_bound_handoff_preserves_exact_bytes_and_no_execution(tmp_path):
    root, candidates=fixture(tmp_path)
    out=tmp_path/"handoff"
    report=handoff.handoff(root,out)
    assert report["candidate_count"]==2
    assert report["distinct_parent_count"]==2
    assert report["candidate_code_executed"] is False
    assert report["source_review_required_before_execution"] is True
    assert report["gpu_execution_audit_completed"] is False
    assert report["audit_inputs_sha256"]==handoff.sha256(
        (out/"audit_inputs.jsonl").read_bytes())
    exported=list(handoff.json_lines(out/"audit_inputs.jsonl"))
    assert all(x["candidate_executed"] is False for x in exported)
    assert [x["target_sha256"] for x in exported]==[
        x["target_sha256"] for x in candidates]
    assert all(x["source_execution_authorized"] is False for x in exported)


def test_frozen_source_modified_after_manifest_is_rejected(tmp_path):
    root, candidates=fixture(tmp_path)
    with (root/"sft_train.jsonl").open("a") as f:
        f.write("{}\n")
    with pytest.raises(ValueError,match="frozen manifest check"):
        handoff.handoff(root,tmp_path/"cannot_create")
    assert not (tmp_path/"cannot_create").exists()


def test_frozen_queue_unknown_source_must_fail(tmp_path):
    root, candidates=fixture(tmp_path)
    path=root/"audit_selection.jsonl"
    selection=list(handoff.json_lines(path))
    selection[0]["target_sha256"]="0"*64
    put(path,selection)
    m=json.loads((root/"manifest.json").read_text())
    m["files"]["audit_selection.jsonl"]["sha256"]=handoff.sha256(path.read_bytes())
    (root/"manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError,match="duplicate/unknown"):
        handoff.handoff(root,tmp_path/"cannot_create")


def test_no_overwrite_of_existing_audit_handoff(tmp_path):
    root,_=fixture(tmp_path)
    target=tmp_path/"handoff"
    target.mkdir()
    (target/"important.txt").write_text("do not overwrite")
    with pytest.raises(ValueError,match="new handoff"):
        handoff.handoff(root,target)
    assert (target/"important.txt").read_text()=="do not overwrite"

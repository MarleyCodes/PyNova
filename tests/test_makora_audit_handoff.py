"""CPU-only source-provenance tests for frozen Makora quality-audit handoff."""
import json
import pytest
from training import makora_audit_handoff as handoff
from training.makora_release import reference_identity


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
        reference=(f"class Model:\n    def forward(self, x): return x+{i}\n"
                   "def get_inputs():\n    return []\n"
                   "def get_init_inputs():\n    return []\n")
        tid="makora:"+reference_identity(reference)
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
            "task_id":tid,"parent_task_id":tid,"task_group_id":tid,
            "split":"train",
            "reference_python_text":reference,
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


def _reseal(root, filename):
    manifest_path=root/"manifest.json"
    m=json.loads(manifest_path.read_text())
    source=root/filename
    m["files"][filename]["sha256"]=handoff.sha256(source.read_bytes())
    manifest_path.write_text(json.dumps(m))


def test_import_only_reference_variant_matches_canonical_ast(tmp_path):
    root, candidates=fixture(tmp_path)
    rl_path=root/"rl_train_tasks.jsonl"
    tasks=list(handoff.json_lines(rl_path))
    # Canonical task identity deliberately ignores additional imports.
    source_ref=candidates[0]["reference_python_text"]
    variant="import math\n\n"+source_ref
    assert handoff.sha256(variant.encode())!=candidates[0]["reference_sha256"]
    assert reference_identity(variant)==reference_identity(source_ref)
    tasks[0]["reference_python_text"]=variant
    tasks[0]["reference_sha256"]=handoff.sha256(variant.encode())
    put(rl_path,tasks)
    _reseal(root,"rl_train_tasks.jsonl")
    out=tmp_path/"variant_handoff"
    m=handoff.handoff(root,out)
    assert m["reference_variant_counts"]=={
        "same_model_helpers_ast_different_reference_text":1,
        "exact_source_match":1,
    }
    rows=list(handoff.json_lines(out/"audit_inputs.jsonl"))
    assert rows[0]["reference_python_text"]==source_ref
    assert rows[0]["reference_sha256"]==candidates[0]["reference_sha256"]
    assert rows[0]["rl_task_reference_sha256"]==tasks[0]["reference_sha256"]
    assert all(x["candidate_executed"] is False for x in rows)


def test_mismatched_model_helper_ast_still_fails_closed(tmp_path):
    root,_=fixture(tmp_path)
    rl_path=root/"rl_train_tasks.jsonl"
    tasks=list(handoff.json_lines(rl_path))
    # An actual change to the underlying computation cannot be treated
    # as merely a different import header.
    original=tasks[0]["reference_python_text"]
    changed=original.replace("return x+0","return x+999")
    assert changed!=original
    tasks[0]["reference_python_text"]=changed
    tasks[0]["reference_sha256"]=handoff.sha256(changed.encode())
    put(rl_path,tasks)
    _reseal(root,"rl_train_tasks.jsonl")
    with pytest.raises(ValueError,match="task ID differs"):
        handoff.handoff(root,tmp_path/"no_handoff")
    assert not (tmp_path/"no_handoff").exists()


def test_mismatched_reference_bytes_hash_fails_before_handoff(tmp_path):
    root,_=fixture(tmp_path)
    rl_path=root/"rl_train_tasks.jsonl"
    tasks=list(handoff.json_lines(rl_path))
    tasks[0]["reference_python_text"]="import math\n"+tasks[0]["reference_python_text"]
    # Deliberately do not update source hash.
    put(rl_path,tasks)
    _reseal(root,"rl_train_tasks.jsonl")
    with pytest.raises(ValueError,match="trusted Dataset contract"):
        handoff.handoff(root,tmp_path/"no_handoff")
    assert not (tmp_path/"no_handoff").exists()

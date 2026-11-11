"""CPU-only tests for immutable pinned upstream reference reconstruction.

No Hugging Face network call, no source Python import, no CUDA execution.
"""
import hashlib
import json

import pytest

from autokernel.data_curation import curate_rows
from training.v40_recover_references import recover,source_manifest


def _upstream(i):
    code=f"""import torch
def reference_{i}(x):
    return torch.relu(x + {i}.0)
"""
    return {
        "uuid":i,
        "original_python_code":code,
        "messages":[
            {"role":"user","content":
             f"Implement PyTorch reference_{i} in Triton, matching behavior "
             "for every input shape and dtype (synthetic test source)."},
            {"role":"assistant","content":
             "import triton\nimport triton.language as tl\n"
             "@triton.jit\ndef kernel(x): return x\n"}
        ],
        "final_speedup":1.2,
    }


def _source(tmp_path,n=50):
    rows=[_upstream(i) for i in range(n)]
    destination=tmp_path/"source"
    destination.parent.mkdir(exist_ok=True)
    curate_rows(
        {"drkernel":rows},destination,
        revisions={"drkernel":{
            "repo":"hkust-nlp/drkernel-coldstart-8k",
            "revision":"a"*40,"license":"MIT"}},
        seed=20261111)
    return destination,rows


def test_v40_ref_recovery_all_splits_by_pinned_hash(tmp_path):
    source,rows=_source(tmp_path)
    result=recover(source,tmp_path/"recovered",dataset_rows=rows)
    assert result["records_expected"]==50
    assert result["records_recovered"]==50
    assert result["unique_reference_task_hashes"]==50
    assert result["reference_trust"]=="UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY"
    assert result["reference_source_executed"] is False
    assert result["gpu_correctness_verification_performed"] is False
    data=(tmp_path/"recovered"/"references.jsonl").read_text().splitlines()
    outputs=[json.loads(row) for row in data]
    assert len(outputs)==50
    assert all(x["reference_status"]=="inert_upstream_untrusted_not_executable"
               for x in outputs)
    assert all(x["source_reference_sha256"]==
               hashlib.sha256(x["python_reference_text"].encode()).hexdigest()
               for x in outputs)
    assert set(x["upstream_id"] for x in outputs)=={
        "drkernel:"+str(i) for i in range(50)}


def test_v40_ref_recovery_rejects_unexpected_changed_source(tmp_path):
    source,rows=_source(tmp_path)
    rows[0]["original_python_code"] = rows[0]["original_python_code"].replace("torch.relu(x + 0.0)", "torch.sigmoid(x)")
    with pytest.raises(ValueError,match="identity hash"):
        recover(source,tmp_path/"nope",dataset_rows=rows)
    assert not (tmp_path/"nope").exists()


def test_v40_ref_recovery_rejects_missing_upstream_record(tmp_path):
    source,rows=_source(tmp_path)
    with pytest.raises(ValueError,match="Could not align"):
        recover(source,tmp_path/"nope",dataset_rows=rows[:-1])


def test_v40_ref_recovery_rejects_duplicate_upstream_uuid(tmp_path):
    source,rows=_source(tmp_path)
    with pytest.raises(ValueError,match="Repeated upstream identity"):
        recover(source,tmp_path/"nope",dataset_rows=[*rows,rows[0]])


def test_v40_ref_recovery_rejects_tampered_curated_manifest(tmp_path):
    source,rows=_source(tmp_path)
    (source/"train.jsonl").write_text("altered")
    with pytest.raises(ValueError,match="SHA"):
        source_manifest(source)


def test_v40_ref_recovery_rejects_pinned_revision_change(tmp_path):
    source,rows=_source(tmp_path)
    path=source/"manifest.json"
    meta=json.loads(path.read_text())
    meta["source_revisions"]["drkernel"]["revision"]="unversioned"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="pinned"):
        source_manifest(source)


def test_v40_ref_recovery_never_executes_source(tmp_path):
    source,rows=_source(tmp_path)
    rows[0]["original_python_code"]="""
import os
os.system('touch /tmp/v40_untrusted_would_be_bad')
def original(x):
    return x
"""
    with pytest.raises(ValueError,match="identity hash"):
        recover(source,tmp_path/"nope",dataset_rows=rows)

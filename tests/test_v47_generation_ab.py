"""CPU-only tests; untrusted generations are NEVER imported or executed."""
import hashlib
import json
from pathlib import Path

import pytest

from training.v47_generation_ab import (
    ADVICE, MARKER, dataset_rows, digest, schedule, syntax_status, variant,
    summary,
)


def test_arms_keep_exact_same_reference_bytes():
    original = "intro\n" + MARKER + "class Model:\n    pass\n"
    assert variant(original,"A")==original
    changed=variant(original,"B")
    assert changed.endswith("class Model:\n    pass\n")
    assert ADVICE in changed and changed.count(MARKER)==1
    assert changed!=original
    with pytest.raises(ValueError,match="reference marker"):
        variant("no reference","B")


def test_ast_only_structural_review_has_no_runtime_claim():
    source="class ModelNew:\n    def forward(self,x):\n        return x\n"
    assert syntax_status(source)=="structural_pass"
    assert syntax_status("class ModelNew: pass")=="missing_forward"
    assert syntax_status("print(1)")=="missing_unique_ModelNew"
    assert syntax_status("")=="empty"
    assert syntax_status("class ModelNew:\n def forward(")!="structural_pass"
    # A fenced module is accepted by static parsing, without executing it.
    b=chr(96)*3
    assert syntax_status(b+"python\n"+source+b)=="structural_pass"


def test_deterministic_stratified_paired_schedule():
    rows=[dict(task_id=f"drkernel:{i}",task_group_id=f"group{i}",
               prompt="base "+str(i)+("\n"*i)+MARKER+"class Model: pass",
               reference_sha256=digest(f"ref{i}".encode()))
          for i in range(20)]
    a=schedule(rows,8,123)
    assert len(a)==16
    assert a==schedule(rows,8,123)
    assert len(set(x["key"] for x in a))==16
    assert len(set(x["task_id"] for x in a))==8
    assert sorted(set(x["bin"] for x in a))==[0,1,2,3]
    for task_id in set(x["task_id"] for x in a):
        arms=[x["arm"] for x in a if x["task_id"]==task_id]
        assert sorted(arms)==["A","B"]
    with pytest.raises(ValueError):
        schedule(rows,7,1)


def test_audited_only_inert_prompt_reader(tmp_path):
    folder=tmp_path/"dataset"
    folder.mkdir()
    text="intro\n"+MARKER+"class Model:\n    pass"
    rows=[dict(task_id=f"drkernel:{i}",task_group_id=f"group{i}",
               split="train",eligible_for_sft=False,
               supervised_target_available=False,candidate_code_executed=False,
               prompt=text,reference_sha256=digest(text.encode()))
          for i in range(8)]
    data="".join(json.dumps(x)+"\n" for x in rows).encode()
    (folder/"drkernel_train_prompts.jsonl").write_bytes(data)
    manifest={"curated_sft_examples":0,
              "files_sha256":{"drkernel_train_prompts.jsonl":digest(data)},
              "drkernel":{"eligible_code_input_prompts":8}}
    (folder/"summary.json").write_text(json.dumps(manifest))
    result,seen=dataset_rows(folder)
    assert len(result)==8 and seen==digest(data)
    rows[0]["eligible_for_sft"]=True
    altered="".join(json.dumps(x)+"\n" for x in rows).encode()
    (folder/"drkernel_train_prompts.jsonl").write_bytes(altered)
    manifest["files_sha256"]["drkernel_train_prompts.jsonl"]=digest(altered)
    (folder/"summary.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match="Non-inert"):
        dataset_rows(folder)


def test_summary_never_marks_training_eligible():
    s=summary([{"arm":"A","status":"structural_pass","finish":"eos","generated_tokens":20},
               {"arm":"B","status":"token_limit","finish":"length","generated_tokens":1024}],2)
    assert s["generated"]==2
    assert s["by_arm"]["A"]["statuses"]["structural_pass"]==1
    assert s["by_arm"]["B"]["statuses"]["token_limit"]==1
    assert s["execution_rl_reward"] is None
    assert s["verified_correctness"] is False
    assert s["training_eligible"] is False

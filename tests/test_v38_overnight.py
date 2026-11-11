"""CPU-only v0.38 checks: no Qwen inference or generated-code execution."""
import ast
import hashlib
import json
from pathlib import Path

import pytest

from autokernel.general_validation import GENERAL_PROFILE
from autokernel.task_catalog import BY_ID, RESERVED_RL_HOLDOUT
from training.multitask_collect import eligible_ids
from training import multitask_rl_general as rl
from training import v38_overnight as night
from training import v38_compare as compare


GOOD = '''import torch
import triton
import triton.language as tl

@triton.jit
def _kernel(A, B, C):
    i = tl.program_id(0)
    tl.store(C + i, tl.load(A + i) + tl.load(B + i))

def candidate(a, b):
    # Intentional structural reward loophole: JIT is declared but unused.
    return a @ b
'''
WRONG_API = GOOD.replace("tl.program_id(0)", "triton.tid(0)")


def test_v38_is_explicitly_structural_not_execution_correctness():
    assert rl.POLICY == "v38_general_validator_reinforce_v1"
    full = rl.static_reward(GOOD, "matmul_basic_001")
    assert full["static_pass"] is True
    assert full["value"] == 0.0
    assert full["gpu_correctness"] == "not_tested"
    assert full["gpu_performance"] == "not_measured"
    assert full["training_eligible_for_gpu_rl"] is False
    # This source does NOT launch Triton; static eligibility is not optimization.
    assert "return a @ b" in GOOD
    bad_api=rl.static_reward(WRONG_API,"matmul_basic_001")
    assert bad_api["value"] < 0
    assert "suspicious_triton_api" in bad_api["issue_codes"]
    assert rl.static_reward("def candidate(a,b):\n    return(\n",
                             "matmul_basic_001")["value"] == -1.
    assert rl.static_reward(
        "def candidate(x): return x\n",
        "matmul_basic_001")["value"] == -0.80
    assert rl.static_reward(
        "def candidate(a,b): return a @ b\n",
        "matmul_basic_001")["value"] == -0.55


def test_general_reward_not_restrictive_legacy_template():
    source = '''import triton as t
import triton.language as tl

@t.jit
def special(X, O):
    i = tl.program_id(0)
    tl.store(O + i, tl.load(X + i))

def candidate(a, b):
    return a @ b
'''
    grade=rl.static_reward(source,"matmul_basic_001")
    assert grade["value"] == 0
    assert grade["review_eligible"] is True
    assert grade["triton_evidence"] is True
    assert grade["validator_profile"] == GENERAL_PROFILE


def test_fixed_training_catalog_and_reserved_holdouts():
    tasks=eligible_ids()
    assert len(tasks)==50
    assert len(set(tasks))==50
    assert not set(tasks)&RESERVED_RL_HOLDOUT
    assert all(BY_ID[t].split=="train" for t in tasks)
    assert len(compare.PRIMARY_TASKS)==8
    assert all(BY_ID[t].split != "train" for t in compare.PRIMARY_TASKS)
    assert not set(compare.PRIMARY_TASKS)&set(tasks)


def _fake_checkpoint(tmp_path, monkeypatch):
    config=tmp_path/"checkpoint.json"
    config.write_text('{"model":"test-pinned-qwen"}')
    monkeypatch.setattr(night,"resolve_checkpoint",lambda _: {
        "model":"test-pinned-qwen",
        "revision":"a"*40,
        "snapshot":"/test/cache/snapshots/"+"a"*40,
    })
    return config


def test_overnight_plan_contains_50_tasks_no_candidate_execution(tmp_path,monkeypatch):
    cfg=_fake_checkpoint(tmp_path,monkeypatch)
    plan=night.experiment_plan(
        checkpoint_path=cfg,seed=42,passes=2,chunk_size=5,
        samples=2,max_tokens=768,hours=10)
    assert plan["task_count"]==50
    assert len(plan["batches"])==20
    assert sum(len(x["tasks"])*x["samples"]
               for x in plan["batches"])==200
    assert plan["candidate_gpu_execution"]=="strictly_disabled"
    assert plan["generated_python_import"]=="strictly_disabled"
    assert plan["gpu_correctness_reward"] is None
    assert plan["performance_reward"] is None
    assert plan["training_eligible"] is False
    assert len({x["batch_id"] for x in plan["batches"]})==20
    for epoch in (1,2):
        tasks=[t for batch in plan["batches"] if batch["epoch"]==epoch
               for t in batch["tasks"]]
        assert len(tasks)==50
        assert set(tasks)==set(eligible_ids())
    assert plan==night.experiment_plan(
        checkpoint_path=cfg,seed=42,passes=2,chunk_size=5,
        samples=2,max_tokens=768,hours=10)


def test_overnight_plan_rejects_invalid_parameters(tmp_path,monkeypatch):
    cfg=_fake_checkpoint(tmp_path,monkeypatch)
    with pytest.raises(ValueError):
        night.experiment_plan(checkpoint_path=cfg,passes=0)
    with pytest.raises(ValueError):
        night.experiment_plan(checkpoint_path=cfg,samples=1)
    with pytest.raises(ValueError):
        night.experiment_plan(checkpoint_path=cfg,max_tokens=5)
    with pytest.raises(ValueError):
        night.experiment_plan(checkpoint_path=cfg,hours=1000)
    monkeypatch.setattr(night, "eligible_ids", lambda: ["matmul_basic_001"]*50)
    with pytest.raises(ValueError):
        night.experiment_plan(checkpoint_path=cfg)


def test_overnight_resume_rejects_changed_checkpoint_and_manifest(tmp_path,monkeypatch):
    cfg=_fake_checkpoint(tmp_path,monkeypatch)
    run=tmp_path/"run"
    run.mkdir()
    record=night.experiment_plan(checkpoint_path=cfg)
    night._save(run/"manifest.json",record)
    got=night._read(run/"manifest.json")
    assert got==record
    with pytest.raises(ValueError,match="Resume settings"):
        night.run(run,checkpoint_path=cfg,resume=True,passes=3)
    with pytest.raises(ValueError,match="Run directory exists"):
        night.run(run,checkpoint_path=cfg,resume=False)


def test_inert_source_output_and_v35_review_compatibility(tmp_path):
    root=tmp_path/"comparison"
    root.mkdir()
    task=compare.PRIMARY_TASKS[0]
    row=compare._record(root,task,"base",
                        "def candidate(x):\\n    return x\\n",
                        17,True)
    assert row["gpu_correctness"]=="not_tested"
    assert row["gpu_performance"]=="not_measured"
    assert row["source_sha256"]==hashlib.sha256(
        (root/"outputs"/task/"base"/"candidate.py").read_bytes()).hexdigest()
    assert compare._summary(root)["models"]["base"]["generated"]==1
    assert (root/"outputs"/task/"base"/"candidate.py").exists()


def test_no_candidate_import_exec_docker_use_in_overnight_sources():
    root=Path(__file__).resolve().parents[1]
    for name in ("training/multitask_rl_general.py",
                 "training/v38_overnight.py","training/v38_compare.py"):
        source=(root/name).read_text()
        ast.parse(source)
    generated_source=(
        (root/"training/multitask_rl_general.py").read_text()
        .split("def static_reward(source, task_id):")[1]
        .split("def _source_file(")[0])
    assert "validate_general(source, task_id)" in generated_source
    assert "exec(" not in generated_source
    assert "eval(" not in generated_source
    assert "subprocess" not in generated_source
    # REINFORCE consumes token IDs, never executes model-authored source.
    assert "candidate_gpu_execution" in (root/"training/v38_overnight.py").read_text()


def test_does_not_claim_timing_or_model_quality_from_structural_rewards():
    grade=rl.static_reward(GOOD,"matmul_basic_001")
    assert grade["value"] <= 0
    assert grade["gpu_correctness"]=="not_tested"
    assert grade["training_eligible_for_gpu_rl"] is False

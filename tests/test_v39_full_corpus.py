"""v0.39 CPU-only full download, split and evidence-tier tests.

No model inference or source execution. Synthetic untrusted rows only.
"""
import ast
import hashlib
import json
from pathlib import Path

import pytest

from training import v39_corpus as corpus
from training import v39_reward as reward
from training import v39_sft as sft
from training import v39_rl as rl
from training import v39_compare as compare
from training import v39_overnight as night


GOOD = '''import torch
import triton
import triton.language as tl

@triton.jit
def _kernel(X,Y):
    i=tl.program_id(0)
    tl.store(Y+i,tl.load(X+i))
def candidate(x):
    output=torch.empty_like(x)
    _kernel[(1,)](x,output)
    return output
'''

BAD = '''import triton
import triton.language as tl
import torch

@triton.jit
def softmax_kernel(x_ptr, out, BLOCK:tl.constexpr):
    v=tl.zeros((BLOCK,),tl.float32)
    v[0]=tl.load(x_ptr)
    tl.sync_mem()
    return v

@triton.autotune
def candidate(x):
    return torch.empty_like(x)
'''


def hashtext(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def make_data(root,*,tasks=150,duplicate=True):
    root.mkdir(exist_ok=True)
    src=root/"source"
    src.mkdir()
    partition={s:[] for s in ("train","validation","test")}
    base_answer=GOOD
    for i in range(tasks):
        source="drkernel" if i<tasks-20 else "sakana_cuda"
        prompt=("Implement " + ("batched reduction" if i%2 else "elementwise "
                "SiLU") + " for input tensor shape "+str(i)+". " +
                "Please preserve all numerical behavior across shape "
                "and layout variations, including noncontiguous tensors. ")*2
        key=hashtext(f"py-reference-{i}")
        if i==1 and duplicate:
            prompt=("Implement elementwise SiLU for input tensor shape 0. " +
                    "Please preserve all numerical behavior across shape "
                    "and layout variations, including noncontiguous tensors. ")*2
        row={
            "id":("drkernel:" if source=="drkernel" else "sakana_cuda:")+str(i),
            "task_group_id":key,
            "source":source,
            "messages":[
                {"role":"user","content":prompt},
                {"role":"assistant","content":(
                    (base_answer+"\n# example "+str(i)) if source=="drkernel"
                    else "extern \"C\" __global__ void kernel() {}")}
            ],
            "metadata":{
                "reported_final_speedup":1.2,
                "performance_reward_eligible":False,
                "local_correctness_verified":False,
            }
        }
        # Simulate original v0.34 split by hashed reference task group.
        p=["train","validation","test"][i%20==18 and 1 or (2 if i%20==19 else 0)]
        partition[p].append(row)
    source_manifest={
        "version":"autokernel_curated_sft_v1",
        "performance_reward_eligible":False,
        "sources":["drkernel","sakana_cuda"],
        "source_raw_limit":0,
        "source_revisions":{
            "drkernel":{"repo":"hkust-nlp/drkernel-coldstart-8k","revision":"a"*40},
            "sakana_cuda":{"repo":"SakanaAI/AI-CUDA-Engineer-Archive","revision":"b"*40}
        },
        "source_license_claims":{"drkernel":"MIT","sakana_cuda":"CC-BY-4.0"},
        "source_counts":{"drkernel:raw":tasks-20,"sakana_cuda:raw":20},
        "retained_after_dedup_and_cap":tasks,
        "splits":{},
    }
    for split,rows in partition.items():
        p=src/(split+".jsonl")
        p.write_text("".join(json.dumps(row)+"\n" for row in rows),
                     encoding="utf8")
        source_manifest["splits"][split]={
            "examples":len(rows),
            "task_groups":len({r["task_group_id"] for r in rows}),
            "sha256":corpus.digest(p.read_bytes())
        }
    (src/"manifest.json").write_text(
        json.dumps(source_manifest,indent=2)+"\n",encoding="utf8")
    return src


def test_v39_audit_all_sources_no_loss_and_heldout_isolation(tmp_path):
    source=make_data(tmp_path)
    summary,parts=corpus.analyze(source,seed=123)
    assert summary["verified_source_record_count"]==150
    assert summary["quality_counts"]["source:drkernel"]==130
    assert summary["quality_counts"]["source:sakana_cuda"]==20
    assert summary["quality_counts"]["locally_verified_records"]==0 if "locally_verified_records" in summary["quality_counts"] else True
    assert summary["reference_implementation_availability"]["original_python_code_text"]=="NOT_RETAINED_IN_V34_CURATED_JSONL"
    assert sum(map(len,parts.values()))==150
    # The intentionally repeated prompt with different source group hashes
    # cannot cross new split boundaries.
    positions=[name for name,rows in parts.items()
               for r in rows if r["id"] in ("drkernel:0","drkernel:1")]
    assert positions==[positions[0],positions[0]]
    assert set(summary["family_counts"])=={"drkernel","sakana_cuda"}


def test_v39_prepare_verify_hashes_and_sft_preflight(tmp_path):
    source=make_data(tmp_path)
    dest=tmp_path/"prepared"
    manifest=corpus.prepare(source,dest,seed=42)
    assert manifest==corpus.verify(dest)
    assert sum(manifest["splits"][x]["examples"] for x in corpus.SPLITS)==150
    summary=sft.preflight(dest)
    assert summary["splits"]["train"]["eligible"]>30
    assert summary["splits"]["validation"]["eligible"]>=4
    assert summary["source_reference_code_local_verified"] is False
    train_groups={r["task_group_id"] for r in corpus._iterate(dest/"train.jsonl")}
    val_groups={r["task_group_id"] for r in corpus._iterate(dest/"validation.jsonl")}
    test_groups={r["task_group_id"] for r in corpus._iterate(dest/"test.jsonl")}
    assert not train_groups&val_groups
    assert not train_groups&test_groups
    assert not val_groups&test_groups
    assert len(rl.candidates(dest))>=20
    assert len(compare._heldouts(dest,per_split=1))==2
    (dest/"validation.jsonl").write_text("tampered")
    with pytest.raises(ValueError,match="hash"):
        corpus.verify(dest)


def test_v39_source_corruption_fails_closed(tmp_path):
    source=make_data(tmp_path)
    (source/"train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError,match="SHA"):
        corpus.analyze(source)


def test_v39_untrusted_reference_and_license_not_auto_authorized(tmp_path):
    source=make_data(tmp_path)
    dest=tmp_path/"prepared"
    corpus.prepare(source,dest)
    with pytest.raises(ValueError,match="acknowledge-unverified-data"):
        sft.train(dest,tmp_path/"not-created",
                  checkpoint_path=tmp_path/"missing",
                  acknowledge_unverified=False)
    with pytest.raises(ValueError,match="acknowledge-unverified-data"):
        night.run(hours=1,output=tmp_path/"never",
                  source=source,acknowledge_unverified=False)


def test_v39_reward_separates_static_and_gpu_evidence():
    good=reward.assess(GOOD)
    bad=reward.assess(BAD)
    assert good["structurally_clean"] is True
    assert good["static_proxy_reward"]==0
    assert bad["static_proxy_reward"]<0
    assert "nonexistent_tl_sync_mem" in bad["warnings_or_failures"]
    assert "tensor_subscript_assignment_in_jit" in bad["warnings_or_failures"]
    assert "autotune_applied_to_candidate_wrapper" in bad["warnings_or_failures"]
    for grade in (good,bad):
        assert grade["gpu_correctness"] is None
        assert grade["gpu_performance"] is None
        assert grade["training_reward_is_verified_correctness"] is False
        assert reward.evidence_ladder(static_result=grade)["can_use_for_verified_gpu_rl"] is False
        assert reward.evidence_ladder(static_result=grade,gpu_receipt={
            "status":"correctness_passed"})["can_use_for_verified_gpu_rl"] is False


def test_v39_reward_rejects_invalid_or_no_jit():
    assert reward.assess("def candidate(x):\n  return(\n")["static_proxy_reward"]==-1
    assert reward.assess("def candidate(x): return x\n")["static_proxy_reward"]==-.60
    assert reward.assess(GOOD.replace("def candidate(x):","def wrong(x):"))["static_proxy_reward"]==-.75
    assert reward.assess(GOOD.replace("tl.program_id(0)","triton.tid(0)"))["static_proxy_reward"]<0


def test_v39_rl_task_weights_with_duplicate_groups():
    feedback_good=reward.assess(GOOD)
    feedback_bad=reward.assess(BAD)
    rows=[
        {"group":"A","source":GOOD,"feedback":feedback_good},
        {"group":"A","source":BAD,"feedback":feedback_bad},
        {"group":"B","source":GOOD,"feedback":feedback_good},
        {"group":"B","source":GOOD,"feedback":feedback_good},
    ]
    weights,informative=rl._plan(rows)
    assert informative==1
    assert len(weights)==2
    assert abs(sum(weights.values()))<1e-12
    assert weights[0]>0
    assert weights[1]<0


def test_v39_source_files_parse_and_no_dynamic_execution():
    root=Path(__file__).resolve().parents[1]
    for module in ("training/v39_corpus.py","training/v39_sft.py",
                   "training/v39_rl.py","training/v39_reward.py",
                   "training/v39_compare.py","training/v39_overnight.py"):
        source=(root/module).read_text(encoding="utf8")
        ast.parse(source)
    source=(root/"training/v39_reward.py").read_text()
    assert "ast.parse(source)" in source
    assert "training_reward_is_verified_correctness" in source


def test_near_duplicate_cache_and_bounded_progress(monkeypatch):
    calls = []
    original = corpus._prompt_features

    def features(prompt):
        calls.append(prompt)
        return original(prompt)

    monkeypatch.setattr(corpus, "_prompt_features", features)
    base = " ".join(f"token{i}" for i in range(80))
    variants = [base, base.upper(), base + "!", base + " another"]
    rows = [
        {"source": "drkernel", "messages": [{"content": prompt}]}
        for prompt in variants
    ] * 2500
    uf = corpus.UnionFind(len(rows))
    stats = corpus.Counter()
    progress = []
    corpus._near_groups(rows, uf, .9, stats, progress.append)
    assert len(calls) == 3
    assert len({uf.find(i) for i in range(len(rows))}) == 1
    assert stats["near_candidate_posting_visits"] <= 4
    assert stats["near_candidate_pairs_checked"] == 1
    assert len(progress) == 11


def test_dense_near_duplicate_index_fails_at_posting_budget(monkeypatch):
    monkeypatch.setattr(corpus, "MAX_POSTING_VISITS", 3)
    # A constant signature deliberately sends unrelated features to hot buckets.
    class Hash:
        def digest(self):
            return bytes(8)

    monkeypatch.setattr(corpus.hashlib, "blake2b", lambda *args, **kwargs: Hash())
    rows = [
        {"source": "drkernel", "messages": [{"content":
            " ".join(f"token{i}_{j}" for j in range(30))}]}
        for i in range(10)
    ]
    with pytest.raises(ValueError, match="posting budget"):
        corpus._near_groups(rows, corpus.UnionFind(len(rows)), .9, corpus.Counter(), None)


def test_rl_uses_distinct_prompts_even_when_reference_group_matches(monkeypatch):
    rows = []
    for i in range(22):
        rows.append({
            "id": str(i), "source": "drkernel",
            "task_group_id": str(max(1, i)),
            "messages": [{"content": f"Generate a Triton kernel for task number {i}"}],
        })
    rows.append({**rows[0], "id": "repeat"})
    monkeypatch.setattr(rl, "verify", lambda _: None)
    monkeypatch.setattr(rl, "_iterate", lambda _: iter(rows))
    selected = rl.candidates("unused")
    assert len(selected) == 22
    assert len({item["group"] for item in selected}) == 21
    assert {item["id"] for item in selected} == {str(i) for i in range(22)}


def test_discovers_dataset_in_registered_worktree(tmp_path, monkeypatch):
    worktree = tmp_path / "worktree with spaces"
    dataset = worktree / "training/datasets/v34---full-fixture"
    dataset.mkdir(parents=True)
    (dataset / "manifest.json").write_text("{}")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(corpus.Path, "home", lambda: tmp_path)
    result = corpus.subprocess.CompletedProcess(
        args=[], returncode=0, stdout=f"worktree {worktree}\0HEAD deadbeef\0\0".encode()
    )
    monkeypatch.setattr(corpus.subprocess, "run", lambda *args, **kwargs: result)
    assert corpus.discover() == dataset.resolve()


def test_overnight_one_hour_budget_reserves_all_phases(tmp_path, monkeypatch):
    source = make_data(tmp_path)
    run_dir = tmp_path / "run"
    phases = []
    monkeypatch.setattr(night, "_check_runtime", lambda _: None)
    monkeypatch.setattr(night.time, "monotonic", lambda: 0)

    def phase(folder, label, command, deadline):
        phases.append(label)
        assert deadline == 3600
        if label == "SFT":
            minutes = float(command[command.index("--minutes") + 1])
            assert 5 <= minutes <= 27
            adapter = folder / "sft/adapter"
            adapter.mkdir(parents=True)
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(b"test")
            night._save(folder / "sft/report.json", {
                "status": "complete", "adapter_sha256": night._sha(weights),
            })
        elif label == "ON_POLICY_RL_STATIC_PROXY":
            adapter = folder / "rl/final"
            adapter.mkdir(parents=True)
            weights = adapter / "adapter_model.safetensors"
            weights.write_bytes(b"test")
            night._save(folder / "rl/final_report.json", {
                "status": "partial_walltime_budget", "training_groups_visited": 1,
                "model_generated_trajectories": 2, "optimizer_updates": 1,
                "gpu_correctness_reward": None, "final_adapter": str(adapter),
                "final_adapter_sha256": night._sha(weights),
            })
        else:
            assert Path(command[command.index("--rl-adapter") + 1]) == folder / "rl/final"
            (folder / "heldout").mkdir()
            night._save(folder / "heldout/summary.json", {"status": "complete"})

    monkeypatch.setattr(night, "_phase", phase)
    assert night.run(hours=1, output=run_dir, source=source, seed=42,
                     heldout_per_split=1, acknowledge_unverified=True) == run_dir
    assert phases == ["SFT", "ON_POLICY_RL_STATIC_PROXY", "MATCHED_HELDOUT_STATIC_ONLY"]
    assert night.status(run_dir)["generated_code_executed"] is False

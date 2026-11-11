"""CPU tests for v45 on-policy GitHub hand-off; NO model inference or code execution."""
import hashlib
import json

import pytest

from training.v43_git_review import PROMPT, prepare, records
from training.v44_scoring_contract import POLICY_ID, POLICY_SHA256
from training.v45_policy_rl import (
    VERSION, audit, balanced_selection, load_scored, sha_bytes,
)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def make_recovery(tmp_path, n=26):
    recovered = tmp_path / "recovered"
    inventory = tmp_path / "inventory"
    recovered.mkdir()
    inventory.mkdir()
    refs, inv = [], []
    for i in range(n):
        source = (
            "import torch\nimport torch.nn as nn\n"
            + "# documented synthetic shape constraints\n" * 12
            + "class Model(nn.Module):\n"
            "    def __init__(self): super().__init__()\n"
            "    def forward(self, x):\n"
            f"        return torch.sigmoid(x + {i}.0) * torch.relu(x)\n"
            "def get_inputs(): return [torch.randn(8,8)]\n"
            "def get_init_inputs(): return []\n"
        )
        task_id = f"drkernel:{i}"
        gid = sha("group-" + str(i))
        refs.append({
            "upstream_id": task_id, "task_group_id": gid,
            "split": "train", "python_reference_text": source,
            "source_reference_sha256": sha(source),
        })
        inv.append({
            "upstream_id": task_id, "task_group_id": gid,
            "split": "train",
            "reference_sha256": sha(source),
            "classification": "model_interface_present_unreviewed",
            "high_risk_calls_lexical": [],
        })
    ref_data = "".join(json.dumps(x) + "\n" for x in refs)
    inv_data = "".join(json.dumps(x) + "\n" for x in inv)
    (recovered / "references.jsonl").write_text(ref_data)
    (recovered / "manifest.json").write_text(json.dumps({
        "reference_trust": "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY",
        "references_jsonl_sha256": sha(ref_data),
        "records_recovered": n,
    }))
    (inventory / "inventory.jsonl").write_text(inv_data)
    (inventory / "summary.json").write_text(json.dumps({
        "input_references_sha256": sha(ref_data),
        "inventory_jsonl_sha256": sha(inv_data),
    }))
    return recovered, inventory


def test_balanced_selection_twenty_distinct_train_references(tmp_path):
    recovery, inventory = make_recovery(tmp_path)
    selected = balanced_selection(records(recovery, inventory), 20)
    assert len(selected) == 20
    assert len({r["task_group_id"] for r, _ in selected}) == 20
    assert all(r["split"] == "train" for r, _ in selected)


def synthetic_batch(tmp_path, count=2, reward_on_first=True):
    recovered, inventory = make_recovery(tmp_path)
    selection = balanced_selection(records(recovered, inventory), count)
    batch = tmp_path / "policy20"
    manifest = prepare(
        batch, recovered, inventory, count=count,
        selected_tasks=selection, generator=lambda *_: "class ModelNew:\n    pass\n")
    state = tmp_path / "local-state"
    initial = state / "initial_adapter"
    initial.mkdir(parents=True)
    adapter = initial / "adapter_model.safetensors"
    adapter.write_bytes(b"inert mock adapter")
    adapter_sha = sha_bytes(adapter.read_bytes())
    traces = []
    for i, (item, (row, _)) in enumerate(zip(manifest["tasks"], selection), 1):
        prompt = PROMPT + row["python_reference_text"]
        traces.append({
            "challenge_index": i,
            "task_id": item["task_id"],
            "prompt": prompt, "prompt_sha256": sha(prompt),
            "token_ids": [100, 101, 102], "prefix_length": 2,
            "candidate_sha256": item["candidate_sha256"],
            "generation_status": item["candidate_status"],
            "policy_adapter_sha256": adapter_sha,
        })
    text = "".join(json.dumps(x) + "\n" for x in traces)
    (batch / "policy_rollouts.jsonl").write_text(text)
    manifest.update({
        "policy_training_pilot": VERSION,
        "score_file_for_review": "scores-v1.jsonl",
        "policy_adapter_sha256": adapter_sha,
        "policy_rollouts_sha256": sha(text),
        "checkpoint_revision": "c" * 40,
        "policy_sample_count": count,
        "sampling": {"seed": 20261111, "temperature": 1.0,
                     "top_p": 1.0, "top_k": 0, "max_new_tokens": 1536},
    })
    (batch / "manifest.json").write_text(json.dumps(manifest))
    (state / "policy_state.json").write_text(json.dumps({
        "version": VERSION,
        "batch_name": "policy20",
        "initial_adapter_sha256": adapter_sha,
        "published_rollouts_sha256": sha(text),
        "sample_count": count,
        "checkpoint": {"revision": "c" * 40},
    }))
    reviews = []
    for i, task in enumerate(manifest["tasks"]):
        c, o = (8, 6) if i == 0 and reward_on_first else (0, 0)
        reviews.append({
            "policy_id": POLICY_ID, "policy_sha256": POLICY_SHA256,
            "challenge_id": task["challenge_id"],
            "task_id": task["task_id"],
            "reference_sha256": task["reference_sha256"],
            "candidate_sha256": task["candidate_sha256"],
            "scored_entrypoint": "ModelNew.forward",
            "review_status": "scored",
            "correctness_score": c, "optimization_score": o,
            "confidence": "medium", "issues": [],
            "rationale": "Mock review record for plumbing test only.",
            "evaluation_type": "llm_static_opinion",
            "verified_correctness": None, "measured_speedup": None,
            "execution_risk_status": "needs_manual_review",
            "execution_risk_findings": [],
            "static_review_execution_permission": False,
            "requires_separate_operator_approval": True,
        })
    (batch / "scores-v1.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in reviews))
    return batch, state


def test_audit_finds_reward_variation(tmp_path):
    batch, state = synthetic_batch(tmp_path)
    data = audit(batch, state)
    assert data["status"] == "ready"
    assert data["nonzero_rewards"] == 1
    assert data["benchmark_measured"] is False


def test_audit_detects_all_zero_rewards(tmp_path):
    batch, state = synthetic_batch(tmp_path, reward_on_first=False)
    assert audit(batch, state)["status"] == "no_reward_variation"


def test_rejects_modified_local_adapter(tmp_path):
    batch, state = synthetic_batch(tmp_path)
    (state / "initial_adapter" / "adapter_model.safetensors").write_bytes(b"altered")
    with pytest.raises(ValueError, match="adapter"):
        load_scored(batch, state)


def test_rejects_modified_candidate(tmp_path):
    batch, state = synthetic_batch(tmp_path)
    item = json.loads((batch / "manifest.json").read_text())["tasks"][0]
    (batch / item["candidate_path"]).write_text("# altered")
    with pytest.raises(ValueError, match="Candidate source"):
        load_scored(batch, state)


def test_rejects_modified_policy_rollout(tmp_path):
    batch, state = synthetic_batch(tmp_path)
    file = batch / "policy_rollouts.jsonl"
    file.write_text(file.read_text() + "\n")
    with pytest.raises(ValueError, match="trajectories"):
        load_scored(batch, state)


def test_rejects_v43_scores_without_v1_policy(tmp_path):
    batch, state = synthetic_batch(tmp_path)
    path = batch / "scores-v1.jsonl"
    lines = path.read_text().splitlines()
    data = json.loads(lines[0])
    data.pop("policy_id")
    lines[0] = json.dumps(data)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="mandatory"):
        load_scored(batch, state)

def test_full_twenty_example_cpu_mock_review_audit(tmp_path):
    """Simulates twenty generation/review handoffs without model calls."""
    batch, state = synthetic_batch(tmp_path, count=20)
    result = audit(batch, state)
    assert result["total_candidates"] == 20
    assert result["scored"] == 20
    assert result["nonzero_rewards"] == 1
    assert result["status"] == "ready"
    assert result["source_executed"] is False

def test_offpolicy_sampling_is_rejected(tmp_path):
    batch, state = synthetic_batch(tmp_path)
    p = batch / "manifest.json"
    manifest = json.loads(p.read_text())
    manifest["sampling"]["temperature"] = 0.8
    p.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="untruncated"):
        load_scored(batch, state)

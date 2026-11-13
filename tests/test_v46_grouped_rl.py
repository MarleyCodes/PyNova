"""v46 CPU-only tests: no untrusted code import, execution or model loading."""
import hashlib
import json

import pytest

from training.v43_git_review import prepare, records
from training.v46_grouped_rl import (
    POLICY_ID, PROMPT, SCORE_FILE, VERSION, active_advantages, audit,
    grouped_moderate_selection, load_scored, policy_sha256,
    quality_from_axes, sha_bytes,
)


def sha(blob):
    return hashlib.sha256(blob.encode()).hexdigest()


def make_inventory(tmp_path, n=8):
    recovery = tmp_path / "recovery"
    inventory = tmp_path / "inventory"
    recovery.mkdir()
    inventory.mkdir()
    refs, inv = [], []
    for i in range(n):
        original = (
            "import torch\nimport torch.nn as nn\n"
            + "# documented data/test contract\n" * 12
            + "class Model(nn.Module):\n"
            "    def __init__(self): super().__init__()\n"
            "    def forward(self, x):\n"
            f"        return torch.relu(x * {i+1}.0) + torch.sigmoid(x)\n"
            "def get_inputs(): return [torch.randn(8, 8)]\n"
            "def get_init_inputs(): return []\n"
        )
        uid = f"drkernel:{i}"
        gid = sha("group-" + str(i))
        refs.append({"upstream_id": uid, "task_group_id": gid,
                     "source_reference_sha256": sha(original),
                     "split": "train", "python_reference_text": original})
        inv.append({"upstream_id": uid, "task_group_id": gid, "split": "train",
                    "reference_sha256": sha(original),
                    "classification": "model_interface_present_unreviewed",
                    "high_risk_calls_lexical": []})
    ref_text = "".join(json.dumps(v) + "\n" for v in refs)
    inv_text = "".join(json.dumps(v) + "\n" for v in inv)
    (recovery / "references.jsonl").write_text(ref_text)
    (recovery / "manifest.json").write_text(json.dumps({
        "reference_trust": "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY",
        "references_jsonl_sha256": sha(ref_text), "records_recovered": n,
    }))
    (inventory / "inventory.jsonl").write_text(inv_text)
    (inventory / "summary.json").write_text(json.dumps({
        "input_references_sha256": sha(ref_text),
        "inventory_jsonl_sha256": sha(inv_text),
    }))
    return recovery, inventory


AXES = ("output_extraction", "interface_structure", "semantic_fidelity",
        "backend_feasibility", "optimization_reasoning")


def synthetic(tmp_path, all_same=False, all_blocked=False):
    recovery, inventory = make_inventory(tmp_path)
    selected = grouped_moderate_selection(records(recovery, inventory), 5, 4)
    seen_prompts = []

    def generator(prompt, model, timeout):
        seen_prompts.append(prompt)
        return ("import torch\nclass ModelNew(torch.nn.Module):\n"
                "    def __init__(self): super().__init__()\n"
                f"    def forward(self,x): return x + {len(seen_prompts)}\n")

    batch = tmp_path / "v46-grouped-mock"
    manifest = prepare(
        batch, recovery, inventory, count=20,
        selected_tasks=selected, allow_repeated_groups=True,
        prompt_template=PROMPT, generator=generator,
    )
    assert len(seen_prompts) == 20
    assert all(prompt == PROMPT + ref["python_reference_text"]
               for prompt, (ref, _) in zip(seen_prompts, selected))
    assert len({t["task_group_id"] for t in manifest["tasks"]}) == 5
    state = tmp_path / "v46-state"
    initial = state / "initial_adapter"
    initial.mkdir(parents=True)
    (initial / "adapter_model.safetensors").write_bytes(b"inert test adapter")
    adapter_sha = sha_bytes(b"inert test adapter")
    traces, scores = [], []
    for i, (task, (ref, _)) in enumerate(zip(manifest["tasks"], selected), 1):
        prompt = PROMPT + ref["python_reference_text"]
        traces.append({
            "challenge_index": i, "task_id": task["task_id"],
            "prompt": prompt, "prompt_sha256": sha(prompt),
            "token_ids": [55, 56, 57], "prefix_length": 2,
            "candidate_sha256": task["candidate_sha256"],
            "generation_status": task["candidate_status"],
            "policy_adapter_sha256": adapter_sha,
        })
        # Four outputs per task; one is deliberately unsafe and excluded.
        risk = ("blocked" if all_blocked or i % 4 == 0
                else "no_obvious_risk_identified")
        scores.append({
            "policy_id": POLICY_ID, "policy_sha256": policy_sha256(),
            "challenge_id": task["challenge_id"], "task_id": task["task_id"],
            "reference_sha256": task["reference_sha256"],
            "candidate_sha256": task["candidate_sha256"],
            "diagnostic_quality_score": (round(
                    quality_from_axes({
                        "output_extraction": 2, "interface_structure": 2,
                        "semantic_fidelity": 1 if all_same else ((i-1) % 4) + 1,
                        "backend_feasibility": 0, "optimization_reasoning": 0,
                    }) * 100, 2)),
            "axes": {"output_extraction": 2, "interface_structure": 2,
                     "semantic_fidelity": 1 if all_same else ((i-1) % 4) + 1,
                     "backend_feasibility": 0, "optimization_reasoning": 0},
            "evidence": {axis: "mock static example, purely for plumbing test"
                         for axis in AXES},
            "execution_risk_status": risk,
            "execution_risk_findings": [],
            "verified_correctness": None, "measured_speedup": None,
            "candidate_executed": False,
        })
    rollouts = "".join(json.dumps(t) + "\n" for t in traces)
    (batch / "policy_rollouts.jsonl").write_text(rollouts)
    (batch / SCORE_FILE).write_text("".join(json.dumps(t) + "\n" for t in scores))
    manifest.update({
        "policy_training_pilot": VERSION,
        "score_file_for_review": SCORE_FILE, "scoring_policy": POLICY_ID,
        "scoring_policy_sha256": policy_sha256(),
        "policy_adapter_sha256": adapter_sha,
        "policy_rollouts_sha256": sha(rollouts), "checkpoint_revision": "x"*40,
        "policy_sample_count": 20, "group_count": 5, "samples_per_group": 4,
        "sampling": {"temperature": 1.0, "top_p": 1.0, "top_k": 0,
                     "seed": 20261112, "max_new_tokens": 1024},
    })
    (batch / "manifest.json").write_text(json.dumps(manifest))
    (state / "policy_state.json").write_text(json.dumps({
        "version": VERSION, "batch_name": batch.name,
        "initial_adapter_sha256": adapter_sha,
        "published_rollouts_sha256": sha(rollouts),
        "scoring_policy_sha256": policy_sha256(),
        "sample_count": 20, "checkpoint": {"revision": "x"*40},
    }))
    return batch, state


def test_five_distinct_tasks_four_samples_each(tmp_path):
    recovery, inventory = make_inventory(tmp_path)
    chosen = grouped_moderate_selection(records(recovery, inventory), 5, 4)
    assert len(chosen) == 20
    assert len({row["task_group_id"] for row, _ in chosen}) == 5
    assert all(chosen[i][0]["task_group_id"] == chosen[i+3][0]["task_group_id"]
               for i in range(0, 20, 4))
    assert all(row["split"] == "train" for row, _ in chosen)


def test_repeated_groups_not_allowed_in_legacy_prepare(tmp_path):
    recovery, inventory = make_inventory(tmp_path)
    chosen = grouped_moderate_selection(records(recovery, inventory), 5, 4)
    with pytest.raises(ValueError, match="distinct"):
        prepare(tmp_path / "legacy", recovery, inventory, count=20,
                selected_tasks=chosen, generator=lambda *_: "pass\n")


def test_scoring_diagnostic_raw_uncapped():
    assert quality_from_axes({
        "output_extraction": 1, "interface_structure": 1,
        "semantic_fidelity": 5, "backend_feasibility": 0,
        "optimization_reasoning": 0,
    }) > 0.50
    with pytest.raises(ValueError, match="axis"):
        quality_from_axes({
            "output_extraction": 3, "interface_structure": 2,
            "semantic_fidelity": 2, "backend_feasibility": 0,
            "optimization_reasoning": 0,
        })


def test_audit_20_scores_grouped_variation(tmp_path):
    batch, state = synthetic(tmp_path)
    result = audit(batch, state)
    assert result["candidates"] == 20
    assert result["eligible_samples"] == 15
    assert result["active_samples"] == 15
    assert result["status"] == "ready"
    assert len(result["groups"]) == 5
    assert all(g["has_reward_contrast"] for g in result["groups"])
    _, _, selected = load_scored(batch, state)
    active, _, excluded = active_advantages(selected)
    assert len(active) == 15 and len(excluded) == 5
    for gid in set(item[0]["task_group_id"] for item in active):
        group = [item for item in active if item[0]["task_group_id"] == gid]
        assert abs(sum(item[-1] for item in group)) < 1e-10


def test_no_reward_variation(tmp_path):
    batch, state = synthetic(tmp_path, all_same=True)
    result = audit(batch, state)
    assert result["status"] == "no_learning_signal"
    assert result["active_samples"] == 0


def test_all_blocked_prevents_training(tmp_path):
    batch, state = synthetic(tmp_path, all_blocked=True)
    result = audit(batch, state)
    assert result["status"] == "no_learning_signal"
    assert result["active_samples"] == 0
    assert result["eligible_samples"] == 0


def test_tampered_candidate_rejected(tmp_path):
    batch, state = synthetic(tmp_path)
    task = json.loads((batch / "manifest.json").read_text())["tasks"][0]
    (batch / task["candidate_path"]).write_text("altered source")
    with pytest.raises(ValueError, match="modified"):
        load_scored(batch, state)


def test_tampered_adapter_rejected(tmp_path):
    batch, state = synthetic(tmp_path)
    (state / "initial_adapter" / "adapter_model.safetensors").write_bytes(b"altered")
    with pytest.raises(ValueError, match="adapter"):
        load_scored(batch, state)


def test_tampered_policy_hash_rejected(tmp_path):
    batch, state = synthetic(tmp_path)
    data = json.loads((batch / "manifest.json").read_text())
    data["scoring_policy_sha256"] = "0"*64
    (batch / "manifest.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="policy"):
        load_scored(batch, state)


def test_tampered_score_source_identity_rejected(tmp_path):
    batch, state = synthetic(tmp_path)
    path = batch / SCORE_FILE
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["candidate_sha256"] = "f"*64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="identity"):
        load_scored(batch, state)


def test_tampered_group_counts_rejected(tmp_path):
    batch, state = synthetic(tmp_path)
    p = batch / "manifest.json"
    manifest = json.loads(p.read_text())
    manifest["tasks"][0]["task_group_id"] = manifest["tasks"][5]["task_group_id"]
    p.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="five groups|share a group ID"):
        load_scored(batch, state)


def test_tampered_reward_fails_formula(tmp_path):
    batch, state = synthetic(tmp_path)
    p = batch / SCORE_FILE
    rows = [json.loads(line) for line in p.read_text().splitlines()]
    rows[0]["diagnostic_quality_score"] = 99
    p.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="inconsistent"):
        load_scored(batch, state)

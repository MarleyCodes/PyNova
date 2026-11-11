"""v43 CPU-only tests; untrusted source never executed and no remote calls."""
import hashlib
import json
from pathlib import Path

import pytest

from training.v43_git_review import (
    VERSION, choose, prepare, export_rewards, records,
)


def sh(text):
    return hashlib.sha256(text.encode()).hexdigest()


def fixture(tmp_path, n=5):
    recovery = tmp_path / "recovery"
    inventory = tmp_path / "inventory"
    recovery.mkdir()
    inventory.mkdir()
    reference_rows, index_rows = [], []
    for i in range(n):
        source = (
            "import torch\nimport torch.nn as nn\n"
            + ("# synthetic inert reference payload\n" * 10)
            + "class Model(nn.Module):\n"
            "    def __init__(self): super().__init__()\n"
            "    def forward(self, x):\n"
            f"        return torch.relu(x + {i}.0) * torch.sigmoid(x)\n"
            "def get_inputs(): return [torch.randn(8, 8)]\n"
            "def get_init_inputs(): return []\n"
        )
        task_group = sh("task" + str(i))
        reference_rows.append({
            "upstream_id": f"drkernel:{i}",
            "python_reference_text": source,
            "source_reference_sha256": sh(source),
            "task_group_id": task_group,
            "split": "train",
        })
        index_rows.append({
            "upstream_id": f"drkernel:{i}",
            "reference_sha256": sh(source),
            "task_group_id": task_group,
            "split": "train",
            "classification": "model_interface_present_unreviewed",
            "high_risk_calls_lexical": [],
            "has_nn_parameter_lexical": False,
            "has_register_buffer_lexical": False,
        })
    data = "".join(json.dumps(row) + "\n" for row in reference_rows)
    index = "".join(json.dumps(row) + "\n" for row in index_rows)
    (recovery / "references.jsonl").write_text(data)
    (recovery / "manifest.json").write_text(json.dumps({
        "reference_trust": "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY",
        "references_jsonl_sha256": sh(data), "records_recovered": n}))
    (inventory / "inventory.jsonl").write_text(index)
    (inventory / "summary.json").write_text(json.dumps({
        "input_references_sha256": sh(data),
        "inventory_jsonl_sha256": sh(index)}))
    return recovery, inventory


def test_selects_distinct_training_tasks(tmp_path):
    r, i = fixture(tmp_path, 20)
    selected = choose(records(r, i), 20)
    assert len(selected) == 20
    assert len({x[0]["upstream_id"] for x in selected}) == 20
    assert all(x[0]["split"] == "train" for x in selected)


def test_generates_review_docs_without_executing_source(tmp_path):
    recovery, inventory = fixture(tmp_path)
    batch = tmp_path / "pilot-20"
    marker = tmp_path / "never_executed"
    calls = []
    def fake(prompt, model, timeout):
        calls.append((prompt, model, timeout))
        return (
            "class ModelNew:\n"
            f"    s = open({str(marker)!r}, 'w').write('bad')\n"
            "    def forward(self,x): return x\n"
        )
    result = prepare(batch, recovery, inventory, count=2, generator=fake)
    assert result["version"] == VERSION
    assert len(result["tasks"]) == 2
    assert len(calls) == 2
    assert not marker.exists()
    for task in result["tasks"]:
        assert (batch / task["review_path"]).exists()
        assert (batch / task["candidate_path"]).exists()
        assert task["candidate_status"] == "syntax_valid_not_executed"


def test_manifest_sha_mismatch_prevents_generation(tmp_path):
    recovery, inventory = fixture(tmp_path)
    path = inventory / "inventory.jsonl"
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="provenance"):
        records(recovery, inventory)


def test_export_rejects_wrong_candidate_digest(tmp_path):
    recovery, inventory = fixture(tmp_path)
    batch = tmp_path / "pilot-20"
    prepare(batch, recovery, inventory, count=1,
            generator=lambda *_: "def candidate(x): return x\n")
    task = json.loads((batch / "manifest.json").read_text())["tasks"][0]
    (batch / "scores.jsonl").write_text(json.dumps({
        "challenge_id": task["challenge_id"],
        "task_id": task["task_id"],
        "candidate_sha256": "0" * 64,
        "evaluation_type": "llm_static_opinion",
        "verified_correctness": None, "measured_speedup": None,
        "correctness_score": 9, "optimization_score": 6,
        "confidence": "medium", "rationale": "Static review only",
    }) + "\n")
    with pytest.raises(ValueError, match="mismatch"):
        export_rewards(batch, tmp_path / "rewards.jsonl")


def test_export_scores_are_offline_proxy_not_verified_rl(tmp_path):
    recovery, inventory = fixture(tmp_path)
    batch = tmp_path / "pilot-20"
    prepare(batch, recovery, inventory, count=1,
            generator=lambda *_: "def candidate(x): return x\n")
    task = json.loads((batch / "manifest.json").read_text())["tasks"][0]
    (batch / "scores.jsonl").write_text(json.dumps({
        "challenge_id": task["challenge_id"],
        "task_id": task["task_id"],
        "candidate_sha256": task["candidate_sha256"],
        "evaluation_type": "llm_static_opinion",
        "verified_correctness": None, "measured_speedup": None,
        "correctness_score": 8, "optimization_score": 7,
        "confidence": "medium", "rationale": "Plausible equivalence",
    }) + "\n")
    out = tmp_path / "rewards.jsonl"
    export_rewards(batch, out)
    reward = json.loads(out.read_text())
    assert reward["reward"] == round(.8**2 * (.8 + .2 * .7), 6)
    assert reward["verified_correctness"] is None
    assert reward["on_policy_rl_trajectory"] is False

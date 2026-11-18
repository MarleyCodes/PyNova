"""CPU contract tests: shared Dataset tasks, v46 reward, exact source identity."""
import copy
import json
from pathlib import Path

import pytest

from training import drkernel_corpus_bridge as bridge
from training import drkernel_policy_rl as runtime
from training.v46_grouped_rl import POLICY_ID

REFERENCE = """
import torch
import torch.nn as nn
class Model(nn.Module):
    def forward(self, x):
        return torch.relu(x)
def get_inputs():
    return [torch.randn(3, 5)]
def get_init_inputs():
    return []
""".strip() + "\n"


def put_jsonl(path, contents):
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n"
                            for row in contents), encoding="utf-8")


def row(task, split, parent, group=None):
    return {
        "task_id": task, "split": split,
        "parent_task_id": parent,
        "task_group_id": group or parent,
        "reference_python_text": REFERENCE,
        "reference_sha256": bridge.digest(REFERENCE.encode()),
        "input_provider": "source_helpers",
        "correctness_contract": {
            "task_id": task, "sha256": "a"*64,
            "verifier": "dataset_native_v2",
            "backend_requirements": {"must_execute_triton": True},
        },
        "target_source": None,
    }


def fixture(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    data = {
        "train": [row("train_001", "train", "parent_train")],
        "dev": [row("dev_001", "dev", "parent_dev")],
        "final": [row("final_001", "final", "parent_final")],
    }
    specs = {}
    for split, entries in data.items():
        path = dataset / (split + ".jsonl")
        put_jsonl(path, entries)
        specs[split] = {
            "path": path.name, "sha256": bridge.digest(path.read_bytes()),
            "count": len(entries)}
    (dataset / "manifest.json").write_text(json.dumps({
        "schema_version": bridge.VERSION,
        "owner": "Dataset", "source_revision": "frozen-upstream-rev",
        "required_interface": "triton_python_ModelNew", "files": specs}))
    manifest, tasks, manifest_sha = bridge.load_task_bundle(dataset)
    return dataset, manifest, tasks, manifest_sha


def rollout(task, manifest_sha, i, origin="fresh_on_policy"):
    return {
        "schema_version": bridge.ROLLOUT_VERSION,
        "rollout_id": f"{task['task_id']}--{i:04d}",
        "task_id": task["task_id"],
        "parent_task_id": task["parent_task_id"],
        "task_group_id": task["task_group_id"],
        "split": task["split"],
        "reference_sha256": task["reference_sha256"],
        "contract_sha256": task["correctness_contract"]["sha256"],
        "task_manifest_sha256": manifest_sha,
        "prompt_sha256": "b"*64,
        "raw_response_sha256": "c"*64,
        "candidate_sha256": "d"*64,
        "generation": {"do_sample": True, "temperature": 1.0,
                       "top_p": 1.0, "max_new_tokens": 4096},
        "origin": origin,
        "sampled_policy_step": 0,
        "base_revision_sha256": "e"*64,
        "tokenizer_sha256": "f"*64,
        "policy_adapter_sha256": "1"*64,
        "token_ids": [11, 12, 13, 14] if origin == "fresh_on_policy" else None,
        "prefix_length": 2 if origin == "fresh_on_policy" else None,
        "source_executed": False,
    }


def review(rollout, score, risk="no_obvious_risk_identified"):
    axes = {
        "output_extraction": 2,
        "interface_structure": 3,
        "semantic_fidelity": score,
        "backend_feasibility": 2,
        "optimization_reasoning": 1,
    }
    return {
        "rollout_id": rollout["rollout_id"],
        "challenge_id": rollout["rollout_id"],
        "task_id": rollout["task_id"],
        "reference_sha256": rollout["reference_sha256"],
        "candidate_sha256": rollout["candidate_sha256"],
        "prompt_sha256": rollout["prompt_sha256"],
        "raw_response_sha256": rollout["raw_response_sha256"],
        "policy_id": POLICY_ID,
        "policy_sha256": bridge.digest(bridge.read(
            bridge.POLICY_PATH, 50000)),
        "axes": axes, "evidence": {
            key: f"Source-specific exact line citation for {key}"
            for key in axes
        },
        "execution_risk_status": risk,
        "execution_risk_findings": [],
        "verified_correctness": None, "measured_speedup": None,
        "candidate_executed": False,
    }


def test_dataset_parent_split_and_reference_helper_audit(tmp_path):
    dataset, _, tasks, _ = fixture(tmp_path)
    assert [len(tasks[k]) for k in bridge.SPLITS] == [1, 1, 1]
    train = dataset / "train.jsonl"
    original = [json.loads(train.read_text())]
    original[0]["parent_task_id"] = "parent_dev"
    put_jsonl(train, original)
    manifest = json.loads((dataset/"manifest.json").read_text())
    manifest["files"]["train"]["sha256"] = bridge.digest(train.read_bytes())
    (dataset/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="leaks"):
        bridge.load_task_bundle(dataset)


def test_manifest_rejects_missing_get_init_inputs(tmp_path):
    dataset, _, _, _ = fixture(tmp_path)
    p = dataset/"train.jsonl"
    entries = [json.loads(x) for x in p.read_text().splitlines()]
    new_ref = REFERENCE.replace("def get_init_inputs():", "def unrelated():")
    entries[0]["reference_python_text"] = new_ref
    entries[0]["reference_sha256"] = bridge.digest(new_ref.encode())
    put_jsonl(p, entries)
    manifest = json.loads((dataset/"manifest.json").read_text())
    manifest["files"]["train"]["sha256"] = bridge.digest(p.read_bytes())
    (dataset/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="get_init_inputs"):
        bridge.load_task_bundle(dataset)


def test_review_rubric_and_rloo_are_original_v46(tmp_path):
    _, manifest, tasks, sha = fixture(tmp_path)
    sample_rows = [rollout(tasks["train"][0], sha, i) for i in range(4)]
    source = tmp_path/"rollouts.jsonl"
    put_jsonl(source, sample_rows)
    samples, _ = bridge.validate_rollouts(source, manifest, tasks, sha)
    review_rows = [review(sample_rows[i], score)
                   for i, score in enumerate((1, 2, 4, 5))]
    review_rows[0]["execution_risk_status"] = "needs_manual_review"
    review_path = tmp_path/"reviews.jsonl"
    put_jsonl(review_path, review_rows)
    reviews = bridge.import_reviews(review_path, samples, tasks)
    assert reviews[sample_rows[0]["rollout_id"]]["quality"] > 0
    assert reviews[sample_rows[0]["rollout_id"]]["review_training_reward"] is None
    plan = bridge.rloo_plan(
        samples, reviews, current_step=0,
        current_adapter_sha256="1"*64)
    assert plan["active_count"] == 3
    assert len(plan["groups"]) == 1
    assert abs(sum(x["advantage"] for x in plan["active"])) < 1e-9
    assert plan["gradient_update_allowed"] is True
    # This is a reviewer reward contrast, NOT evidence of correct kernels.
    assert all(reviews[r]["verified_correctness"] is None for r in reviews)


def test_stale_and_external_rollouts_not_weight_updated(tmp_path):
    _, manifest, tasks, sha = fixture(tmp_path)
    samples = [rollout(tasks["train"][0], sha, i) for i in range(4)]
    samples[3]["origin"] = "historical_external"
    samples[3]["token_ids"] = None
    samples[3]["prefix_length"] = None
    path = tmp_path/"rollouts.jsonl"
    put_jsonl(path, samples)
    mapped, _ = bridge.validate_rollouts(path, manifest, tasks, sha)
    rp = tmp_path/"reviews.jsonl"
    put_jsonl(rp, [review(sample, i+1) for i, sample in enumerate(samples)])
    reviews = bridge.import_reviews(rp, mapped, tasks)
    plan = bridge.rloo_plan(mapped, reviews,
                            current_step=1, current_adapter_sha256="1"*64)
    assert plan["active_count"] == 0
    assert any(row[1] == "not_on_policy" for row in plan["excluded"])


def test_execution_claim_not_confused_with_verified_correctness(tmp_path):
    _, _, tasks, sha = fixture(tmp_path)
    r = rollout(tasks["dev"][0], sha, 0)
    execution_path = tmp_path/"execution.jsonl"
    put_jsonl(execution_path, [{
        "schema_version": bridge.EXECUTION_VERSION,
        "rollout_id": r["rollout_id"], "task_id": r["task_id"],
        "candidate_sha256": r["candidate_sha256"],
        "raw_response_sha256": r["raw_response_sha256"],
        "contract_sha256": r["contract_sha256"],
        "status": "correctness_passed",
        "dataset_audit_status": "independently_audited_from_worker_logs",
        "audit_receipt_sha256": "2"*64, "worker_log_sha256": "3"*64,
        "triton_launches": 1,
        "backend_trace_status": "actual_triton_execution_verified",
        "independent_audit_replayed_by_training": True,
    }])
    rows = bridge.import_execution(execution_path, {r["rollout_id"]: r}, tasks)
    assert rows[r["rollout_id"]]["gpu_verified"] is False
    assert rows[r["rollout_id"]]["execution_success"] is None
    report = bridge.reviewer_execution_alignment({r["rollout_id"]: r}, {}, rows)
    assert report["status"] == "insufficient_verified_dev_comparisons"


def test_success_requires_triton_execution_trace(tmp_path):
    _, _, tasks, sha = fixture(tmp_path)
    r = rollout(tasks["dev"][0], sha, 0)
    path = tmp_path/"results.jsonl"
    put_jsonl(path, [{
        "schema_version": bridge.EXECUTION_VERSION,
        "rollout_id": r["rollout_id"], "task_id": r["task_id"],
        "candidate_sha256": r["candidate_sha256"],
        "raw_response_sha256": r["raw_response_sha256"],
        "contract_sha256": r["contract_sha256"],
        "status": "correctness_passed",
        "dataset_audit_status": "independently_audited_from_worker_logs",
        "audit_receipt_sha256": "2"*64, "worker_log_sha256": "3"*64,
        "triton_launches": 0,
        "backend_trace_status": "reference_only_fallback",
    }])
    with pytest.raises(ValueError, match="cannot pass"):
        bridge.import_execution(path, {r["rollout_id"]: r}, tasks)


def test_corpus_rl_gpu_gate_blocks_small_dataset(tmp_path):
    _, _, tasks, _ = fixture(tmp_path)
    with pytest.raises(ValueError, match="Missing substantial"):
        runtime.verify_full_train_corpus(tasks)


def test_development_alignment_keeps_reward_separate(tmp_path):
    _, _, tasks, sha = fixture(tmp_path)
    r1 = rollout(tasks["dev"][0], sha, 0)
    r2 = rollout(tasks["dev"][0], sha, 1)
    review_rows = {r1["rollout_id"]: {"quality": 90.0},
                   r2["rollout_id"]: {"quality": 10.0}}
    execution_rows = {
        r1["rollout_id"]: {"gpu_verified": True, "execution_success": True},
        r2["rollout_id"]: {"gpu_verified": True, "execution_success": False},
    }
    # Already-audited *internal* fixtures test pure statistics only;
    # import_execution separately fails closed on untrusted claimed receipts.
    report = bridge.reviewer_execution_alignment(
        {r1["rollout_id"]: r1, r2["rollout_id"]: r2},
        review_rows, execution_rows)
    assert report["concordance"] == 1.0
    assert report["comparable_pairs"] == 1
    assert report["review_execution_reward_combination"] is None


def test_versioned_rollout_source_identity_and_settings(tmp_path):
    _, manifest, tasks, sha = fixture(tmp_path)
    r = rollout(tasks["train"][0], sha, 0)
    path = tmp_path/"rollouts.jsonl"
    r["generation"]["do_sample"] = False
    put_jsonl(path, [r])
    with pytest.raises(ValueError, match="stochastic"):
        bridge.validate_rollouts(path, manifest, tasks, sha)



def test_full_corpus_shards_do_not_split_parents():
    originals = []
    for i in range(257):
        for variant in range(2):
            originals.append({
                "task_id": f"t{i}_{variant}",
                "parent_task_id": f"family{i:03d}",
                "task_group_id": f"family{i:03d}",
            })
    first, spec0 = runtime.choose_shard(originals, 0, 128)
    second, spec1 = runtime.choose_shard(originals, 1, 128)
    assert spec0["shard_count"] == spec1["shard_count"] == 2
    parents0 = {x["parent_task_id"] for x in first}
    parents1 = {x["parent_task_id"] for x in second}
    assert not parents0.intersection(parents1)
    assert parents0 | parents1 == {
        x["parent_task_id"] for x in originals}
    assert len(parents0) >= 100 and len(parents1) >= 100


def test_actual_dataset_replay_hook_required_before_execution_pass(tmp_path):
    _, _, tasks, sha = fixture(tmp_path)
    r = rollout(tasks["dev"][0], sha, 0)
    execution_path = tmp_path/"execution.jsonl"
    put_jsonl(execution_path, [{
        "schema_version": bridge.EXECUTION_VERSION,
        "rollout_id": r["rollout_id"],
        "task_id": r["task_id"],
        "candidate_sha256": r["candidate_sha256"],
        "raw_response_sha256": r["raw_response_sha256"],
        "contract_sha256": r["contract_sha256"],
        "status": "correctness_passed",
        "dataset_audit_status": "independently_audited_from_worker_logs",
        "audit_receipt_sha256": "2"*64,
        "worker_log_sha256": "3"*64,
        "triton_launches": 2,
        "backend_trace_status": "actual_triton_execution_verified",
    }])
    replay_calls = []
    def independently_replay(row, sample, task):
        replay_calls.append(sample["rollout_id"])
        return {
            "source": "trusted_dataset_worker_replay",
            "task_id": sample["task_id"],
            "status": "correctness_passed",
            "candidate_sha256": sample["candidate_sha256"],
            "contract_sha256": task["correctness_contract"]["sha256"],
            "worker_log_sha256": "3"*64,
            "audit_receipt_sha256": "2"*64,
            "numerical_reference_replayed": True,
            "backend_trace_replayed": True,
            "audited_triton_launch_count": 2,
        }
    outcomes = bridge.import_execution(
        execution_path, {r["rollout_id"]: r}, tasks,
        independent_replay=independently_replay)
    assert replay_calls == [r["rollout_id"]]
    assert outcomes[r["rollout_id"]]["gpu_verified"] is True
    assert outcomes[r["rollout_id"]]["execution_success"] is True


def test_report_costs_abstains_when_review_duration_missing(tmp_path):
    path = tmp_path/"rollouts.jsonl"
    put_jsonl(path, [{"rollout_id": "a"}])
    reviews = tmp_path/"reviews.jsonl"
    put_jsonl(reviews, [{"review_wall_seconds": 1.25},
                        {"review_wall_seconds": 3.25}])
    costs = bridge.observed_costs(path, reviews, None)
    assert costs["review_wall_seconds"] == 4.5
    assert costs["review_seconds_per_candidate"] == 2.25
    assert costs["generation_wall_seconds"] is None
    assert costs["execution_wall_seconds"] is None
    assert costs["gpu_generation_cost_measured"] is False



def test_corpus_sft_imports_source_bound_dataset_verified_target(tmp_path):
    from training import drkernel_corpus_sft as sft
    dataset, _, _, _ = fixture(tmp_path)
    path = dataset/"train.jsonl"
    records = [json.loads(x) for x in path.read_text().splitlines()]
    source = ("import torch\nimport triton\nimport triton.language as tl\n"
              "@triton.jit\ndef kernel(X, Y, B: tl.constexpr): pass\n"
              "class ModelNew(torch.nn.Module):\n"
              "    def forward(self, x): return x\n")
    sha = bridge.digest(source.encode())
    records[0]["target_source"] = source
    records[0]["target_sha256"] = sha
    records[0]["target_evidence_file"] = "source-proof.json"
    put_jsonl(path, records)
    proof = {
        "schema_version": sft.EVIDENCE_VERSION,
        "task_id": "train_001", "candidate_source_sha256": sha,
        "contract_sha256": "a"*64,
        "status": "correctness_passed",
        "source_approved": True,
        "dataset_native_audit_passed": True,
        "actual_triton_launch_trace_verified": True,
        "triton_launch_count": 1, "cases_attempted": 10,
        "worker_sha256": "b"*64,
        "original_worker_logs_sha256": "c"*64,
        "independent_host_comparison_sha256": "d"*64,
    }
    proof_file = dataset/"source-proof.json"
    proof_file.write_text(json.dumps(proof))
    records[0]["target_evidence_sha256"] = bridge.digest(proof_file.read_bytes())
    put_jsonl(path, records)
    old = json.loads((dataset/"manifest.json").read_text())
    old["files"]["train"]["sha256"] = bridge.digest(path.read_bytes())
    (dataset/"manifest.json").write_text(json.dumps(old))
    _, _, eligible, parents = sft.verified_rows(dataset)
    assert len(eligible) == 1 and parents == {"parent_train"}
    assert eligible[0]["target_sha256"] == sha
    assert eligible[0]["evidence_sha256"] == bridge.digest(
        proof_file.read_bytes())
    # A self-edited evidence file must fail back-end trace checks.
    proof["actual_triton_launch_trace_verified"] = False
    proof_file.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match="manifest did not pin"):
        sft.verified_rows(dataset)



def test_prompt_for_corpus_reuses_previous_drkernel_prompt_b(tmp_path):
    from training.drkernel_poc_contract import build_prompt
    task = row("train_001", "train", "parent_train")
    assert runtime.prompt_for(task) == build_prompt(REFERENCE)
    assert "NUMERICAL AND LAYOUT RULES" in runtime.prompt_for(task)

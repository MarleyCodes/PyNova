"""CPU-only Dataset contract, masking and paired correctness regressions."""
import json
from pathlib import Path

import pytest

from training import drkernel_poc_contract as contract
from training import drkernel_poc_eval as compare
from training.v47_generation_ab import MODEL, REVISION


REF = ("import torch\nimport torch.nn as nn\n\n"
       "class Model(nn.Module):\n"
       "    def __init__(self): super().__init__()\n"
       "    def forward(self, x): return torch.abs(x)\n"
       "def get_inputs(): return []\n"
       "def get_init_inputs(): return []\n")
TARGET = ("import torch\nimport torch.nn as nn\n"
          "import triton\nimport triton.language as tl\n"
          "@triton.jit\n"
          "def abs_jit(x, y, N: tl.constexpr):\n"
          "    i = tl.arange(0, 128)\n"
          "    a = tl.load(x+i, i<N, other=0)\n"
          "    tl.store(y+i, tl.abs(a), i<N)\n"
          "class ModelNew(nn.Module):\n"
          "    def forward(self, x):\n"
          "        out = torch.empty_like(x)\n"
          "        abs_jit[(triton.cdiv(x.numel(),128),)](x,out,x.numel())\n"
          "        return out\n")


def put(root, name, value):
    raw = (json.dumps(value, sort_keys=True) + "\n").encode()
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(raw)
    return contract.sha(raw)


def fixture(root, ntrain=100, ndev=20, nfinal=50):
    manifest = {
        "schema_version": contract.VERSION,
        "owner": "Dataset",
        "checkpoint": {"model": MODEL, "revision": REVISION},
        "target_language_interface": contract.TARGET,
        "prompt_policy": "v47_prompt_B",
        "split_policy": "parent_and_template_group_disjoint",
        "correctness_evidence_policy": "dataset_verified_gpu_only",
        "splits": {},
    }
    for split, n, offset in [
        ("train", ntrain, 1000), ("dev", ndev, 3000),
        ("final", nfinal, 5000)
    ]:
        rows = []
        for i in range(n):
            uid = f"drkernel:{offset+i}"
            source = REF + f"# unique original {uid}\n"
            rec = {
                "task_id": uid, "parent_task_id": uid,
                "template_group_id": f"template:{offset+i}",
                "reference_source": source,
                "reference_sha256": contract.sha(source.encode()),
            }
            if split == "train":
                rec.update({
                    "target_source": TARGET,
                    "target_sha256": contract.sha(TARGET.encode()),
                })
                evidence = {
                    "schema_version": "pynova_dataset_gpu_target_receipt_v1",
                    "task_id": uid,
                    "candidate_sha256": rec["target_sha256"],
                    "reference_sha256": rec["reference_sha256"],
                    "status": "correctness_passed",
                    "tested_cases": 4, "failed_cases": 0,
                    "trusted_contract_sha256": "a"*64,
                    "approved_source_sha256": "b"*64,
                    "worker_receipt_sha256": "c"*64,
                }
                name = f"evidence/{offset+i}.json"
                rec["verification"] = {
                    "status": "gpu_correctness_passed",
                    "candidate_sha256": rec["target_sha256"],
                    "receipt_file": name,
                    "receipt_sha256": put(root, name, evidence),
                }
            else:
                name = f"contracts/{offset+i}.json"
                rec["evaluation_contract_file"] = name
                rec["evaluation_contract_sha256"] = put(root, name, {
                    "schema_version": "pynova_dataset_gpu_eval_contract_v1",
                    "task_id": uid, "reference_sha256": rec["reference_sha256"],
                    "training_eligible": False, "case_count": 4,
                })
            rows.append(rec)
        raw = "".join(json.dumps(r, sort_keys=True)+"\n" for r in rows).encode()
        (root / f"{split}.jsonl").write_bytes(raw)
        manifest["splits"][split] = {
            "file": f"{split}.jsonl", "sha256": contract.sha(raw), "count": n
        }
    put(root, "manifest.json", manifest)
    return manifest


class Tokenizer:
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert tokenize is True
        prefix = [42, 11, 13, 8, 19]
        if add_generation_prompt:
            assert len(messages) == 1
            return prefix
        assert len(messages) == 2
        target = messages[1]["content"]
        return prefix + [ord(x) for x in target] + [99]


def test_group_manifest_100_20_50(tmp_path):
    fixture(tmp_path)
    report, rows = contract.load(tmp_path, require_budget=True)
    assert report["split_counts"] == {"train": 100, "dev": 20, "final": 50}
    assert report["verified_train_receipts_recorded"] == 100
    assert report["budget_met"]
    assert all("target_source" not in r for r in rows["final"])
    assert all("evaluation_contract_sha256" in r for r in rows["dev"])
    assert "NUMERICAL AND LAYOUT RULES" in rows["train"][0]["prompt"]


def test_assistant_mask_and_complete_targets(tmp_path):
    fixture(tmp_path, 2, 1, 1)
    _, rows = contract.load(tmp_path)
    item = contract.tokenize_target(Tokenizer(), rows["train"][0], 2048)
    assert item["labels"][:5] == [-100]*5
    assert item["labels"][5:] == item["input_ids"][5:]
    assert item["target_tokens"] > 100
    with pytest.raises(ValueError, match="No examples were silently truncated"):
        contract.tokenize_target(Tokenizer(), rows["train"][0], 64)


def test_parent_leakage_rejected(tmp_path):
    manifest = fixture(tmp_path, 2, 1, 1)
    rows = [json.loads(s) for s in (tmp_path / "dev.jsonl").read_text().splitlines()]
    rows[0]["parent_task_id"] = "drkernel:1000"
    raw = (json.dumps(rows[0]) + "\n").encode()
    (tmp_path / "dev.jsonl").write_bytes(raw)
    manifest["splits"]["dev"]["sha256"] = contract.sha(raw)
    put(tmp_path, "manifest.json", manifest)
    with pytest.raises(ValueError, match="parent leakage"):
        contract.load(tmp_path)


def test_template_leakage_rejected(tmp_path):
    manifest = fixture(tmp_path, 2, 1, 1)
    rows = [json.loads(s) for s in (tmp_path / "final.jsonl").read_text().splitlines()]
    rows[0]["template_group_id"] = "template:1000"
    raw = (json.dumps(rows[0]) + "\n").encode()
    (tmp_path / "final.jsonl").write_bytes(raw)
    manifest["splits"]["final"]["sha256"] = contract.sha(raw)
    put(tmp_path, "manifest.json", manifest)
    with pytest.raises(ValueError, match="template leakage"):
        contract.load(tmp_path)


def test_bad_train_gpu_receipt_refused(tmp_path):
    fixture(tmp_path, 2, 1, 1)
    receipt = tmp_path / "evidence/1000.json"
    receipt.write_text(receipt.read_text().replace('"failed_cases": 0', '"failed_cases": 1'))
    with pytest.raises(ValueError, match="Dataset receipt"):
        contract.load(tmp_path)


def test_heldout_target_leakage_refused(tmp_path):
    manifest = fixture(tmp_path, 2, 1, 1)
    rows = [json.loads(s) for s in (tmp_path / "final.jsonl").read_text().splitlines()]
    rows[0]["target_source"] = TARGET
    raw = (json.dumps(rows[0]) + "\n").encode()
    (tmp_path / "final.jsonl").write_bytes(raw)
    manifest["splits"]["final"]["sha256"] = contract.sha(raw)
    put(tmp_path, "manifest.json", manifest)
    with pytest.raises(ValueError, match="Held-out task"):
        contract.load(tmp_path)


def test_missing_evaluation_contract_refused(tmp_path):
    fixture(tmp_path, 2, 1, 1)
    (tmp_path / "contracts/3000.json").write_text("{}")
    with pytest.raises(ValueError, match="contract bytes changed"):
        contract.load(tmp_path)


def test_strict_budget_refuses_small_synthetic(tmp_path):
    fixture(tmp_path, 2, 1, 1)
    with pytest.raises(ValueError, match="Missing planned"):
        contract.load(tmp_path, require_budget=True)


def test_tampered_source_path_symlink_refused(tmp_path):
    fixture(tmp_path, 2, 1, 1)
    (tmp_path / "contracts/3000.json").unlink()
    (tmp_path / "contracts/3000.json").symlink_to(tmp_path / "manifest.json")
    with pytest.raises(ValueError, match="contract bytes changed|symlink"):
        contract.load(tmp_path)


def test_paired_correctness_report():
    tasks = [f"drkernel:{i}" for i in range(50)]
    statuses = {}
    for i, uid in enumerate(tasks):
        statuses[(uid, "base")] = (
            "compile_failure" if i < 15 else
            "passed" if i < 30 else "incorrect_output")
        statuses[(uid, "adapter")] = (
            "passed" if i < 15 else
            "incorrect_output" if i < 20 else
            "passed" if i < 30 else "runtime_failure")
    result = compare.paired_summary(statuses, tasks)
    assert result["n_paired"] == 50
    assert result["wins"] == 15
    assert result["regressions"] == 5
    assert result["both_pass"] == 10
    assert result["both_fail"] == 20
    assert result["correctness"]["base"]["passed"] == 15
    assert result["correctness"]["adapter"]["passed"] == 25
    assert result["paired_rate_difference"] == pytest.approx(0.2)
    assert 0 < result["mcnemar_exact_two_sided_p"] < 0.05


def test_same_pinned_prompts_in_both_generation_arms(tmp_path):
    fixture(tmp_path, 2, 1, 1)
    audit, rows = contract.load(tmp_path)
    training = {"adapter_sha256": "d"*64}
    b = compare.output_manifest("dev", "base", audit, training, "a"*64, rows["dev"])
    a = compare.output_manifest("dev", "adapter", audit, training, "a"*64, rows["dev"])
    assert a["decoding"] == b["decoding"]
    assert a["prompt_sha256"] == b["prompt_sha256"]
    assert a["evaluation_contract_sha256"] == b["evaluation_contract_sha256"]
    assert a["adapter_sha256"] == b["adapter_sha256"]
    assert a["arm"] != b["arm"]


def test_synthetic_smoke_is_inert_short_modelnew_training_text():
    from training import drkernel_poc_smoke as smoke
    row = smoke.sample()
    assert row["task_id"].startswith("synthetic:")
    assert "triton.jit" in row["target_source"]
    encoded = contract.tokenize_target(Tokenizer(), row, 2048)
    assert encoded["prefix_tokens"] == 5
    assert encoded["target_tokens"] > 16
    assert all(x == -100 for x in encoded["labels"][:5])
    assert encoded["labels"][5:] == encoded["input_ids"][5:]


def test_stage_exact_source_without_execution():
    from training.drkernel_poc_stage import extract_exact
    raw = TARGET.encode("utf-8")
    candidate, mode = extract_exact(raw)
    assert candidate == raw
    assert mode == "raw_python"
    assert contract.sha(candidate) == contract.sha(raw)


def test_stage_does_not_repair_invalid_generated_source():
    from training.drkernel_poc_stage import extract_exact
    with pytest.raises((SyntaxError, ValueError)):
        extract_exact(b"```python\nclass ModelNew(\n```")


def test_stage_extracts_one_fence_only():
    from training.drkernel_poc_stage import extract_exact
    source, method = extract_exact(
        ("```python\n" + TARGET + "```\n").encode("utf-8"))
    assert source == (TARGET.strip() + "\n").encode("utf-8")
    assert method == "single_python_fence"


def test_stage_fenced_python_surrounded_by_model_commentary():
    from training.drkernel_poc_stage import extract_exact
    raw = ("I will implement this with Triton.\n\n```python\n"
           + TARGET + "```\n\nThis handles NaNs.\n").encode("utf-8")
    candidate, mode = extract_exact(raw)
    assert mode == "single_python_fence"
    assert candidate == (TARGET.strip() + "\n").encode("utf-8")
    assert contract.sha(candidate) != contract.sha(raw)


def test_stage_rejects_multiple_fences_without_joining_or_picking():
    from training.drkernel_poc_stage import extract_exact
    raw = ("```python\n" + TARGET + "```\n"
           + "```python\n" + TARGET + "```\n").encode("utf-8")
    with pytest.raises(ValueError, match="Multiple code fences"):
        extract_exact(raw)


def test_stage_rejects_unclosed_python_fence():
    from training.drkernel_poc_stage import extract_exact
    with pytest.raises(ValueError, match="Unclosed"):
        extract_exact(("```python\n" + TARGET).encode("utf-8"))


def test_stage_rejects_naked_prose_python_without_fence():
    from training.drkernel_poc_stage import extract_exact
    with pytest.raises(ValueError, match="Expected raw Python"):
        extract_exact(("Here is the code:\n" + TARGET).encode("utf-8"))


def test_stage_rejects_ambiguous_unlabeled_non_python_fence():
    from training.drkernel_poc_stage import extract_exact
    with pytest.raises(ValueError, match="Only a Python-labeled"):
        extract_exact(("```javascript\n" + TARGET + "```").encode("utf-8"))

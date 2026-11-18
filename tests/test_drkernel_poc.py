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


UNSAFE_TRITON_STRIDED = """
import torch
import triton
import triton.language as tl

if True:
    @triton.jit
    def compute(x_ptr, out_ptr, n_elements, x_stride, BLOCK: tl.constexpr):
        offs = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        idx = offs * x_stride
        values = tl.load(x_ptr + idx, mask=mask, other=0.0)
        tl.store(out_ptr + offs, values, mask=mask)

class ModelNew(torch.nn.Module):
    def forward(self, x):
        out = torch.empty_like(x)
        compute[(triton.cdiv(x.numel(), 128),)](
            x, out, x.numel(), x.stride(0), BLOCK=128)
        return out
"""


def test_static_veto_detects_exact_multidim_stride0_pointer_error():
    from training.drkernel_poc_static_veto import evidence_from_ast, REASON
    proof = evidence_from_ast(UNSAFE_TRITON_STRIDED.encode())
    assert proof["rule_id"] == REASON
    assert proof["witness"]["numel"] == 6
    assert proof["witness"]["computed_pointer_offset"] == 15
    assert proof["witness"]["last_valid_contiguous_storage_offset"] == 5
    assert proof["gpu_executed"] is False


def test_static_veto_catches_contiguous_2d_input_variant():
    from training.drkernel_poc_static_veto import evidence_from_ast
    source = (UNSAFE_TRITON_STRIDED
              .replace("out = torch.empty_like(x)",
                       "x_contig = x.contiguous()\n        out = torch.empty_like(x_contig)")
              .replace("x, out, x.numel(), x.stride(0),",
                       "x_contig, out, x.numel(), x_contig.stride(0),"))
    proof = evidence_from_ast(source.encode())
    assert proof["rule_id"] == "flattened_multidim_stride0_out_of_bounds"


def test_static_veto_refuses_safe_linear_index():
    from training.drkernel_poc_static_veto import evidence_from_ast
    source = UNSAFE_TRITON_STRIDED.replace(
        "idx = offs * x_stride", "idx = offs"
    )
    with pytest.raises(ValueError, match="No unique evidence"):
        evidence_from_ast(source.encode())


def test_paired_summary_counts_unevaluated_gpu_cases_separately():
    results = {
        ("drkernel_7665_nanmask", "base"): "static_safety_rejection",
        ("drkernel_7665_nanmask", "adapter"): "static_safety_rejection",
    }
    scored = compare.paired_summary(results, ["drkernel_7665_nanmask"])
    assert scored["wins"] == 0
    assert scored["regressions"] == 0
    assert scored["both_fail"] == 1
    assert scored["correctness"]["base"]["pre_execution_safety_rejections"] == 1
    assert scored["correctness"]["adapter"]["pre_execution_safety_rejections"] == 1
    assert scored["correctness"]["base"]["gpu_executed_outcome_count"] == 0
    assert scored["correctness"]["adapter"]["gpu_executed_outcome_count"] == 0
    assert scored["paired_rate_difference"] == 0
    assert scored["mcnemar_exact_two_sided_p"] == 1


def test_dev_selection_binds_file_hash_and_tie_rule(tmp_path):
    from training.drkernel_poc_eval import selection_valid
    from training.drkernel_poc_contract import sha as digest
    report = {
        "split": "dev", "dataset_manifest_sha256": "a"*64,
        "adapter_sha256": "b"*64, "feasibility_only": True,
        "n_paired": 1, "wins": 0, "regressions": 0,
    }
    raw = (json.dumps(report) + "\n").encode()
    (tmp_path / "dev-comparison.json").write_bytes(raw)
    selection = {
        "schema_version": "pynova_drkernel_dev_selection_v1",
        "source_split": "dev", "selected_arm": "base",
        "dataset_manifest_sha256": "a"*64,
        "adapter_sha256": "b"*64,
        "final_was_not_inspected_for_selection": True,
        "selection_policy": "single_pilot_adapter_only_if_net_correctness_wins_positive",
        "dev_result_filename": "dev-comparison.json",
        "dev_result_sha256": digest(raw),
    }
    path = tmp_path / "dev_selection.json"
    path.write_text(json.dumps(selection))
    audit = {"manifest_sha256": "a"*64, "feasibility_only": True,
             "split_counts": {"dev": 1}}
    train = {"adapter_sha256": "b"*64}
    assert selection_valid(path, audit, train)["selected_arm"] == "base"
    selection["selected_arm"] = "adapter"
    path.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="contradicts"):
        selection_valid(path, audit, train)


FINAL_DIRECT_CALL_FIXTURE = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

if True:
    @triton.jit
    def _scale_bias_kernel(x_ptr, y_ptr, weight, bias, n_elements, n_cols):
        offs = tl.program_id(axis=0) * n_cols + tl.arange(0, n_cols)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0)
        tl.store(y_ptr + offs, x, mask=mask)

class ModelNew(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(scale))
        self.register_buffer("bias", torch.tensor(0.3))

    def forward(self, x):
        grid = (triton.cdiv(x.numel(), 1024),)
        _scale_bias_kernel(x, x, 1., 0., x.numel(), 1024)
        return x
"""


def test_final_source_review_identifies_direct_jit_call():
    from training.drkernel_poc_final_static import invalid_triton_launch, REASON
    proof = invalid_triton_launch(FINAL_DIRECT_CALL_FIXTURE.encode())
    assert proof["reason"] == REASON
    assert proof["source_executed"] is False
    assert proof["prediction_not_observed_execution"] is True
    assert proof["additional_untested_issue"] == "tl.arange_uses_non_constexpr_n_cols"


def test_final_source_review_rejects_correct_launch():
    from training.drkernel_poc_final_static import invalid_triton_launch
    source = FINAL_DIRECT_CALL_FIXTURE.replace(
        "_scale_bias_kernel(x, x, 1., 0., x.numel(), 1024)",
        "_scale_bias_kernel[grid](x, x, 1., 0., x.numel(), 1024)")
    with pytest.raises(ValueError, match="Not the frozen direct-call failure"):
        invalid_triton_launch(source.encode())


def test_final_source_review_rejects_constexpr_corrected_signature():
    from training.drkernel_poc_final_static import invalid_triton_launch
    source = FINAL_DIRECT_CALL_FIXTURE.replace(
        "n_elements, n_cols):", "n_elements, n_cols: tl.constexpr):")
    with pytest.raises(ValueError, match="Frozen n_cols"):
        invalid_triton_launch(source.encode())

"""CPU-only tests for strict SFT label gate and 8,920-reference corpus audit."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from training.v47_sft_dataset import (
    VERSION, audit_drkernel, prepare, validate_sft_rows,
)


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fixture_corpus(tmp_path, n_train=4, n_validation=1, n_test=1):
    refdir = tmp_path / "recovered"
    invdir = tmp_path / "inventory"
    refdir.mkdir()
    invdir.mkdir()
    refs, inv = [], []
    splits = ["train"] * n_train + ["validation"] * n_validation + ["test"] * n_test
    for i, split in enumerate(splits):
        source = (
            "import torch\nimport torch.nn as nn\n"
            "class Model(nn.Module):\n"
            "    def forward(self, x):\n"
            f"        return torch.relu(x + {i}.0)\n"
            "def get_inputs(): return [torch.randn(8, 8)]\n"
            "def get_init_inputs(): return []\n"
        )
        uid = f"drkernel:{i}"
        group = sha(f"group-{i}")
        refs.append({
            "upstream_id": uid, "task_group_id": group, "split": split,
            "python_reference_text": source, "source_reference_sha256": sha(source)
        })
        inv.append({
            "upstream_id": uid, "task_group_id": group, "split": split,
            "reference_sha256": sha(source),
            "classification": "model_interface_present_unreviewed",
            "high_risk_calls_lexical": [],
        })
    ref_text = "".join(json.dumps(r) + "\n" for r in refs)
    inv_text = "".join(json.dumps(r) + "\n" for r in inv)
    (refdir / "references.jsonl").write_text(ref_text)
    (refdir / "manifest.json").write_text(json.dumps({
        "reference_trust": "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY",
        "records_recovered": len(refs),
        "references_jsonl_sha256": sha(ref_text),
    }))
    (invdir / "inventory.jsonl").write_text(inv_text)
    (invdir / "summary.json").write_text(json.dumps({
        "input_references_sha256": sha(ref_text),
        "inventory_jsonl_sha256": sha(inv_text),
    }))
    runs = tmp_path / "runs"
    runs.mkdir()
    return refdir / "references.jsonl", invdir / "inventory.jsonl", runs


def test_exact_split_counts_and_prompts_never_sft(tmp_path):
    refs, inv, runs = fixture_corpus(tmp_path)
    prompts, stats = audit_drkernel(refs, inv)
    assert stats["corpus_records"] == 6
    assert stats["splits"] == {"test": 1, "train": 4, "validation": 1}
    assert len(prompts) == 4
    assert all(p["mode"] == "code_to_code" and p["eligible_for_sft"] is False
               and p["supervised_target_available"] is False for p in prompts)


def test_export_without_curation_has_zero_sft_labels(tmp_path):
    refs, inv, runs = fixture_corpus(tmp_path)
    out = tmp_path / "sft_v47"
    report = prepare(references=refs, inventory=inv, runs_dir=runs,
                     output_dir=out)
    assert report["status"] == "no_curated_supervised_targets"
    assert report["curated_sft_examples"] == 0
    assert report["drkernel"]["eligible_code_input_prompts"] == 4
    assert (out / "sft_train.jsonl").read_text() == ""
    assert len((out / "drkernel_train_prompts.jsonl").read_text().splitlines()) == 4
    assert (out / "summary.json").is_file()


def test_refuse_overwriting_existing_export(tmp_path):
    refs, inv, runs = fixture_corpus(tmp_path)
    out = tmp_path / "sft_v47"
    prepare(references=refs, inventory=inv, runs_dir=runs, output_dir=out)
    with pytest.raises(ValueError, match="NEW dataset directory"):
        prepare(references=refs, inventory=inv, runs_dir=runs, output_dir=out)


def test_mutated_reference_rejected(tmp_path):
    refs, inv, runs = fixture_corpus(tmp_path)
    refs.write_text(refs.read_text().replace("torch.relu", "torch.sin"))
    with pytest.raises(ValueError, match="manifest digest"):
        audit_drkernel(refs, inv)


def test_mutated_inventory_rejected(tmp_path):
    refs, inv, runs = fixture_corpus(tmp_path)
    inv.write_text(inv.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest digest"):
        audit_drkernel(refs, inv)


def test_task_group_cross_split_leak_rejected(tmp_path):
    refs, inv, runs = fixture_corpus(tmp_path)
    rows = [json.loads(s) for s in refs.read_text().splitlines()]
    ir = [json.loads(s) for s in inv.read_text().splitlines()]
    rows[-1]["task_group_id"] = rows[0]["task_group_id"]
    ir[-1]["task_group_id"] = ir[0]["task_group_id"]
    newrefs = "".join(json.dumps(r) + "\n" for r in rows)
    newinv = "".join(json.dumps(r) + "\n" for r in ir)
    refs.write_text(newrefs)
    inv.write_text(newinv)
    (refs.parent / "manifest.json").write_text(json.dumps({
        "reference_trust": "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY",
        "records_recovered": 6, "references_jsonl_sha256": sha(newrefs),
    }))
    (inv.parent / "summary.json").write_text(json.dumps({
        "input_references_sha256": sha(newrefs),
        "inventory_jsonl_sha256": sha(newinv),
    }))
    with pytest.raises(ValueError, match="leakage across splits"):
        audit_drkernel(refs, inv)


def fake_verified_row():
    code = "import torch\ndef candidate(x): return x * x + 2*x + 1\n"
    return {
        "messages": [
            {"role": "user", "content": "Implement polynomial as Triton kernel"},
            {"role": "assistant", "content": code},
        ],
        "metadata": {
            "task_id": "elementwise_polynomial_001",
            "split": "train", "run_id": "run-abc123",
            "source_sha256": sha(code), "suite_passed": True,
            "holdout_excluded": True, "performance_superiority_proven": False,
        }
    }


def test_curated_sft_requires_target_source_hash():
    row = fake_verified_row()
    validate_sft_rows([row])
    row["messages"][-1]["content"] += "# edited"
    with pytest.raises(ValueError, match="reviewed snapshot"):
        validate_sft_rows([row])


def test_curated_sft_requires_train_and_no_holdout():
    row = fake_verified_row()
    row["metadata"]["split"] = "validation"
    with pytest.raises(ValueError, match="outside verified training set"):
        validate_sft_rows([row])


def test_curated_output_from_existing_gated_exporter(tmp_path):
    refs, inv, runs = fixture_corpus(tmp_path)
    manifest = tmp_path / "curation.json"
    manifest.write_text("{}")
    row = fake_verified_row()
    with patch("training.v47_sft_dataset.export_curated", return_value=[row]) as validated:
        report = prepare(references=refs, inventory=inv, runs_dir=runs,
                         output_dir=tmp_path / "curated", curation=manifest)
    assert validated.call_count == 1
    assert report["status"] == "curated_sft_ready"
    assert report["curated_sft_examples"] == 1
    sft = [json.loads(x) for x in (tmp_path / "curated" / "sft_train.jsonl").read_text().splitlines()]
    assert sft == [row]


def test_without_curation_exporter_never_called(tmp_path):
    refs, inv, runs = fixture_corpus(tmp_path)
    with patch("training.v47_sft_dataset.export_curated") as export:
        prepare(references=refs, inventory=inv, runs_dir=runs,
                output_dir=tmp_path / "no-labels")
    export.assert_not_called()


def test_sft_rejects_duplicate_curated_target():
    row = fake_verified_row()
    with pytest.raises(ValueError, match="Repeated curated target"):
        validate_sft_rows([row, row])


def test_whitespace_only_ast_duplicate_across_splits_is_rejected(tmp_path):
    refs, inv, _ = fixture_corpus(tmp_path)
    original = [json.loads(line) for line in refs.read_text().splitlines()]
    inventory = [json.loads(line) for line in inv.read_text().splitlines()]
    # Copy a TRAIN architecture into a TEST record with only formatting
    # changes: the raw SHA changes but the parsed Python AST is identical.
    source = original[0]["python_reference_text"]
    variant = "# innocuous extra comment\\n" + source.replace(
        "return torch.relu", "return  torch.relu")
    assert source != variant
    original[-1]["python_reference_text"] = variant
    original[-1]["source_reference_sha256"] = sha(variant)
    inventory[-1]["reference_sha256"] = sha(variant)
    ref_text = "".join(json.dumps(x) + "\\n" for x in original)
    inv_text = "".join(json.dumps(x) + "\\n" for x in inventory)
    refs.write_text(ref_text)
    inv.write_text(inv_text)
    (refs.parent / "manifest.json").write_text(json.dumps({
        "reference_trust": "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY",
        "records_recovered": 6,
        "references_jsonl_sha256": sha(ref_text),
    }))
    (inv.parent / "summary.json").write_text(json.dumps({
        "input_references_sha256": sha(ref_text),
        "inventory_jsonl_sha256": sha(inv_text),
    }))
    with pytest.raises(ValueError, match="AST-equivalent source leakage"):
        audit_drkernel(refs, inv)

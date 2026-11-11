"""Pure CPU tests: no GPU, torch, imports of recovered source or network."""
import hashlib
import json

import pytest

from training.v41_reference_inventory import inspect_reference, inventory, InventoryError


def _source():
    return '''import torch\nimport torch.nn as nn\nclass Model(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x):\n        return torch.relu(x) * 2\ndef get_inputs():\n    return [torch.randn(4, 4)]\ndef get_init_inputs():\n    return []\n'''


def _write(tmp_path, texts):
    from training.v41_reference_inventory import _semantic_task_hash
    recovery = tmp_path / "recovered"
    recovery.mkdir()
    rows = []
    for i, text in enumerate(texts):
        rows.append({
            "upstream_id": f"drkernel:{i}", "split": "train",
            "python_reference_text": text,
            "source_reference_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "task_group_id": _semantic_task_hash(text, __import__("ast").parse(text)),
            "source_revision": "a" * 40,
            "reference_status": "inert_upstream_untrusted_not_executable",
            "independently_gpu_verified": False,
            "manual_semantics_reviewed": False,
        })
    path = recovery / "references.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    manifest = {"references_jsonl_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "records_recovered": len(rows), "retained_splits": {"train": len(rows)},
                "reference_trust": "UNTRUSTED_UPSTREAM_PYTHON_TEXT_ONLY"}
    (recovery / "manifest.json").write_text(json.dumps(manifest))
    return recovery


def test_inventory_relu_model_signature_and_inert(tmp_path):
    recovery = _write(tmp_path, [_source()])
    summary = inventory(recovery, tmp_path / "inventory")
    assert summary["total_records"] == 1
    assert summary["counts"]["nn_module_inheritance_lexical"] == 1
    assert summary["reference_code_executed"] is False
    result = json.loads((tmp_path / "inventory" / "inventory.jsonl").read_text())
    assert result["forward_signature"]["positional_or_keyword"] == ["self", "x"]
    assert result["model_count"] == 1
    assert result["classification"] == "model_interface_present_unreviewed"
    assert not result["human_reviewed"]


def test_state_random_function_argument_and_structured_return():
    source = '''import torch\nimport torch.nn as nn\ndef condition(x):\n    return x > 0\nclass Model(nn.Module):\n    def __init__(self, func):\n        super().__init__()\n        self.p = nn.Parameter(torch.randn(3))\n        self.func = func\n    def forward(self, x):\n        return (x * self.p, {'b': self.func(x)})\ndef get_inputs():\n    return [torch.randn(3)]\ndef get_init_inputs():\n    return [condition]\n'''
    r = inspect_reference(source)
    assert r["has_nn_parameter_lexical"] is True
    assert r["callable_init_arguments_lexical"] == ["condition"]
    assert r["forward_return_forms_lexical"] == ["tuple"]
    assert "torch.randn" in r["random_calls_lexical"]


def test_unreviewed_text_not_executed(tmp_path):
    marker = tmp_path / "should_not_exist"
    text = _source() + f'\nopen({str(marker)!r}, "w").write("danger")\n'
    recovery = _write(tmp_path, [text])
    result = inventory(recovery, tmp_path / "out")
    assert result["counts"]["high_risk_calls_lexical"] == 1
    assert not marker.exists()


def test_rejects_tampered_raw_file_before_output(tmp_path):
    recovery = _write(tmp_path, [_source()])
    path = recovery / "references.jsonl"
    path.write_text(path.read_text() + " ")
    with pytest.raises(InventoryError, match="SHA-256"):
        inventory(recovery, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_rejects_tampered_hash_with_recomputed_container_digest(tmp_path):
    recovery = _write(tmp_path, [_source()])
    path = recovery / "references.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["task_group_id"] = "f"*64
    path.write_text(json.dumps(rows[0]) + "\n")
    manifest_path = recovery / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["references_jsonl_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(InventoryError, match="AST hash"):
        inventory(recovery, tmp_path / "out")


def test_rejects_duplicate_identity(tmp_path):
    recovery = _write(tmp_path, [_source(), _source()])
    path = recovery / "references.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[1]["upstream_id"] = "drkernel:0"
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    manifest_path = recovery / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["references_jsonl_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(InventoryError, match="duplicate"):
        inventory(recovery, tmp_path / "out")


def test_rejects_symlink(tmp_path):
    recovery = _write(tmp_path, [_source()])
    target = recovery / "references.jsonl"
    copy = recovery / "copy.jsonl"
    target.rename(copy)
    target.symlink_to(copy)
    with pytest.raises(InventoryError, match="non-symlink"):
        inventory(recovery, tmp_path / "out")


def test_syntax_invalid_not_confused_with_valid_model():
    r = inspect_reference("def bad(:\n    pass")
    assert not r["syntax_valid"]
    assert r["model_count"] == 0


def test_model_and_module_count_not_infer_success():
    source = '''import torch.nn as nn\nclass Model(nn.Module):\n    def forward(self, x):\n        return x\nclass Model(nn.Module):\n    def forward(self, x):\n        return x\n'''
    r = inspect_reference(source)
    assert r["model_count"] == 2
    assert r["classification"] == "manual_interface_triage_required"

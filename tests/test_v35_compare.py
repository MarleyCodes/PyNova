"""v0.35 base-versus-adapter: no GPU and no candidate code execution."""
import json
from pathlib import Path
import subprocess

import pytest

from training import v35_compare as c


def test_holdout_identity_and_runner_capability():
    assert len(c.PRIMARY_TASKS) == 8
    assert len(set(c.PRIMARY_TASKS)) == 8
    assert set(c.PRIMARY_TASKS).isdisjoint(c.EXPANSION_TASKS)
    assert len(c.EXPANSION_TASKS) == 16
    assert [c.BY_ID[t].split for t in c.PRIMARY_TASKS[:4]] == ["validation"] * 4
    assert [c.BY_ID[t].split for t in c.PRIMARY_TASKS[4:]] == ["test"] * 4
    assert all(t in c.EVALUATIONS for t in c.PRIMARY_TASKS[:4])
    assert all(t not in c.EVALUATIONS for t in c.PRIMARY_TASKS[4:])


def test_same_prompt_for_both_models_and_required_signature():
    a = c.prompt_for(c.BY_ID["normalization_softmax_001"])
    b = c.prompt_for(c.BY_ID["normalization_softmax_001"])
    assert a == b
    assert "candidate(x)" in a
    assert "torch.softmax(x, dim=-1)" in a
    matmul = c.prompt_for(c.BY_ID["matmul_basic_001"])
    assert "candidate(a, b)" in matmul


def test_extract_code_is_inert_and_fence_safe(tmp_path):
    marker = tmp_path / "must_not_be_created"
    payload = "import triton\nopen(" + repr(str(marker)) + ", 'w').write('BAD')\n"
    src, outcome = c.extract_source(payload)
    assert outcome == "parseable"
    assert "open(" in src
    assert not marker.exists()
    fence = chr(96) * 3
    cleaned, status = c.extract_source("Code:\n" + fence + "python\n"
                                       + payload + fence)
    assert status == "parseable"
    assert cleaned == src
    assert not marker.exists()


def test_static_is_not_gpu_correctness():
    source = "def candidate(x):\n    return x\n"
    result = c.review_static(source, "normalization_softmax_001")
    assert result["python_syntax"] is True
    assert result["candidate_signature"] is True
    assert result["auto_kernel_static"] is False
    bad = c.review_static("def nope(", "normalization_softmax_001")
    assert bad["python_syntax"] is False
    assert bad["auto_kernel_static"] is False
    multi = c.review_static(
        "def candidate(a, b):\n    return a @ b",
        "matmul_basic_001")
    assert multi["candidate_signature"] is True
    assert multi["auto_kernel_static"] is False


def test_results_not_executed_and_hash_persisted(tmp_path):
    root = tmp_path / "first"
    root.mkdir()
    code = "import triton\n\ndef candidate(x):\n    return x\n"
    item = c.record(root, "normalization_softmax_001", "base",
                    code, 100, True, root / "review_requests")
    assert item["static"]["python_syntax"]
    assert item["gpu_correctness"] == "not_tested"
    assert item["reviewable_run"] is None
    assert c.sha_bytes(code.encode()) == item["source_sha256"]
    assert (root / "outputs" / "normalization_softmax_001" /
            "base" / "result.json").exists()
    result = c.aggregate(root)
    assert result["models"]["base"]["generated"] == 1
    assert result["models"]["adapted"]["generated"] == 0
    assert result["is_gpu_capability_improvement_proven"] is False


def test_run_identity_enforces_report_and_weights_hash(tmp_path, monkeypatch):
    from training import rl_pilot
    fake = {
        "model": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "revision": "f"*40, "snapshot": str(tmp_path / ("f"*40))
    }
    (tmp_path / ("f"*40)).mkdir()
    monkeypatch.setattr(rl_pilot, "resolve_checkpoint",
                        lambda _: fake)
    root = tmp_path / "training-run"
    adapter = root / "adapter"
    adapter.mkdir(parents=True)
    weights = adapter / "adapter_model.safetensors"
    weights.write_bytes(b"test only")
    (adapter / "adapter_config.json").write_text(json.dumps({
        "peft_type":"LORA", "task_type":"CAUSAL_LM"}))
    report = root / "report.json"
    report.write_text(json.dumps({
        "status":"complete", "pinned_base":fake, "train_samples":240,
        "adapter_sha256":c.sha_bytes(weights.read_bytes())}))
    assert c.validate_identity(tmp_path / "checkpoint.json", report)[2] == adapter
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        c.validate_identity(tmp_path / "checkpoint.json", report)


def test_shell_script_syntax():
    p = Path(__file__).resolve().parents[1] / "scripts/v35_run_comparison.sh"
    result = subprocess.run(["bash","-n",str(p)],timeout=10,
                            capture_output=True,text=True)
    assert result.returncode == 0, result.stderr

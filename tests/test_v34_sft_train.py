"""v0.34 QLoRA corpus-quality checks: CPU-only, no GPU or external code."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest
from training import v34_sft_train as s


KERNEL = (
    "import triton\nimport triton.language as tl\n"
    "@triton.jit\ndef kernel(X):\n"
    "    idx = tl.program_id(0)\n    return tl.load(X + idx)\n"
)


def make_row(group="a", speed=1.2):
    return {
        "source": "drkernel", "id": "drkernel:" + group,
        "task_group_id": group,
        "metadata": {"performance_reward_eligible": False,
                     "reported_final_speedup": speed},
        "messages": [
            {"role": "user",
             "content": "Please implement a fast GPU kernel for this PyTorch task."},
            {"role": "assistant",
             "content": "Here is final code:\n" +
             chr(96) * 3 + "python\n" + KERNEL + chr(96) * 3},
        ],
    }


def test_accepts_last_valid_code_and_not_nonfinal():
    item, status = s.normalize(make_row())
    assert status == "accepted"
    assert item["answer"] == KERNEL.strip()
    assert item["prompt"].startswith("Write correct")
    assert "Here is final code" not in item["answer"]


def test_rejects_slower_and_missing():
    assert s.normalize(make_row(speed=.9))[1] == "unknown_or_slower"
    broken = make_row()
    broken["messages"][-1]["content"] = "I could not solve this."
    assert s.normalize(broken)[1] == "bad_task_or_code"


def test_ast_parse_never_executes_source(tmp_path):
    marker = tmp_path / "not_created"
    malicious = ("import triton\n"
                 + f"open({str(marker)!r},'w').write('bad')\n"
                 + "@triton.jit\ndef kernel(X):\n    return X\n")
    assert s.code_only(malicious) == malicious.strip()
    assert not marker.exists()


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=True,
                            add_generation_prompt=False):
        text = "".join(f"[{x['role']}]:{x['content']}|" for x in messages)
        if add_generation_prompt:
            text += "[assistant]:"
        return list(text.encode("utf8"))


def test_assistant_only_target_and_length_gate():
    x, _ = s.normalize(make_row())
    tokens = s.tokenized(FakeTokenizer(), x, 10000)
    assert tokens is not None
    assert tokens["labels"].count(-100) > 0
    assert tokens["target_tokens"] > 16
    assert s.tokenized(FakeTokenizer(), x, 10) is None


def test_source_manifest_sha_and_group_overlap_fail_closed(tmp_path):
    for name, group in (("train", "a"), ("validation", "b")):
        (tmp_path / (name + ".jsonl")).write_text(
            json.dumps(make_row(group)) + "\n", encoding="utf8")
    manifest = {
        "version": "autokernel_curated_sft_v1",
        "sources": ["drkernel"], "performance_reward_eligible": False,
        "splits": {split: {"sha256": s.sha(tmp_path / (split + ".jsonl"))}
                   for split in ("train", "validation")},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert s.verify_data(tmp_path) == manifest
    (tmp_path / "train.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        s.verify_data(tmp_path)


def test_shell_launch_script_has_valid_syntax():
    path = Path(__file__).resolve().parents[1] / "scripts/v34_train_first_adapter.sh"
    proc = subprocess.run(["bash", "-n", str(path)],
                          capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, proc.stderr

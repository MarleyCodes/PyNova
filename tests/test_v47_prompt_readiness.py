"""Pure CPU coverage for full-corpus prompt-readiness diagnostics."""
from __future__ import annotations
import hashlib
import json

import pytest

from training.v47_prompt_readiness import summarize


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture_dataset(tmp_path, length=3):
    root = tmp_path / "audit"
    root.mkdir()
    rows = [
        dict(task_id=f"drkernel:{i}", task_group_id=f"group{i}", split="train",
             mode="code_to_code", prompt="Implement Triton: " + ("x" * (30 + i * 20)),
             supervised_target_available=False, eligible_for_sft=False,
             candidate_code_executed=False)
        for i in range(length)
    ]
    blob = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (root / "drkernel_train_prompts.jsonl").write_bytes(blob)
    manifest = dict(
        version="v47_curated_sft_dataset_preparation_v1",
        curated_sft_examples=0,
        files_sha256={"drkernel_train_prompts.jsonl": sha(blob)},
        drkernel={"eligible_code_input_prompts": length}
    )
    (root / "summary.json").write_text(json.dumps(manifest))
    return root


class FakeTokenizer:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        assert tokenize is True
        assert add_generation_prompt is True
        assert len(msgs) == 1 and msgs[0]["role"] == "user"
        return [1] * len(msgs[0]["content"])


def test_profile_uses_source_hash_and_correct_record_count(tmp_path):
    dataset = fixture_dataset(tmp_path)
    observed = summarize(dataset)
    assert observed["status"] == "prompt_length_diagnostic_only"
    assert observed["records"] == observed["task_groups"] == 3
    assert observed["measured_chat_template_token_counts"] is None
    assert observed["prompts_over_total_context"] is None
    assert observed["curated_targets_created"] == 0
    assert observed["training_ready"] is False


def test_optional_token_counts_have_explicit_reserve(tmp_path):
    dataset = fixture_dataset(tmp_path)
    obs = summarize(dataset, tokenizer=FakeTokenizer(), context_budget=90,
                    reserved_target_tokens=30)
    assert obs["tokenizer_used"] is True
    assert obs["measured_chat_template_token_counts"]["max"] == 88
    assert obs["prompts_over_context_after_output_reserve"] == 2
    assert obs["prompts_over_total_context"] == 0


def test_reject_changed_dataset_bytes(tmp_path):
    dataset = fixture_dataset(tmp_path)
    with (dataset / "drkernel_train_prompts.jsonl").open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="Prompt bytes differ"):
        summarize(dataset)


def test_reject_fabricated_training_label(tmp_path):
    dataset = fixture_dataset(tmp_path)
    path = dataset / "drkernel_train_prompts.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    rows[0]["eligible_for_sft"] = True
    data = "".join(json.dumps(x) + "\n" for x in rows).encode()
    path.write_bytes(data)
    manifest_path = dataset / "summary.json"
    meta = json.loads(manifest_path.read_text())
    meta["files_sha256"]["drkernel_train_prompts.jsonl"] = sha(data)
    manifest_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="unpaired, inert"):
        summarize(dataset)


def test_reject_wrong_count_and_duplicate_id(tmp_path):
    dataset = fixture_dataset(tmp_path)
    manifest_path = dataset / "summary.json"
    meta = json.loads(manifest_path.read_text())
    meta["drkernel"]["eligible_code_input_prompts"] = 4
    manifest_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="audited prompt count"):
        summarize(dataset)


@pytest.mark.parametrize("reserve,limit", [(0, 1024), (1024, 1024), (1025, 1024)])
def test_invalid_token_reserve_rejected(tmp_path, reserve, limit):
    with pytest.raises(ValueError, match="Invalid context"):
        summarize(fixture_dataset(tmp_path), context_budget=limit,
                  reserved_target_tokens=reserve)
